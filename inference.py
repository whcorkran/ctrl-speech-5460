"""
ControlSpeech TTS Inference Script with NAR (Non-Autoregressive) Decoder

Based on ControlSpeech paper (arXiv:2406.01205) with NAR decoder.

Inference Pipeline:
1. Text → Phonemes → TextEncoder → text_hidden
2. Style text → SMSD → style_emb
3. Voice prompt → FACodecEncoder → voice_codec → TimbreExtractor → timbre_emb
4. DurationPredictor → durations
5. StyleConditioningPipeline → styled_frames
6. NARDecoder (iterative parallel decoding, timbre via conditional norm Eq.3) → codec tokens
7. FACodecDecoder → audio waveform

Usage:
    python inference.py \
        --checkpoint checkpoints/best_model.pt \
        --text "Hello, this is a test." \
        --style "Speak in a calm and friendly voice." \
        --voice reference_audio.wav \
        --output output.wav
"""

import argparse
import json
import os
from pathlib import Path
from typing import Optional, Tuple, List
import warnings
warnings.filterwarnings("ignore")

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import soundfile as sf
import yaml
import torchaudio

from text_encoder import TextProcessor, TextEncoder, DurationPredictor
from smsd import SMSD
from style_cross_attention import StyleConditioningPipeline
from nar_decoder import NARDecoder, MASK_TOKEN_ID
from timbre_extractor import TimbreExtractor
from data_utils.text_processor import TxtProcessor

# Import Config class for checkpoint loading (needed for pickle)
from train import Config

# FACodec imports
from lib.naturalspeech3_facodec.ns3_codec import FACodecEncoderV2, FACodecDecoderV2
from huggingface_hub import hf_hub_download


# ============================================================================
# Architecture constants (must match training)
# ============================================================================
D_MODEL = 512
D_STYLE = 512
VOCAB_SIZE_AUDIO = 1024
NUM_QUANTIZERS = 6
SAMPLE_RATE = 16000
BERT_MODEL = "bert-base-uncased"
BERT_DIM = 768

# Text Encoder constants
TEXT_N_HEADS = 2
TEXT_D_K = 64
TEXT_D_V = 64
TEXT_D_INNER = 1024
TEXT_KERNEL_SIZE = (9, 1)
TEXT_MAX_SEQ_LEN = 3000

# Duration Predictor constants
DUR_FILTER_SIZE = 256
DUR_KERNEL_SIZE = 3

# SMSD constants
SMSD_HIDDEN_DIM = 512

# Style Conditioning constants
STYLE_NUM_HEADS = 8

# NAR Decoder constants
NAR_N_HEADS = 8
NAR_D_FF = 2048

# NAR generation parameters
DEFAULT_NUM_ITERATIONS = 10  # Number of iterative refinement steps


class FACodecWrapper:
    """
    FACodec encoder/decoder wrapper for inference.
    Handles encoding voice prompts and decoding generated tokens to audio.
    """
    
    def __init__(self, device: str = "cuda", max_seq_len: int = 1024):
        self.device = device
        self.max_seq_len = max_seq_len
        
        print("  Loading FACodec encoder...", end=" ", flush=True)
        self.encoder = FACodecEncoderV2(
            ngf=32,
            up_ratios=[2, 4, 5, 5],
            out_channels=256,
        )
        
        print("decoder...", end=" ", flush=True)
        self.decoder = FACodecDecoderV2(
            in_channels=256,
            upsample_initial_channel=1024,
            ngf=32,
            up_ratios=[5, 5, 4, 2],
            vq_num_q_c=2,
            vq_num_q_p=1,
            vq_num_q_r=3,
            vq_dim=256,
            codebook_dim=8,
            codebook_size_prosody=10,
            codebook_size_content=10,
            codebook_size_residual=10,
            use_gr_x_timbre=True,
            use_gr_residual_f0=True,
            use_gr_residual_phone=True,
        )
        
        # Download and load pretrained weights
        print("downloading weights...", end=" ", flush=True)
        encoder_ckpt = hf_hub_download(
            repo_id="amphion/naturalspeech3_facodec", 
            filename="ns3_facodec_encoder_v2.bin"
        )
        decoder_ckpt = hf_hub_download(
            repo_id="amphion/naturalspeech3_facodec", 
            filename="ns3_facodec_decoder_v2.bin"
        )
        
        self.encoder.load_state_dict(torch.load(encoder_ckpt, weights_only=True))
        self.decoder.load_state_dict(torch.load(decoder_ckpt, weights_only=True))
        
        # Move to device and set eval mode
        self.encoder.to(device).eval().requires_grad_(False)
        self.decoder.to(device).eval().requires_grad_(False)
        
        # Style projection: 256 → 512 (matches training)
        self.style_projection = nn.Sequential(
            nn.Linear(256, 512),
            nn.LayerNorm(512),
        )
        nn.init.xavier_uniform_(self.style_projection[0].weight)
        nn.init.zeros_(self.style_projection[0].bias)
        self.style_projection.to(device).eval()
        
        print("✓")
    
    def encode_audio(self, audio_path: str) -> Tuple[torch.Tensor, torch.Tensor, int]:
        """
        Encode audio file to codec tokens and speaker embedding.
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            codec_tokens: (1, T, 6) codec tokens in ControlSpeech order (may be padded)
            speaker_emb: (1, 512) speaker embedding (after projection)
            actual_length: int, actual number of frames before padding
        """
        # Load and preprocess audio
        audio, orig_sr = torchaudio.load(audio_path)
        audio = audio.mean(dim=0) if audio.dim() > 1 and audio.shape[0] > 1 else audio.squeeze(0)
        
        if orig_sr != SAMPLE_RATE:
            audio = torchaudio.functional.resample(audio.unsqueeze(0), orig_sr, SAMPLE_RATE).squeeze(0)
        
        # Prepare for encoder: (1, 1, T)
        audio_batch = audio.unsqueeze(0).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            # Encode
            enc = self.encoder(audio_batch)
            prosody = self.encoder.get_prosody_feature(audio_batch)
            
            # Align prosody length
            if prosody.shape[2] != enc.shape[2]:
                if prosody.shape[2] > enc.shape[2]:
                    prosody = prosody[:, :, :enc.shape[2]]
                else:
                    prosody = F.pad(prosody, (0, enc.shape[2] - prosody.shape[2]))
            
            # Quantize
            _, vq_id, _, _, spk_emb_256 = self.decoder(enc, prosody, eval_vq=False, vq=True)
            
            # vq_id: (6, 1, T) - prosody(1) + content(2) + residual(3)
            # Reorder to ControlSpeech format: Ys (prosody+residual) + Yc (content)
            prosody_code = vq_id[:1]    # (1, 1, T)
            content_code = vq_id[1:3]   # (2, 1, T)
            residual_code = vq_id[3:]   # (3, 1, T)
            
            # ControlSpeech order: prosody(1) + residual(3) + content(2)
            codec = torch.cat([prosody_code, residual_code, content_code], dim=0)  # (6, 1, T)
            
            # Record actual length before padding
            actual_length = codec.shape[2]
            
            # Truncate/pad to max_seq_len
            if actual_length > self.max_seq_len:
                codec = codec[:, :, :self.max_seq_len]
                actual_length = self.max_seq_len
            elif actual_length < self.max_seq_len:
                codec = F.pad(codec, (0, self.max_seq_len - actual_length))
            
            # Project speaker embedding: 256 → 512
            spk_emb_512 = self.style_projection(spk_emb_256)
            
            # Return in (B, T, 6) format
            codec_tokens = codec.permute(1, 2, 0)  # (1, T, 6)
            
        return codec_tokens, spk_emb_512, actual_length
    
    def decode_tokens(
        self, 
        codec_tokens: torch.Tensor, 
        speaker_emb: torch.Tensor
    ) -> np.ndarray:
        """
        Decode codec tokens to audio waveform.
        
        Args:
            codec_tokens: (1, T, 6) in ControlSpeech order [prosody, residual, content]
            speaker_emb: (1, 256) speaker embedding (original 256-dim, not projected)
            
        Returns:
            audio: numpy array of audio samples
        """
        with torch.no_grad():
            # Convert from (1, T, 6) to (6, 1, T)
            tokens = codec_tokens.permute(2, 0, 1).long()  # (6, 1, T)
            
            # Reorder from ControlSpeech format to FACodec format
            # ControlSpeech: [prosody(1), residual(3), content(2)] = indices [0, 1,2,3, 4,5]
            # FACodec expects: [prosody(1), content(2), residual(3)] = indices [0, 4,5, 1,2,3]
            prosody_tokens = tokens[:1]      # (1, 1, T) - index 0
            residual_tokens = tokens[1:4]    # (3, 1, T) - indices 1,2,3
            content_tokens = tokens[4:]      # (2, 1, T) - indices 4,5
            
            # Reorder to FACodec format
            vq_tokens = torch.cat([prosody_tokens, content_tokens, residual_tokens], dim=0)  # (6, 1, T)
            
            # Convert tokens to embeddings using vq2emb
            embeddings = self.decoder.vq2emb(vq_tokens, use_residual=True)  # (1, 256, T)
            
            # Decode to audio
            audio = self.decoder.inference(embeddings, speaker_emb)  # (1, 1, T_audio)
            
            # Convert to numpy
            audio_np = audio.squeeze().cpu().numpy()
            
            # Normalize
            if np.abs(audio_np).max() > 0:
                audio_np = audio_np / np.abs(audio_np).max() * 0.95
            
        return audio_np


class MambaTTSInference:
    """
    Complete inference pipeline for ControlSpeech + Mamba TTS.
    """
    
    def __init__(
        self,
        checkpoint_path: str,
        config_path: Optional[str] = None,
        device: Optional[str] = None,
        max_audio_len: int = 1024,
    ):
        """
        Initialize inference model.
        
        Args:
            checkpoint_path: Path to trained model checkpoint
            config_path: Optional path to config.yaml
            device: Device to run on ('cuda' or 'cpu')
            max_audio_len: Maximum audio sequence length for FACodec
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_audio_len = max_audio_len
        
        print(f"\n{'='*60}")
        print(f"Loading Mamba TTS Inference Model")
        print(f"{'='*60}")
        print(f"  Device: {self.device}")
        
        # Load checkpoint
        print(f"  Loading checkpoint...", end=" ", flush=True)
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        print("✓")
        
        # Load config - MUST be from checkpoint or explicit config_path
        if config_path:
            with open(config_path, 'r') as f:
                self.config = yaml.safe_load(f)
            print(f"  Loaded config from {config_path}")
        elif "config" in checkpoint:
            self.config = checkpoint["config"]
            print(f"  Using config from checkpoint")
        else:
            raise ValueError(
                "No config found! The checkpoint must contain a 'config' key, "
                "or you must provide --config path. "
                "Using default config could cause architecture mismatches."
            )
        
        # Get config values with nested access - NO FALLBACK DEFAULTS
        def get_config(keys):
            """Get nested config value. Raises error if not found."""
            val = self.config
            path = []
            for key in keys:
                path.append(key)
                if isinstance(val, dict) and key in val:
                    val = val[key]
                elif hasattr(val, key):
                    val = getattr(val, key)
                else:
                    raise KeyError(
                        f"Config key not found: {'.'.join(path)}. "
                        f"Available keys at {'.'.join(path[:-1]) or 'root'}: "
                        f"{list(val.keys()) if isinstance(val, dict) else dir(val)}"
                    )
            return val
        
        # Load phoneme vocabulary
        print(f"  Loading phoneme vocabulary...", end=" ", flush=True)
        vocab_path = get_config(["paths", "phoneme_vocab"])
        self.text_processor = TextProcessor(vocab_path=vocab_path)
        self.txt_processor = TxtProcessor()
        print(f"✓ ({self.text_processor.vocab_size} tokens)")
        
        # Build models - ALL config values are REQUIRED, no defaults
        print(f"  Building TextEncoder...", end=" ", flush=True)
        self.text_encoder = TextEncoder(
            vocab_size=self.text_processor.vocab_size,
            d_model=D_MODEL,
            n_layers=get_config(["model", "text_encoder", "n_layers"]),
            n_head=TEXT_N_HEADS,
            d_k=TEXT_D_K,
            d_v=TEXT_D_V,
            d_inner=TEXT_D_INNER,
            kernel_size=TEXT_KERNEL_SIZE,
            dropout=get_config(["model", "text_encoder", "dropout"]),
            max_seq_len=TEXT_MAX_SEQ_LEN,
        ).to(self.device)
        print("✓")
        
        print(f"  Building DurationPredictor...", end=" ", flush=True)
        self.dur_predictor = DurationPredictor(
            d_model=D_MODEL,
            filter_size=DUR_FILTER_SIZE,
            kernel_size=DUR_KERNEL_SIZE,
            dropout=get_config(["model", "duration_predictor", "dropout"]),
        ).to(self.device)
        print("✓")
        
        print(f"  Building SMSD (loading BERT)...", end=" ", flush=True)
        self.smsd = SMSD(
            bert_model=BERT_MODEL,
            bert_dim=BERT_DIM,
            style_dim=D_STYLE,
            num_mixtures=get_config(["model", "smsd", "num_mixtures"]),
            hidden_dim=SMSD_HIDDEN_DIM,
            dropout=get_config(["model", "smsd", "dropout"]),
            variance_mode=get_config(["model", "smsd", "variance_mode"]),
            freeze_bert=True,
        ).to(self.device)
        print("✓")
        
        print(f"  Building StyleConditioningPipeline...", end=" ", flush=True)
        self.style_pipe = StyleConditioningPipeline(
            d_style=D_STYLE,
            d_model=D_MODEL,
            num_heads=STYLE_NUM_HEADS,
            dropout=get_config(["model", "style_conditioning", "dropout"]),
        ).to(self.device)
        print("✓")
        
        print(f"  Building NARDecoder (bidirectional Transformer)...", end=" ", flush=True)
        self.decoder = NARDecoder(
            vocab_size_audio=VOCAB_SIZE_AUDIO,
            d_model=D_MODEL,
            n_layers=get_config(["model", "mamba_decoder", "n_layers"]),  # Reuse config key
            n_heads=NAR_N_HEADS,
            d_ff=NAR_D_FF,
            max_len=get_config(["model", "mamba_decoder", "max_len"]),
            num_quantizers=NUM_QUANTIZERS,
            dropout=0.0,  # No dropout at inference
        ).to(self.device)
        print("✓")
        
        print(f"  Building TimbreExtractor (Conformer-based)...", end=" ", flush=True)
        self.timbre_extractor = TimbreExtractor(
            vocab_size=VOCAB_SIZE_AUDIO,
            d_model=D_MODEL,
            n_layers=4,  # Conformer blocks for timbre extraction
            n_heads=8,
            num_quantizers=NUM_QUANTIZERS,
            dropout=0.0,  # No dropout at inference
        ).to(self.device)
        print("✓")
        
        # Load weights (handle DDP "module." prefix)
        def strip_ddp_prefix(state_dict):
            """Remove 'module.' prefix from DDP-saved checkpoints."""
            new_state = {}
            for k, v in state_dict.items():
                if k.startswith("module."):
                    new_state[k[7:]] = v
                else:
                    new_state[k] = v
            return new_state
        
        print(f"  Loading model weights...", end=" ", flush=True)
        self.text_encoder.load_state_dict(strip_ddp_prefix(checkpoint["text_encoder"]))
        self.dur_predictor.load_state_dict(strip_ddp_prefix(checkpoint["dur_predictor"]))
        self.smsd.load_state_dict(strip_ddp_prefix(checkpoint["smsd"]))
        self.style_pipe.load_state_dict(strip_ddp_prefix(checkpoint["style_pipe"]))
        self.decoder.load_state_dict(strip_ddp_prefix(checkpoint["decoder"]))
        self.timbre_extractor.load_state_dict(strip_ddp_prefix(checkpoint["timbre_extractor"]))
        print("✓")
        
        # Set to eval mode
        self.text_encoder.eval()
        self.dur_predictor.eval()
        self.smsd.eval()
        self.style_pipe.eval()
        self.decoder.eval()
        self.timbre_extractor.eval()
        
        # Initialize FACodec
        print(f"  Initializing FACodec...")
        self.facodec = FACodecWrapper(device=self.device, max_seq_len=max_audio_len)
        
        print(f"{'='*60}")
        print(f"✓ Model loaded successfully!")
        print(f"{'='*60}\n")
    
    def text_to_phonemes(self, text: str) -> Tuple[List[int], str]:
        """Convert text to phoneme IDs."""
        # Use TxtProcessor for G2P conversion
        ph_str, _, _, _, _ = self.txt_processor.txt_to_ph(text)
        phonemes = ph_str.split()
        
        # Convert to IDs
        phoneme_ids = self.text_processor.phonemes_to_ids(phonemes)
        
        return phoneme_ids, ph_str
    
    # NOTE: embed_voice_tokens removed - per ControlSpeech paper (Figure 2c),
    # timbre is ADDED to decoder output, not cross-attended via embedded tokens.
    # We use spk_emb (512-dim from FACodec) directly as timbre_emb.
    
    @torch.no_grad()
    def generate(
        self,
        text: str,
        style_text: str,
        voice_audio_path: str,
        num_iterations: int = DEFAULT_NUM_ITERATIONS,
        temperature: float = 0.8,
        top_k: Optional[int] = 50,
        top_p: Optional[float] = 0.9,
        duration_scale: float = 1.0,
    ) -> Tuple[np.ndarray, dict]:
        """
        Generate speech from text using NAR (Non-Autoregressive) iterative decoding.
        
        Args:
            text: Content text to synthesize
            style_text: Style description (e.g., "speak calmly and clearly")
            voice_audio_path: Path to reference audio for voice cloning
            num_iterations: Number of iterative refinement steps (default: 10)
            temperature: Sampling temperature
            top_k: Top-k sampling (None to disable)
            top_p: Nucleus sampling threshold (None to disable)
            duration_scale: Scale factor for predicted durations
            
        Returns:
            audio: Generated audio waveform (numpy array)
            info: Dictionary with generation info
        """
        self.num_iterations = num_iterations  # Store for use in generation
        print(f"\n--- Generating Speech ---")
        print(f"Text: \"{text}\"")
        print(f"Style: \"{style_text}\"")
        print(f"Voice: {voice_audio_path}")
        
        # 1. Text → Phonemes → TextEncoder
        print("  [1/7] Converting text to phonemes...", end=" ", flush=True)
        phoneme_ids, ph_str = self.text_to_phonemes(text)
        phoneme_ids_tensor = torch.LongTensor([phoneme_ids]).to(self.device)
        phoneme_mask = torch.zeros_like(phoneme_ids_tensor, dtype=torch.bool)
        print(f"✓ ({len(phoneme_ids)} phonemes)")
        
        print("  [2/7] Encoding text...", end=" ", flush=True)
        text_hidden = self.text_encoder(phoneme_ids_tensor, mask=phoneme_mask)
        print("✓")
        
        # 2. Style text → SMSD → style_emb
        print("  [3/7] Generating style embedding...", end=" ", flush=True)
        style_emb = self.smsd([style_text])  # (1, 512)
        print("✓")
        
        # 3. Voice prompt → FACodec → TimbreExtractor
        # Per ControlSpeech paper (Figure 2c): Timbre is ADDED to decoder output
        # Paper (Appendix F): "The timbre extractor consists of several conformer blocks"
        print("  [4/7] Encoding voice prompt...", end=" ", flush=True)
        voice_codec, _, voice_actual_len = self.facodec.encode_audio(voice_audio_path)
        # voice_codec: (1, T, 6) codec tokens
        
        # Extract timbre using conformer-based timbre extractor (per paper)
        # Mask: True for actual frames, False for padding
        num_frames = voice_codec.shape[1]  # Padded length (e.g., 200)
        voice_mask = torch.zeros(1, num_frames, dtype=torch.bool, device=self.device)
        voice_mask[0, :voice_actual_len] = True  # Only actual frames are valid
        timbre_emb = self.timbre_extractor(voice_codec, voice_mask)  # (1, 512)
        print(f"✓ ({voice_actual_len} frames)")
        
        # Get original 256-dim speaker embedding for FACodec decoder
        audio, orig_sr = torchaudio.load(voice_audio_path)
        audio = audio.mean(dim=0) if audio.dim() > 1 else audio.squeeze(0)
        if orig_sr != SAMPLE_RATE:
            audio = torchaudio.functional.resample(audio.unsqueeze(0), orig_sr, SAMPLE_RATE).squeeze(0)
        audio_batch = audio.unsqueeze(0).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            enc = self.facodec.encoder(audio_batch)
            prosody = self.facodec.encoder.get_prosody_feature(audio_batch)
            if prosody.shape[2] != enc.shape[2]:
                if prosody.shape[2] > enc.shape[2]:
                    prosody = prosody[:, :, :enc.shape[2]]
                else:
                    prosody = F.pad(prosody, (0, enc.shape[2] - prosody.shape[2]))
            _, _, _, _, spk_emb_256 = self.facodec.decoder(enc, prosody, eval_vq=False, vq=True)
        
        # 4. Stage 1: Apply style to text BEFORE duration prediction
        # Per ControlSpeech paper, duration predictor sees styled features
        # so that speaking rate varies with style (fast/slow/excited/calm)
        styled_text, style_K, style_V = self.style_pipe.apply_style_to_text(
            text_hidden, style_emb, text_mask=phoneme_mask
        )
        
        # 5. Duration prediction (now uses STYLED text)
        print("  [5/7] Predicting durations...", end=" ", flush=True)
        log_dur_pred = self.dur_predictor(styled_text, mask=phoneme_mask)
        durations = torch.exp(log_dur_pred).clamp(min=1.0) * duration_scale
        total_frames = int(durations.sum().item())
        print(f"✓ ({total_frames} frames)")
        
        # 6. Stage 2: Length regulation + second cross-attention
        print("  [6/7] Applying style conditioning...", end=" ", flush=True)
        styled_frames, frame_lengths = self.style_pipe.apply_length_regulation(
            styled_text, durations, style_K, style_V
        )
        
        # Create frame mask
        max_frame = styled_frames.shape[1]
        frame_mask = torch.arange(max_frame, device=self.device)[None, :] < frame_lengths[:, None]
        print("✓")
        
        # 6. NAR Iterative Generation (MaskGIT-style)
        # Per ControlSpeech paper: cross-attend to styled_frames, timbre via conditional norm (Eq. 3)
        print(f"  [7/7] Generating tokens (iterative NAR)...", end=" ", flush=True)
        
        # Determine token count based on frame length
        num_frames = int(frame_lengths[0].item())
        total_tokens = num_frames * NUM_QUANTIZERS  # T-major layout
        
        # Use NAR decoder generation
        num_iterations = getattr(self, 'num_iterations', DEFAULT_NUM_ITERATIONS)
        
        # Try all-at-once first (simpler, works with early training)
        generated_tokens = self.decoder.generate(
            styled_frames=styled_frames,
            num_frames=num_frames,
            styled_mask=frame_mask,
            timbre_emb=timbre_emb,
            num_iterations=num_iterations,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
        )  # (1, T*Q) in T-major layout
        
        num_tokens = generated_tokens.shape[1]
        num_time_steps = num_tokens // NUM_QUANTIZERS
        print(f"✓ ({num_tokens} tokens, {num_time_steps} time steps, {num_iterations} iterations)")
        
        # Reshape tokens from T-major (1, T*Q) to (1, T, Q)
        # T-major: [t0_q0, t0_q1, ..., t0_q5, t1_q0, t1_q1, ..., t1_q5, ...]
        # Direct reshape to (1, T, 6) for FACodec
        codec_tokens = generated_tokens.view(1, num_time_steps, NUM_QUANTIZERS)  # (1, T, Q)
        
        # DEBUG: Print token statistics
        print(f"  [DEBUG] Token diversity per quantizer:")
        for q in range(NUM_QUANTIZERS):
            vals = codec_tokens[0, :, q].cpu().numpy()
            unique = len(set(vals.tolist()))
            print(f"    Q{q}: unique={unique}/{num_time_steps}, mean={vals.mean():.1f}, std={vals.std():.1f}")
        
        # 7. Decode to audio
        print("  Decoding to audio...", end=" ", flush=True)
        audio = self.facodec.decode_tokens(codec_tokens, spk_emb_256)
        duration_sec = len(audio) / SAMPLE_RATE
        print(f"✓ ({duration_sec:.2f}s)")
        
        info = {
            "phonemes": ph_str,
            "num_phonemes": len(phoneme_ids),
            "num_frames": total_frames,
            "num_tokens": num_tokens,
            "num_time_steps": num_time_steps,
            "duration_seconds": duration_sec,
            "sample_rate": SAMPLE_RATE,
        }
        
        return audio, info
    
    def synthesize(
        self,
        text: str,
        style_text: str,
        voice_audio_path: str,
        output_path: str,
        **kwargs
    ) -> Tuple[np.ndarray, int]:
        """
        Synthesize speech and save to file.
        
        Args:
            text: Content text to synthesize
            style_text: Style description
            voice_audio_path: Reference audio for voice cloning
            output_path: Path to save output audio
            **kwargs: Additional arguments for generate()
            
        Returns:
            audio: Generated audio
            sample_rate: Sample rate
        """
        audio, info = self.generate(text, style_text, voice_audio_path, **kwargs)
        
        # Save audio
        sf.write(output_path, audio, SAMPLE_RATE)
        print(f"\n✓ Saved audio to {output_path}")
        print(f"  Duration: {info['duration_seconds']:.2f}s")
        print(f"  Phonemes: {info['num_phonemes']}")
        print(f"  Frames: {info['num_frames']}")
        
        return audio, SAMPLE_RATE


def main():
    parser = argparse.ArgumentParser(
        description="ControlSpeech + Mamba TTS Inference",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--checkpoint", "-c",
        type=str,
        required=True,
        help="Path to trained model checkpoint (.pt file)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to config.yaml (optional)",
    )
    parser.add_argument(
        "--text", "-t",
        type=str,
        required=True,
        help="Text to synthesize",
    )
    parser.add_argument(
        "--style", "-s",
        type=str,
        required=True,
        help="Style description (e.g., 'speak calmly and clearly')",
    )
    parser.add_argument(
        "--voice", "-v",
        type=str,
        required=True,
        help="Path to reference audio for voice cloning",
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default="output.wav",
        help="Output audio file path",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device ('cuda' or 'cpu', default: auto-detect)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.8,
        help="Sampling temperature (default: 0.8)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=50,
        help="Top-k sampling (default: 50, 0 to disable)",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=0.9,
        help="Nucleus sampling threshold (default: 0.9, 0 to disable)",
    )
    parser.add_argument(
        "--duration-scale",
        type=float,
        default=1.0,
        help="Duration scale factor (default: 1.0)",
    )
    parser.add_argument(
        "--num-iterations",
        type=int,
        default=DEFAULT_NUM_ITERATIONS,
        help=f"Number of NAR refinement iterations (default: {DEFAULT_NUM_ITERATIONS})",
    )
    
    args = parser.parse_args()
    
    # Initialize model
    model = MambaTTSInference(
        checkpoint_path=args.checkpoint,
        config_path=args.config,
        device=args.device,
    )
    
    # Synthesize with NAR
    model.synthesize(
        text=args.text,
        style_text=args.style,
        voice_audio_path=args.voice,
        output_path=args.output,
        temperature=args.temperature,
        top_k=args.top_k if args.top_k > 0 else None,
        top_p=args.top_p if args.top_p > 0 else None,
        duration_scale=args.duration_scale,
        num_iterations=args.num_iterations,
    )


if __name__ == "__main__":
    main()
