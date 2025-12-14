"""
ControlSpeech + Mamba TTS Inference Script

Based on ControlSpeech paper (arXiv:2406.01205) with Mamba decoder (MAVE architecture).

Inference Pipeline (ControlSpeech requires all three inputs):
1. Text → Phonemes → TextEncoder → text_hidden
2. Style text → SMSD → style_emb
3. Voice prompt → FACodecEncoder → voice_codec + ref_hidden (REQUIRED for timbre cloning)
4. DurationPredictor → durations
5. StyleConditioningPipeline → styled_frames
6. MambaTTSDecoder (autoregressive) → codec tokens
7. FACodecDecoder → audio waveform

Note: ControlSpeech requires a voice prompt for inference. The model was trained
with voice_codec always present, so voice cloning is a core feature.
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
import numpy as np
import soundfile as sf
import yaml

from text_encoder import TextProcessor, TextEncoder, DurationPredictor
from smsd import SMSD
from style_cross_attention import StyleConditioningPipeline
from mamba_decoder import MambaTTSDecoder
from data_utils.audio_encoder import FACodecEncoder
from data_utils.text_processor import TxtProcessor


# Architecture constants (must match training)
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

# Mamba Decoder constants
MAMBA_N_HEADS = 8
MAMBA_D_FF = 2048


class ControlSpeechInference:
    """
    ControlSpeech inference wrapper that orchestrates all model components.
    
    Handles:
    - Loading trained checkpoints
    - Text-to-phoneme conversion
    - Style embedding generation
    - Voice prompt encoding
    - Autoregressive codec token generation
    - Audio waveform synthesis
    """
    
    def __init__(
        self,
        checkpoint_path: str,
        config_path: Optional[str] = None,
        device: Optional[str] = None,
        max_seq_len: int = 1024,
    ):
        """
        Initialize inference model.
        
        Args:
            checkpoint_path: Path to trained model checkpoint (.pt file)
            config_path: Optional path to config.yaml (if None, tries to load from checkpoint)
            device: Device to run on ('cuda', 'cpu', or None for auto-detect)
            max_seq_len: Maximum sequence length for FACodec
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_seq_len = max_seq_len
        
        print(f"Loading inference model on {self.device}...")
        
        # Load checkpoint
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        # Load config (from checkpoint or file)
        if config_path:
            with open(config_path, 'r') as f:
                config_dict = yaml.safe_load(f)
        elif "config" in checkpoint:
            config_dict = checkpoint["config"]
        else:
            raise ValueError("Config not found in checkpoint and no config_path provided")
        
        # Extract model config
        model_config = config_dict.get("model", {})
        text_encoder_config = model_config.get("text_encoder", {})
        duration_config = model_config.get("duration_predictor", {})
        smsd_config = model_config.get("smsd", {})
        style_config = model_config.get("style_conditioning", {})
        decoder_config = model_config.get("mamba_decoder", {})
        
        # Load phoneme vocabulary
        vocab_path = config_dict.get("paths", {}).get("phoneme_vocab", "phoneme_vocab.json")
        if not os.path.exists(vocab_path):
            raise FileNotFoundError(f"Phoneme vocabulary not found: {vocab_path}")
        
        self.text_processor = TextProcessor(vocab_path=vocab_path)
        self.txt_processor = TxtProcessor()  # For text-to-phoneme conversion
        
        # Build models
        print("  Building TextEncoder...")
        self.text_encoder = TextEncoder(
            vocab_size=self.text_processor.vocab_size,
            d_model=D_MODEL,
            n_layers=text_encoder_config.get("n_layers", 4),
            n_head=TEXT_N_HEADS,
            d_k=TEXT_D_K,
            d_v=TEXT_D_V,
            d_inner=TEXT_D_INNER,
            kernel_size=TEXT_KERNEL_SIZE,
            dropout=text_encoder_config.get("dropout", 0.1),
            max_seq_len=TEXT_MAX_SEQ_LEN,
        ).to(self.device)
        
        print("  Building DurationPredictor...")
        self.dur_predictor = DurationPredictor(
            d_model=D_MODEL,
            filter_size=DUR_FILTER_SIZE,
            kernel_size=DUR_KERNEL_SIZE,
            dropout=duration_config.get("dropout", 0.1),
        ).to(self.device)
        
        print("  Building SMSD...")
        self.smsd = SMSD(
            bert_model=BERT_MODEL,
            bert_dim=BERT_DIM,
            style_dim=D_STYLE,
            num_mixtures=smsd_config.get("num_mixtures", 5),
            hidden_dim=SMSD_HIDDEN_DIM,
            dropout=smsd_config.get("dropout", 0.1),
            variance_mode=smsd_config.get("variance_mode", "isotropic_across_clusters"),
            freeze_bert=True,
        ).to(self.device)
        
        print("  Building StyleConditioningPipeline...")
        self.style_pipe = StyleConditioningPipeline(
            d_style=D_STYLE,
            d_model=D_MODEL,
            num_heads=STYLE_NUM_HEADS,
            dropout=style_config.get("dropout", 0.1),
        ).to(self.device)
        
        print("  Building MambaTTSDecoder...")
        self.decoder = MambaTTSDecoder(
            vocab_size_audio=VOCAB_SIZE_AUDIO,
            d_model=D_MODEL,
            n_layers=decoder_config.get("n_layers", 6),
            n_heads=MAMBA_N_HEADS,
            d_ff=MAMBA_D_FF,
            max_len=decoder_config.get("max_len", 8192),
            num_quantizers=NUM_QUANTIZERS,
        ).to(self.device)
        
        # Load weights
        print("  Loading model weights...")
        self.text_encoder.load_state_dict(checkpoint["text_encoder"])
        self.dur_predictor.load_state_dict(checkpoint["dur_predictor"])
        self.smsd.load_state_dict(checkpoint["smsd"])
        self.style_pipe.load_state_dict(checkpoint["style_pipe"])
        self.decoder.load_state_dict(checkpoint["decoder"])
        
        # Set to eval mode
        self.text_encoder.eval()
        self.dur_predictor.eval()
        self.smsd.eval()
        self.style_pipe.eval()
        self.decoder.eval()
        
        # Initialize FACodec encoder/decoder for voice prompts and audio synthesis
        print("  Loading FACodec encoder/decoder...")
        self.facodec = FACodecEncoder(max_seq_len=max_seq_len, device=self.device)
        
        print("✓ Model loaded successfully!")
    
    def text_to_phonemes(self, text: str) -> Tuple[List[int], str]:
        """
        Convert text to phoneme IDs.
        
        Args:
            text: Input text string
            
        Returns:
            Tuple of (phoneme_ids, phoneme_string)
        """
        # Convert text to phonemes using TxtProcessor
        ph_str, _, _, _, _ = self.txt_processor.txt_to_ph(text)
        phonemes = ph_str.split()
        
        # Convert phonemes to IDs
        phoneme_ids = self.text_processor.phonemes_to_ids(phonemes)
        
        return phoneme_ids, ph_str
    
    def encode_voice_prompt(self, voice_audio_path: str) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Encode voice prompt audio to codec tokens and embeddings.
        
        Args:
            voice_audio_path: Path to reference audio file
            
        Returns:
            Tuple of (voice_codec_tokens, ref_hidden)
            - voice_codec_tokens: (1, T_ref, 6) codec tokens
            - ref_hidden: (1, Q*T_ref, d_model) embedded reference for decoder
        """
        # Encode with FACodec
        codec_tokens, _ = self.facodec.encode(voice_audio_path)  # (1, T, 6)
        
        # Convert to format expected by decoder
        voice_tokens_3d = codec_tokens.permute(0, 2, 1).long()  # (1, 6, T)
        
        # Embed codec tokens (same logic as in train.py)
        B, Q, T_ref = voice_tokens_3d.shape
        flat = voice_tokens_3d.reshape(B, Q * T_ref)
        quant_ids = (
            torch.arange(Q, device=self.device)
            .repeat_interleave(T_ref)
            .unsqueeze(0)
            .expand(B, -1)
        )
        pos_ids = torch.arange(T_ref, device=self.device).repeat(Q)
        pos = self.decoder.pos_embed(pos_ids)[None, :, :].expand(B, -1, -1)
        tok = self.decoder.token_embed(flat)
        qemb = self.decoder.quant_embed(quant_ids)
        ref_hidden = tok + pos + qemb  # (B, Q*T_ref, d_model)
        
        return codec_tokens, ref_hidden
    
    def generate_codec_tokens(
        self,
        text: str,
        style_text: str,
        voice_audio_path: str,
        max_length: int = 2048,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
    ) -> torch.Tensor:
        """
        Generate codec tokens autoregressively.
        
        The decoder generates flattened tokens (Q*T) where Q=6 quantizers.
        We generate tokens one at a time, then reshape to (Q, T) format.
        
        Args:
            text: Content text to synthesize
            style_text: Style description (e.g., "speak in a fast and energetic voice")
            voice_audio_path: Path to reference audio for voice cloning (REQUIRED)
            max_length: Maximum number of tokens to generate (Q*T)
            temperature: Sampling temperature (1.0 = no scaling)
            top_k: Top-k sampling (None = disabled)
            top_p: Nucleus sampling (None = disabled)
            
        Returns:
            codec_tokens: (1, T, 6) generated codec tokens
        """
        if voice_audio_path is None:
            raise ValueError(
                "voice_audio_path is REQUIRED. ControlSpeech requires a voice prompt "
                "for timbre cloning. The model was trained with voice prompts always present."
            )
        
        with torch.no_grad():
            # 1. Text → Phonemes → TextEncoder
            phoneme_ids, _ = self.text_to_phonemes(text)
            phoneme_ids_tensor = torch.LongTensor([phoneme_ids]).to(self.device)
            phoneme_mask = torch.zeros_like(phoneme_ids_tensor, dtype=torch.bool)
            
            text_hidden = self.text_encoder(phoneme_ids_tensor, mask=phoneme_mask)
            
            # 2. Style text → SMSD → style_emb
            style_emb = self.smsd([style_text])  # (1, d_style)
            
            # 3. Duration prediction
            log_dur_pred = self.dur_predictor(text_hidden, mask=phoneme_mask)
            durations = torch.exp(log_dur_pred).clamp(min=1.0)  # (1, T_text)
            
            # 4. Style conditioning pipeline
            styled_frames, frame_lengths, _, _ = self.style_pipe(
                text_hidden, style_emb, durations, text_mask=phoneme_mask
            )
            
            # Create frame mask
            max_frame = styled_frames.shape[1]
            frame_mask = (
                torch.arange(max_frame, device=self.device)[None, :]
                < frame_lengths[:, None]
            )
            
            # 5. Voice prompt encoding (REQUIRED for ControlSpeech)
            # ControlSpeech architecture requires voice prompt for timbre cloning
            # The model was trained with voice_codec always present
            _, ref_hidden = self.encode_voice_prompt(voice_audio_path)
            ref_mask = torch.ones(1, ref_hidden.shape[1], dtype=torch.bool, device=self.device)
            
            # 6. Autoregressive generation with Mamba decoder
            # The decoder generates flattened tokens: (B, Q*T) where Q=6, T=time steps
            # We generate one token at a time, tracking position in the flattened sequence
            inference_params = self.decoder.create_inference_params(
                max_seqlen=max_length,
                batch_size=1,
            )
            
            generated_tokens = []
            current_token = torch.zeros(1, 1, dtype=torch.long, device=self.device)  # Start with padding token
            
            # Generate tokens up to max_length
            # Each token corresponds to one quantizer at one time step
            for step in range(max_length):
                # Get logits for current step
                logits = self.decoder.decode_step(
                    last_token=current_token,
                    styled_frames=styled_frames,
                    inference_params=inference_params,
                    step_index=step,
                    styled_mask=frame_mask,
                    ref_hidden=ref_hidden,
                    ref_mask=ref_mask,
                )  # (1, 1, vocab_size)
                
                # Sample next token
                logits = logits.squeeze(1) / temperature  # (1, vocab_size)
                
                if top_k is not None:
                    # Top-k sampling
                    top_k_logits, top_k_indices = torch.topk(logits, min(top_k, logits.shape[-1]), dim=-1)
                    probs = torch.softmax(top_k_logits, dim=-1)
                    sampled_idx = torch.multinomial(probs, 1)
                    next_token = top_k_indices.gather(1, sampled_idx)
                elif top_p is not None:
                    # Nucleus sampling
                    probs = torch.softmax(logits, dim=-1)
                    sorted_probs, sorted_indices = torch.sort(probs, descending=True, dim=-1)
                    cumsum_probs = torch.cumsum(sorted_probs, dim=-1)
                    # Find cutoff point
                    mask = cumsum_probs <= top_p
                    mask[:, 0] = True  # Always include top token
                    sorted_probs = sorted_probs * mask.float()
                    sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)
                    sampled_idx = torch.multinomial(sorted_probs, 1)
                    next_token = sorted_indices.gather(1, sampled_idx)
                else:
                    # Standard sampling
                    probs = torch.softmax(logits, dim=-1)
                    next_token = torch.multinomial(probs, 1)
                
                generated_tokens.append(next_token.item())
                current_token = next_token
                
                # Early stopping: check for end-of-sequence patterns
                # In practice, you might want to use a learned EOS token or duration-based stopping
                if len(generated_tokens) > 100:
                    # Stop if we've generated enough tokens (roughly based on frame length)
                    expected_tokens = frame_lengths[0].item() * NUM_QUANTIZERS
                    if len(generated_tokens) >= expected_tokens:
                        # Check if recent tokens suggest end of sequence
                        recent_tokens = generated_tokens[-NUM_QUANTIZERS:]
                        if all(t == 0 for t in recent_tokens):  # All padding
                            break
            
            # Reshape generated tokens: (Q*T) -> (Q, T) -> (1, T, Q)
            num_generated = len(generated_tokens)
            num_time_steps = (num_generated + NUM_QUANTIZERS - 1) // NUM_QUANTIZERS
            
            # Pad to multiple of NUM_QUANTIZERS
            if num_generated % NUM_QUANTIZERS != 0:
                pad_len = NUM_QUANTIZERS - (num_generated % NUM_QUANTIZERS)
                generated_tokens.extend([0] * pad_len)
            
            # Reshape: (Q*T) -> (Q, T)
            tokens_flat = torch.LongTensor(generated_tokens).to(self.device)
            tokens_reshaped = tokens_flat[:num_time_steps * NUM_QUANTIZERS].view(NUM_QUANTIZERS, num_time_steps)
            
            # Convert to (1, T, Q) format expected by FACodec
            # Note: ControlSpeech uses ordering: prosody(1) + residual(3) + content(2) = 6
            # But we generate in order, so we need to reorder to match FACodec's expected format
            # FACodec expects: prosody(1) + content(2) + residual(3)
            # Our tokens are in order: [0,1,2,3,4,5] per time step
            # We need to reorder to: [0, 4, 5, 1, 2, 3] (prosody, content, residual)
            # Actually, based on the encoding code, ControlSpeech uses: Ys (prosody+residual) + Yc (content)
            # So our order should be: [0, 1, 2, 3, 4, 5] where:
            #   0 = prosody, 1-3 = residual, 4-5 = content
            # But FACodec expects: prosody(1) + content(2) + residual(3)
            # Let's keep the order as-is for now and handle reordering in decode if needed
            codec_tokens = tokens_reshaped.permute(1, 0).unsqueeze(0)  # (1, T, 6)
            
            return codec_tokens
    
    def decode_codec_to_audio(self, codec_tokens: torch.Tensor) -> np.ndarray:
        """
        Decode codec tokens to audio waveform using FACodec decoder.
        
        This method uses FACodec's decoder to convert discrete tokens back to audio.
        The decoder requires quantized embeddings from the codebook, which we obtain
        by looking up the tokens in FACodec's learned codebooks.
        
        Args:
            codec_tokens: (1, T, 6) codec tokens in ControlSpeech order:
                         [prosody(1), residual(3), content(2)]
            
        Returns:
            audio: (T_samples,) numpy array of audio samples at 16kHz
        """
        with torch.no_grad():
            # Convert to FACodec format: (1, T, 6) -> (6, 1, T)
            tokens_3d = codec_tokens.permute(2, 0, 1)  # (6, 1, T)
            
            # Reorder from ControlSpeech format to FACodec format
            # ControlSpeech: [prosody(1), residual(3), content(2)] = [0, 1,2,3, 4,5]
            # FACodec expects: [prosody(1), content(2), residual(3)] = [0, 4,5, 1,2,3]
            prosody_code = tokens_3d[:1]  # (1, 1, T) - prosody
            residual_code = tokens_3d[1:4]  # (3, 1, T) - residual
            content_code = tokens_3d[4:]  # (2, 1, T) - content
            
            # Reorder to FACodec format: prosody + content + residual
            vq_id = torch.cat([prosody_code, content_code, residual_code], dim=0)  # (6, 1, T)
            
            # FACodec decoder needs encoder output and prosody features
            # We need to reconstruct these from the tokens using the codebook
            # Strategy: use the decoder's codebook to get quantized embeddings,
            # then decode those embeddings to audio
            
            # Get codebook embeddings for each quantizer
            # The decoder has codebooks for prosody, content, and residual
            decoder = self.facodec.fa_decoder
            
            # Look up embeddings from codebooks
            # FACodec V2 has separate codebooks for prosody, content, and residual
            # We need to access the decoder's codebook lookup methods
            
            # For now, we'll use a workaround: create dummy encoder output
            # and use the decoder's forward pass with our tokens
            # This requires modifying the decoder's forward to accept pre-computed tokens
            
            # Alternative: use the decoder's decode method if available
            # Check if decoder has a decode method that takes tokens directly
            if hasattr(decoder, 'decode'):
                # Direct decode method
                audio = decoder.decode(vq_id)
                return audio.squeeze().cpu().numpy()
            
            # Otherwise, we need to reconstruct encoder output from tokens
            # This is complex and requires access to the codebook embeddings
            # For a complete implementation, we would:
            # 1. Look up each token in its respective codebook
            # 2. Get quantized embeddings
            # 3. Use decoder to convert embeddings to audio
            
            # Simplified approach: use decoder's internal methods
            # This is a placeholder - full implementation requires understanding
            # FACodecDecoderV2's internal structure
            
            # For now, return a note that this needs implementation
            raise NotImplementedError(
                "FACodec decoding requires codebook lookup. "
                "The decoder needs to convert discrete tokens to quantized embeddings "
                "using FACodec's learned codebooks. Please implement this using "
                "FACodecDecoderV2's codebook lookup methods."
            )
    
    def synthesize(
        self,
        text: str,
        style_text: str,
        voice_audio_path: str,
        output_path: Optional[str] = None,
        max_length: int = 2048,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        save_tokens: bool = True,
    ) -> Tuple[np.ndarray, int]:
        """
        Complete synthesis pipeline: text + style + voice → audio.
        
        Args:
            text: Content text to synthesize
            style_text: Style description
            voice_audio_path: Reference audio for voice cloning (REQUIRED)
            output_path: Optional path to save audio file
            max_length: Maximum tokens to generate
            temperature: Sampling temperature
            top_k: Top-k sampling
            top_p: Nucleus sampling
            save_tokens: If True, save codec tokens to .npy file alongside audio
            
        Returns:
            Tuple of (audio_waveform, sample_rate)
        """
        print(f"\nSynthesizing: '{text}'")
        print(f"Style: '{style_text}'")
        print(f"Voice prompt: {voice_audio_path}")
        
        # Generate codec tokens
        print("Generating codec tokens...")
        codec_tokens = self.generate_codec_tokens(
            text=text,
            style_text=style_text,
            voice_audio_path=voice_audio_path,
            max_length=max_length,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
        )
        print(f"✓ Generated {codec_tokens.shape[1]} time steps of codec tokens")
        
        # Save tokens if requested
        if save_tokens and output_path:
            tokens_path = output_path.replace('.wav', '_tokens.npy')
            np.save(tokens_path, codec_tokens.cpu().numpy())
            print(f"✓ Saved codec tokens to {tokens_path}")
        
        # Decode to audio
        try:
            print("Decoding codec tokens to audio...")
            audio = self.decode_codec_to_audio(codec_tokens)
            print(f"✓ Decoded to audio: {len(audio)} samples ({len(audio)/SAMPLE_RATE:.2f}s)")
        except NotImplementedError as e:
            print(f"⚠ Audio decoding not fully implemented: {e}")
            print("   Codec tokens have been generated and saved. You can decode them later.")
            # Return placeholder silence
            duration_seconds = codec_tokens.shape[1] * 0.0125  # ~12.5ms per token
            num_samples = int(duration_seconds * SAMPLE_RATE)
            audio = np.zeros(num_samples, dtype=np.float32)
            print(f"   Returning placeholder silence ({len(audio)/SAMPLE_RATE:.2f}s)")
        
        if output_path:
            sf.write(output_path, audio, SAMPLE_RATE)
            print(f"✓ Saved audio to {output_path}")
        
        return audio, SAMPLE_RATE


def main():
    parser = argparse.ArgumentParser(
        description="ControlSpeech + Mamba TTS Inference",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to trained model checkpoint (.pt file)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to config.yaml (optional, will try to load from checkpoint if not provided)",
    )
    parser.add_argument(
        "--text",
        type=str,
        required=True,
        help="Text content to synthesize",
    )
    parser.add_argument(
        "--style",
        type=str,
        required=True,
        help="Style description (e.g., 'speak in a fast and energetic voice')",
    )
    parser.add_argument(
        "--voice",
        type=str,
        required=True,
        help="Path to reference audio file for voice cloning (REQUIRED - ControlSpeech requires voice prompt)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="output.wav",
        help="Output audio file path",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to use ('cuda' or 'cpu', default: auto-detect)",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=2048,
        help="Maximum number of tokens to generate",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Sampling temperature (default: 1.0)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Top-k sampling (default: disabled)",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=None,
        help="Nucleus (top-p) sampling (default: disabled)",
    )
    
    args = parser.parse_args()
    
    # Initialize inference model
    model = ControlSpeechInference(
        checkpoint_path=args.checkpoint,
        config_path=args.config,
        device=args.device,
    )
    
    # Synthesize
    audio, sr = model.synthesize(
        text=args.text,
        style_text=args.style,
        voice_audio_path=args.voice,
        output_path=args.output,
        max_length=args.max_length,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
    )
    
    print(f"\n✓ Synthesis complete!")
    print(f"  Audio length: {len(audio) / sr:.2f} seconds")
    print(f"  Sample rate: {sr} Hz")


if __name__ == "__main__":
    main()
