"""
Training script following ControlSpeech architecture with NAR (Non-Autoregressive) decoder.

TRAINING STATUS: Training from SCRATCH (not using pretrained ControlSpeech)
============================================================================

NAR DECODER (Dec 2025): MaskGIT/SoundStorm-style Training
----------------------------------------------------------
The decoder uses Non-Autoregressive training (like the original ControlSpeech):
  - Randomly mask some codec tokens (replace with MASK_TOKEN_ID)
  - Model predicts original tokens at masked positions
  - Loss computed ONLY on masked positions
  - Bidirectional self-attention allows seeing all unmasked tokens

Inference uses iterative refinement:
  - Start with ALL tokens masked
  - Predict all tokens, keep most confident ones
  - Re-mask uncertain tokens, repeat
  - Cosine schedule for number of tokens to unmask per iteration

This matches ControlSpeech's design and allows parallel generation with refinement.

============================================================================
Components and their training status:

FROZEN (Pretrained, Not Trained):
  ✓ FACodec Encoder/Decoder: Downloaded from HuggingFace, used for audio encoding
  ✓ BERT (in SMSD): bert-base-uncased, frozen for style text encoding

TRAINED (Your Model Components):
  ✓ Text Encoder: FastSpeech2-style FFT blocks (4 layers, 512-dim)
  ✓ Duration Predictor: Predicts phoneme durations (requires MFA alignments)
  ✓ SMSD: Mixture Density Network mapping text descriptions → style vectors
  ✓ Style Conditioning: Two cross-attention layers + length regulator
  ✓ NAR Decoder: 6 Transformer layers (bidirectional) - matches ControlSpeech
  ✓ FACodec Style Projection: 256→512 linear layer (trainable)

Architecture Flow (ControlSpeech):
==================================================
Inputs:
  - Text prompt (content to synthesize)
  - Style prompt (prosody/emotion text description)
  - Voice prompt (reference audio for timbre cloning)

Pipeline:
  1. Text Encoder: text → phoneme-level features (B, T_text, d_model)
  
  2. SMSD (Style Mixture Semantic Density):
     - BERT encodes style text description (frozen)
     - Mixture Density Network samples style embedding (B, d_style) (trained)
     
  3. Style Conditioning Pipeline:
     a. Project style to K, V for cross-attention
     b. Cross-Attention #1: Text ⊗ Style → styled text features
     c. Duration Predictor: predict phoneme durations from styled text
     d. Length Regulation: upsample phoneme → frame level
     e. Cross-Attention #2: Frames ⊗ Style → styled frames (B, T_frame, d_model)
  
  4. Voice Prompt Processing:
     - FACodec encodes voice prompt → codec tokens (frozen encoder)
     - Embed as reference for timbre cloning
  
  5. NAR Decoder (bidirectional Transformer - matching ControlSpeech):
     - Input: partially masked codec tokens
     - Architecture: Self-Attn (bidirectional) → Cross-Attn → FFN (per layer)
     - Cross-attention: attend to [ref_hidden || styled_frames]
     - Output: codec token logits (B, T, vocab_size)
  
  6. Target Processing:
     - FACodec encodes target audio → codec tokens for supervision (frozen)

Loss = w_codec * L_codec + w_dur * L_dur + w_smsd * L_smsd
  - L_codec: cross-entropy on MASKED positions only (NAR training)
  - L_dur: duration prediction MSE loss
  - L_smsd: mixture NLL for style modeling

This implementation matches the original ControlSpeech paper's NAR approach.
"""

import argparse
import os
from pathlib import Path
from typing import Dict, Optional, List
import yaml
import json
from datetime import datetime
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
from torch.utils.data.distributed import DistributedSampler
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from tqdm import tqdm
import matplotlib.pyplot as plt


# ============================================================================
# DISTRIBUTED TRAINING UTILITIES
# ============================================================================
def setup_ddp(rank: int, world_size: int):
    """Initialize the distributed process group for DDP training."""
    dist.init_process_group(backend="nccl", init_method="env://", world_size=world_size, rank=rank)
    torch.cuda.set_device(rank)

def cleanup_ddp():
    """Clean up the distributed process group"""
    if dist.is_initialized():
        dist.destroy_process_group()

def is_main_process() -> bool:
    """Check if this is the main process (rank 0)"""
    return not dist.is_initialized() or dist.get_rank() == 0

def get_world_size() -> int:
    """Get the total number of processes"""
    return dist.get_world_size() if dist.is_initialized() else 1

def get_rank() -> int:
    """Get the rank of this process"""
    return dist.get_rank() if dist.is_initialized() else 0

def print_rank0(*args, **kwargs):
    """Print only on rank 0"""
    if is_main_process():
        print(*args, **kwargs)

def get_module(model: nn.Module) -> nn.Module:
    """Get the underlying module from a DDP wrapper"""
    return model.module if isinstance(model, DDP) else model

from dataset import PreprocessedTTSDataset, create_frame_dataloader, FrameBatchSampler
from text_encoder import TextProcessor, TextEncoder, DurationPredictor
from smsd import SMSD
from style_cross_attention import StyleConditioningPipeline
from nar_decoder import NARDecoder, mask_tokens_for_training, MASK_TOKEN_ID
from timbre_extractor import TimbreExtractor


# ============================================================================
# ARCHITECTURE CONSTANTS (hardcoded by ControlSpeech + MAVE papers)
# ============================================================================
D_MODEL = 512  # ControlSpeech hidden dimension
D_STYLE = 512  # Style vector dimension (after FACodec 256→512 projection)
VOCAB_SIZE_AUDIO = 1024  # FACodec codebook size per quantizer
NUM_QUANTIZERS = 6  # FACodec: 1 prosody + 2 content + 3 residual
SAMPLE_RATE = 16000  # FACodec operates at 16kHz
BERT_MODEL = "bert-base-uncased"  # SMSD always uses this
BERT_DIM = 768  # bert-base-uncased output dimension
FREEZE_BERT = True  # BERT always frozen

# Text Encoder (FastSpeech2 architecture)
TEXT_N_HEADS = 2  # Baseline confirmed
TEXT_D_K = 64
TEXT_D_V = 64
TEXT_D_INNER = 1024  # FFN dimension
TEXT_KERNEL_SIZE = (9, 1)  # Conv kernel
TEXT_MAX_SEQ_LEN = 3000

# NAR Training (MaskGIT-style)
# MASK_TOKEN_ID is imported from nar_decoder.py (value: 1024, outside vocab 0-1023)

# Duration Predictor (VariancePredictor architecture)
DUR_FILTER_SIZE = 256
DUR_KERNEL_SIZE = 3

# SMSD
SMSD_HIDDEN_DIM = 512  # MLP hidden dimension

# Style Conditioning
STYLE_NUM_HEADS = 8  # Cross-attention heads

# Mamba Decoder (MAVE + ControlSpeech)
MAMBA_N_HEADS = 8  # Cross-attention heads
MAMBA_D_FF = 2048  # 4 × D_MODEL
# ============================================================================


class Config:
    """Simple config class that allows dot notation access"""
    def __init__(self, config_dict):
        for key, value in config_dict.items():
            if isinstance(value, dict):
                setattr(self, key, Config(value))
            else:
                setattr(self, key, value)
    
    def __repr__(self):
        return f"Config({self.__dict__})"


def load_config(config_path: str) -> Config:
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        config_dict = yaml.safe_load(f)
    return Config(config_dict)


def codec_ce_loss(logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
    """
    Cross-entropy over flattened codec tokens with proper masking.
    
    NOTE: We use explicit masking instead of ignore_index because:
    - FACodec tokens are 0-1023, so token 0 is VALID
    - Using ignore_index=0 would skip valid token 0 positions
    - We use ignore_index=-100 only for padding positions marked by mask
    
    Args:
        logits: (B, T, vocab) - predicted logits
        targets: (B, T) long - target token IDs (0-1023)
        mask: (B, T) bool - True = VALID, False = PADDING (to ignore)
    
    Returns:
        Scalar loss value
    """
    B, T, V = logits.shape
    
    # Clone targets to avoid modifying original
    targets_masked = targets.clone()
    
    # Mark padding positions with -100 (PyTorch's ignore_index)
    if mask is not None:
        targets_masked[~mask] = -100
    
    return F.cross_entropy(
        logits.view(B * T, V),
        targets_masked.view(B * T),
        ignore_index=-100,
    )


def nar_codec_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask_positions: torch.Tensor,
    padding_mask: torch.Tensor = None
) -> torch.Tensor:
    """
    NAR Cross-entropy loss computed ONLY on masked positions.
    
    Args:
        logits: (B, T, vocab) - predicted logits for all positions
        targets: (B, T) long - target token IDs (0-1023)
        mask_positions: (B, T) bool - True = position was MASKED (compute loss here)
        padding_mask: (B, T) bool - True = VALID, False = PADDING (ignore padding)
    
    Returns:
        Scalar loss value (averaged over masked positions)
    """
    B, T, V = logits.shape
    
    # Combine mask_positions with padding_mask
    # Only compute loss where: position was masked AND position is not padding
    loss_mask = mask_positions.clone()
    if padding_mask is not None:
        loss_mask = loss_mask & padding_mask  # Both masked AND valid
    
    # Get logits and targets for masked positions only
    if loss_mask.sum() == 0:
        # Edge case: no masked positions (shouldn't happen with min_masks > 0)
        return torch.tensor(0.0, device=logits.device, requires_grad=True)
    
    masked_logits = logits[loss_mask]  # (num_masked, vocab)
    masked_targets = targets[loss_mask]  # (num_masked,)
    
    return F.cross_entropy(masked_logits, masked_targets)


def build_models(config: Config, device: torch.device):
    """Build all models according to config"""
    print("\n" + "=" * 60)
    print("Building models...")
    print("=" * 60)
    
    print("  [1/7] Loading phoneme vocabulary...", end=" ", flush=True)
    vocab_path = Path(config.paths.phoneme_vocab)
    text_processor = TextProcessor(vocab_path=str(vocab_path))
    print(f"✓ ({text_processor.vocab_size} tokens)")

    print("  [2/7] Building TextEncoder...", end=" ", flush=True)
    text_encoder = TextEncoder(
        vocab_size=text_processor.vocab_size,
        d_model=D_MODEL,
        n_layers=config.model.text_encoder.n_layers,
        n_head=TEXT_N_HEADS,
        d_k=TEXT_D_K,
        d_v=TEXT_D_V,
        d_inner=TEXT_D_INNER,
        kernel_size=TEXT_KERNEL_SIZE,
        dropout=config.model.text_encoder.dropout,
        max_seq_len=TEXT_MAX_SEQ_LEN,
    ).to(device)
    print(f"✓ ({config.model.text_encoder.n_layers} layers)")

    print("  [3/7] Building DurationPredictor...", end=" ", flush=True)
    dur_predictor = DurationPredictor(
        d_model=D_MODEL,
        filter_size=DUR_FILTER_SIZE,
        kernel_size=DUR_KERNEL_SIZE,
        dropout=config.model.duration_predictor.dropout,
    ).to(device)
    print("✓")
    
    print("  [4/7] Building SMSD (downloading BERT if needed)...", flush=True)
    print("        This may take a minute on first run...")
    smsd = SMSD(
        bert_model=BERT_MODEL,
        bert_dim=BERT_DIM,
        style_dim=D_STYLE,
        num_mixtures=config.model.smsd.num_mixtures,
        hidden_dim=SMSD_HIDDEN_DIM,
        dropout=config.model.smsd.dropout,
        variance_mode=config.model.smsd.variance_mode,
        freeze_bert=FREEZE_BERT,
    ).to(device)
    print(f"        ✓ SMSD ready ({config.model.smsd.num_mixtures} mixtures)")
    
    print("  [5/7] Building StyleConditioningPipeline...", end=" ", flush=True)
    style_pipe = StyleConditioningPipeline(
        d_style=D_STYLE,
        d_model=D_MODEL,
        num_heads=STYLE_NUM_HEADS,
        dropout=config.model.style_conditioning.dropout,
    ).to(device)
    print("✓")

    print("  [6/7] Building NARDecoder (bidirectional Transformer)...", end=" ", flush=True)
    decoder = NARDecoder(
        vocab_size_audio=VOCAB_SIZE_AUDIO,
        d_model=D_MODEL,
        n_layers=config.model.mamba_decoder.n_layers,  # Reuse config key
        n_heads=MAMBA_N_HEADS,
        d_ff=MAMBA_D_FF,
        max_len=config.model.mamba_decoder.max_len,
        num_quantizers=NUM_QUANTIZERS,
        dropout=0.1,
    ).to(device)
    print(f"✓ ({config.model.mamba_decoder.n_layers} layers, NAR)")
    
    print("  [7/7] Building TimbreExtractor (Conformer-based)...", end=" ", flush=True)
    timbre_extractor = TimbreExtractor(
        vocab_size=VOCAB_SIZE_AUDIO,
        d_model=D_MODEL,
        n_layers=4,  # Conformer blocks for timbre extraction
        n_heads=8,
        num_quantizers=NUM_QUANTIZERS,
        dropout=0.1,
    ).to(device)
    print("✓ (4 conformer blocks)")
    
    # Apply torch.compile for faster training (PyTorch 2.0+)
    # NOTE: Disabled due to Inductor/Dynamo issues with symbolic shape tracing
    # causing AssertionError with negative values in shape calculations.
    # Uncomment below if you want to try torch.compile with fixed shapes:
    # print("\nApplying torch.compile() for optimized execution...")
    # text_encoder = torch.compile(text_encoder, dynamic=False)
    # dur_predictor = torch.compile(dur_predictor, dynamic=False)
    # style_pipe = torch.compile(style_pipe, dynamic=False)
    # decoder = torch.compile(decoder, dynamic=False)
    # print("✓ Models compiled (first batch will be slow due to compilation)")
    print("\nSkipping torch.compile() (dynamic shapes not supported)")
    
    # Count parameters
    total_params = sum(
        sum(p.numel() for p in model.parameters())
        for model in [text_encoder, dur_predictor, smsd, style_pipe, decoder, timbre_extractor]
    )
    trainable_params = sum(
        sum(p.numel() for p in model.parameters() if p.requires_grad)
        for model in [text_encoder, dur_predictor, smsd, style_pipe, decoder, timbre_extractor]
    )
    print(f"\nModel Statistics:")
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")
    print("=" * 60)

    return text_processor, text_encoder, dur_predictor, smsd, style_pipe, decoder, timbre_extractor


# NOTE: embed_codec_tokens removed - per ControlSpeech paper (Eq. 3, Section 3.2.2),
# timbre is fused via conditional normalization (FiLM/AdaSpeech style), not cross-attended.
# Formula: Y = Wγ * Yt * (Ycodec - μc) / σc + Wβ * Yt
# We use timbre_emb from TimbreExtractor (512-dim).


def validate_config(config: Config):
    """Validate configuration to catch issues before training starts"""
    # Training hyperparameters
    assert config.training.batch_size > 0, "batch_size must be positive"
    assert config.training.max_steps > 0, "max_steps must be positive"
    assert config.training.lr > 0, "learning rate must be positive"
    lr_decay = getattr(config.training, 'lr_decay', None)
    if lr_decay is not None:
        assert 0 < lr_decay <= 1.0, "lr_decay must be in (0, 1] or null"
    assert config.training.warmup_steps >= 0, "warmup_steps must be non-negative"
    assert config.training.clip_grad_norm > 0, "clip_grad_norm must be positive"
    
    # Loss weights - all should be non-negative
    assert config.training.w_codec >= 0, "w_codec must be non-negative"
    assert config.training.w_dur >= 0, "w_dur must be non-negative"
    assert config.training.w_smsd >= 0, "w_smsd must be non-negative"
    assert (config.training.w_codec + config.training.w_dur + config.training.w_smsd) > 0, \
        "At least one loss weight must be positive"
    
    # Model dimensions
    assert config.model.d_model > 0, "d_model must be positive"
    assert config.model.d_style > 0, "d_style must be positive"
    assert config.model.vocab_size_audio > 0, "vocab_size_audio must be positive"
    assert config.model.num_quantizers > 0, "num_quantizers must be positive"
    
    # Dataset paths (updated for preprocessed data)
    from pathlib import Path
    processed_dir = Path(config.data.processed_dir)
    assert processed_dir.exists(), f"Processed data directory not found: {processed_dir}"
    assert (processed_dir / "metadata.json").exists(), f"Metadata not found: {processed_dir / 'metadata.json'}"
    assert (processed_dir / "tensors").exists(), f"Tensors directory not found: {processed_dir / 'tensors'}"
    
    mfa_root = Path(config.data.mfa_root)
    if config.data.require_mfa:
        assert mfa_root.exists(), f"MFA root not found: {mfa_root}"
    
    assert Path(config.paths.phoneme_vocab).exists(), f"Phoneme vocab not found: {config.paths.phoneme_vocab}"
    assert config.training.save_interval > 0, "save_interval must be positive"
    assert config.training.early_stopping_patience >= 0, "early_stopping_patience must be non-negative (0 = disabled)"
    assert config.data.validation_split >= 0 and config.data.validation_split < 1, "validation_split must be in [0, 1)"
    test_split = getattr(config.data, 'test_split', 0)
    assert test_split >= 0 and test_split < 1, "test_split must be in [0, 1)"
    assert config.data.validation_split + test_split < 1, "validation_split + test_split must be < 1"
    
    print("✓ Configuration validation passed")


def save_checkpoint(
    checkpoint_name: str,
    step: int,
    text_encoder: nn.Module,
    dur_predictor: nn.Module,
    smsd: nn.Module,
    style_pipe: nn.Module,
    decoder: nn.Module,
    timbre_extractor: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler,
    config: Config,
    checkpoint_dir: Path,
    val_loss: float = None,
    extra_info: dict = None,
) -> Path:
    """
    Save training checkpoint
    
    Args:
        checkpoint_name: Name of checkpoint file (e.g., "best_model.pt" or "last_checkpoint.pt")
        step: Current training step
        text_encoder, dur_predictor, smsd, style_pipe, decoder, timbre_extractor: Model components
        optimizer: Optimizer state
        scheduler: LR scheduler state
        config: Training configuration
        checkpoint_dir: Directory to save checkpoints
        val_loss: Optional validation loss to save with checkpoint
        extra_info: Optional extra information dict to save
    
    Returns:
        Path to saved checkpoint
    """
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    checkpoint_path = checkpoint_dir / checkpoint_name
    
    checkpoint = {
        'step': step,
        'text_encoder': text_encoder.state_dict(),
        'dur_predictor': dur_predictor.state_dict(),
        'smsd': smsd.state_dict(),
        'style_pipe': style_pipe.state_dict(),
        'decoder': decoder.state_dict(),
        'timbre_extractor': timbre_extractor.state_dict(),
        'optimizer': optimizer.state_dict(),
        'scheduler': scheduler.state_dict() if scheduler is not None else None,
        'config': config.__dict__,
        'val_loss': val_loss,
        'timestamp': datetime.now().isoformat(),
    }
    
    if extra_info:
        checkpoint.update(extra_info)
    
    torch.save(checkpoint, checkpoint_path)
    
    return checkpoint_path


def load_checkpoint(
    checkpoint_path: str,
    text_encoder: nn.Module,
    dur_predictor: nn.Module,
    smsd: nn.Module,
    style_pipe: nn.Module,
    decoder: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler,
    device: torch.device,
) -> int:
    """
    Load training checkpoint
    
    Args:
        checkpoint_path: Path to checkpoint file
        text_encoder, dur_predictor, smsd, style_pipe, decoder: Model components to load into
        optimizer: Optimizer to load state into
        scheduler: LR scheduler to load state into
        device: Device to load checkpoint to
    
    Returns:
        step: Training step to resume from
    """
    print(f"\n{'=' * 60}")
    print(f"Loading checkpoint from {checkpoint_path}")
    print(f"{'=' * 60}")
    
    print("  Loading checkpoint file...", end=" ", flush=True)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    print("✓")
    
    print("  Restoring model weights...", end=" ", flush=True)
    text_encoder.load_state_dict(checkpoint['text_encoder'])
    dur_predictor.load_state_dict(checkpoint['dur_predictor'])
    smsd.load_state_dict(checkpoint['smsd'])
    style_pipe.load_state_dict(checkpoint['style_pipe'])
    decoder.load_state_dict(checkpoint['decoder'])
    print("✓")
    
    print("  Restoring optimizer state...", end=" ", flush=True)
    optimizer.load_state_dict(checkpoint['optimizer'])
    if scheduler is not None and checkpoint.get('scheduler') is not None:
        scheduler.load_state_dict(checkpoint['scheduler'])
    print("✓")
    
    step = checkpoint['step']
    print(f"\n✓ Resumed from step {step}")
    if 'val_loss' in checkpoint and checkpoint['val_loss'] is not None:
        print(f"  Last validation loss: {checkpoint['val_loss']:.4f}")
    if 'timestamp' in checkpoint:
        print(f"  Checkpoint saved at: {checkpoint['timestamp']}")
    print(f"{'=' * 60}")
    
    return step


def validate(
    val_loader: DataLoader,
    text_encoder: nn.Module,
    dur_predictor: nn.Module,
    smsd: nn.Module,
    style_pipe: nn.Module,
    decoder: nn.Module,
    timbre_extractor: nn.Module,
    config: Config,
    device: torch.device,
    max_batches: int = None,
) -> Dict[str, float]:
    """
    Run validation and return metrics (using preprocessed data)
    
    Args:
        val_loader: Validation data loader
        text_encoder, dur_predictor, smsd, style_pipe, decoder, timbre_extractor: Model components
        config: Training configuration
        device: Device to run on
        max_batches: Optional limit on number of batches to validate (for speed)
    
    Returns:
        Dictionary of validation metrics
    """
    # Set to eval mode
    text_encoder.eval()
    dur_predictor.eval()
    smsd.eval()
    style_pipe.eval()
    decoder.eval()
    timbre_extractor.eval()
    
    total_loss_codec = 0.0
    total_loss_dur = 0.0
    total_loss_smsd = 0.0
    num_batches = 0
    
    # Determine total batches for progress bar
    total_batches = min(max_batches, len(val_loader)) if max_batches else len(val_loader)
    
    with torch.no_grad():
        pbar = tqdm(enumerate(val_loader), total=total_batches, desc="Validating", leave=False)
        for batch_idx, batch in pbar:
            if max_batches and batch_idx >= max_batches:
                break
                
            try:
                inputs, target_codec = batch
                
                # Move tensors to device
                phoneme_ids = inputs['phoneme_ids'].to(device)
                phoneme_mask = inputs['phoneme_mask'].to(device)
                style_embs_gt = inputs['style_emb'].to(device)
                voice_codec = inputs['voice_codec'].to(device)
                target_codec = target_codec.to(device)
                target_codec_mask = inputs['target_codec_mask'].to(device)
                
                style_prompts = inputs['style_prompt']
                B = phoneme_ids.shape[0]
                
                # Convert target codec to audio tokens - T-MAJOR layout
                # target_codec: (B, T, 6) -> audio_tokens: (B, T*6) in T-major
                # T-major: [t0_q0, t0_q1, ..., t0_q5, t1_q0, t1_q1, ..., t1_q5, ...]
                audio_tokens = target_codec.reshape(B, -1).long()  # (B, T*6) T-major
                
                # Flatten the mask - T-MAJOR: each frame's mask repeated for all 6 quantizers
                T_target = target_codec_mask.shape[1]
                audio_mask = target_codec_mask.unsqueeze(-1).expand(B, T_target, NUM_QUANTIZERS).reshape(B, -1)  # (B, T*6) T-major
                
                # NAR validation: use channel-by-channel masking (ControlSpeech style)
                masked_tokens, mask_positions = mask_tokens_for_training(
                    audio_tokens, mask_ratio=0.15, min_masks=1,
                    num_quantizers=NUM_QUANTIZERS, channel_by_channel=True
                )
                target_tokens = audio_tokens
                
                # Text encoding
                text_hidden = text_encoder(phoneme_ids, mask=phoneme_mask)
                
                # Style encoding and loss
                style_emb = smsd(style_prompts)
                style_emb = style_emb.to(device)
                loss_smsd = smsd(style_prompts, y_true=style_embs_gt)
                
                # Stage 1: Apply style to text BEFORE duration prediction
                # Per ControlSpeech paper, duration predictor should see styled features
                styled_text, style_K, style_V = get_module(style_pipe).apply_style_to_text(
                    text_hidden, style_emb, text_mask=phoneme_mask
                )
                
                # Duration prediction (now uses STYLED text, so style affects speaking rate)
                log_dur_pred = dur_predictor(styled_text, mask=phoneme_mask)
                
                durations_target = inputs['durations']
                # NO SILENT FALLBACK - durations are required (per ControlSpeech)
                assert durations_target is not None, (
                    "Durations missing in batch! MFA durations are required.\n"
                    "Re-run preprocessing with MFA phonemes to generate duration tensors."
                )
                durations_target = durations_target.to(device)
                
                # Handle length mismatch (should be minimal with MFA-aligned phonemes)
                dur_len = durations_target.shape[1]
                ph_len = phoneme_ids.shape[1]
                if dur_len != ph_len:
                    if dur_len < ph_len:
                        durations_target = F.pad(durations_target, (0, ph_len - dur_len), value=0)
                    else:
                        durations_target = durations_target[:, :ph_len]
                loss_dur = get_module(dur_predictor).compute_loss(log_dur_pred, durations_target, mask=phoneme_mask)
                
                # Use GROUND TRUTH durations for length regulation in validation
                durations_for_lr = durations_target.float().clamp(min=1.0)
                
                # Stage 2: Length regulation and second cross-attention
                styled_frames, frame_lengths = get_module(style_pipe).apply_length_regulation(
                    styled_text, durations_for_lr, style_K, style_V
                )
                
                max_frame = styled_frames.shape[1]
                frame_mask = torch.arange(max_frame, device=device)[None, :].expand(B, -1) < frame_lengths[:, None]
                
                # Timbre embedding (per ControlSpeech paper: ADDED to output)
                # Extract timbre from voice prompt using conformer-based timbre extractor
                voice_codec_mask = inputs['voice_codec_mask'].to(device)  # (B, T_ref) True=valid
                timbre_emb = timbre_extractor(voice_codec, voice_codec_mask)  # (B, 512)
                
                # NAR Decoder with masked tokens
                # Per paper: cross-attend to styled_frames, timbre via conditional norm (Eq. 3)
                logits = decoder(
                    masked_tokens=masked_tokens,  # Tokens with some positions masked
                    styled_frames=styled_frames,
                    styled_mask=frame_mask,
                    timbre_emb=timbre_emb,  # Conditional normalization (per paper Eq. 3)
                    token_mask=audio_mask,  # Padding mask
                    num_quantizers=NUM_QUANTIZERS,
                )
                
                # NAR loss: only on masked positions
                loss_codec = nar_codec_loss(logits, target_tokens, mask_positions, audio_mask)
                
                total_loss_codec += loss_codec.item()
                total_loss_dur += loss_dur.item()
                total_loss_smsd += loss_smsd.item()
                num_batches += 1
                
                # Update progress bar
                pbar.set_postfix({
                    'codec': f'{loss_codec.item():.3f}',
                    'dur': f'{loss_dur.item():.3f}',
                    'smsd': f'{loss_smsd.item():.3f}'
                })
                
            except Exception as e:
                print(f"\nWarning: Validation batch {batch_idx} failed: {e}")
                continue
        
        pbar.close()
    
    # Set back to train mode
    text_encoder.train()
    dur_predictor.train()
    smsd.train()
    style_pipe.train()
    decoder.train()
    timbre_extractor.train()
    
    if num_batches == 0:
        return {'val_loss_total': float('inf'), 'val_loss_codec': float('inf'), 
                'val_loss_dur': float('inf'), 'val_loss_smsd': float('inf')}
    
    avg_codec = total_loss_codec / num_batches
    avg_dur = total_loss_dur / num_batches
    avg_smsd = total_loss_smsd / num_batches
    avg_total = (config.training.w_codec * avg_codec + 
                 config.training.w_dur * avg_dur + 
                 config.training.w_smsd * avg_smsd)
    
    return {
        'val_loss_total': avg_total,
        'val_loss_codec': avg_codec,
        'val_loss_dur': avg_dur,
        'val_loss_smsd': avg_smsd,
    }


def save_final_model(
    text_encoder: nn.Module,
    dur_predictor: nn.Module,
    smsd: nn.Module,
    style_pipe: nn.Module,
    decoder: nn.Module,
    timbre_extractor: nn.Module,
    config: Config,
    save_dir: Path,
):
    """
    Save final trained model (weights only, no optimizer state)
    
    Args:
        text_encoder, dur_predictor, smsd, style_pipe, decoder, timbre_extractor: Model components
        config: Training configuration
        save_dir: Directory to save final model
    """
    save_dir.mkdir(parents=True, exist_ok=True)
    
    final_model_path = save_dir / "final_model.pt"
    
    final_model = {
        'text_encoder': text_encoder.state_dict(),
        'dur_predictor': dur_predictor.state_dict(),
        'smsd': smsd.state_dict(),
        'style_pipe': style_pipe.state_dict(),
        'decoder': decoder.state_dict(),
        'timbre_extractor': timbre_extractor.state_dict(),
        'config': config.__dict__,
        'timestamp': datetime.now().isoformat(),
    }
    
    torch.save(final_model, final_model_path)
    print(f"✓ Saved final model to {final_model_path}")
    
    # Also save config as JSON for easy inspection
    config_path = save_dir / "config.json"
    with open(config_path, 'w') as f:
        json.dump(config.__dict__, f, indent=2, default=str)
    print(f"✓ Saved config to {config_path}")


def save_training_plots(
    history: Dict[str, List[float]], 
    save_dir: Path,
    filename: str = "training_curves.png"
):
    """
    Save training and validation loss plots.
    
    Args:
        history: Dict with keys like 'train_loss', 'val_loss', 'train_codec', etc.
        save_dir: Directory to save plots
        filename: Output filename
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Training Progress', fontsize=14, fontweight='bold')
    
    # Plot 1: Total Loss (Train vs Val)
    ax = axes[0, 0]
    if 'train_loss' in history and history['train_loss']:
        ax.plot(history['train_steps'], history['train_loss'], 'b-', label='Train', alpha=0.7)
    if 'val_loss' in history and history['val_loss']:
        ax.plot(history['val_steps'], history['val_loss'], 'r-o', label='Validation', markersize=4)
    ax.set_xlabel('Step')
    ax.set_ylabel('Loss')
    ax.set_title('Total Loss')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 2: Codec Loss
    ax = axes[0, 1]
    if 'train_codec' in history and history['train_codec']:
        ax.plot(history['train_steps'], history['train_codec'], 'b-', label='Train', alpha=0.7)
    if 'val_codec' in history and history['val_codec']:
        ax.plot(history['val_steps'], history['val_codec'], 'r-o', label='Validation', markersize=4)
    ax.set_xlabel('Step')
    ax.set_ylabel('Loss')
    ax.set_title('Codec Loss')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 3: Duration Loss
    ax = axes[1, 0]
    if 'train_dur' in history and history['train_dur']:
        ax.plot(history['train_steps'], history['train_dur'], 'b-', label='Train', alpha=0.7)
    if 'val_dur' in history and history['val_dur']:
        ax.plot(history['val_steps'], history['val_dur'], 'r-o', label='Validation', markersize=4)
    ax.set_xlabel('Step')
    ax.set_ylabel('Loss')
    ax.set_title('Duration Loss')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 4: SMSD Loss
    ax = axes[1, 1]
    if 'train_smsd' in history and history['train_smsd']:
        ax.plot(history['train_steps'], history['train_smsd'], 'b-', label='Train', alpha=0.7)
    if 'val_smsd' in history and history['val_smsd']:
        ax.plot(history['val_steps'], history['val_smsd'], 'r-o', label='Validation', markersize=4)
    ax.set_xlabel('Step')
    ax.set_ylabel('Loss')
    ax.set_title('SMSD Loss')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plot_path = save_dir / filename
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved training plots to {plot_path}")


def main():
    parser = argparse.ArgumentParser(description="Train ControlSpeech + Mamba TTS")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config file")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume from")
    parser.add_argument("--local_rank", type=int, default=-1, help="Local rank for DDP (set by torchrun)")
    args = parser.parse_args()

    # ============================================================================
    # DDP SETUP - Critical for multi-GPU training
    # ============================================================================
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", args.local_rank if args.local_rank >= 0 else 0))
    
    use_ddp = world_size > 1
    
    if use_ddp:
        setup_ddp(rank, world_size)
        device = torch.device(f"cuda:{local_rank}")
        torch.cuda.set_device(local_rank)  # Ensure correct GPU
        print(f"[Rank {rank}/{world_size}] Using GPU {local_rank}")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Running in single-process mode on {device}")

    # Load configuration
    config = load_config(args.config)
    print_rank0(f"Loaded config from {args.config}")
    
    # Validate configuration early to catch errors
    if is_main_process():
        validate_config(config)
    if use_ddp:
        dist.barrier()
    
    # Set random seed for reproducibility
    seed = config.training.seed + rank
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.backends.cudnn.benchmark = True

    print_rank0(f"Using device: {device}")

    # Setup checkpoint directory
    checkpoint_dir = Path(config.paths.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    print(f"Checkpoint directory: {checkpoint_dir}")

    # Build models (no FACodec encoder needed - we use preprocessed tensors)
    text_processor, text_encoder, dur_predictor, smsd, style_pipe, decoder, timbre_extractor = build_models(config, device)

    # ============================================================================
    # WRAP MODELS IN DDP
    # ============================================================================
    if use_ddp:
        print_rank0("\nWrapping models in DistributedDataParallel...")
        text_encoder = DDP(text_encoder, device_ids=[local_rank], output_device=local_rank)
        dur_predictor = DDP(dur_predictor, device_ids=[local_rank], output_device=local_rank)
        smsd = DDP(smsd, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True)
        style_pipe = DDP(style_pipe, device_ids=[local_rank], output_device=local_rank)
        decoder = DDP(decoder, device_ids=[local_rank], output_device=local_rank)
        timbre_extractor = DDP(timbre_extractor, device_ids=[local_rank], output_device=local_rank)
        print_rank0("✓ All models wrapped in DDP")

    # Setup dataset using preprocessed tensors
    print_rank0("\n" + "=" * 60)
    print_rank0("Loading dataset...")
    print_rank0("=" * 60)
    full_dataset = PreprocessedTTSDataset(
        processed_dir=config.data.processed_dir,
        mfa_root=config.data.mfa_root,
        require_mfa=config.data.require_mfa,
        sample_rate=SAMPLE_RATE,
        cache_in_ram=getattr(config.data, 'cache_in_ram', False),
        max_samples=getattr(config.data, 'max_samples', None),  # Limit BEFORE caching
        skip_nan_emotion=getattr(config.data, 'skip_nan_emotion', True),  # Skip ~247K neutral samples
    )
    
    # Store reference to collate_fn
    collate_fn = full_dataset.collate_fn
    
    # Split into train, validation, and test
    print_rank0("\nSplitting dataset...", end=" ", flush=True)
    val_split = getattr(config.data, 'validation_split', 0)
    test_split = getattr(config.data, 'test_split', 0)
    
    if val_split > 0 or test_split > 0:
        val_size = int(len(full_dataset) * val_split)
        test_size = int(len(full_dataset) * test_split)
        train_size = len(full_dataset) - val_size - test_size
        
        train_dataset, val_dataset, test_dataset = random_split(
            full_dataset, 
            [train_size, val_size, test_size],
            generator=torch.Generator().manual_seed(config.training.seed)
        )
        print_rank0(f"✓ ({train_size:,} train, {val_size:,} val, {test_size:,} test)")
    else:
        train_dataset = full_dataset
        val_dataset = None
        test_dataset = None
        print_rank0(f"✓ (all {len(full_dataset):,} samples for training, no validation/test)")
    
    print_rank0("Creating data loaders...", end=" ", flush=True)
    
    # =========================================================================
    # Frame-based batching (per ControlSpeech paper Section E)
    # "each batch accommodating 3500 frames of the discrete codec"
    # =========================================================================
    max_frames = getattr(config.training, 'max_frames_per_batch', 3500)
    use_frame_batching = getattr(config.training, 'frame_batching', True)
    
    if use_frame_batching:
        if use_ddp:
            # EXPLICIT: DDP not yet supported with frame batching
            raise NotImplementedError(
                "Frame-based batching is not yet compatible with DDP.\n"
                "Either:\n"
                "  1. Disable DDP (single GPU training)\n"
                "  2. Set frame_batching: false in config (NOT RECOMMENDED - deviates from ControlSpeech)\n"
                "Frame batching is required to match ControlSpeech paper."
            )
        
        # Frame-based batching (ControlSpeech style) - no padding waste!
        print_rank0(f"Using frame-based batching (max {max_frames} frames/batch)...")
        train_sampler = None  # No DistributedSampler with frame batching
        
        loader = create_frame_dataloader(
            train_dataset,
            max_frames_per_batch=max_frames,
            shuffle=config.data.shuffle,
            num_workers=config.data.num_workers,
            pin_memory=config.data.pin_memory,
        )
        
        val_loader = None
        if val_dataset is not None:
            val_loader = create_frame_dataloader(
                val_dataset,
                max_frames_per_batch=max_frames,
                shuffle=False,
                num_workers=config.data.num_workers,
                pin_memory=config.data.pin_memory,
            )
        
        print_rank0(f"✓ Frame batching: {len(loader)} train batches, "
                   f"{len(val_loader) if val_loader else 0} val batches")
    else:
        # EXPLICIT WARNING: Sample-based batching deviates from paper
        print_rank0("⚠️  WARNING: frame_batching=false - this DEVIATES from ControlSpeech paper!")
        print_rank0("    Paper says: 'each batch accommodating 3500 frames'")
        print_rank0("    Using sample-based batching with padding instead.")
        
        train_sampler = None
        val_sampler = None
        shuffle = config.data.shuffle
        
        if use_ddp:
            train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=config.data.shuffle)
            shuffle = False  # Sampler handles shuffling
        
        loader = DataLoader(
            train_dataset,
            batch_size=config.training.batch_size,
            shuffle=shuffle,
            sampler=train_sampler,
            num_workers=config.data.num_workers,
            pin_memory=config.data.pin_memory,
            collate_fn=collate_fn,
            prefetch_factor=getattr(config.data, 'prefetch_factor', 2) if config.data.num_workers > 0 else None,
            persistent_workers=config.data.num_workers > 0,
            drop_last=use_ddp,
        )
        
        val_loader = None
        if val_dataset is not None:
            if use_ddp:
                val_sampler = DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False)
            val_loader = DataLoader(
                val_dataset,
                batch_size=config.training.batch_size,
                shuffle=False,
                sampler=val_sampler,
                num_workers=config.data.num_workers,
                pin_memory=config.data.pin_memory,
                collate_fn=collate_fn,
                prefetch_factor=getattr(config.data, 'prefetch_factor', 2) if config.data.num_workers > 0 else None,
                persistent_workers=config.data.num_workers > 0,
                drop_last=use_ddp,
            )
        
        effective_batch = config.training.batch_size * world_size
        print_rank0(f"✓ Sample batching: batch={config.training.batch_size}×{world_size}={effective_batch}")
    print_rank0("=" * 60)

    # Setup optimizer with proper hyperparameters
    optim = torch.optim.Adam(
        list(text_encoder.parameters())
        + list(dur_predictor.parameters())
        + list(smsd.parameters())
        + list(style_pipe.parameters())
        + list(decoder.parameters())
        + list(timbre_extractor.parameters()),
        lr=config.training.lr,
        betas=tuple(config.training.betas),
        eps=config.training.eps,
        weight_decay=config.training.weight_decay,
    )
    
    # Setup learning rate scheduler (optional - only if lr_decay is set)
    lr_decay = getattr(config.training, 'lr_decay', None)
    scheduler = None
    if lr_decay is not None and lr_decay < 1.0:
        scheduler = torch.optim.lr_scheduler.ExponentialLR(optim, gamma=lr_decay)
        print_rank0(f"Using ExponentialLR scheduler with gamma={lr_decay}")
    else:
        print_rank0("No LR decay - constant learning rate after warmup")

    # Resume from checkpoint if specified
    step = 0
    if args.resume:
        step = load_checkpoint(
            args.resume,
            text_encoder,
            dur_predictor,
            smsd,
            style_pipe,
            decoder,
            optim,
            scheduler,
            device,
        )
        step += 1  # Start from next step

    # Set models to training mode
    decoder.train()
    text_encoder.train()
    dur_predictor.train()
    smsd.train()
    style_pipe.train()
    timbre_extractor.train()

    # Training loop with best model tracking
    best_val_loss = float('inf')
    steps_without_improvement = 0
    early_stop = False
    
    # History tracking for plots
    history = {
        'train_steps': [], 'train_loss': [], 'train_codec': [], 'train_dur': [], 'train_smsd': [],
        'val_steps': [], 'val_loss': [], 'val_codec': [], 'val_dur': [], 'val_smsd': [],
    }
    
    print(f"\n{'=' * 60}")
    print(f"Starting training from step {step} to {config.training.max_steps}")
    print(f"{'=' * 60}")
    print(f"  Best model: {checkpoint_dir / 'best_model.pt'}")
    if config.training.save_last_checkpoint:
        print(f"  Last checkpoint: {checkpoint_dir / 'last_checkpoint.pt'}")
    if config.training.early_stopping_patience > 0:
        print(f"  Early stopping: patience={config.training.early_stopping_patience}, "
              f"min_delta={config.training.early_stopping_min_delta}")
    print(f"  Hyperparameters: lr={config.training.lr}, batch_size={config.training.batch_size}, "
          f"warmup={config.training.warmup_steps}")
    print(f"  Logging every {config.training.log_interval} steps, "
          f"checkpointing every {config.training.save_interval} steps")
    print(f"{'=' * 60}\n")
    
    # Calculate approximate epochs
    steps_per_epoch = len(loader)
    total_epochs = (config.training.max_steps - step) / steps_per_epoch
    print(f"Dataset: {len(train_dataset)} samples, {steps_per_epoch} batches/epoch, ~{total_epochs:.1f} epochs total\n")
    
    # Create progress bar for training
    pbar = tqdm(
        total=config.training.max_steps - step,
        initial=0,
        desc="Training",
        unit="step",
        dynamic_ncols=True,
    )
    
    # Track metrics for progress bar
    recent_losses = {'codec': [], 'dur': [], 'smsd': [], 'total': []}
    smoothing_window = 50
    
    epoch = 0
    first_batch = True
    
    # Initialize gradients for accumulation
    optim.zero_grad()
    
    while step < config.training.max_steps and not early_stop:
        epoch += 1
        
        # Set epoch for DistributedSampler
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        
        if is_main_process():
            tqdm.write(f"\n--- Epoch {epoch} starting (step {step}) ---")
        
        for batch in loader:
            if step >= config.training.max_steps or early_stop:
                break
            
            # First batch may be slow due to CUDA kernel compilation
            if first_batch:
                tqdm.write("Processing first batch (CUDA compilation may take a moment)...")
                first_batch = False

            # ============================================================================
            # Batch format from PreprocessedTTSDataset:
            #   inputs: dict with phoneme_ids, phoneme_mask, text_prompt, style_prompt,
            #           style_emb (precomputed), durations, voice_codec
            #   target_codec: (B, T_target, 6) preprocessed FACodec tokens
            # ============================================================================
            inputs, target_codec = batch
            
            # Validate batch structure
            assert isinstance(inputs, dict), f"inputs must be dict, got {type(inputs)}"
            required_keys = ['phoneme_ids', 'phoneme_mask', 'style_emb', 'voice_codec', 
                            'text_prompt', 'style_prompt', 'durations']
            for key in required_keys:
                assert key in inputs, f"Missing required key '{key}' in batch inputs"
            
            # Move tensors to device
            phoneme_ids = inputs['phoneme_ids'].to(device)           # (B, T_phonemes)
            phoneme_mask = inputs['phoneme_mask'].to(device)         # (B, T_phonemes) True=pad
            style_embs_gt = inputs['style_emb'].to(device)           # (B, 512) precomputed
            voice_codec = inputs['voice_codec'].to(device)           # (B, T_ref, 6)
            target_codec = target_codec.to(device)                   # (B, T_target, 6)
            target_codec_mask = inputs['target_codec_mask'].to(device)  # (B, T_target) True=valid
            
            text_prompts = inputs['text_prompt']                     # List[str]
            style_prompts = inputs['style_prompt']                   # List[str]
            
            B = phoneme_ids.shape[0]
            assert B > 0, "Batch size is 0"
            
            # Validate tensor shapes
            assert phoneme_ids.dim() == 2, f"phoneme_ids should be (B, T), got {phoneme_ids.shape}"
            assert phoneme_mask.shape == phoneme_ids.shape, \
                f"phoneme_mask shape {phoneme_mask.shape} != phoneme_ids shape {phoneme_ids.shape}"
            assert style_embs_gt.shape == (B, 512), f"style_embs_gt should be (B, 512), got {style_embs_gt.shape}"
            assert voice_codec.dim() == 3 and voice_codec.shape[2] == 6, \
                f"voice_codec should be (B, T_ref, 6), got {voice_codec.shape}"
            assert target_codec.dim() == 3 and target_codec.shape[2] == 6, \
                f"target_codec should be (B, T_target, 6), got {target_codec.shape}"
            assert len(text_prompts) == B, f"text_prompts length {len(text_prompts)} != batch size {B}"
            assert len(style_prompts) == B, f"style_prompts length {len(style_prompts)} != batch size {B}"
            
            # Convert target codec to audio tokens for decoder - T-MAJOR layout
            # target_codec: (B, T, 6) -> audio_tokens: (B, T*6) in T-major
            # T-major: [t0_q0, t0_q1, ..., t0_q5, t1_q0, t1_q1, ..., t1_q5, ...]
            audio_tokens = target_codec.reshape(B, -1).long()  # (B, T*6) T-major
            
            # Flatten the mask - T-MAJOR: each frame's mask repeated for all 6 quantizers
            # target_codec_mask: (B, T) -> audio_mask: (B, T*6)
            # [mask_t0, mask_t0, ...(6 times), mask_t1, mask_t1, ...(6 times), ...]
            T_target = target_codec_mask.shape[1]
            audio_mask = target_codec_mask.unsqueeze(-1).expand(B, T_target, NUM_QUANTIZERS).reshape(B, -1)  # (B, T*6) T-major
            
            # ============================================================================
            # NAR TRAINING: Randomly mask tokens and predict masked positions
            # ============================================================================
            # Non-Autoregressive training (MaskGIT/SoundStorm style):
            #   - Randomly mask ~15% of tokens (variable, can use cosine schedule)
            #   - Model sees all unmasked tokens (bidirectional attention)
            #   - Predict original tokens at masked positions only
            #   - Loss computed only on masked positions
            #
            # At inference, iterative refinement:
            #   - Start with all tokens masked
            #   - Predict all, keep most confident, re-mask others
            #   - Repeat until all unmasked
            # ============================================================================
            # CHANNEL-BY-CHANNEL MASKING (per ControlSpeech paper Section 3.2.2):
            # - Randomly select one quantizer level i per batch
            # - Levels j < i: fully visible (condition on these)
            # - Level i: partially masked with cosine schedule
            # - Levels j > i: fully masked (predict from scratch)
            masked_tokens, mask_positions = mask_tokens_for_training(
                audio_tokens, min_masks=1,
                num_quantizers=NUM_QUANTIZERS, channel_by_channel=True
            )
            target_tokens = audio_tokens  # Original sequence as target

            # Use BF16 mixed precision for faster training on A100
            # BF16 has same exponent range as FP32, so no GradScaler needed
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                # Text encoding using preprocessed phoneme IDs
                text_hidden = text_encoder(phoneme_ids, mask=phoneme_mask)  # (B, T_text, d_model)

                # Style Processing (SMSD module)
                # ============================================================================
                # The preprocessed style_emb is the ground truth from FACodec.
                # SMSD learns to predict this from style text descriptions.
                # ============================================================================
                
                # Training mode: compute SMSD loss (text description → ground truth style)
                loss_smsd = smsd(style_prompts, y_true=style_embs_gt)
                assert not torch.isnan(loss_smsd), "SMSD loss is NaN"
                assert not torch.isinf(loss_smsd), "SMSD loss is inf"
                
                # Inference mode: sample style embedding from SMSD's learned distribution
                # NOTE: We use SMSD's sampled output (not ground truth) to match inference behavior
                with torch.no_grad():
                    style_emb = smsd(style_prompts)
                style_emb = style_emb.to(device)

                # Stage 1: Apply style to text BEFORE duration prediction
                # ============================================================================
                # Per ControlSpeech paper, duration predictor should see style-conditioned
                # features so that speaking rate can vary with style (fast/slow/excited/calm).
                # ============================================================================
                styled_text, style_K, style_V = get_module(style_pipe).apply_style_to_text(
                    text_hidden, style_emb, text_mask=phoneme_mask
                )

                # Duration Prediction (REQUIRES MFA ALIGNMENTS)
                # ============================================================================
                # Now uses STYLED text (not raw text), so style affects predicted durations.
                # Durations come from MFA TextGrid files, loaded by PreprocessedTTSDataset.
                # ============================================================================
                log_dur_pred = dur_predictor(styled_text, mask=phoneme_mask)  # (B, T_text)
                
                # MFA durations are REQUIRED - dataset filters samples without them
                durations_target = inputs['durations']
                if durations_target is None:
                    raise RuntimeError(
                        "MFA durations are None! This should not happen with require_mfa=True. "
                        "Check your MFA TextGrid files in VccmDataset/mfa_outputs/"
                    )
                durations_target = durations_target.to(device)
                
                # Handle potential length mismatch between durations and phoneme_ids
                # (MFA may have different phoneme count than our tokenizer)
                dur_len = durations_target.shape[1]
                ph_len = phoneme_ids.shape[1]
                if dur_len != ph_len:
                    # Log warning for significant mismatches (> 20% difference)
                    mismatch_ratio = abs(dur_len - ph_len) / max(dur_len, ph_len)
                    if mismatch_ratio > 0.2:
                        print(f"WARNING: Large duration/phoneme length mismatch: "
                              f"dur={dur_len}, ph={ph_len} ({mismatch_ratio:.1%} diff). "
                              f"This may indicate tokenizer/MFA alignment issues.")
                    
                    # Pad or truncate durations to match phoneme length
                    if dur_len < ph_len:
                        durations_target = F.pad(durations_target, (0, ph_len - dur_len), value=0)
                    else:
                        durations_target = durations_target[:, :ph_len]
                
                assert durations_target.shape == (B, ph_len), \
                    f"Duration shape mismatch after adjustment: {durations_target.shape} vs expected ({B}, {ph_len})"
                
                loss_dur = get_module(dur_predictor).compute_loss(log_dur_pred, durations_target, mask=phoneme_mask)
                assert not torch.isnan(loss_dur), "Duration loss is NaN"
                assert not torch.isinf(loss_dur), "Duration loss is inf"
                
                # Use GROUND TRUTH durations for length regulation (matches FS2-style training)
                durations_for_lr = durations_target.float().clamp(min=1.0)

                # Stage 2: Length regulation + second cross-attention
                styled_frames, frame_lengths = get_module(style_pipe).apply_length_regulation(
                    styled_text, durations_for_lr, style_K, style_V
                )
                # styled_frames: (B, T_frame, d_model) - frame-level, style-conditioned features
                
                # Validate style pipeline outputs
                assert styled_frames.dim() == 3 and styled_frames.shape[0] == B, \
                    f"styled_frames should be (B, T_frame, d_model), got {styled_frames.shape}"
                assert styled_frames.shape[2] == D_MODEL, \
                    f"styled_frames d_model mismatch: {styled_frames.shape[2]} != {D_MODEL}"
                assert frame_lengths.shape == (B,), f"frame_lengths should be (B,), got {frame_lengths.shape}"
                assert (frame_lengths > 0).all(), "All frame_lengths must be positive"
                
                # Create frame-level mask based on actual lengths
                max_frame = styled_frames.shape[1]
                frame_mask = torch.arange(max_frame, device=device)[None, :].expand(B, -1) < frame_lengths[:, None]

                # Timbre embedding for voice cloning
                # Per ControlSpeech paper (Eq. 3): Timbre via conditional normalization
                # Y = Wγ * Yt * (Ycodec - μc) / σc + Wβ * Yt
                voice_codec_mask = inputs['voice_codec_mask'].to(device)  # (B, T_ref) True=valid
                timbre_emb = timbre_extractor(voice_codec, voice_codec_mask)  # (B, 512)
                
                # NAR Decoder forward pass with MASKED tokens
                # Per ControlSpeech paper:
                # - Cross-attention to styled_frames ONLY (Text & Style)
                # - Timbre via conditional normalization (Eq. 3, FiLM/AdaSpeech-style)
                logits = decoder(
                    masked_tokens=masked_tokens,  # Tokens with some positions masked
                    styled_frames=styled_frames,
                    styled_mask=frame_mask,
                    timbre_emb=timbre_emb,  # Conditional normalization (per paper Eq. 3)
                    token_mask=audio_mask,  # Padding mask for tokens
                    num_quantizers=NUM_QUANTIZERS,
                )
                
                # Validate decoder output
                expected_logits_shape = (B, target_tokens.shape[1], VOCAB_SIZE_AUDIO)
                assert logits.shape == expected_logits_shape, \
                    f"Decoder logits shape mismatch: {logits.shape} != expected {expected_logits_shape}"
                assert not torch.isnan(logits).any(), "Decoder produced NaN logits"
                assert not torch.isinf(logits).any(), "Decoder produced Inf logits"
                
                # NAR Loss: compute loss ONLY on masked positions
                # This is different from AR where we compute loss on all positions
                # The mask_positions tensor tells us which positions were masked
                loss_codec = nar_codec_loss(logits, target_tokens, mask_positions, audio_mask)
                assert not torch.isnan(loss_codec), "Codec loss is NaN"
                assert not torch.isinf(loss_codec), "Codec loss is inf"

                # Compute total loss with configured weights
                loss_total = (
                    config.training.w_codec * loss_codec +
                    config.training.w_dur * loss_dur +
                    config.training.w_smsd * loss_smsd
                )
            
            # Validate total loss before backward (outside autocast)
            assert not torch.isnan(loss_total), \
                f"Total loss is NaN (codec={loss_codec.item():.4f}, dur={loss_dur.item():.4f}, smsd={loss_smsd.item():.4f})"
            assert not torch.isinf(loss_total), \
                f"Total loss is inf (codec={loss_codec.item():.4f}, dur={loss_dur.item():.4f}, smsd={loss_smsd.item():.4f})"
            assert loss_total.item() >= 0, f"Total loss is negative: {loss_total.item()}"

            # Gradient accumulation
            accum_steps = getattr(config.training, 'gradient_accumulation_steps', 1)
            loss_scaled = loss_total / accum_steps  # Scale loss for accumulation
            loss_scaled.backward()
            
            # Only update weights every accum_steps
            if (step + 1) % accum_steps == 0:
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(
                    list(text_encoder.parameters()) +
                    list(dur_predictor.parameters()) +
                    list(smsd.parameters()) +
                    list(style_pipe.parameters()) +
                    list(decoder.parameters()) +
                    list(timbre_extractor.parameters()),
                    config.training.clip_grad_norm
                )
                
                optim.step()
                optim.zero_grad()
                
                # Learning rate schedule: warmup then exponential decay
                actual_step = (step + 1) // accum_steps
                if actual_step < config.training.warmup_steps:
                    # Linear warmup
                    lr_scale = actual_step / config.training.warmup_steps
                    for param_group in optim.param_groups:
                        param_group['lr'] = config.training.lr * lr_scale
                else:
                    # Exponential decay after warmup (if scheduler exists)
                    if scheduler is not None:
                        scheduler.step()
            
            # Track losses for smoothed progress bar display
            recent_losses['codec'].append(loss_codec.item())
            recent_losses['dur'].append(loss_dur.item())
            recent_losses['smsd'].append(loss_smsd.item())
            recent_losses['total'].append(loss_total.item())
            
            # Keep only recent losses for smoothing
            for key in recent_losses:
                if len(recent_losses[key]) > smoothing_window:
                    recent_losses[key] = recent_losses[key][-smoothing_window:]
            
            # Update progress bar with ALL loss components
            current_lr = optim.param_groups[0]['lr']
            avg_total = sum(recent_losses['total']) / len(recent_losses['total'])
            avg_codec = sum(recent_losses['codec']) / len(recent_losses['codec'])
            avg_dur = sum(recent_losses['dur']) / len(recent_losses['dur'])
            avg_smsd = sum(recent_losses['smsd']) / len(recent_losses['smsd'])
            pbar.set_postfix({
                'loss': f'{avg_total:.1f}',
                'codec': f'{avg_codec:.1f}',
                'dur': f'{avg_dur:.2f}',
                'smsd': f'{avg_smsd:.2f}',
                'lr': f'{current_lr:.1e}',
            })
            pbar.update(1)
            
            # Detailed logging at intervals (using print for reliable output)
            if step % config.training.log_interval == 0:
                print(
                    f"\n[Step {step:6d}] lr={current_lr:.2e} | "
                    f"loss={loss_total.item():.4f} "
                    f"(codec={loss_codec.item():.4f}, "
                    f"dur={loss_dur.item():.4f}, "
                    f"smsd={loss_smsd.item():.4f})"
                )
                
                # Track training history for plots
                history['train_steps'].append(step)
                history['train_loss'].append(avg_total)
                history['train_codec'].append(avg_codec)
                history['train_dur'].append(avg_dur)
                history['train_smsd'].append(avg_smsd)
            
            # Validation and checkpointing
            if step % config.training.save_interval == 0 and step > 0:
                # Run validation if available
                if val_loader is not None:
                    tqdm.write(f"\n{'=' * 40}")
                    tqdm.write(f"Running validation at step {step}...")
                    val_metrics = validate(
                        val_loader,
                        text_encoder,
                        dur_predictor,
                        smsd,
                        style_pipe,
                        decoder,
                        timbre_extractor,
                        config,
                        device,
                        max_batches=50,  # Limit validation time
                    )
                    
                    val_loss = val_metrics['val_loss_total']
                    tqdm.write(f"Validation: loss={val_loss:.4f} "
                               f"(codec={val_metrics['val_loss_codec']:.4f}, "
                               f"dur={val_metrics['val_loss_dur']:.4f}, "
                               f"smsd={val_metrics['val_loss_smsd']:.4f})")
                    
                    # Track validation history for plots
                    history['val_steps'].append(step)
                    history['val_loss'].append(val_loss)
                    history['val_codec'].append(val_metrics['val_loss_codec'])
                    history['val_dur'].append(val_metrics['val_loss_dur'])
                    history['val_smsd'].append(val_metrics['val_loss_smsd'])
                    
                    # Check if this is the best model
                    improvement = best_val_loss - val_loss
                    if improvement > config.training.early_stopping_min_delta:
                        tqdm.write(f"✓ New best model! (previous: {best_val_loss:.4f}, improvement: {improvement:.4f})")
                        best_val_loss = val_loss
                        steps_without_improvement = 0
                        
                        # Save best model
                        tqdm.write(f"  Saving best model...")
                        save_checkpoint(
                            "best_model.pt",
                            step,
                            text_encoder,
                            dur_predictor,
                            smsd,
                            style_pipe,
                            decoder,
                            timbre_extractor,
                            optim,
                            scheduler,
                            config,
                            checkpoint_dir,
                            val_loss=val_loss,
                            extra_info={'val_metrics': val_metrics},
                        )
                        tqdm.write(f"  ✓ Saved to {checkpoint_dir / 'best_model.pt'}")
                    else:
                        steps_without_improvement += 1
                        tqdm.write(f"  No improvement ({steps_without_improvement}/{config.training.early_stopping_patience})")
                        
                        # Early stopping check
                        if config.training.early_stopping_patience > 0 and \
                           steps_without_improvement >= config.training.early_stopping_patience:
                            tqdm.write(f"\n⚠ Early stopping triggered! No improvement for {steps_without_improvement} validations.")
                            early_stop = True
                    
                    tqdm.write(f"{'=' * 40}\n")
                
                # Save last checkpoint (for recovery)
                if config.training.save_last_checkpoint:
                    tqdm.write(f"  Saving checkpoint...")
                    save_checkpoint(
                        "last_checkpoint.pt",
                        step,
                        text_encoder,
                        dur_predictor,
                        smsd,
                        style_pipe,
                        decoder,
                        timbre_extractor,
                        optim,
                        scheduler,
                        config,
                        checkpoint_dir,
                        val_loss=val_loss if val_loader else None,
                    )
                    tqdm.write(f"  ✓ Saved to {checkpoint_dir / 'last_checkpoint.pt'}")
            
            step += 1
    
    # Close progress bar
    pbar.close()
    
    # Training finished
    print("\n")
    if early_stop:
        print(f"✓ Training stopped early at step {step} (early stopping triggered)")
    else:
        print(f"✓ Training completed after {step} steps!")
    
    print(f"\n{'='*60}")
    print(f"Training Summary:")
    print(f"  Final step: {step}")
    print(f"  Epochs completed: {epoch}")
    if val_loader:
        print(f"  Best validation loss: {best_val_loss:.4f}")
        print(f"  Best model saved to: {checkpoint_dir / 'best_model.pt'}")
    if config.training.save_last_checkpoint:
        print(f"  Last checkpoint: {checkpoint_dir / 'last_checkpoint.pt'}")
    print(f"\nTo resume training, use: --resume {checkpoint_dir / 'last_checkpoint.pt'}")
    print(f"For inference, use: {checkpoint_dir / 'best_model.pt'}")
    print(f"{'='*60}")
    
    # Save training plots
    if is_main_process() and (history['train_loss'] or history['val_loss']):
        save_training_plots(history, checkpoint_dir, "training_curves.png")
    
    print_rank0(f"\n{'='*60}")
    print_rank0(f"Training finished!")
    print_rank0(f"Final checkpoint saved to: {checkpoint_dir / 'final_model.pt'}")
    print_rank0(f"To resume training, use: --resume {checkpoint_dir / f'checkpoint_step_{step:07d}.pt'}")
    print_rank0(f"{'='*60}")
    
    # Cleanup DDP
    if use_ddp:
        cleanup_ddp()


if __name__ == "__main__":
    main()
