"""
Timbre Extractor for ControlSpeech

Per ControlSpeech paper (Appendix F):
"The timbre extractor consists of several conformer blocks."

This module processes voice prompt codec tokens to extract a global timbre embedding.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

from flash_attention import FlashMultiheadAttention


class ConformerBlock(nn.Module):
    """
    Conformer block for timbre extraction.
    
    Architecture (Conformer):
    1. Feed-Forward Module (1/2)
    2. Multi-Head Self-Attention Module
    3. Convolution Module
    4. Feed-Forward Module (1/2)
    """
    
    def __init__(
        self,
        d_model: int = 512,
        n_heads: int = 8,
        conv_kernel_size: int = 31,
        dropout: float = 0.1,
    ):
        super().__init__()
        
        # Feed-forward module 1 (first half)
        self.ffn1 = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model * 4),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )
        
        # Multi-head self-attention (Flash Attention for memory efficiency)
        self.norm_attn = nn.LayerNorm(d_model)
        self.self_attn = FlashMultiheadAttention(
            embed_dim=d_model, num_heads=n_heads, dropout=dropout, batch_first=True
        )
        self.dropout_attn = nn.Dropout(dropout)
        
        # Convolution module
        self.norm_conv = nn.LayerNorm(d_model)
        self.conv = nn.Sequential(
            nn.Conv1d(d_model, d_model * 2, 1),
            nn.GLU(dim=1),
            nn.Conv1d(d_model, d_model, conv_kernel_size, padding=(conv_kernel_size - 1) // 2, groups=d_model),
            nn.BatchNorm1d(d_model),
            nn.SiLU(),
            nn.Conv1d(d_model, d_model, 1),
            nn.Dropout(dropout),
        )
        
        # Feed-forward module 2 (second half)
        self.ffn2 = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model * 4),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )
        
        self.norm_out = nn.LayerNorm(d_model)
    
    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            x: (B, T, d_model)
            mask: (B, T) bool, True = valid, False = padding
        
        Returns:
            x: (B, T, d_model)
        """
        # FFN 1 (half step)
        x = x + 0.5 * self.ffn1(x)
        
        # Self-attention
        h = self.norm_attn(x)
        key_padding_mask = None
        if mask is not None:
            key_padding_mask = ~mask  # PyTorch convention: True = ignore
        attn_out, _ = self.self_attn(h, h, h, key_padding_mask=key_padding_mask)
        x = x + self.dropout_attn(attn_out)
        
        # Convolution
        h = self.norm_conv(x)
        h = h.transpose(1, 2)  # (B, d_model, T)
        conv_out = self.conv(h)
        conv_out = conv_out.transpose(1, 2)  # (B, T, d_model)
        x = x + conv_out
        
        # FFN 2 (half step)
        x = x + 0.5 * self.ffn2(x)
        
        x = self.norm_out(x)
        return x


class TimbreExtractor(nn.Module):
    """
    Timbre Extractor using Conformer blocks.
    
    Per ControlSpeech paper (Appendix F):
    "The timbre extractor consists of several conformer blocks."
    
    Processes voice prompt codec tokens to extract a global timbre embedding.
    """
    
    def __init__(
        self,
        vocab_size: int = 1024,
        d_model: int = 512,
        n_layers: int = 4,
        n_heads: int = 8,
        conv_kernel_size: int = 31,
        num_quantizers: int = 6,
        dropout: float = 0.1,
    ):
        super().__init__()
        
        self.d_model = d_model
        self.num_quantizers = num_quantizers
        
        # Token embedding for codec tokens (+2 for MASK=1024 and PAD=1025)
        self.token_embed = nn.Embedding(vocab_size + 2, d_model)
        
        # Quantizer embedding (distinguishes prosody/content/residual)
        self.quant_embed = nn.Embedding(num_quantizers, d_model)
        
        # Positional embedding
        self.pos_embed = nn.Embedding(8192, d_model)
        
        # Conformer blocks
        self.conformer_blocks = nn.ModuleList([
            ConformerBlock(d_model, n_heads, conv_kernel_size, dropout)
            for _ in range(n_layers)
        ])
        
        # Global pooling and projection to timbre embedding
        self.norm_out = nn.LayerNorm(d_model)
        self.timbre_projection = nn.Linear(d_model, d_model)
        
        # Initialize embeddings
        self._init_embeddings()
    
    def _init_embeddings(self):
        """Initialize quantizer embeddings with orthogonal vectors"""
        with torch.no_grad():
            # Orthogonal quantizer embeddings (same fix as NARDecoder)
            Q = torch.zeros(self.num_quantizers, self.d_model)
            nn.init.orthogonal_(Q)
            Q = Q * (self.d_model ** 0.5)
            self.quant_embed.weight.copy_(Q)
            print(f"[TimbreExtractor] Initialized quantizer embeddings with orthogonal vectors")
    
    def forward(
        self,
        codec_tokens: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        max_frames: int = 200,  # ~3 seconds at 16kHz/256hop - enough for timbre
    ) -> torch.Tensor:
        """
        Extract timbre embedding from voice prompt codec tokens.
        
        Args:
            codec_tokens: (B, T, Q) or (B, T*Q) codec tokens
            mask: (B, T) bool, True = valid, False = padding
            max_frames: Maximum number of frames to use (truncate longer sequences)
                        200 frames ≈ 3 seconds, enough for speaker timbre extraction
        
        Returns:
            timbre_emb: (B, d_model) global timbre embedding
        """
        Q = self.num_quantizers
        
        # Handle input format - convert to T-major layout
        if codec_tokens.dim() == 3:
            # (B, T, Q) -> truncate T if needed -> (B, T*Q)
            B, T, _ = codec_tokens.shape
            if T > max_frames:
                codec_tokens = codec_tokens[:, :max_frames, :]
                if mask is not None:
                    mask = mask[:, :max_frames]
                T = max_frames
            codec_tokens = codec_tokens.reshape(B, -1).long()
        else:
            # Already (B, T*Q) in T-major - truncate if needed
            B, TQ = codec_tokens.shape
            T = TQ // Q
            if T > max_frames:
                codec_tokens = codec_tokens[:, :max_frames * Q]
                if mask is not None:
                    mask = mask[:, :max_frames]
                T = max_frames
            codec_tokens = codec_tokens.long()
        
        T_total = codec_tokens.shape[1]
        num_frames = T_total // Q
        
        # Token embeddings
        tok = self.token_embed(codec_tokens)  # (B, T*Q, d_model)
        
        # T-MAJOR layout: [t0_q0, t0_q1, ..., t0_q5, t1_q0, t1_q1, ...]
        # Quantizer IDs: [0,1,2,3,4,5, 0,1,2,3,4,5, ...] - repeating pattern
        quant_ids = torch.arange(Q, device=codec_tokens.device).repeat(num_frames)
        quant_ids = quant_ids.unsqueeze(0).expand(B, -1)
        qemb = self.quant_embed(quant_ids)
        
        # Position embeddings - FRAME-BASED (same for all 6 quantizers in a frame)
        # [0,0,0,0,0,0, 1,1,1,1,1,1, 2,2,2,2,2,2, ...]
        time_ids = torch.arange(num_frames, device=codec_tokens.device).repeat_interleave(Q)
        pos = self.pos_embed(time_ids).unsqueeze(0).expand(B, -1, -1)
        
        # Combine embeddings
        x = tok + qemb + pos  # (B, T*Q, d_model)
        
        # Expand mask to T*Q if provided - T-MAJOR style
        if mask is not None:
            # mask is (B, T), expand to (B, T*Q) in T-major
            # [mask_t0, mask_t0, ...(6 times), mask_t1, mask_t1, ...(6 times), ...]
            mask = mask.unsqueeze(-1).expand(B, num_frames, Q).reshape(B, -1)
        
        # Pass through conformer blocks
        for conformer_block in self.conformer_blocks:
            x = conformer_block(x, mask)
        
        x = self.norm_out(x)
        
        # Global average pooling (masked)
        if mask is not None:
            # Mask out padding positions
            x = x * mask.unsqueeze(-1)
            timbre_emb = x.sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp(min=1)
        else:
            timbre_emb = x.mean(dim=1)
        
        # Project to timbre space
        timbre_emb = self.timbre_projection(timbre_emb)  # (B, d_model)
        
        return timbre_emb


def test_timbre_extractor():
    """Test the timbre extractor"""
    print("Testing Timbre Extractor...")
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    
    # Initialize
    timbre_extractor = TimbreExtractor(
        vocab_size=1024,
        d_model=512,
        n_layers=4,
        n_heads=8,
        num_quantizers=6,
    ).to(device)
    
    # Test inputs
    B = 2
    T = 100  # Time frames
    Q = 6
    
    # Format 1: (B, T, Q)
    codec_tokens_3d = torch.randint(0, 1024, (B, T, Q), device=device)
    mask = torch.ones(B, T, dtype=torch.bool, device=device)
    mask[0, 80:] = False  # Add some padding
    
    print(f"\nTest 1: Input (B, T, Q) = {codec_tokens_3d.shape}")
    timbre_emb = timbre_extractor(codec_tokens_3d, mask)
    print(f"Output: {timbre_emb.shape}")
    assert timbre_emb.shape == (B, 512), f"Expected (B, 512), got {timbre_emb.shape}"
    
    # Format 2: (B, Q*T)
    codec_tokens_flat = codec_tokens_3d.permute(0, 2, 1).reshape(B, -1)
    print(f"\nTest 2: Input (B, Q*T) = {codec_tokens_flat.shape}")
    timbre_emb2 = timbre_extractor(codec_tokens_flat, mask)
    print(f"Output: {timbre_emb2.shape}")
    assert timbre_emb2.shape == (B, 512), f"Expected (B, 512), got {timbre_emb2.shape}"
    
    # Check that embeddings are different for different samples
    print(f"\nEmbedding difference: {(timbre_emb[0] - timbre_emb[1]).abs().mean().item():.4f}")
    
    print("\n✅ Timbre Extractor tests passed!")
    print(f"Parameters: {sum(p.numel() for p in timbre_extractor.parameters()):,}")


if __name__ == "__main__":
    test_timbre_extractor()

