"""
Style Extractor Module for ControlSpeech

Per ControlSpeech paper (Appendix F):
"The Style Extractor is a module comprising both convolutional and LSTM 
networks from FACodec and outputs a 512-dimensional global ground truth 
style vector."

Input: Ys (style codec tokens) = Q0, Q1, Q2, Q3 (prosody + acoustic)
Output: Y's = 512-dimensional global style vector

This is used as the SMSD training target (Section 3.3, 3.4).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class StyleExtractor(nn.Module):
    """
    Style Extractor that takes Ys codec tokens and produces a global style vector.
    
    Architecture (per ControlSpeech paper - Conv + LSTM):
    1. Embed each quantizer's tokens
    2. Concatenate embeddings across quantizers
    3. Apply convolutional layers (residual units)
    4. Apply bidirectional LSTM
    5. Mean pool over time
    6. Project to style_dim (512)
    """
    
    def __init__(
        self,
        vocab_size: int = 1024,       # FACodec codebook size
        num_style_quantizers: int = 4, # Ys = Q0-Q3 (prosody + acoustic)
        embed_dim: int = 128,          # Per-quantizer embedding dim
        hidden_dim: int = 512,         # Conv/LSTM hidden dim
        style_dim: int = 512,          # Output style vector dim
        num_conv_layers: int = 3,      # Number of residual conv blocks
        lstm_layers: int = 2,          # Number of LSTM layers
        dropout: float = 0.1,
    ):
        super().__init__()
        
        self.num_style_quantizers = num_style_quantizers
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.style_dim = style_dim
        
        # 1. Token embeddings for each quantizer (+2 for MASK=1024 and PAD=1025)
        self.token_embeds = nn.ModuleList([
            nn.Embedding(vocab_size + 2, embed_dim) 
            for _ in range(num_style_quantizers)
        ])
        
        # 2. Convolutional layers (residual units like FACodec)
        input_dim = embed_dim * num_style_quantizers  # Concatenated embeddings
        
        self.input_proj = nn.Conv1d(input_dim, hidden_dim, kernel_size=1)
        
        self.conv_layers = nn.ModuleList()
        for i in range(num_conv_layers):
            self.conv_layers.append(
                ResidualConvBlock(hidden_dim, dilation=2**i, dropout=dropout)
            )
        
        # 3. Bidirectional LSTM
        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim // 2,  # Bidirectional doubles this
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if lstm_layers > 1 else 0,
        )
        
        # 4. Output projection to style_dim
        self.output_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, style_dim),
        )
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights"""
        for embed in self.token_embeds:
            nn.init.normal_(embed.weight, mean=0, std=0.02)
        
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(
        self,
        ys_tokens: torch.Tensor,
        mask: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Extract global style vector from Ys codec tokens.
        
        Args:
            ys_tokens: (B, T, 4) - style codec tokens for Q0-Q3
                       OR (B, T*6, ) in T-major layout (will extract Q0-Q3)
            mask: (B, T) - True for valid frames, False for padding
        
        Returns:
            style_emb: (B, style_dim) - global style vector (512-dim)
        """
        B = ys_tokens.shape[0]
        
        # Handle different input formats
        if ys_tokens.dim() == 2:
            # T-major layout: (B, T*6) -> extract Q0-Q3
            T_total = ys_tokens.shape[1]
            T = T_total // 6
            ys_tokens = ys_tokens.view(B, T, 6)[:, :, :4]  # (B, T, 4)
        
        T = ys_tokens.shape[1]
        
        # 1. Embed each quantizer's tokens
        embeds = []
        for q in range(self.num_style_quantizers):
            q_tokens = ys_tokens[:, :, q]  # (B, T)
            q_embed = self.token_embeds[q](q_tokens)  # (B, T, embed_dim)
            embeds.append(q_embed)
        
        # Concatenate across quantizers: (B, T, embed_dim * 4)
        x = torch.cat(embeds, dim=-1)
        
        # 2. Apply conv layers: (B, T, D) -> (B, D, T) -> conv -> (B, D, T)
        x = x.transpose(1, 2)  # (B, D, T)
        x = self.input_proj(x)  # (B, hidden_dim, T)
        
        for conv_layer in self.conv_layers:
            x = conv_layer(x)  # (B, hidden_dim, T)
        
        # 3. Apply LSTM: (B, D, T) -> (B, T, D)
        x = x.transpose(1, 2)  # (B, T, hidden_dim)
        
        # Pack if mask provided for efficiency
        if mask is not None:
            lengths = mask.sum(dim=1).cpu()
            x = nn.utils.rnn.pack_padded_sequence(
                x, lengths, batch_first=True, enforce_sorted=False
            )
        
        x, _ = self.lstm(x)  # (B, T, hidden_dim)
        
        if mask is not None:
            x, _ = nn.utils.rnn.pad_packed_sequence(x, batch_first=True)
        
        # 4. Mean pool over time (masked)
        if mask is not None:
            # Expand mask: (B, T) -> (B, T, 1)
            mask_expanded = mask.unsqueeze(-1).float()
            x = (x * mask_expanded).sum(dim=1) / mask_expanded.sum(dim=1).clamp(min=1)
        else:
            x = x.mean(dim=1)  # (B, hidden_dim)
        
        # 5. Project to style_dim
        style_emb = self.output_proj(x)  # (B, style_dim)
        
        return style_emb


class ResidualConvBlock(nn.Module):
    """
    Residual convolutional block similar to FACodec's ResidualUnit.
    
    Architecture: Conv1d -> ReLU -> Conv1d -> Dropout -> Add residual
    """
    
    def __init__(self, channels: int, dilation: int = 1, dropout: float = 0.1):
        super().__init__()
        
        self.conv1 = nn.Conv1d(
            channels, channels,
            kernel_size=3, padding=dilation, dilation=dilation
        )
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=1)
        self.norm1 = nn.GroupNorm(8, channels)
        self.norm2 = nn.GroupNorm(8, channels)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.GELU()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, T)
        Returns:
            (B, C, T)
        """
        residual = x
        
        x = self.norm1(x)
        x = self.activation(x)
        x = self.conv1(x)
        
        x = self.norm2(x)
        x = self.activation(x)
        x = self.conv2(x)
        
        x = self.dropout(x)
        
        return x + residual


def test_style_extractor():
    """Test the Style Extractor module"""
    print("Testing Style Extractor...")
    
    # Initialize
    extractor = StyleExtractor(
        vocab_size=1024,
        num_style_quantizers=4,
        embed_dim=128,
        hidden_dim=512,
        style_dim=512,
    )
    
    # Test input: Ys tokens (B, T, 4)
    B, T = 2, 100
    ys_tokens = torch.randint(0, 1024, (B, T, 4))
    mask = torch.ones(B, T, dtype=torch.bool)
    mask[1, 80:] = False  # Second sample has padding
    
    print(f"  Input shape: {ys_tokens.shape}")
    print(f"  Mask shape: {mask.shape}")
    
    # Forward pass
    style_emb = extractor(ys_tokens, mask=mask)
    
    print(f"  Output shape: {style_emb.shape}")
    print(f"  Expected: torch.Size([{B}, 512])")
    
    # Test with T-major layout input
    print("\nTesting with T-major layout input...")
    ys_tokens_tmajor = torch.randint(0, 1024, (B, T * 6))  # (B, T*6)
    style_emb_tmajor = extractor(ys_tokens_tmajor)
    print(f"  T-major input shape: {ys_tokens_tmajor.shape}")
    print(f"  Output shape: {style_emb_tmajor.shape}")
    
    # Count parameters
    num_params = sum(p.numel() for p in extractor.parameters())
    print(f"\nTotal parameters: {num_params:,}")
    
    print("\n✓ Style Extractor test passed!")


if __name__ == "__main__":
    test_style_extractor()

