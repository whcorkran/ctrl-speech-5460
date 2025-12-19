"""
Non-Autoregressive (NAR) Decoder for ControlSpeech

This implements a MaskGIT/SoundStorm-style NAR decoder following ControlSpeech paper (Figure 2c):
1. Uses bidirectional self-attention (Transformer encoder-style)
2. Cross-attention to styled_frames ONLY (Text & Style from cross-attention pipeline)
3. Timbre is ADDED to output, NOT cross-attended
4. Training: Randomly mask tokens, predict masked tokens given unmasked context
5. Inference: Start all masked, iteratively unmask with confidence-based scheduling

Token Layout: T-MAJOR (interleaved, like SoundStorm)
- [t0_q0, t0_q1, ..., t0_q5, t1_q0, t1_q1, ..., t1_q5, ...]
- All 6 quantizers for frame 0, then all 6 for frame 1, etc.
- Better for NAR: tokens from same frame are adjacent
- Aligns naturally with styled_frames (1 frame = 6 tokens)

References:
- MaskGIT (Chang et al., 2022): Masked Generative Image Transformer
- SoundStorm (Borsos et al., 2023): Efficient Parallel Audio Generation
- ControlSpeech (Ji et al., 2024): Uses similar NAR approach for codec generation

Architecture per layer (per ControlSpeech paper):
- Bidirectional Self-Attention (sees all positions)
- Cross-Attention to styled_frames ONLY (not voice reference!)
- Feed-Forward Network

Timbre handling (per ControlSpeech paper Figure 2c):
- Timbre embedding is ADDED (+) to decoder output before output projection
- This is different from cross-attention - timbre conditions ALL positions equally
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple
from flash_attention import FlashMultiheadAttention


MASK_TOKEN_ID = 1024  # Outside normal vocab (0-1023)
PAD_TOKEN_ID = 1025   # Padding token (different from MASK and valid tokens)


class ConformerConvModule(nn.Module):
    """Conformer convolutional module (pointwise → depthwise → GLU → BN → Swish → pointwise)."""
    def __init__(self, d_model: int, kernel_size: int = 31, dropout: float = 0.1):
        super().__init__()
        self.pointwise_conv1 = nn.Conv1d(d_model, 2 * d_model, kernel_size=1)
        self.depthwise_conv = nn.Conv1d(
            d_model, d_model, kernel_size=kernel_size, padding=kernel_size // 2, groups=d_model
        )
        self.batch_norm = nn.BatchNorm1d(d_model)
        self.pointwise_conv2 = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D)
        x = x.transpose(1, 2)  # (B, D, T)
        x = self.pointwise_conv1(x)
        # GLU
        x = F.glu(x, dim=1)
        x = self.depthwise_conv(x)
        x = self.batch_norm(x)
        x = F.silu(x)
        x = self.pointwise_conv2(x)
        x = x.transpose(1, 2)  # (B, T, D)
        return self.dropout(x)


class ConformerDecoderLayer(nn.Module):
    """
    Conformer-style NAR decoder layer (matches paper: Conformer-based codec generator).
    Order: Self-Attn → Cross-Attn (to styled_frames) → Conv → FFN.
    """

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1, conv_kernel: int = 31):
        super().__init__()

        self.norm_self = nn.LayerNorm(d_model)
        self.self_attn = FlashMultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )

        self.norm_cross = nn.LayerNorm(d_model)
        self.cross_attn = FlashMultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )

        self.norm_conv = nn.LayerNorm(d_model)
        self.conv_module = ConformerConvModule(d_model, kernel_size=conv_kernel, dropout=dropout)

        self.norm_ff = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        conditioning: torch.Tensor,
        x_mask: Optional[torch.Tensor] = None,
        cond_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # 1) Self-attention (bidirectional)
        h = self.norm_self(x)
        self_kpm = ~x_mask if x_mask is not None else None
        attn_out, _ = self.self_attn(query=h, key=h, value=h, key_padding_mask=self_kpm)
        x = x + self.dropout(attn_out)

        # 2) Cross-attention to styled_frames ONLY
        h = self.norm_cross(x)
        cross_kpm = ~cond_mask if cond_mask is not None else None
        attn_out, _ = self.cross_attn(query=h, key=conditioning, value=conditioning, key_padding_mask=cross_kpm)
        x = x + self.dropout(attn_out)

        # 3) Conformer conv module
        h = self.norm_conv(x)
        x = x + self.conv_module(h)

        # 4) Feed-forward
        h = self.norm_ff(x)
        ff_out = self.ff(h)
        x = x + ff_out

        return x


class NARDecoder(nn.Module):
    """
    Non-Autoregressive Decoder for ControlSpeech.
    
    Architecture (per ControlSpeech paper Figure 2):
        - Codec Generator takes masked frames + Text & Style (styled_frames)
        - Cross-attention to styled_frames ONLY (not voice reference!)
        - Timbre is ADDED to output, not cross-attended
    
    Training:
        - Input: codec tokens with some positions masked (MASK_TOKEN_ID)
        - Conditioning: styled_frames (from style cross-attention pipeline)
        - Timbre: ADDED to hidden states before output projection
        - Output: predict original tokens at masked positions
        - Loss: cross-entropy only on masked positions
    
    Inference:
        - Start with all positions masked
        - Iteratively unmask based on confidence scores
        - Use cosine schedule for number of tokens to unmask per step
    """
    
    def __init__(
        self,
        vocab_size_audio: int = 1024,
        d_model: int = 512,
        n_layers: int = 6,
        n_heads: int = 8,
        d_ff: int = 2048,
        max_len: int = 8192,
        num_quantizers: int = 6,
        dropout: float = 0.1,
    ):
        super().__init__()
        
        self.vocab_size_audio = vocab_size_audio
        self.d_model = d_model
        self.num_quantizers = num_quantizers
        
        # Token embedding: vocab + 1 for MASK token
        self.token_embed = nn.Embedding(vocab_size_audio + 2, d_model)  # +2 for MASK (1024) and PAD (1025)
        
        # Positional embedding
        self.pos_embed = nn.Embedding(max_len, d_model)
        
        # Quantizer embedding (distinguishes individual quantizers Q0-Q5)
        self.quant_embed = nn.Embedding(num_quantizers, d_model)
        
        # ControlSpeech paper: Ys (style) vs Yc (content) are DIFFERENT codec groups
        # Preprocessing reorders FACodec to [Ys(4), Yc(2)]:
        # Group 0 = Ys (style: prosody + residual) = Q0, Q1, Q2, Q3
        # Group 1 = Yc (content) = Q4, Q5
        self.codec_group_embed = nn.Embedding(2, d_model)  # 2 groups: Ys vs Yc
        
        # Conformer-based decoder layers (per paper: conformer blocks, 6 layers)
        self.layers = nn.ModuleList([
            ConformerDecoderLayer(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])
        
        # Output projection
        self.norm_out = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size_audio)  # Predict vocab (not MASK)
        
        # Timbre Conditional Normalization (per ControlSpeech paper Eq. 3, Section 3.2.2)
        # Y = Wγ * Yt * (Ycodec - μc) / σc + Wβ * Yt
        # This is AdaSpeech-style Feature-wise Linear Modulation (FiLM)
        self.timbre_gamma = nn.Linear(d_model, d_model)  # Wγ: timbre → scale
        self.timbre_beta = nn.Linear(d_model, d_model)   # Wβ: timbre → bias
        
        # Initialize
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights with Xavier/Glorot, but ORTHOGONAL for quantizer embeddings"""
        for name, p in self.named_parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        
        # CRITICAL: Make quantizer embeddings ORTHOGONAL so model can distinguish Q0-Q5
        # Without this, embeddings stay similar and model cannot learn quantizer-specific patterns
        with torch.no_grad():
            # Create 6 orthogonal vectors in d_model space
            Q = torch.zeros(self.num_quantizers, self.d_model)
            nn.init.orthogonal_(Q)
            Q = Q * (self.d_model ** 0.5)
            self.quant_embed.weight.copy_(Q)
            
            # Initialize codec group embeddings to be distinct (and orthogonal to each other)
            G = torch.zeros(2, self.d_model)
            nn.init.orthogonal_(G)
            G = G * (self.d_model ** 0.5)
            self.codec_group_embed.weight.copy_(G)
            
            print(f"[NARDecoder] Initialized with orthogonal quantizer + codec group embeddings")
    
    def forward(
        self,
        masked_tokens: torch.Tensor,
        styled_frames: torch.Tensor,
        styled_mask: Optional[torch.Tensor] = None,
        timbre_emb: Optional[torch.Tensor] = None,
        token_mask: Optional[torch.Tensor] = None,
        num_quantizers: int = 6,
    ) -> torch.Tensor:
        """
        Forward pass for training.
        
        Per ControlSpeech paper (Figure 2c):
        - Cross-attention is to styled_frames ONLY (Text & Style)
        - Timbre is ADDED to output, not cross-attended
        
        Args:
            masked_tokens: (B, T_total) - codec tokens with some positions set to MASK_TOKEN_ID
                           Layout: T-MAJOR (interleaved) [t0_q0, t0_q1, ..., t0_q5, t1_q0, ...]
                           All 6 quantizers for frame 0, then all 6 for frame 1, etc.
            styled_frames: (B, T_frame, d_model) - style-conditioned frames (Text & Style)
            styled_mask: (B, T_frame) - True = VALID for styled_frames
            timbre_emb: (B, d_model) - timbre embedding (conditional normalization per Eq. 3)
            token_mask: (B, T_total) - True = VALID for masked_tokens (padding mask)
            num_quantizers: number of quantizers (default 6)
        
        Returns:
            logits: (B, T_total, vocab_size_audio) - predicted logits for all positions
        """
        B, T_total = masked_tokens.shape
        device = masked_tokens.device
        Q = num_quantizers
        num_frames = T_total // Q
        
        # T-MAJOR layout: [t0_q0, t0_q1, ..., t0_q5, t1_q0, t1_q1, ..., t1_q5, ...]
        # Token at position i: time = i // Q, quantizer = i % Q
        
        # Quantizer IDs: [0,1,2,3,4,5, 0,1,2,3,4,5, ...] - repeating pattern
        quant_ids = torch.arange(Q, device=device).repeat(num_frames)
        quant_ids = quant_ids.unsqueeze(0).expand(B, -1)
        
        # Codec group IDs (per ControlSpeech paper):
        # Preprocessing reorders FACodec output to: [Ys(4), Yc(2)]
        # Q0-Q3 = Ys (style: prosody + residual) → group 0
        # Q4-Q5 = Yc (content) → group 1
        group_pattern = torch.tensor([0, 0, 0, 0, 1, 1], device=device)  # Q0-Q3=Ys, Q4-Q5=Yc
        group_ids = group_pattern.repeat(num_frames)
        group_ids = group_ids.unsqueeze(0).expand(B, -1)
        
        # Embed tokens
        tok = self.token_embed(masked_tokens)  # (B, T_total, d_model)
        
        # Positional embeddings - FRAME-BASED (same for all 6 quantizers in a frame)
        # [0,0,0,0,0,0, 1,1,1,1,1,1, 2,2,2,2,2,2, ...]
        time_ids = torch.arange(num_frames, device=device).repeat_interleave(Q)
        pos = self.pos_embed(time_ids).unsqueeze(0).expand(B, -1, -1)  # (B, T_total, d_model)
        
        # Quantizer embeddings (distinguishes q0-q5 within each frame)
        qemb = self.quant_embed(quant_ids)  # (B, T_total, d_model)
        
        # Codec group embeddings (distinguishes Ys style vs Yc content per ControlSpeech)
        gemb = self.codec_group_embed(group_ids)  # (B, T_total, d_model)
        
        # Combine embeddings: token + time_position + quantizer_id + codec_group
        x = tok + pos + qemb + gemb
        
        # Cross-attention conditioning: styled_frames ONLY (per paper)
        # NO voice reference in cross-attention!
        conditioning = styled_frames
        cond_mask = styled_mask
        
        # Pass through layers
        for layer in self.layers:
            x = layer(x, conditioning, x_mask=token_mask, cond_mask=cond_mask)
        
        # Output projection
        x = self.norm_out(x)
        
        # Timbre Conditional Normalization (per ControlSpeech paper Eq. 3, Section 3.2.2)
        # Y = Wγ * Yt * (Ycodec - μc) / σc + Wβ * Yt
        # This is AdaSpeech-style Feature-wise Linear Modulation (FiLM)
        if timbre_emb is not None:
            # Compute scale (gamma) and bias (beta) from timbre embedding
            gamma = self.timbre_gamma(timbre_emb)  # (B, d_model)
            beta = self.timbre_beta(timbre_emb)    # (B, d_model)
            
            # Normalize x along feature dimension (per-position normalization)
            x_mean = x.mean(dim=-1, keepdim=True)  # (B, T, 1)
            x_std = x.std(dim=-1, keepdim=True).clamp(min=1e-5)  # (B, T, 1)
            x_norm = (x - x_mean) / x_std  # (B, T, d_model)
            
            # Apply FiLM: gamma * x_norm + beta
            # Expand gamma/beta: (B, d_model) -> (B, 1, d_model)
            x = gamma.unsqueeze(1) * x_norm + beta.unsqueeze(1)
        
        logits = self.head(x)  # (B, T, vocab_size)
        
        return logits
    
    @torch.no_grad()
    def generate(
        self,
        styled_frames: torch.Tensor,
        num_frames: int,
        styled_mask: Optional[torch.Tensor] = None,
        timbre_emb: Optional[torch.Tensor] = None,
        num_iterations: int = 10,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
    ) -> torch.Tensor:
        """
        Iterative NAR generation (MaskGIT-style).
        
        Per ControlSpeech paper (Figure 2c):
        - Cross-attention is to styled_frames ONLY
        - Timbre is ADDED to output, not cross-attended
        
        Args:
            styled_frames: (B, T_frame, d_model) - style-conditioned frames (Text & Style)
            num_frames: Number of time frames
            styled_mask: (B, T_frame) - mask for styled_frames
            timbre_emb: (B, d_model) - timbre embedding (conditional normalization)
            num_iterations: Number of refinement iterations
            temperature: Sampling temperature
            top_k: Top-k sampling (optional)
            top_p: Nucleus sampling threshold (optional)
        
        Returns:
            tokens: (B, T * Q) - generated codec tokens in T-MAJOR layout
                    [t0_q0, t0_q1, ..., t0_q5, t1_q0, t1_q1, ..., t1_q5, ...]
        """
        B = styled_frames.shape[0]
        device = styled_frames.device
        Q = self.num_quantizers
        T = num_frames
        total_tokens = Q * T
        
        # Initialize all tokens as MASK
        tokens = torch.full((B, total_tokens), MASK_TOKEN_ID, dtype=torch.long, device=device)
        
        # Track which positions are still masked
        is_masked = torch.ones(B, total_tokens, dtype=torch.bool, device=device)
        
        # Cosine schedule for number of tokens to unmask per iteration
        # More tokens unmasked in later iterations (confidence grows)
        def cosine_schedule(t, T):
            """Returns fraction of tokens to mask at step t"""
            return math.cos(math.pi * t / (2 * T))
        
        for iter_idx in range(num_iterations):
            # Get predictions for all positions
            # Cross-attention to styled_frames ONLY, timbre ADDED to output
            logits = self.forward(
                masked_tokens=tokens,
                styled_frames=styled_frames,
                styled_mask=styled_mask,
                timbre_emb=timbre_emb,
                num_quantizers=Q,
            )
            
            # Apply temperature
            logits = logits / temperature
            
            # Apply top-k if specified
            if top_k is not None and top_k > 0:
                top_k_val = min(top_k, logits.size(-1))
                indices_to_remove = logits < torch.topk(logits, top_k_val)[0][..., -1, None]
                logits[indices_to_remove] = float('-inf')
            
            # Apply top-p (nucleus) if specified
            if top_p is not None and top_p > 0:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                
                # Remove tokens with cumulative probability above threshold
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = 0
                
                # Scatter back
                indices_to_remove = sorted_indices_to_remove.scatter(
                    dim=-1, index=sorted_indices, src=sorted_indices_to_remove
                )
                logits[indices_to_remove] = float('-inf')
            
            # Get probabilities and sample
            probs = F.softmax(logits, dim=-1)
            
            # Sample tokens
            sampled_tokens = torch.multinomial(
                probs.view(-1, probs.size(-1)), num_samples=1
            ).view(B, total_tokens)
            
            # Get confidence scores (probability of sampled token)
            confidence = probs.gather(dim=-1, index=sampled_tokens.unsqueeze(-1)).squeeze(-1)
            
            # Determine how many tokens to unmask this iteration
            # Cosine schedule: unmask more tokens as iterations progress
            mask_ratio = cosine_schedule(iter_idx + 1, num_iterations)
            num_to_mask = max(1, int(total_tokens * mask_ratio))
            num_to_unmask = total_tokens - num_to_mask
            
            if iter_idx == num_iterations - 1:
                # Last iteration: unmask everything
                num_to_unmask = total_tokens
            
            # For masked positions, get confidence and unmask the most confident ones
            # Set confidence of already unmasked positions to infinity so they're kept
            confidence_for_sort = confidence.clone()
            confidence_for_sort[~is_masked] = float('inf')
            
            # Get indices sorted by confidence (ascending, so lowest = most uncertain)
            _, sorted_indices = torch.sort(confidence_for_sort, dim=1, descending=True)
            
            # Unmask top-k most confident positions
            for b in range(B):
                unmasked_count = 0
                for idx in sorted_indices[b]:
                    if is_masked[b, idx] and unmasked_count < num_to_unmask:
                        tokens[b, idx] = sampled_tokens[b, idx]
                        is_masked[b, idx] = False
                        unmasked_count += 1
        
        # Ensure no MASK tokens remain
        remaining_masks = (tokens == MASK_TOKEN_ID)
        if remaining_masks.any():
            # Fill remaining masks with most likely token
            logits = self.forward(
                masked_tokens=tokens,
                styled_frames=styled_frames,
                styled_mask=styled_mask,
                timbre_emb=timbre_emb,
                num_quantizers=Q,
            )
            tokens[remaining_masks] = logits[remaining_masks].argmax(dim=-1)
        
        return tokens
    
    @torch.no_grad()
    def generate_hierarchical(
        self,
        styled_frames: torch.Tensor,
        num_frames: int,
        styled_mask: Optional[torch.Tensor] = None,
        timbre_emb: Optional[torch.Tensor] = None,
        num_iterations_per_level: int = 4,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
    ) -> torch.Tensor:
        """
        Hierarchical channel-by-channel generation (matches training strategy).
        
        Per ControlSpeech paper Section 3.2.2:
        - Generate channels in order: Q0 → Q1 → Q2 → Q3 → Q4 → Q5
        - Each channel conditions on all previous channels (visible)
        - Higher channels are masked during current channel generation
        
        This matches training where we train one channel at a time with lower
        channels visible and higher channels masked.
        
        Args:
            styled_frames: (B, T_frame, d_model) - style-conditioned frames
            num_frames: Number of time frames
            styled_mask: (B, T_frame) - mask for styled_frames
            timbre_emb: (B, d_model) - timbre embedding
            num_iterations_per_level: Iterations per quantizer level
            temperature: Sampling temperature
            top_k: Top-k sampling (optional)
            top_p: Nucleus sampling (optional)
        
        Returns:
            tokens: (B, T * Q) - generated tokens in T-MAJOR layout
        """
        B = styled_frames.shape[0]
        device = styled_frames.device
        Q = self.num_quantizers
        T = num_frames
        total_tokens = Q * T
        
        # Initialize all tokens as MASK
        tokens = torch.full((B, total_tokens), MASK_TOKEN_ID, dtype=torch.long, device=device)
        
        # Generate each quantizer level in order
        for target_q in range(Q):
            # Get indices for this quantizer level (T-major: q, q+Q, q+2Q, ...)
            q_indices = torch.arange(target_q, total_tokens, Q, device=device)  # (T,)
            
            # Levels < target_q are already generated (visible)
            # Level target_q needs to be generated
            # Levels > target_q stay masked
            
            # Track which positions in target level are still masked
            level_masked = torch.ones(B, T, dtype=torch.bool, device=device)
            
            # Iterative unmasking for this level
            for iter_idx in range(num_iterations_per_level):
                # Get predictions
                logits = self.forward(
                    masked_tokens=tokens,
                    styled_frames=styled_frames,
                    styled_mask=styled_mask,
                    timbre_emb=timbre_emb,
                    num_quantizers=Q,
                )
                
                # Apply temperature
                logits = logits / temperature
                
                # Apply top-k
                if top_k is not None and top_k > 0:
                    top_k_val = min(top_k, logits.size(-1))
                    indices_to_remove = logits < torch.topk(logits, top_k_val)[0][..., -1, None]
                    logits[indices_to_remove] = float('-inf')
                
                # Apply top-p (nucleus)
                if top_p is not None and top_p > 0:
                    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                    sorted_indices_to_remove = cumulative_probs > top_p
                    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                    sorted_indices_to_remove[..., 0] = 0
                    indices_to_remove = sorted_indices_to_remove.scatter(
                        dim=-1, index=sorted_indices, src=sorted_indices_to_remove
                    )
                    logits[indices_to_remove] = float('-inf')
                
                # Sample
                probs = F.softmax(logits, dim=-1)
                sampled_tokens = torch.multinomial(
                    probs.view(-1, probs.size(-1)), num_samples=1
                ).view(B, total_tokens)
                
                # Confidence for positions in this level
                confidence = probs.gather(dim=-1, index=sampled_tokens.unsqueeze(-1)).squeeze(-1)
                level_confidence = confidence[:, q_indices]  # (B, T)
                level_sampled = sampled_tokens[:, q_indices]  # (B, T)
                
                # Cosine schedule: how many to unmask this iteration
                mask_ratio = math.cos(math.pi * (iter_idx + 1) / (2 * num_iterations_per_level))
                num_to_unmask = max(1, T - int(T * mask_ratio))
                
                if iter_idx == num_iterations_per_level - 1:
                    num_to_unmask = T  # Last iteration: unmask all
                
                # Unmask most confident positions
                for b in range(B):
                    conf = level_confidence[b].clone()
                    conf[~level_masked[b]] = float('inf')  # Already unmasked
                    
                    _, sorted_idx = torch.sort(conf, descending=True)
                    unmasked_count = 0
                    for idx in sorted_idx:
                        if level_masked[b, idx] and unmasked_count < num_to_unmask:
                            # Convert level index to global index
                            global_idx = q_indices[idx]
                            tokens[b, global_idx] = level_sampled[b, idx]
                            level_masked[b, idx] = False
                            unmasked_count += 1
            
            # Ensure no masks remain at this level
            for b in range(B):
                for t_idx in range(T):
                    global_idx = q_indices[t_idx]
                    if tokens[b, global_idx] == MASK_TOKEN_ID:
                        logits = self.forward(
                            masked_tokens=tokens,
                            styled_frames=styled_frames,
                            styled_mask=styled_mask,
                            timbre_emb=timbre_emb,
                            num_quantizers=Q,
                        )
                        tokens[b, global_idx] = logits[b, global_idx].argmax()
        
        return tokens


def mask_tokens_for_training(
    tokens: torch.Tensor,
    mask_ratio: float = 0.15,
    min_masks: int = 1,
    num_quantizers: int = 6,
    channel_by_channel: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Channel-by-channel masking for NAR training (per ControlSpeech paper Section 3.2.2).
    
    ControlSpeech training strategy:
        - Randomly select ONE quantizer level i for each batch
        - Levels j < i: FULLY VISIBLE (no masking) - model conditions on these
        - Level i: PARTIALLY MASKED (cosine schedule) - model predicts these
        - Levels j > i: FULLY MASKED - model must predict these from scratch
    
    This creates hierarchical dependencies: Q0 → Q1 → Q2 → ... → Q5
    where each quantizer can condition on all previous quantizers.
    
    Args:
        tokens: (B, T_total) - codec tokens in T-major layout [t0_q0, t0_q1, ..., t0_q5, t1_q0, ...]
        mask_ratio: Fraction of tokens to mask at selected level (0-1)
        min_masks: Minimum masks at selected level per sample
        num_quantizers: Number of quantizer levels (default 6)
        channel_by_channel: If True, use ControlSpeech's channel-by-channel training
    
    Returns:
        masked_tokens: (B, T_total) - tokens with masking applied
        mask_positions: (B, T_total) - bool tensor, True = compute loss at this position
    """
    B, T_total = tokens.shape
    device = tokens.device
    Q = num_quantizers
    num_frames = T_total // Q
    
    if not channel_by_channel:
        # NO SILENT FALLBACK - channel-by-channel is required per ControlSpeech
        raise ValueError(
            "channel_by_channel=False is not supported.\n"
            "ControlSpeech paper Section 3.2.2 requires channel-by-channel masking:\n"
            "  'we randomly select the i-th channel for training'\n"
            "Set channel_by_channel=True (default)."
        )
    
    # ===== CHANNEL-BY-CHANNEL TRAINING (ControlSpeech) =====
    # Randomly select which quantizer level to train this batch
    # Sample from uniform [0, Q-1] to train all levels equally
    target_level = torch.randint(0, Q, (1,)).item()
    
    masked_tokens = tokens.clone()
    mask_positions = torch.zeros(B, T_total, dtype=torch.bool, device=device)
    
    # T-major layout: positions for quantizer q are at indices q, q+Q, q+2Q, ...
    # i.e., for frame t and quantizer q: index = t * Q + q
    
    for q in range(Q):
        # Get indices for this quantizer level
        q_indices = torch.arange(q, T_total, Q, device=device)  # [q, q+Q, q+2Q, ...]
        
        if q < target_level:
            # Levels BEFORE target: FULLY VISIBLE (condition on these)
            # No masking - keep original tokens
            pass
            
        elif q == target_level:
            # Target level: PARTIALLY MASKED (cosine schedule per paper)
            # Sample mask ratio from cosine schedule: p = cos(u') where u' ~ U(0, π/2)
            u_prime = torch.rand(1).item() * (math.pi / 2)
            level_mask_ratio = math.cos(u_prime)  # Higher ratio = harder task
            
            num_to_mask_level = max(min_masks, int(num_frames * level_mask_ratio))
            
            for b in range(B):
                # Randomly select which frames to mask at this level
                perm = torch.randperm(num_frames, device=device)[:num_to_mask_level]
                frame_indices_to_mask = perm * Q + q  # Convert to T-major indices
                masked_tokens[b, frame_indices_to_mask] = MASK_TOKEN_ID
                mask_positions[b, frame_indices_to_mask] = True
                
        else:
            # Levels AFTER target: FULLY MASKED with LOSS
            # While paper says "we randomly select the i-th channel for training",
            # in practice we need to compute loss on all masked positions to provide
            # sufficient gradient signal. Otherwise each channel only gets trained
            # 1/6 of the time, leading to mode collapse.
            # This is consistent with SoundStorm which trains all levels together.
            for b in range(B):
                masked_tokens[b, q_indices] = MASK_TOKEN_ID
                mask_positions[b, q_indices] = True  # Compute loss here too
    
    return masked_tokens, mask_positions


def cosine_mask_schedule(step: int, total_steps: int, min_ratio: float = 0.1, max_ratio: float = 0.9) -> float:
    """
    Cosine schedule for mask ratio during training.
    
    Varies mask ratio smoothly to help model learn different difficulty levels.
    
    Args:
        step: Current training step
        total_steps: Total training steps
        min_ratio: Minimum mask ratio
        max_ratio: Maximum mask ratio
    
    Returns:
        mask_ratio: Fraction of tokens to mask
    """
    # Cosine annealing between min and max
    progress = step / total_steps
    cos_val = 0.5 * (1 + math.cos(math.pi * progress))
    mask_ratio = min_ratio + (max_ratio - min_ratio) * cos_val
    return mask_ratio


def test_nar_decoder():
    """Test NAR decoder"""
    print("Testing NAR Decoder...")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Initialize decoder
    decoder = NARDecoder(
        vocab_size_audio=1024,
        d_model=512,
        n_layers=6,
        n_heads=8,
        d_ff=2048,
        num_quantizers=6,
    ).to(device)
    
    # Test inputs
    B = 2
    T_frame = 100  # number of time frames
    Q = 6
    T = Q * T_frame  # total tokens
    
    # Dummy inputs
    tokens = torch.randint(0, 1024, (B, T), device=device)
    styled_frames = torch.randn(B, T_frame, 512, device=device)
    # Timbre embedding: (B, d_model) - conditional normalization per ControlSpeech Eq. 3
    timbre_emb = torch.randn(B, 512, device=device)
    
    # Test training forward
    print("\n1. Testing training forward pass...")
    masked_tokens, mask_positions = mask_tokens_for_training(tokens, mask_ratio=0.15)
    logits = decoder(
        masked_tokens=masked_tokens,
        styled_frames=styled_frames,
        timbre_emb=timbre_emb,  # Conditional normalization per ControlSpeech Eq. 3
    )
    print(f"   Input: masked_tokens {masked_tokens.shape}")
    print(f"   Output: logits {logits.shape}")
    print(f"   Masked positions: {mask_positions.sum().item()} / {T * B}")
    
    # Compute loss (only on masked positions)
    loss = F.cross_entropy(
        logits[mask_positions].view(-1, 1024),
        tokens[mask_positions].view(-1),
    )
    print(f"   Loss: {loss.item():.4f}")
    
    # Test generation
    print("\n2. Testing NAR generation...")
    decoder.eval()
    generated = decoder.generate(
        styled_frames=styled_frames[:1],  # Single sample
        num_frames=T_frame,
        timbre_emb=timbre_emb[:1],  # Conditional normalization per ControlSpeech Eq. 3
        num_iterations=5,
        temperature=1.0,
    )
    print(f"   Generated tokens: {generated.shape}")
    print(f"   Token range: {generated.min().item()} - {generated.max().item()}")
    
    # Verify no MASK tokens
    assert (generated != MASK_TOKEN_ID).all(), "Generated tokens should not contain MASK"
    print("   ✓ No MASK tokens in output")
    
    print("\n✅ NAR Decoder tests passed!")
    
    # Print parameter count
    num_params = sum(p.numel() for p in decoder.parameters())
    print(f"\nModel parameters: {num_params:,}")


if __name__ == "__main__":
    test_nar_decoder()

