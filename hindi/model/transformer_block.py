"""
WHAT: A single Transformer block — the repeating unit we stack N times.
WHY:  Each block adds one round of "gather context" (attention) then
      "process context" (feed-forward). Stacking multiple blocks lets
      the model build increasingly complex understanding.
HOW:  "Pre-Norm": LayerNorm runs BEFORE each sub-layer, on a COPY of x —
      the original x is added back afterward, unnormalized (residual):
        output = x + Attention(LayerNorm(x))
        output = output + FeedForward(LayerNorm(output))

TENSOR SHAPES:
  Input and Output are both: (batch, seq_len, d_model)
  The shape never changes — blocks are stackable like LEGO bricks.

⚠️ VIVA: Why "pre-norm" instead of "post-norm"?
  - Pre-norm: normalize the input embedding "x" FIRST, then run Attention on it; add the original,
  un-normalized x back afterward (the residual path stays "clean").
  - Post-norm: run Attention on the raw input embedding "x" first; add the residual, THEN normalize
  the combined result.
  
  -Pre-norm:  output = x + Attention(LayerNorm(x))     ← we use this
   Post-norm: output = LayerNorm(x + Attention(x))
  
  -Pre-Norm trains more easily when stacking many Transformer blocks (like in this project where we have 8 transformer blocks).
    Reason: In Pre-Norm, LayerNorm is applied *before* Attention and FFN, not after the residual addition. 
    This allows the original input `x` to travel directly through the residual connections using simple addition (+), without passing through LayerNorm at every block. 
    During backpropagation, these direct residual paths also provide a highway for gradients to flow backwards, making training more stable and easier.
    In Post-Norm, LayerNorm is applied after every residual addition. 
    Consequently, both the forward information and backward gradients pass through repeated normalization operations across blocks, which can make training deeper networks more difficult and less stable.
    The original Transformer paper used Post-Norm, whereas GPT-2 and many modern LLMs use Pre-Norm because it generally makes deep Transformer training easier.
"""

import torch
import torch.nn as nn
from hindi.model.attention import MultiHeadAttention
from hindi.model.feed_forward import FeedForward


class TransformerBlock(nn.Module):
    """
    One Transformer block = Attention + FeedForward + Residuals + LayerNorm.
    Stack N of these to build the full model.
    """

    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()

        # Layer normalization before attention
        # ⚠️ VIVA: LayerNorm normalizes across the d_model dimension.
        # For each token independently, it adjusts the d_model values
        # to have mean=0 and variance=1, then applies learned scale (γ)
        # and shift (β) parameters. This has 2 × d_model parameters.
        self.norm1 = nn.LayerNorm(d_model)

        # Multi-head self-attention (from attention.py)
        self.attention = MultiHeadAttention(d_model, n_heads, dropout)

        # Layer normalization before feed-forward
        self.norm2 = nn.LayerNorm(d_model)

        # Feed-forward network (from feed_forward.py)
        self.feed_forward = FeedForward(d_model, d_ff, dropout)

        # Dropout for residual connections
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        """
        Forward pass through one Transformer block.

        Args:
            x: (batch, seq_len, d_model)
            mask: causal mask (1, 1, seq_len, seq_len)

        Returns:
            output: (batch, seq_len, d_model)
            attn_weights: (batch, n_heads, seq_len, seq_len) for visualization
        """
        # ===== SUB-LAYER 1: Attention with residual =====

        # Step 1a: Normalize the input (pre-norm)
        normed = self.norm1(x)

        # Step 1b: Apply multi-head attention
        attn_output, attn_weights = self.attention(normed, mask)

        # Step 1c: Residual connection — add the original input back
        # ⚠️ VIVA: This is the key insight of residual connections.
        # x + attn_output means the layer only needs to learn the DIFFERENCE
        # (the "residual") from the input, not a whole new representation.
        # This makes training much easier and prevents gradient vanishing.
        x = x + self.dropout(attn_output)

        # ===== SUB-LAYER 2: Feed-forward with residual =====

        # Step 2a: Normalize
        normed = self.norm2(x)

        # Step 2b: Apply feed-forward network
        ff_output = self.feed_forward(normed)

        # Step 2c: Residual connection
        x = x + self.dropout(ff_output)

        return x, attn_weights


# ===== SIMPLE TEST =====
if __name__ == "__main__":
    import sys
    import os
    # Add project root to path so imports work
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

    from hindi.model.attention import create_causal_mask

    print("Testing Transformer Block...")

    batch_size, seq_len, d_model, n_heads, d_ff = 2, 10, 64, 4, 256

    x = torch.randn(batch_size, seq_len, d_model)
    mask = create_causal_mask(seq_len)
    block = TransformerBlock(d_model, n_heads, d_ff, dropout=0.0)

    output, weights = block(x, mask)

    print(f"Input shape:  {x.shape}")         # (2, 10, 64)
    print(f"Output shape: {output.shape}")     # (2, 10, 64)
    print(f"Attn weights: {weights.shape}")    # (2, 4, 10, 10)
    assert x.shape == output.shape, "Block input/output shapes must match!"
    print("✓ Transformer block test passed!")
