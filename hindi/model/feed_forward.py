"""
WHAT: Position-wise Feed-Forward Network (FFN).
WHY:  After attention gathers context, the FFN processes it.
      Attention = "gather info from other tokens"
      FFN = "think about what you've gathered"
HOW:  Two linear layers with GELU activation in between.
      Input (d_model) → expand (d_ff) → GELU → shrink (d_model) → Output

TENSOR SHAPES:
  Input:  (batch, seq_len, d_model)    e.g. (32, 512, 512)
  After first linear: (batch, seq_len, d_ff)    (32, 512, 2048)
  After second linear: (batch, seq_len, d_model) (32, 512, 512)

The word "position-wise" means the SAME FFN is applied independently
to every position (token). There's no information flow between positions
here — that's attention's job.
"""

import torch
import torch.nn as nn


class FeedForward(nn.Module):
    """
    Two-layer feed-forward network with GELU activation.

    ⚠️ VIVA: Why GELU instead of ReLU?
    ReLU(x) = max(0, x) — hard cutoff at 0, completely kills negative values.
    GELU(x) ≈ x · Φ(x) — smoothly scales values based on how positive they are.
    GELU lets small negative values through slightly, which helps training.
    Most modern Transformers (GPT-2, BERT, etc.) use GELU.
    """

    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()

        # First linear: expand from d_model to d_ff (e.g. 512 → 2048)
        # This "expands" the representation into a higher-dimensional space
        # where the model has more room to learn complex patterns.
        #
        # ⚠️ VIVA: there really are 2 separate learned matrices here — one to
        # EXPAND, one to SHRINK. Unlike W_Q/W_K/W_V in attention.py (which stay
        # SQUARE, d_model→d_model, with no real size change), these two FFN
        # matrices genuinely change the vector's width via real matrix multiplies:
        #   linear1: (d_model, d_ff) weight  → expands d_model → d_ff
        #   linear2: (d_ff, d_model) weight  → shrinks d_ff → back to d_model
        # This is real dimension change done by learned weights — not a reshape.
        # Also, this happens independently for EVERY token position (that's what
        # "position-wise" means) — no mixing of information across tokens here;
        # that's attention's job. The FFN just gives each token more "room to
        # think" in the wide d_ff space before compressing back to d_model.
        self.linear1 = nn.Linear(d_model, d_ff)

        # GELU activation — the non-linearity
        # ⚠️ VIVA: Without a non-linearity, stacking two linear layers
        # is equivalent to ONE linear layer (matrix A × matrix B = matrix C).
        # The activation makes the network truly deeper and more powerful.
        self.gelu = nn.GELU()

        # Second linear: shrink from d_ff back to d_model (e.g. 2048 → 512)
        # Compresses the expanded representation back to model dimension.
        self.linear2 = nn.Linear(d_ff, d_model)

        # Dropout for regularization
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        """
        Forward pass: expand → activate → shrink → dropout

        Args:
            x: (batch, seq_len, d_model)
        Returns:
            output: (batch, seq_len, d_model) — same shape as input
        """
        x = self.linear1(x)   # (batch, seq_len, d_model) → (batch, seq_len, d_ff)
        x = self.gelu(x)      # Apply non-linearity (same shape)
        x = self.linear2(x)   # (batch, seq_len, d_ff) → (batch, seq_len, d_model)
        x = self.dropout(x)   # Randomly zero out 10% of values during training
        return x


# ===== SIMPLE TEST =====
if __name__ == "__main__":
    print("Testing Feed-Forward Network...")

    batch_size, seq_len, d_model, d_ff = 2, 10, 64, 256

    x = torch.randn(batch_size, seq_len, d_model)
    ffn = FeedForward(d_model, d_ff, dropout=0.0)
    output = ffn(x)

    print(f"Input shape:  {x.shape}")       # (2, 10, 64)
    print(f"Output shape: {output.shape}")   # (2, 10, 64)
    assert x.shape == output.shape, "Input and output shapes must match!"
    print("✓ Feed-forward test passed!")
