"""
Transformer Block for the Nepali model.
Same implementation as Hindi — see hindi/model/transformer_block.py for details.
"""

import torch
import torch.nn as nn
from nepali.model.attention import MultiHeadAttention
from nepali.model.feed_forward import FeedForward


class TransformerBlock(nn.Module):
    """Pre-norm Transformer block: Attention + FFN + residuals."""

    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attention = MultiHeadAttention(d_model, n_heads, dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.feed_forward = FeedForward(d_model, d_ff, dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        # Sub-layer 1: Attention with residual
        normed = self.norm1(x)
        attn_output, attn_weights = self.attention(normed, mask)
        x = x + self.dropout(attn_output)

        # Sub-layer 2: Feed-forward with residual
        normed = self.norm2(x)
        ff_output = self.feed_forward(normed)
        x = x + self.dropout(ff_output)

        return x, attn_weights
