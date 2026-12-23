"""
Multi-Head Causal Self-Attention for the Nepali model.
Same implementation as Hindi — see hindi/model/attention.py for detailed
line-by-line explanations of every step.

The architecture is identical. What makes it independent:
  - Trained on DIFFERENT data (Nepali corpus)
  - Used with a DIFFERENT tokenizer (Nepali SentencePiece)
  - Weights are learned SEPARATELY (no sharing with Hindi)
"""

import torch
import torch.nn as nn
import math


class MultiHeadAttention(nn.Module):
    """Multi-Head Causal Self-Attention."""

    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"

        # Q, K, V projections and output projection
        self.W_Q = nn.Linear(d_model, d_model)
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)
        self.W_O = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        batch_size, seq_len, _ = x.shape

        # Project to Q, K, V
        Q = self.W_Q(x)
        K = self.W_K(x)
        V = self.W_V(x)

        # Split into heads: (batch, seq_len, d_model) → (batch, n_heads, seq_len, d_k)
        Q = Q.view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        K = K.view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        V = V.view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)

        # Scaled dot-product attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)

        # Apply causal mask
        # ⚠️ VIVA: Use the dtype's minimum value, not a hardcoded -1e9.
        # Under mixed-precision training, scores may be float16, which can
        # only hold values up to ~±65,504 — a hardcoded -1e9 overflows it.
        if mask is not None:
            mask_value = torch.finfo(scores.dtype).min
            scores = scores.masked_fill(mask == 0, mask_value)

        # Softmax → attention weights
        attn_weights = torch.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # Weighted sum of values
        context = torch.matmul(attn_weights, V)

        # Concatenate heads
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)

        # Output projection
        output = self.W_O(context)
        return output, attn_weights


def create_causal_mask(seq_len, device='cpu'):
    """Lower-triangular causal mask: position i can attend to 0..i."""
    mask = torch.tril(torch.ones(seq_len, seq_len, device=device))
    return mask.unsqueeze(0).unsqueeze(0)
