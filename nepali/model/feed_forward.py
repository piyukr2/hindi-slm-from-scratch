"""
Position-wise Feed-Forward Network for the Nepali model.
Same implementation as Hindi — see hindi/model/feed_forward.py for details.
"""

import torch
import torch.nn as nn


class FeedForward(nn.Module):
    """Two-layer FFN: expand → GELU → shrink → dropout."""

    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.gelu = nn.GELU()
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.linear1(x)
        x = self.gelu(x)
        x = self.linear2(x)
        x = self.dropout(x)
        return x
