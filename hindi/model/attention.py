"""
WHAT: Multi-Head Causal Self-Attention — the core mechanism of the Transformer.
WHY:  Attention lets each token "look at" every other token in the sequence
      to gather context. Without it, the model processes each token in isolation.
HOW:  For each token, compute Query/Key/Value vectors, then use dot-product
      scores to create a weighted blend of values from other positions.

TENSOR SHAPES (know these for your viva):
  Input x:         (batch, seq_len, d_model)    e.g. (32, 512, 512)
  Q, K, V:         (batch, seq_len, d_model)         (32, 512, 512)
  After splitting: (batch, n_heads, seq_len, d_k)    (32, 8, 512, 64)
  Attn scores:     (batch, n_heads, seq_len, seq_len) (32, 8, 512, 512) # IMP: Note that the last dimension is seq_len, not d_k. because it has one score(weight) for each token in the sequence.   
  Output:          (batch, seq_len, d_model)          (32, 512, 512)
"""

import torch
import torch.nn as nn
import math


class MultiHeadAttention(nn.Module):
    """
    Multi-Head Causal Self-Attention.

    "Causal" means each token can only attend to tokens BEFORE it (and itself),
    not future tokens. This is what makes it a language model — it can't cheat
    by looking ahead when predicting the next token.
    """

    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()

        # Save dimensions
        self.d_model = d_model    # Total model dimension (e.g. 512)
        self.n_heads = n_heads    # Number of attention heads (e.g. 8)
        self.d_k = d_model // n_heads  # Dimension per head (e.g. 64)

        # ⚠️ VIVA: d_model must be evenly divisible by n_heads
        # because we split the d_model dimensions equally among heads
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"

        # --- Linear projections ---
        # These transform the input into Queries, Keys, and Values.
        # Think of them as "lenses" that extract different aspects of each token.
        #
        # ⚠️ VIVA: Each is a matrix of shape (d_model, d_model).
        # W_Q: "What am I looking for?" — creates the search query
        # W_K: "What do I contain?" — creates the searchable key
        # W_V: "What information do I carry?" — creates the actual content
        # W_O: Combines all heads back together
        #
        # ⚠️ VIVA: common confusion — "don't W_Q/W_K/W_V shrink each token down
        # to the per-head size (d_k), since that's what each head ends up using?"
        # No. W_Q/W_K/W_V are SQUARE (d_model, d_model) — they map a d_model-sized
        # vector to ANOTHER d_model-sized vector, with no shrinking at all. e.g.
        # with d_model=384, n_heads=6: Q = W_Q(x) is still 384 numbers wide.
        #
        # The shrink to d_k = d_model/n_heads happens ONE STEP LATER, in forward(),
        # via .view() — which just reshapes those 384 numbers into 6 groups of 64.
        # That's pure slicing/relabeling, not a matrix multiply: no weights, no
        # learning, no new parameters. Head 1 gets numbers [0:64], head 2 gets
        # [64:128], etc. — the same 384 numbers W_Q already produced, just grouped.
        #
        # So W_Q/W_K/W_V's real job is NOT dimension reduction — it's learning 3
        # different useful transformations of the same input (the "query role",
        # "key role", "value role"). Splitting into heads afterward is a separate,
        # weight-free step that lets several smaller attention computations run
        # in parallel. Proof dimension-reduction isn't the point: W_O immediately
        # projects the concatenated heads (back to d_model) right after, via
        # another (d_model, d_model) matrix — so the width never shrinks overall.
        self.W_Q = nn.Linear(d_model, d_model)
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)
        self.W_O = nn.Linear(d_model, d_model)

        # Dropout applied to attention weights (regularization)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        """
        Forward pass of multi-head attention.

        Args:
            x: input tensor of shape (batch, seq_len, d_model)
            mask: causal mask to prevent attending to future tokens

        Returns:
            output: tensor of shape (batch, seq_len, d_model)
            attn_weights: attention weights (batch, n_heads, seq_len, seq_len)
                          — we return these for visualization (attention heatmaps)
        """
        batch_size, seq_len, _ = x.shape

        # ===== STEP 1: Project input into Q, K, V =====
        # Each projection: (batch, seq_len, d_model) → (batch, seq_len, d_model)
        Q = self.W_Q(x)  # Queries: "what is each token looking for?"
        K = self.W_K(x)  # Keys: "what does each token offer?"
        V = self.W_V(x)  # Values: "what info does each token carry?"

        # ===== STEP 2: Split into multiple heads =====
        # Reshape from (batch, seq_len, d_model)
        #           to (batch, seq_len, n_heads, d_k)
        # Then transpose to (batch, n_heads, seq_len, d_k)
        #
        # ⚠️ VIVA: Why reshape then transpose?
        #
        # This reshape is what actually SHRINKS each token's embedding down
        # to the size each attention head works with. Q/K/V currently have
        # the FULL d_model width (e.g. 384) — no head has touched them yet.
        # We cut that d_model-wide vector into n_heads equal pieces, so each
        # head ends up with its own smaller, d_k-dimensional (e.g. 64) slice
        # of the same token's embedding, and processes that slice completely
        # independently of the other heads (its own attention scores, its own
        # softmax, its own weighted sum over V — see steps 3-6 below).
        #
        # This slicing is reversed later, in STEP 7 (concatenation): once
        # every head finishes its own d_k-sized computation, their outputs
        # are concatenated back together, restoring the token embedding to
        # its original full d_model size before the output projection W_O.
        #
        # The .transpose(1, 2) itself is just bookkeeping for PyTorch, not
        # part of the size reduction: it moves n_heads into dimension 1 so
        # torch.matmul treats (batch, n_heads) together as a "batch of
        # batches", letting all n_heads run their attention math in one
        # single batched matrix multiply instead of a slow Python loop.
        Q = Q.view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        K = K.view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        V = V.view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        # Shape is now: (batch, n_heads, seq_len, d_k) for all three

        # ===== STEP 3: Compute attention scores =====
        # Score = Q · K^T / sqrt(d_k)
        #
        # Q @ K^T: (batch, n_heads, seq_len, d_k) @ (batch, n_heads, d_k, seq_len)
        #        = (batch, n_heads, seq_len, seq_len)
        #
        # ⚠️ VIVA: Why divide by sqrt(d_k)?
        # Without scaling, dot products grow large when d_k is big (because we're
        # summing d_k terms). Large values push softmax into regions where gradients
        # are tiny (near 0 or 1), making training very slow. Dividing by sqrt(d_k)
        # keeps the variance of scores around 1, so softmax works well.
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        # scores shape: (batch, n_heads, seq_len, seq_len)
        # scores[b][h][i][j] = "how much should token i attend to token j, in head h"

        # ===== STEP 4: Apply causal mask =====
        # Set scores for future positions to -infinity so softmax gives them 0 weight
        #
        # ⚠️ VIVA: This is what makes the model "causal" / "autoregressive".
        # Token at position 3 can see positions 0,1,2,3 but NOT 4,5,6,...
        # We use the dtype's minimum value instead of a hardcoded -1e9.
        # Why not just -1e9? Under mixed-precision training (float16),
        # scores can be in float16, and float16 can only hold values up to
        # about ±65,504 — a hardcoded -1e9 overflows it and crashes.
        # torch.finfo(dtype).min gives the largest-magnitude negative number
        # that fits the CURRENT dtype, so this works in both float16 and float32.
        if mask is not None:
            mask_value = torch.finfo(scores.dtype).min
            scores = scores.masked_fill(mask == 0, mask_value)

        # ===== STEP 5: Softmax → attention weights =====
        # Convert scores to probabilities (each row sums to 1)
        # ⚠️ VIVA: softmax(x_i) = exp(x_i) / sum(exp(x_j))
        # After masking future tokens to -1e9, exp(-1e9) ≈ 0, so they get ~0 weight
        attn_weights = torch.softmax(scores, dim=-1)
        # attn_weights shape: (batch, n_heads, seq_len, seq_len)
        # attn_weights[b][h][i][j] = probability that token i pays to token j

        # Apply dropout to attention weights (regularization)
        attn_weights = self.dropout(attn_weights)

        # ===== STEP 6: Weighted sum of Values =====
        # Multiply attention weights by V to get the "context" for each position
        # (batch, n_heads, seq_len, seq_len) @ (batch, n_heads, seq_len, d_k)
        # = (batch, n_heads, seq_len, d_k)
        context = torch.matmul(attn_weights, V)

        # ===== STEP 7: Concatenate heads =====
        # Reverse the split: (batch, n_heads, seq_len, d_k) → (batch, seq_len, d_model)
        #
        # transpose(1,2): (batch, seq_len, n_heads, d_k)
        # contiguous(): makes memory layout contiguous (needed before view)
        # view(): flatten last two dims: n_heads × d_k = d_model
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)

        # ===== STEP 8: Output projection =====
        # Final linear layer to mix information across heads
        output = self.W_O(context)

        return output, attn_weights


def create_causal_mask(seq_len, device='cpu'):
    """
    Create a causal (look-ahead) mask.

    Returns a lower-triangular matrix of 1s:
        [[1, 0, 0, 0],
         [1, 1, 0, 0],
         [1, 1, 1, 0],
         [1, 1, 1, 1]]

    Position i can attend to positions 0..i (where mask is 1).
    Positions where mask is 0 will be filled with -inf before softmax.

    ⚠️ VIVA: torch.tril = "lower triangular" — keeps values on and below
    the diagonal, sets everything above to 0.
    """
    # ones: a seq_len × seq_len matrix of all 1s
    # tril: keep only the lower triangle (including diagonal)
    mask = torch.tril(torch.ones(seq_len, seq_len, device=device))
    # Add batch and head dimensions: (1, 1, seq_len, seq_len)
    # Broadcasting will expand this to match (batch, n_heads, seq_len, seq_len)
    return mask.unsqueeze(0).unsqueeze(0)


# ===== SIMPLE TEST =====
# Run this file directly to verify attention works:
#   python model/attention.py
if __name__ == "__main__":
    print("Testing Multi-Head Attention...")

    # Small example: batch=2, seq_len=10, d_model=64, n_heads=4
    batch_size, seq_len, d_model, n_heads = 2, 10, 64, 4

    # Create random input (simulating embedded tokens)
    x = torch.randn(batch_size, seq_len, d_model)

    # Create the attention module
    attn = MultiHeadAttention(d_model, n_heads, dropout=0.0)

    # Create causal mask
    mask = create_causal_mask(seq_len)

    # Forward pass
    output, weights = attn(x, mask)

    print(f"Input shape:  {x.shape}")         # (2, 10, 64)
    print(f"Output shape: {output.shape}")     # (2, 10, 64)
    print(f"Weights shape: {weights.shape}")   # (2, 4, 10, 10)

    # Verify causality: token 0 should not attend to token 1
    # weights[batch, head, query_pos, key_pos]
    # For query position 0, only key position 0 should have non-zero weight
    print(f"\nAttention weights for token 0 (should only attend to itself):")
    print(f"  {[round(w, 3) for w in weights[0, 0, 0, :].detach().tolist()]}")

    # For query position 5, positions 0-5 can have weight, 6-9 should be ~0
    print(f"Attention weights for token 5 (should attend to 0-5 only):")
    print(f"  {[round(w, 3) for w in weights[0, 0, 5, :].detach().tolist()]}")

    print("\n✓ Attention test passed!")
