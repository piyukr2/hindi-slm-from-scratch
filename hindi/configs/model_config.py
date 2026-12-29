"""
WHAT: All hyperparameters for the Hindi Transformer model, in one place.
WHY:  No magic numbers scattered across files. Every value is explained.
      During your viva, you should be able to justify each choice.

HOW TO USE: Import this config wherever you need model dimensions.
    from configs.model_config import ModelConfig
    config = ModelConfig()
"""


class ModelConfig:
    """
    Configuration for a ~25M parameter decoder-only Transformer.

    ⚠️ VIVA: The parameter count comes from these components:
      - Token embeddings:  vocab_size × d_model
      - Position embeddings: max_seq_len × d_model
      - Per transformer block:
          - Attention: 4 × (d_model × d_model) = 4 × d_model²
            (the 4 learned weight matrices W_Q, W_K, W_V, W_O in attention.py —
             each one is a Linear(d_model, d_model), so each has d_model×d_model
             parameters. These are fixed after training; Q, K, V themselves are
             NOT parameters — they're computed fresh from W_Q/W_K/W_V every
             forward pass and are not counted here.

             ⚠️ VIVA: common confusion — these matrices are SQUARE (d_model×d_model),
             they do NOT shrink each token down to the per-head size d_k. Q=W_Q(x)
             is still d_model numbers wide. The split into n_heads pieces of d_k
             each happens AFTERWARDS, via reshaping (.view() in attention.py) — pure relabeling
             of the existing d_model numbers into n_heads groups, with no extra
             weights or parameters. So W_Q/W_K/W_V's job isn't dimension reduction;
             it's learning 3 different useful transformations of the same input
             (query/key/value roles). See attention.py for the full walkthrough.)
          - Feed-forward: 2 × (d_model × d_ff) + 2 × d_model (biases)
            (2 learned weight matrices in feed_forward.py — linear1: (d_model, d_ff)
             EXPANDS each token's vector d_model → d_ff; linear2: (d_ff, d_model)
             SHRINKS it back d_ff → d_model. Unlike W_Q/W_K/W_V above, which stay
             SQUARE and never really change size, these two matrices genuinely
             change the vector's width via real matrix multiplies, not a reshape.
             This expand → activate (GELU) → shrink happens independently for
             every token position ("position-wise") — no mixing across tokens,
             that's attention's job. Exact bias total is d_ff + d_model, not
             2×d_model — the "2×d_model" here is a simplification, tiny either
             way next to the 2×d_model×d_ff weight term.)
          - LayerNorm: 2 × (2 × d_model) = 4 × d_model
      - Final LayerNorm: 2 × d_model
        (self.final_norm in transformer.py — a SEPARATE, single LayerNorm, created
         and applied only ONCE for the whole model: AFTER all 8 transformer blocks
         have run, right before the output head. NOT one of the 16 LayerNorms that
         live inside the 8 blocks (2 per block × 8 = 16) — those are counted
         separately above. 17 LayerNorms total in the whole model.

         Purpose, in brief: after 8 blocks of residual additions, the numbers in
         each token's vector can drift to very different scales. This final
         LayerNorm re-normalizes everything to a consistent scale one last time,
         so the output head receives clean, stable input instead of
         arbitrarily large or small numbers.)
      - Output head: d_model × vocab_size (tied with token embeddings)

    With the values below:
      Embeddings: 32000 × 384 = 12.3M
      Positions: 512 × 384 = 0.2M
      8 blocks × (4×384² + 2×384×1536 + norms) ≈ 8 × 1.77M ≈ 14.2M
      Total ≈ ~26.7M (output head shares weights with token embedding)
    """

    def __init__(self):
        # ===== VOCABULARY =====
        # Must match the SentencePiece tokenizer's vocab_size
        self.vocab_size = 32000

        # ===== MODEL DIMENSIONS =====
        # d_model: the "width" of the model — every token becomes a vector of this size
        # Think of it as: how many features/numbers describe each token
        # Range: 256 (tiny) to 1024 (large).
        # ⚠️ VIVA: We use 384 instead of 512 to stay near the ~25M param target.
        # The token embedding (vocab_size × d_model) is the biggest cost.
        # 384 × 32000 = 12.3M for embeddings, leaving room for 8 layers.
        self.d_model = 384

        # n_heads: how many attention heads run in parallel
        # Each head looks at the input from a different "perspective"
        # d_model must be divisible by n_heads (384 / 6 = 64 per head)
        # ⚠️ VIVA: More heads = more diverse attention patterns, but each head
        # has fewer dimensions to work with (d_k = d_model / n_heads = 64)
        self.n_heads = 6

        # n_layers: how many transformer blocks stacked on top of each other
        # More layers = model can learn more complex patterns
        # But also more parameters and slower training
        # 8 layers gives us depth while staying near 25M params
        self.n_layers = 8

        # d_ff: the hidden size of the feed-forward network inside each block
        # Convention: d_ff = 4 × d_model (from the original Transformer paper)
        # ⚠️ VIVA: Why 4×? The FFN needs to be wider than d_model so it can
        # learn complex transformations. 4× is empirically a good ratio.
        self.d_ff = 1536  # 4 × 384

        # ===== SEQUENCE LENGTH =====
        # max_seq_len: the longest sequence the model can process
        # Limited by positional embeddings — we learn one vector per position
        # 512 tokens is enough for most paragraphs
        self.max_seq_len = 512

        # ===== REGULARIZATION =====
        # dropout: randomly zero out this fraction of values during training
        # Prevents overfitting by forcing the model to not rely on any single neuron
        # 0.1 = drop 10% of values. Range: 0.0 (no dropout) to 0.3 (aggressive)
        self.dropout = 0.1

        # ===== SPECIAL TOKEN IDS =====
        # Must match the tokenizer's special token IDs
        self.pad_id = 0
        self.unk_id = 1
        self.bos_id = 2
        self.eos_id = 3

        # ===== TRAINING HYPERPARAMETERS =====
        # learning_rate: how big a step the optimizer takes each update
        # Too high → training is unstable. Too low → training is slow.
        # 3e-4 is a standard starting point (from the "Attention is All You Need" paper)
        self.learning_rate = 3e-4

        # batch_size: how many sequences to process at once
        # Larger = more stable gradients but needs more GPU memory
        # 32 works well on a Colab T4 GPU (16GB VRAM) with seq_len=512
        self.batch_size = 32

        # Number of training epochs (full passes through the data)
        # For 500M tokens, 1-2 epochs is typical
        self.num_epochs = 2

        # Warmup steps: gradually increase learning rate from 0 to learning_rate
        # over this many steps. Prevents early instability.
        # ⚠️ VIVA: Why warmup? At the start, model weights are random, so
        # gradients can be wild. Small LR at first = gentle start.
        self.warmup_steps = 2000

        # How often to save a checkpoint (in steps)
        # ⚠️ VIVA: Lower = safer against crashes/Colab disconnects (less lost
        # progress), but writes a ~100MB+ file to Drive more often, which
        # costs time. 1000 matches our eval_every, so every validation also
        # gets a resumable checkpoint.
        self.checkpoint_every = 1000

        # How often to evaluate on validation set (in steps)
        self.eval_every = 1000

        # Gradient clipping: cap the gradient magnitude to prevent explosions
        # ⚠️ VIVA: If gradients are too large, weights change too much in one
        # step and training diverges. Clipping at 1.0 is standard.
        self.max_grad_norm = 1.0

    @property
    def d_k(self):
        """
        Dimension of each attention head.
        ⚠️ VIVA: d_k = d_model / n_heads
        Each head works in a smaller subspace of the full d_model dimensions.
        """
        return self.d_model // self.n_heads

    def count_parameters_estimate(self):
        """
        Estimate total trainable parameters.
        Useful for verifying we're near the ~25M target.
        """
        # Token embeddings (shared with output head, so count once)
        emb = self.vocab_size * self.d_model

        # Position embeddings
        pos = self.max_seq_len * self.d_model

        # Per transformer block
        # Attention: W_Q, W_K, W_V, W_O (each d_model × d_model) + biases
        attn = 4 * (self.d_model * self.d_model) + 4 * self.d_model
        # Feed-forward: two linear layers (d_model→d_ff, d_ff→d_model) + biases
        ff = 2 * (self.d_model * self.d_ff) + self.d_ff + self.d_model
        # LayerNorm: 2 per block (one for attn, one for ff), each has 2×d_model params
        ln = 4 * self.d_model

        per_block = attn + ff + ln
        all_blocks = self.n_layers * per_block

        # Final layer norm
        final_ln = 2 * self.d_model

        total = emb + pos + all_blocks + final_ln
        return total

    def __repr__(self):
        params = self.count_parameters_estimate()
        return (
            f"ModelConfig(\n"
            f"  vocab_size={self.vocab_size}, d_model={self.d_model},\n"
            f"  n_heads={self.n_heads}, n_layers={self.n_layers},\n"
            f"  d_ff={self.d_ff}, max_seq_len={self.max_seq_len},\n"
            f"  dropout={self.dropout},\n"
            f"  estimated_params={params:,} (~{params/1e6:.1f}M)\n"
            f")"
        )


# ===== QUICK TEST =====
# Run this file directly to see the config and parameter estimate:
#   python configs/model_config.py
if __name__ == "__main__":
    config = ModelConfig()
    print(config)
    print(f"\nd_k (per-head dimension) = {config.d_k}")
