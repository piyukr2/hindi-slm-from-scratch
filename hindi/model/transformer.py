"""
WHAT: The complete decoder-only Transformer language model.
WHY:  This is the main model class that ties everything together.
      It takes token IDs as input and outputs next-token predictions.
HOW:  Embeddings → N × TransformerBlock → LayerNorm → Output logits.

THE FULL FLOW:
  Token IDs (batch, seq_len)
      ↓ Token Embedding
  Token vectors (batch, seq_len, d_model)
      ↓ + Position Embedding
  Positioned vectors (batch, seq_len, d_model)
      ↓ Dropout
      ↓ TransformerBlock × n_layers
  Contextualized vectors (batch, seq_len, d_model)
      ↓ Final LayerNorm
      ↓ Output projection (Linear)
  Logits (batch, seq_len, vocab_size)

Each logit value represents how likely each vocabulary word is as the
next token at that position.
"""

import torch
import torch.nn as nn
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from hindi.model.attention import create_causal_mask
from hindi.model.transformer_block import TransformerBlock


class TransformerLM(nn.Module):
    """
    Decoder-only Transformer Language Model.
    Takes token IDs → predicts next token at each position.
    """

    def __init__(self, vocab_size, d_model, n_heads, n_layers, d_ff,
                 max_seq_len, dropout=0.1, pad_id=0):
        super().__init__()

        self.d_model = d_model
        self.max_seq_len = max_seq_len
        self.pad_id = pad_id

        # ===== EMBEDDING LAYERS =====

        # Token embedding: maps each token ID to a d_model-dimensional vector
        # ⚠️ VIVA: This is a lookup table of shape (vocab_size, d_model).
        # Token ID 42 → row 42 of this table → a vector of d_model numbers.
        # These vectors are LEARNED during training (they start random).
        # padding_idx: the pad token always maps to a zero vector.
        self.token_embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)

        # Position embedding: maps each position (0, 1, 2, ...) to a vector
        # ⚠️ VIVA: Why do we need position embeddings?
        # Attention is "permutation invariant" — it doesn't know word ORDER.
        # "The cat chased the dog" and "The dog chased the cat" would look
        # the same to attention without position info. Position embeddings
        # tell the model WHERE each token sits in the sequence.
        self.position_embedding = nn.Embedding(max_seq_len, d_model)

        # Dropout on the combined embeddings
        self.embedding_dropout = nn.Dropout(dropout)

        # ===== TRANSFORMER BLOCKS =====
        # Stack n_layers transformer blocks
        # ⚠️ VIVA: nn.ModuleList (not a Python list) so PyTorch
        # properly registers the blocks as sub-modules and tracks
        # their parameters for training.
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])

        # ===== OUTPUT LAYERS =====
        # Final layer normalization (applied after all blocks)
        self.final_norm = nn.LayerNorm(d_model)

        # Output projection: d_model → vocab_size
        # Produces one score (logit) per vocabulary word at each position
        self.output_head = nn.Linear(d_model, vocab_size, bias=False)

        # ⚠️ VIVA: Weight tying — share weights between token embedding
        # and output head. This means the output head uses the SAME matrix
        # as the embedding (just transposed).
        # Why? (1) Saves ~16M parameters (vocab_size × d_model).
        # (2) Makes semantic sense: tokens with similar embeddings should
        # be predicted similarly. If "good" and "great" have similar
        # embeddings, the model naturally assigns similar probabilities
        # to both when either would fit.
        self.output_head.weight = self.token_embedding.weight

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """
        Initialize model weights.

        ⚠️ VIVA: Why not just use PyTorch defaults?
        Proper initialization helps training start smoothly.
        - Normal distribution with std=0.02 is from GPT-2.
        - Biases start at 0 (no initial preference).
        - LayerNorm starts with scale=1 and shift=0 (identity).
        """
        for module in self.modules():
            if isinstance(module, nn.Linear):
                # Small random weights prevent neurons from starting identical
                torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    torch.nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
                # Keep pad token as zeros
                if module.padding_idx is not None:
                    module.weight.data[module.padding_idx].zero_()
            elif isinstance(module, nn.LayerNorm):
                # scale=1, shift=0 → starts as identity
                torch.nn.init.ones_(module.weight)
                torch.nn.init.zeros_(module.bias)

    def forward(self, input_ids, targets=None):
        """
        Forward pass of the full model.

        Args:
            input_ids: (batch, seq_len) — integer token IDs
            targets: (batch, seq_len) — target token IDs for computing loss
                     (optional, omit during generation)

        Returns:
            logits: (batch, seq_len, vocab_size) — prediction scores
            loss: scalar — cross-entropy loss (only if targets provided)
            attn_weights_all: list of attention weights from each layer
        """
        batch_size, seq_len = input_ids.shape

        # Safety check: sequence can't be longer than what we have position embeddings for
        assert seq_len <= self.max_seq_len, \
            f"Sequence length {seq_len} exceeds max {self.max_seq_len}"

        # ===== STEP 1: Embeddings =====

        # Token embeddings: (batch, seq_len) → (batch, seq_len, d_model)
        tok_emb = self.token_embedding(input_ids)

        # Position IDs: [0, 1, 2, ..., seq_len-1]
        positions = torch.arange(seq_len, device=input_ids.device)
        # Position embeddings: (seq_len,) → (seq_len, d_model)
        pos_emb = self.position_embedding(positions)

        # ⚠️ VIVA: Add token and position embeddings element-wise.
        # Each token's vector now carries BOTH its identity (what word)
        # AND its position (where in the sequence). Broadcasting handles
        # the batch dimension: pos_emb is (seq_len, d_model) but gets
        # added to every item in the batch.
        x = tok_emb + pos_emb

        # Apply dropout to the combined embeddings
        x = self.embedding_dropout(x)

        # ===== STEP 2: Create causal mask =====
        # This prevents tokens from attending to future positions
        mask = create_causal_mask(seq_len, device=input_ids.device)

        # ===== STEP 3: Pass through all Transformer blocks =====
        # Collect attention weights from every layer (for heatmaps later)
        all_attn_weights = []

        for block in self.blocks:
            x, attn_weights = block(x, mask)
            all_attn_weights.append(attn_weights)

        # ===== STEP 4: Final normalization =====
        x = self.final_norm(x)

        # ===== STEP 5: Project to vocabulary =====
        # (batch, seq_len, d_model) → (batch, seq_len, vocab_size)
        # Each position now has a score for every word in the vocabulary
        logits = self.output_head(x)

        # ===== STEP 6: Compute loss if targets are given =====
        loss = None
        if targets is not None:
            # ⚠️ VIVA: Cross-entropy loss for language modeling.
            # At position t, the model predicts what comes at position t+1.
            # We shift: logits at positions [0..T-2] predict targets at [1..T-1].
            #
            # Reshape for cross_entropy:
            #   logits: (batch × (seq_len-1), vocab_size)
            #   targets: (batch × (seq_len-1),)
            #
            # ignore_index=pad_id: don't compute loss on padding tokens.
            shift_logits = logits[:, :-1, :].contiguous()
            shift_targets = targets[:, 1:].contiguous()

            loss_fn = nn.CrossEntropyLoss(ignore_index=self.pad_id)
            loss = loss_fn(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_targets.view(-1)
            )

        return logits, loss, all_attn_weights

    def count_parameters(self):
        """Count total trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @torch.no_grad()
    def generate(self, input_ids, max_new_tokens=50, temperature=1.0,
                 repetition_penalty=1.0):
        """
        Generate text autoregressively (one token at a time).

        ⚠️ VIVA: How autoregressive generation works:
        1. Feed the prompt through the model
        2. Take the logits at the LAST position
        3. Sample a token from that distribution
        4. Append it to the input
        5. Repeat

        Args:
            input_ids: (1, prompt_len) — the starting tokens
            max_new_tokens: how many new tokens to generate
            temperature: controls randomness.
                0.0 = greedy (always pick most likely)
                1.0 = sample from full distribution
                >1.0 = more random / creative
            repetition_penalty: discourages repeating already-generated
                tokens. 1.0 = no effect (default, original behavior).
                >1.0 = penalize repeats more strongly (1.2-1.5 is a
                common range). See the penalty step below for exactly
                how it's applied, and the docstring on WHY greedy
                decoding especially needs this: it tends to loop on the
                same phrase once it starts one, since it always re-picks
                the single most likely next token.

        Returns:
            generated_ids: (1, prompt_len + max_new_tokens)
            This is the ORIGINAL prompt tokens with the newly generated
            tokens appended after them — not just the new tokens alone.
            e.g. prompt_len=5, max_new_tokens=3 → shape (1, 8): the first
            5 values are the prompt you passed in, unchanged; the last 3
            are the newly generated tokens.

            ⚠️ VIVA: Why is the prompt included in the output, not just the
            new tokens? The prompt is never thrown away or recomputed — it's
            kept at the front of input_ids for the WHOLE loop below, because
            the model needs to re-read it as context at every single step to
            predict the next token. input_ids just keeps growing via
            torch.cat each iteration (see below), and whatever that one
            tensor looks like at the end is exactly what gets returned — no
            separate "generated-only" tensor is tracked. This is also
            convenient: callers usually want to decode prompt + continuation
            together as one readable sentence, not the new part in isolation.
        """
        self.eval()  # Turn off dropout

        for _ in range(max_new_tokens):
            # If the sequence is too long, crop to max_seq_len
            # (keep the most recent tokens)
            if input_ids.size(1) > self.max_seq_len:
                input_ids = input_ids[:, -self.max_seq_len:]

            # Forward pass — we only need logits, not loss
            logits, _, _ = self.forward(input_ids)

            # Take logits at the last position only
            # (batch, vocab_size)
            next_logits = logits[:, -1, :]

            if repetition_penalty != 1.0:
                # ⚠️ VIVA: Penalize every token that already appears
                # anywhere in the sequence so far (prompt + generated).
                # A positive logit gets DIVIDED by the penalty (shrinks
                # it towards 0 — less attractive); a negative logit gets
                # MULTIPLIED by the penalty (pushes it further negative —
                # also less attractive). Either way, already-used tokens
                # become less likely to be picked again. This is a pure
                # inference-time trick — no retraining needed — and
                # directly targets the repeat-the-same-phrase loop that
                # greedy decoding (temperature=0.0) is prone to.
                for token_id in set(input_ids[0].tolist()):
                    if next_logits[0, token_id] > 0:
                        next_logits[0, token_id] /= repetition_penalty
                    else:
                        next_logits[0, token_id] *= repetition_penalty

            if temperature == 0.0:
                # Greedy: pick the most probable token
                next_token = next_logits.argmax(dim=-1, keepdim=True)
            else:
                # ⚠️ VIVA: Temperature scaling.
                # Dividing logits by temperature before softmax:
                #   T < 1.0 → sharper distribution (more confident)
                #   T = 1.0 → unchanged
                #   T > 1.0 → flatter distribution (more random)
                probs = torch.softmax(next_logits / temperature, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)

            # Append the new token to the sequence
            input_ids = torch.cat([input_ids, next_token], dim=1)

        return input_ids


def build_model_from_config(config):
    """
    Helper: build a TransformerLM from a ModelConfig object.
    This is what you'll call in your training script.
    """
    model = TransformerLM(
        vocab_size=config.vocab_size,
        d_model=config.d_model,
        n_heads=config.n_heads,
        n_layers=config.n_layers,
        d_ff=config.d_ff,
        max_seq_len=config.max_seq_len,
        dropout=config.dropout,
        pad_id=config.pad_id,
    )
    return model


# ===== SIMPLE TEST =====
if __name__ == "__main__":
    print("Testing Complete Transformer LM...")

    # Small test model (not the full 25M-param version)
    model = TransformerLM(
        vocab_size=1000,
        d_model=64,
        n_heads=4,
        n_layers=2,
        d_ff=256,
        max_seq_len=32,
        dropout=0.0,
        pad_id=0,
    )

    # Count parameters
    n_params = model.count_parameters()
    print(f"Test model parameters: {n_params:,}")

    # Create fake input (batch=2, seq_len=10)
    input_ids = torch.randint(1, 1000, (2, 10))
    targets = torch.randint(1, 1000, (2, 10))

    # Forward pass with loss
    logits, loss, attn_weights = model(input_ids, targets)
    print(f"Input shape:  {input_ids.shape}")     # (2, 10)
    print(f"Logits shape: {logits.shape}")         # (2, 10, 1000)
    print(f"Loss: {loss.item():.4f}")              # Should be ~6.9 (ln(1000))
    print(f"Num layers with attn: {len(attn_weights)}")  # 2

    # Test generation
    prompt = torch.randint(1, 1000, (1, 5))
    generated = model.generate(prompt, max_new_tokens=10, temperature=1.0)
    print(f"Generated shape: {generated.shape}")   # (1, 15)

    # Verify causality: changing a future token should not affect past logits
    print("\nCausality check...")
    input_a = torch.tensor([[1, 2, 3, 4, 5]])
    input_b = torch.tensor([[1, 2, 3, 99, 99]])  # Different tokens at pos 3,4
    logits_a, _, _ = model(input_a)
    logits_b, _, _ = model(input_b)
    # Logits at positions 0,1,2 should be IDENTICAL for both inputs
    # because causal masking prevents seeing positions 3,4
    diff = (logits_a[0, :3, :] - logits_b[0, :3, :]).abs().max().item()
    print(f"  Max diff at positions 0-2: {diff:.10f}")
    assert diff < 1e-5, "CAUSALITY VIOLATED! Future tokens affected past predictions!"
    print("  ✓ Causality verified — future tokens don't affect past predictions")

    print("\n✓ All Transformer tests passed!")
