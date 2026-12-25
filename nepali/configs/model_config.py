"""
WHAT: Hyperparameters for the Nepali Transformer model.
WHY:  Same architecture as Hindi, but kept separate as required by project rules.
      The vocab_size MUST match the Nepali tokenizer (trained independently).

NOTE: The architecture is identical to Hindi's. This is fine — the project
requires independent DATA, TOKENIZER, and WEIGHTS. The architecture choice
is yours and can be the same for both models.
"""


class ModelConfig:
    """
    Configuration for the Nepali ~25M parameter Transformer.
    See hindi/configs/model_config.py for detailed parameter explanations.
    """

    def __init__(self):
        # Vocabulary — must match Nepali SentencePiece tokenizer
        self.vocab_size = 32000

        # Architecture — same dimensions as Hindi
        self.d_model = 384
        self.n_heads = 6
        self.n_layers = 8
        self.d_ff = 1536       # 4 × d_model
        self.max_seq_len = 512
        self.dropout = 0.1

        # Special tokens (must match Nepali tokenizer)
        self.pad_id = 0
        self.unk_id = 1
        self.bos_id = 2
        self.eos_id = 3

        # Training hyperparameters
        self.learning_rate = 3e-4
        self.batch_size = 32
        self.num_epochs = 2
        self.warmup_steps = 2000
        self.checkpoint_every = 1000
        self.eval_every = 1000
        self.max_grad_norm = 1.0

    @property
    def d_k(self):
        return self.d_model // self.n_heads

    def count_parameters_estimate(self):
        emb = self.vocab_size * self.d_model
        pos = self.max_seq_len * self.d_model
        attn = 4 * (self.d_model * self.d_model) + 4 * self.d_model
        ff = 2 * (self.d_model * self.d_ff) + self.d_ff + self.d_model
        ln = 4 * self.d_model
        per_block = attn + ff + ln
        all_blocks = self.n_layers * per_block
        final_ln = 2 * self.d_model
        return emb + pos + all_blocks + final_ln

    def __repr__(self):
        params = self.count_parameters_estimate()
        return (
            f"ModelConfig(Nepali)\n"
            f"  vocab={self.vocab_size}, d_model={self.d_model}, "
            f"n_heads={self.n_heads}, n_layers={self.n_layers}\n"
            f"  estimated_params={params:,} (~{params/1e6:.1f}M)"
        )


if __name__ == "__main__":
    config = ModelConfig()
    print(config)
