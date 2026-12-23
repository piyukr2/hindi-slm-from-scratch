"""
Complete Decoder-only Transformer LM for Nepali.
Same architecture as Hindi — see hindi/model/transformer.py for detailed
line-by-line explanations of every component.
"""

import torch
import torch.nn as nn
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from nepali.model.attention import create_causal_mask
from nepali.model.transformer_block import TransformerBlock


class TransformerLM(nn.Module):
    """Decoder-only Transformer Language Model for Nepali."""

    def __init__(self, vocab_size, d_model, n_heads, n_layers, d_ff,
                 max_seq_len, dropout=0.1, pad_id=0):
        super().__init__()
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        self.pad_id = pad_id

        # Embeddings
        self.token_embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.position_embedding = nn.Embedding(max_seq_len, d_model)
        self.embedding_dropout = nn.Dropout(dropout)

        # Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])

        # Output
        self.final_norm = nn.LayerNorm(d_model)
        self.output_head = nn.Linear(d_model, vocab_size, bias=False)

        # Weight tying
        self.output_head.weight = self.token_embedding.weight

        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    torch.nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.padding_idx is not None:
                    module.weight.data[module.padding_idx].zero_()
            elif isinstance(module, nn.LayerNorm):
                torch.nn.init.ones_(module.weight)
                torch.nn.init.zeros_(module.bias)

    def forward(self, input_ids, targets=None):
        batch_size, seq_len = input_ids.shape
        assert seq_len <= self.max_seq_len

        # Embeddings = token + position
        tok_emb = self.token_embedding(input_ids)
        positions = torch.arange(seq_len, device=input_ids.device)
        pos_emb = self.position_embedding(positions)
        x = self.embedding_dropout(tok_emb + pos_emb)

        # Causal mask
        mask = create_causal_mask(seq_len, device=input_ids.device)

        # Pass through all blocks
        all_attn_weights = []
        for block in self.blocks:
            x, attn_weights = block(x, mask)
            all_attn_weights.append(attn_weights)

        # Output logits
        x = self.final_norm(x)
        logits = self.output_head(x)

        # Loss (if targets given)
        loss = None
        if targets is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_targets = targets[:, 1:].contiguous()
            loss_fn = nn.CrossEntropyLoss(ignore_index=self.pad_id)
            loss = loss_fn(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_targets.view(-1)
            )

        return logits, loss, all_attn_weights

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @torch.no_grad()
    def generate(self, input_ids, max_new_tokens=50, temperature=1.0):
        self.eval()
        for _ in range(max_new_tokens):
            if input_ids.size(1) > self.max_seq_len:
                input_ids = input_ids[:, -self.max_seq_len:]
            logits, _, _ = self.forward(input_ids)
            next_logits = logits[:, -1, :]
            if temperature == 0.0:
                next_token = next_logits.argmax(dim=-1, keepdim=True)
            else:
                probs = torch.softmax(next_logits / temperature, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
            input_ids = torch.cat([input_ids, next_token], dim=1)
        return input_ids


def build_model_from_config(config):
    """Build a TransformerLM from a Nepali ModelConfig."""
    return TransformerLM(
        vocab_size=config.vocab_size,
        d_model=config.d_model,
        n_heads=config.n_heads,
        n_layers=config.n_layers,
        d_ff=config.d_ff,
        max_seq_len=config.max_seq_len,
        dropout=config.dropout,
        pad_id=config.pad_id,
    )
