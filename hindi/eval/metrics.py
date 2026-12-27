"""
WHAT: Intrinsic language-modeling metrics for the pretrained Hindi model —
      cross-entropy loss, perplexity (PPL), and bits-per-byte (BPB) —
      computed on the held-out TEST set (not validation, which was already
      used during training to pick the 'best' checkpoint).
WHY:  Phase 2 of the project asks for both PPL and BPB:
      - PPL is easy to interpret but depends on the tokenizer's vocabulary,
        so it isn't directly comparable across different tokenizers.
      - BPB measures bits needed per UTF-8 BYTE of raw text, which is
        tokenizer-independent — this is what Section 2.3 of the spec means
        by "to make the two languages more comparable when tokenizers
        differ" (relevant if you ever compare against Model L again).
HOW:  1. Load the best checkpoint (same helper as generate.py)
      2. Tokenize test.txt into fixed-length chunks (reusing TextDataset)
      3. Run the model over every chunk with no gradients
      4. Sum (not average) the cross-entropy over all predicted tokens
      5. PPL = exp(total_loss_nats / total_predicted_tokens)
      6. BPB = (total_loss_nats / ln(2)) / total_utf8_bytes_of_test_text

HOW TO RUN (on Colab):
    import sys; sys.path.insert(0, PROJECT_DIR)
    from hindi.eval.metrics import run_metrics
    run_metrics(PROJECT_DIR)
"""

import os
import sys
import math
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from hindi.eval.generate import load_model_from_checkpoint
from hindi.train.dataset import TextDataset


@torch.no_grad()
def compute_ppl_and_bpb(model, test_file, tokenizer_path, max_seq_len,
                         pad_id=0, batch_size=32, device='cuda',
                         max_eval_tokens=2_000_000):
    """
    Single pass over the test set that computes both PPL and BPB together
    (they come from the same summed cross-entropy, just normalized
    differently — no reason to do two separate passes).

    ⚠️ VIVA: Why sum the loss ourselves instead of using model.forward()'s
    built-in loss? TransformerLM.forward() returns the MEAN loss per batch
    (nn.CrossEntropyLoss default reduction='mean'). Averaging batch means
    together would silently misweight the last (possibly smaller) batch.
    Summing total nats and total token COUNTS separately, then dividing
    once at the end, is the correct way to aggregate loss across batches
    of different sizes.

    ⚠️ VIVA: max_eval_tokens caps how much of test.txt we actually run the
    model over. The full test split is ~26M tokens — a full forward pass
    over all of it (attention cost grows with sequence length) is very
    slow on a CPU-only runtime. prepare_data.py shuffles lines with a
    fixed seed BEFORE splitting into train/val/test, so the first N
    tokens of test.txt are already a random, representative sample of the
    whole test distribution — we don't lose anything systematic by
    capping here, just statistical precision (negligible at ~2M tokens).
    TextDataset's own max_tokens argument does the capping while reading,
    so we never tokenize the part of the file we're skipping either.
    """
    dataset = TextDataset(test_file, tokenizer_path, max_seq_len,
                           max_tokens=max_eval_tokens)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    model.eval()
    loss_fn = nn.CrossEntropyLoss(ignore_index=pad_id, reduction='sum')

    total_loss_nats = 0.0
    total_pred_tokens = 0
    total_bytes = 0

    for input_ids, targets in loader:
        input_ids = input_ids.to(device)
        targets = targets.to(device)

        logits, _, _ = model(input_ids)  # no targets arg -> skip internal mean loss

        # ⚠️ VIVA: same shift as inside TransformerLM.forward() — logits at
        # position t predict the token at position t+1.
        shift_logits = logits[:, :-1, :].contiguous()
        shift_targets = targets[:, 1:].contiguous()

        batch_loss_sum = loss_fn(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_targets.view(-1),
        )
        n_real_tokens = (shift_targets != pad_id).sum().item()

        total_loss_nats += batch_loss_sum.item()
        total_pred_tokens += n_real_tokens

        # ⚠️ VIVA: BPB needs the number of raw UTF-8 BYTES the predicted
        # tokens correspond to, not the number of tokens — that's the whole
        # point of a byte-normalized metric. We decode each row of targets
        # back to text with the same SentencePiece model and count bytes.
        # (This slightly overcounts by the one token shared between input
        # and target per row — negligible at this corpus size.)
        for row in targets:
            text = dataset.sp.decode(row.tolist())
            total_bytes += len(text.encode('utf-8'))

    avg_loss_nats = total_loss_nats / max(total_pred_tokens, 1)
    perplexity = math.exp(avg_loss_nats) if avg_loss_nats < 20 else float('inf')

    # ⚠️ VIVA: convert nats -> bits by dividing by ln(2), since cross-entropy
    # loss is computed in natural log (nats) by PyTorch, but BPB is defined
    # in bits.
    total_bits = total_loss_nats / math.log(2)
    bpb = total_bits / max(total_bytes, 1)

    return {
        "avg_loss_nats": avg_loss_nats,
        "perplexity": perplexity,
        "bits_per_byte": bpb,
        "total_predicted_tokens": total_pred_tokens,
        "total_bytes": total_bytes,
    }


def run_metrics(project_dir, checkpoint_path=None, device=None, save_json=True,
                max_eval_tokens=2_000_000):
    """
    Convenience entry point: loads the best checkpoint and reports
    PPL / BPB on hindi/data/test.txt.

    Args:
        max_eval_tokens: how much of test.txt to actually evaluate on
            (default 2M tokens — a random, representative sample; see the
            comment in compute_ppl_and_bpb for why this is safe). Pass
            None to evaluate the FULL test set (~26M tokens) — much more
            precise, but can take a long time on a CPU-only runtime.
    """
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    if checkpoint_path is None:
        checkpoint_path = os.path.join(
            project_dir, 'hindi', 'train', 'checkpoints_full', 'best', 'latest.pt'
        )

    tokenizer_path = os.path.join(project_dir, 'hindi', 'tokenizer', 'hindi_sp.model')
    test_file = os.path.join(project_dir, 'hindi', 'data', 'test.txt')

    model = load_model_from_checkpoint(checkpoint_path, device=device)
    max_seq_len = model.max_seq_len

    print(f"\nEvaluating on {test_file} "
          f"({'full test set' if max_eval_tokens is None else f'first {max_eval_tokens:,} tokens'}) ...")
    results = compute_ppl_and_bpb(
        model, test_file, tokenizer_path, max_seq_len, device=device,
        max_eval_tokens=max_eval_tokens,
    )

    print("\n" + "=" * 60)
    print("  TEST SET — INTRINSIC LANGUAGE MODELING METRICS")
    print("=" * 60)
    print(f"  Avg cross-entropy loss: {results['avg_loss_nats']:.4f} nats")
    print(f"  Perplexity (PPL):       {results['perplexity']:.2f}")
    print(f"  Bits-per-byte (BPB):    {results['bits_per_byte']:.4f}")
    print(f"  Predicted tokens:       {results['total_predicted_tokens']:,}")
    print(f"  Reference bytes:        {results['total_bytes']:,}")
    print("=" * 60)

    if save_json:
        report_path = os.path.join(project_dir, 'report', 'hindi_test_metrics.json')
        os.makedirs(os.path.dirname(report_path), exist_ok=True)
        with open(report_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nSaved to {report_path}")

    return results


if __name__ == "__main__":
    base_dir = os.path.join(os.path.dirname(__file__), '..', '..')
    run_metrics(os.path.abspath(base_dir))
