"""
WHAT: Supervised Finetuning (SFT) of the pretrained Hindi model via LoRA.
WHY:  Pretraining taught the model "predict the next Hindi word" on raw
      text. SFT teaches it a NEW behavior: "given an instruction, produce
      a helpful answer" — using a small (3,000-example) reasoning-flavored
      instruction dataset. LoRA keeps this cheap: instead of updating all
      ~26.7M pretrained parameters, we freeze every one of them and train
      only ~98K new parameters (two tiny matrices per W_Q/W_V, in each of
      the 8 blocks — see lora.py for the exact math).
HOW:  1. Load the pretrained checkpoint (same loader generate.py uses).
      2. Wrap W_Q and W_V in every block with LoRALinear (rank r=8).
      3. Freeze everything except the new LoRA matrices.
      4. Train on the 3,000-example SFT set with the model's EXISTING
         forward(input_ids, targets) — no new loss code needed, because
         SFTDataset already masks the targets correctly (see sft_dataset.py).
      5. Save ONLY the small LoRA weights (a few hundred KB, not 100MB+).

HOW TO RUN (on Colab, with Drive mounted and PROJECT_DIR set, as in
colab_train_hindi.py):
    import sys; sys.path.insert(0, PROJECT_DIR)
    from hindi.finetune.train_sft import run_sft
    run_sft(PROJECT_DIR)
"""

import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from hindi.eval.generate import load_model_from_checkpoint, generate_samples
from hindi.finetune.lora import (
    apply_lora_to_attention,
    freeze_non_lora_parameters,
    get_lora_parameters,
    count_trainable_parameters,
    save_lora_checkpoint,
)
from hindi.finetune.sft_dataset import build_sft_dataset

import sentencepiece as spm
from torch.utils.data import DataLoader


def train_sft(model, train_loader, device, num_epochs=3, lr=3e-4,
              log_every=20, max_grad_norm=1.0):
    """
    The actual SFT training loop.

    ⚠️ VIVA: Compare this to train.py's train() function for pretraining —
    it's deliberately much simpler:
      - No learning-rate warmup/decay schedule (a fixed lr is fine for a
        few thousand steps on a tiny, already-pretrained model).
      - No validation split / checkpoint-every-N-steps resume logic (this
        run is short enough to just finish in one sitting).
      - optimizer only sees get_lora_parameters(model) — the ~98K LoRA
        parameters — NOT model.parameters() (~26.7M), because every other
        parameter has requires_grad=False (see freeze_non_lora_parameters).
    """
    optimizer = torch.optim.AdamW(get_lora_parameters(model), lr=lr)

    model.train()
    step = 0
    start_time = time.time()

    for epoch in range(num_epochs):
        print(f"\n--- SFT Epoch {epoch + 1}/{num_epochs} ---")
        for input_ids, targets in train_loader:
            input_ids = input_ids.to(device)
            targets = targets.to(device)

            # Reuses the EXACT SAME forward() as pretraining — it already
            # computes cross-entropy loss with ignore_index=pad_id, and
            # our targets array already has pad_id everywhere we want to
            # skip (the instruction portion) — see sft_dataset.py.
            _, loss, _ = model(input_ids, targets)

            optimizer.zero_grad()
            loss.backward()

            # ⚠️ VIVA: clip_grad_norm_ only sees the parameters we pass it.
            # We pass the LoRA parameters specifically — clipping frozen
            # parameters' (non-existent) gradients would be meaningless.
            torch.nn.utils.clip_grad_norm_(get_lora_parameters(model), max_grad_norm)

            optimizer.step()
            step += 1

            if step % log_every == 0:
                elapsed = time.time() - start_time
                print(f"  Step {step:>5d} | Loss: {loss.item():.4f} | "
                      f"Elapsed: {elapsed:.0f}s")

    print(f"\nSFT training complete — {step} total steps.")
    return model


def run_sft(project_dir, pretrained_checkpoint=None, r=8, alpha=16,
            lora_dropout=0.05, n_examples=3000, max_len=512,
            batch_size=8, num_epochs=3, lr=3e-4, device=None):
    """
    Convenience entry point: loads the pretrained checkpoint, applies
    LoRA, builds the 3,000-example reasoning SFT dataset, trains, saves
    the LoRA checkpoint, and runs a quick before/after generation check.

    ⚠️ VIVA: max_len=512 matches the pretrained model's max_seq_len (see
    configs/model_config.py) — that's the hard ceiling, since the model
    only has learned position embeddings for positions 0-511. With the
    earlier max_len=256, roughly half of the 3,000 examples (prompt +
    answer combined) were too long and got skipped entirely; 512 keeps
    far more of them, giving SFT a bigger training set to learn from.
    """
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    if pretrained_checkpoint is None:
        pretrained_checkpoint = os.path.join(
            project_dir, 'hindi', 'train', 'checkpoints_full', 'best', 'latest.pt'
        )

    tokenizer_path = os.path.join(project_dir, 'hindi', 'tokenizer', 'hindi_sp.model')
    sft_checkpoint_dir = os.path.join(project_dir, 'hindi', 'finetune', 'checkpoints')
    os.makedirs(sft_checkpoint_dir, exist_ok=True)

    # ===== STEP 1: Load the pretrained base model =====
    print("===== Loading pretrained checkpoint =====")
    model = load_model_from_checkpoint(pretrained_checkpoint, device=device)

    sp = spm.SentencePieceProcessor()
    sp.load(tokenizer_path)

    prompts = ["भारत एक", "अगर आज बारिश होती तो"]
    print("\n===== BEFORE finetuning — sample generations =====")
    generate_samples(model, sp, prompts, device=device, max_new_tokens=40,
                      temperatures=(0.0,))

    # ===== STEP 2: Apply LoRA, freeze everything else =====
    print("\n===== Applying LoRA (r={}) to W_Q, W_V in every block =====".format(r))
    apply_lora_to_attention(model, r=r, alpha=alpha, dropout=lora_dropout)
    freeze_non_lora_parameters(model)

    n_trainable = count_trainable_parameters(model)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"  Trainable (LoRA) parameters: {n_trainable:,}")
    print(f"  Total parameters:            {n_total:,}")
    print(f"  Trainable fraction:          {100 * n_trainable / n_total:.2f}%")

    # ===== STEP 3: Build the SFT dataset =====
    print(f"\n===== Building SFT dataset ({n_examples} reasoning-flavored examples) =====")
    sft_dataset = build_sft_dataset(
        tokenizer_path, n_examples=n_examples, max_len=max_len,
        pad_id=model.pad_id, eos_id=3,
    )
    train_loader = DataLoader(sft_dataset, batch_size=batch_size, shuffle=True)

    # ===== STEP 4: Train =====
    print("\n===== Starting SFT training =====")
    model = train_sft(model, train_loader, device, num_epochs=num_epochs, lr=lr)

    # ===== STEP 5: Save the (small) LoRA checkpoint =====
    save_path = os.path.join(sft_checkpoint_dir, "lora_r8.pt")
    save_lora_checkpoint(model, save_path, r=r, alpha=alpha,
                          target_matrices=('W_Q', 'W_V'))

    # ===== Sanity check: generate again, now with LoRA applied =====
    print("\n===== AFTER finetuning — sample generations =====")
    generate_samples(model, sp, prompts, device=device, max_new_tokens=40,
                      temperatures=(0.0,))

    return model


if __name__ == "__main__":
    base_dir = os.path.join(os.path.dirname(__file__), '..', '..')
    run_sft(os.path.abspath(base_dir))
