"""
WHAT: Supervised Finetuning (SFT) of the pretrained Hindi model via LoRA.
WHY:  Pretraining taught the model "predict the next Hindi word" on raw
      text. SFT teaches it a NEW behavior: "given an instruction, produce
      a helpful answer" — using a small reasoning-flavored
      instruction dataset. LoRA keeps this cheap: instead of updating all
      ~26.7M pretrained parameters, we freeze every one of them and train
      only a small number of new parameters (two tiny matrices per
      W_Q/W_V, in each of the 8 blocks — see lora.py for the exact math;
      rank r controls how tiny — r=8 gives ~98K trainable parameters).
HOW:  1. Load the pretrained checkpoint (same loader generate.py uses).
      2. Wrap W_Q and W_V in every block with LoRALinear (rank r).
      3. Freeze everything except the new LoRA matrices.
      4. Train on the reasoning-flavored SFT set (held out 10% as validation)
         with the model's EXISTING forward(input_ids, targets) — no new
         loss code needed, because SFTDataset already masks the targets
         correctly (see sft_dataset.py).
      5. Save ONLY the small LoRA weights (a few hundred KB, not 100MB+).

HOW TO RUN (on Colab, with Drive mounted and PROJECT_DIR set, as in
colab_train_hindi.py):
    import sys; sys.path.insert(0, PROJECT_DIR)
    from hindi.finetune.train_sft import run_sft
    result = run_sft(PROJECT_DIR, r=8, alpha=16)
    print(result['final_val_loss'])

⚠️ VIVA: run_sft() returns a dict (not just the model) — {'model', 'r',
'alpha', 'final_val_loss', 'checkpoint_path'} — specifically so you can
call it with a few different `r` values and compare their
'final_val_loss' to pick the best rank. See the rank-comparison cell in
SLM_pretraining.ipynb.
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
from torch.utils.data import DataLoader, random_split


@torch.no_grad()
def evaluate_sft(model, val_loader, device):
    """
    Average loss over the held-out SFT validation examples.

    ⚠️ VIVA: Why bother with a validation split for a small SFT
    set? Training loss alone can't tell apart "this rank/config actually
    learned the task" from "this rank memorized the small training set."
    A higher LoRA rank has more trainable parameters, so it's MORE prone
    to overfitting a small dataset like this one — val loss is what lets
    us compare ranks fairly instead of just picking whichever one
    memorized hardest.
    """
    model.eval()
    total_loss = 0.0
    total_batches = 0
    for input_ids, targets in val_loader:
        input_ids = input_ids.to(device)
        targets = targets.to(device)
        _, loss, _ = model(input_ids, targets)
        total_loss += loss.item()
        total_batches += 1
    model.train()
    return total_loss / max(total_batches, 1)


def train_sft(model, train_loader, device, val_loader=None, num_epochs=3,
              lr=3e-4, log_every=20, max_grad_norm=1.0):
    """
    The actual SFT training loop.

    ⚠️ VIVA: Compare this to train.py's train() function for pretraining —
    it's deliberately much simpler:
      - No learning-rate warmup/decay schedule (a fixed lr is fine for a
        few thousand steps on a tiny, already-pretrained model).
      - No checkpoint-every-N-steps resume logic (this run is short
        enough to just finish in one sitting).
      - optimizer only sees get_lora_parameters(model) — the ~98K LoRA
        parameters — NOT model.parameters() (~26.7M), because every other
        parameter has requires_grad=False (see freeze_non_lora_parameters).

    If val_loader is given, prints validation loss after every epoch
    (see evaluate_sft) — useful for comparing different LoRA ranks.
    """
    optimizer = torch.optim.AdamW(get_lora_parameters(model), lr=lr)

    model.train()
    step = 0
    start_time = time.time()
    final_val_loss = None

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

        if val_loader is not None:
            final_val_loss = evaluate_sft(model, val_loader, device)
            print(f"  📊 Validation loss after epoch {epoch + 1}: {final_val_loss:.4f}")

    print(f"\nSFT training complete — {step} total steps.")
    return model, final_val_loss


def run_sft(project_dir, pretrained_checkpoint=None, r=8, alpha=16,
            lora_dropout=0.05, n_examples=3000, max_len=320,
            batch_size=8, num_epochs=3, lr=3e-4, device=None):
    """
    Convenience entry point: loads the pretrained checkpoint, applies
    LoRA, builds the reasoning-flavored SFT dataset, trains, saves the
    LoRA checkpoint, and runs a quick before/after generation check.

    ⚠️ VIVA: max_len directly sets the per-step compute cost, not just
    which examples survive — SFTDataset right-pads EVERY example to
    exactly max_len tokens, so every batch has shape
    (batch_size, max_len) regardless of how short the actual text is.
    Attention cost scales roughly with max_len², so max_len=320 (instead
    of 512) cuts attention compute to roughly (320/512)² ≈ 39% per step,
    while still keeping noticeably more examples than max_len=256 did.
    This is a speed/dataset-size tradeoff: raise it back towards 512 if
    you want more examples kept and can afford the slower per-step cost;
    lower it if even 320 is too slow (comparing 3 LoRA ranks back-to-back
    makes this cost 3x).

    ⚠️ VIVA: n_examples=3000 — the dataset has 6,587 reasoning-flavored
    examples total (see load_reasoning_subset's print output), so 3,000
    stays comfortably within that pool (no generic non-reasoning
    examples mixed in), while keeping total training time per rank
    manageable for comparing 3 ranks in one sitting.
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

    # ===== STEP 3: Build the SFT dataset, held out 10% as validation =====
    print(f"\n===== Building SFT dataset ({n_examples} reasoning-flavored examples) =====")
    sft_dataset = build_sft_dataset(
        tokenizer_path, n_examples=n_examples, max_len=max_len,
        pad_id=model.pad_id, eos_id=3,
    )
    # ⚠️ VIVA: A FIXED generator seed (not the global random seed) means
    # every call to run_sft() — whatever rank r you pass — gets the EXACT
    # SAME train/val split, since load_reasoning_subset() is itself
    # deterministic (seed=42 default). That's what makes comparing
    # validation loss ACROSS DIFFERENT RANKS a fair comparison: every
    # rank is trained and evaluated on the identical examples.
    n_val = max(1, int(0.1 * len(sft_dataset)))
    n_train = len(sft_dataset) - n_val
    train_set, val_set = random_split(
        sft_dataset, [n_train, n_val],
        generator=torch.Generator().manual_seed(42),
    )
    print(f"  Split: {n_train} train / {n_val} validation examples")
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)

    # ===== STEP 4: Train =====
    print("\n===== Starting SFT training =====")
    model, final_val_loss = train_sft(
        model, train_loader, device, val_loader=val_loader,
        num_epochs=num_epochs, lr=lr,
    )

    # ===== STEP 5: Save the (small) LoRA checkpoint =====
    # ⚠️ Filename includes the rank so different ranks don't overwrite
    # each other's checkpoint when comparing several.
    save_path = os.path.join(sft_checkpoint_dir, f"lora_r{r}.pt")
    save_lora_checkpoint(model, save_path, r=r, alpha=alpha,
                          target_matrices=('W_Q', 'W_V'))

    # ===== Sanity check: generate again, now with LoRA applied =====
    print("\n===== AFTER finetuning — sample generations =====")
    generate_samples(model, sp, prompts, device=device, max_new_tokens=40,
                      temperatures=(0.0,))

    return {
        'model': model,
        'r': r,
        'alpha': alpha,
        'final_val_loss': final_val_loss,
        'checkpoint_path': save_path,
    }


if __name__ == "__main__":
    base_dir = os.path.join(os.path.dirname(__file__), '..', '..')
    run_sft(os.path.abspath(base_dir))
