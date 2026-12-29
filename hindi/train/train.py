"""
WHAT: Training loop for the Hindi Transformer language model.
WHY:  This is where the model actually LEARNS — we feed it data, compute
      how wrong its predictions are (loss), and adjust weights to improve.
HOW:  Standard PyTorch training loop with:
      - AdamW optimizer (adaptive learning rates + weight decay)
      - Linear warmup + cosine decay learning rate schedule
      - Gradient clipping (prevent exploding gradients)
      - Checkpoint save/resume (MANDATORY for Colab — it disconnects!)
      - Validation evaluation every N steps
      - Training loss logging

DESIGNED FOR GOOGLE COLAB PRO:
  - Checkpoints save every 1000 steps (auto-resume on reconnect)
  - Mixed precision (float16) for faster training on T4/A100 GPUs
  - Memory-efficient: data loaded in chunks, not all at once
  - Progress printed every 100 steps (shows up in Colab output)
"""

import torch
import torch.nn as nn
import os
import sys
import json
import time
import math

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from hindi.configs.model_config import ModelConfig
from hindi.model.transformer import TransformerLM, build_model_from_config
from hindi.train.dataset import create_dataloaders


# ============================================================
#  LEARNING RATE SCHEDULER
# ============================================================

def get_lr(step, config):
    """
    Compute the learning rate for a given training step.

    Uses "linear warmup + cosine decay":
      1. Steps 0 → warmup_steps: LR increases linearly from 0 to max_lr
      2. Steps warmup_steps → total: LR decreases following a cosine curve

    ⚠️ VIVA: Why this schedule?
    - Warmup: At the start, model weights are random, so gradients point in
      random directions. A large LR would cause wild parameter updates.
      Starting small and gradually increasing lets the model find a reasonable
      region of parameter space before taking big steps.
    - Cosine decay: After warmup, we want the LR to decrease smoothly.
      Cosine gives a gentle curve — fast at first, slow near the end.
      This helps the model "settle" into a good minimum.

    Args:
        step: current training step (0-indexed)
        config: ModelConfig with learning_rate and warmup_steps

    Returns:
        lr: the learning rate to use at this step
    """
    max_lr = config.learning_rate
    warmup = config.warmup_steps

    if step < warmup:
        # Linear warmup: lr goes from 0 to max_lr over warmup steps
        # At step 0: lr = 0. At step warmup: lr = max_lr.
        return max_lr * (step / warmup)
    else:
        # Cosine decay: lr decreases from max_lr toward 0
        # We use a minimum of max_lr * 0.1 so it never reaches exactly 0
        min_lr = max_lr * 0.1
        # progress goes from 0.0 (at warmup) to 1.0 (at total_steps)
        # We estimate total_steps — it doesn't need to be exact
        total_steps = 100000  # Rough estimate, cosine still works
        progress = min((step - warmup) / (total_steps - warmup), 1.0)
        # ⚠️ VIVA: cos(0)=1, cos(π)=-1. We map progress [0,1] to angle [0,π].
        # (1 + cos(progress * π)) / 2 goes from 1.0 to 0.0 smoothly.
        cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr + (max_lr - min_lr) * cosine_decay


# ============================================================
#  CHECKPOINT SAVE / LOAD
# ============================================================

def save_checkpoint(model, optimizer, step, epoch, train_loss, config, save_dir):
    """
    Save everything needed to resume training later.

    ⚠️ VIVA: Why save all of these?
    - model state_dict: the learned weights
    - optimizer state_dict: Adam's momentum and variance accumulators
      (without these, the optimizer "forgets" its history and training
       quality degrades on resume)
    - step & epoch: so we continue from where we stopped
    - config: so we can rebuild the model with the same architecture
    - train_loss: for monitoring continuity

    This is MANDATORY for Colab — sessions can disconnect at any time.
    """
    os.makedirs(save_dir, exist_ok=True)

    checkpoint = {
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'step': step,
        'epoch': epoch,
        'train_loss': train_loss,
        'config': {
            'vocab_size': config.vocab_size,
            'd_model': config.d_model,
            'n_heads': config.n_heads,
            'n_layers': config.n_layers,
            'd_ff': config.d_ff,
            'max_seq_len': config.max_seq_len,
            'dropout': config.dropout,
            'learning_rate': config.learning_rate,
        },
    }

    # Save with a step number so we keep multiple checkpoints
    path = os.path.join(save_dir, f"checkpoint_step_{step}.pt")
    torch.save(checkpoint, path)
    print(f"\n💾 Checkpoint saved: {path}")

    # Also save as 'latest.pt' for easy resume
    latest_path = os.path.join(save_dir, "latest.pt")
    torch.save(checkpoint, latest_path)

    return path


def load_checkpoint(save_dir, model, optimizer=None, device='cpu'):
    """
    Load the latest checkpoint and resume training.

    Returns:
        step: the step to resume from
        epoch: the epoch to resume from
    """
    latest_path = os.path.join(save_dir, "latest.pt")

    if not os.path.exists(latest_path):
        print("No checkpoint found — starting from scratch.")
        return 0, 0, 0.0

    print(f"Loading checkpoint: {latest_path}")
    checkpoint = torch.load(latest_path, map_location=device, weights_only=False)

    # Restore model weights
    model.load_state_dict(checkpoint['model_state_dict'])

    # Restore optimizer state (if provided)
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    step = checkpoint['step']
    epoch = checkpoint['epoch']
    loss = checkpoint.get('train_loss', 0)

    print(f"  Resumed from step {step}, epoch {epoch}, loss={loss:.4f}")
    return step, epoch, loss


# ============================================================
#  VALIDATION
# ============================================================

@torch.no_grad()
def evaluate(model, val_loader, device):
    """
    Compute average loss on the validation set.

    ⚠️ VIVA: Why @torch.no_grad()?
    During evaluation, we don't need gradients (we're not updating weights).
    Disabling gradient computation saves memory and is faster.

    Returns:
        avg_loss: average cross-entropy loss over all validation batches
        perplexity: exp(avg_loss) — how "surprised" the model is
    """
    model.eval()  # Turn off dropout (it's only used during training)

    total_loss = 0.0
    total_batches = 0

    for input_ids, targets in val_loader:
        input_ids = input_ids.to(device)
        targets = targets.to(device)

        _, loss, _ = model(input_ids, targets)
        total_loss += loss.item()
        total_batches += 1

    avg_loss = total_loss / max(total_batches, 1)

    # ⚠️ VIVA: Perplexity = e^(cross_entropy_loss)
    # It represents: "on average, the model is choosing between this many
    # equally likely words." Lower is better.
    # Random model: perplexity ≈ vocab_size (32000)
    # Good model: perplexity < 100
    # Great model: perplexity < 30
    perplexity = math.exp(avg_loss) if avg_loss < 20 else float('inf')

    model.train()  # Turn dropout back on
    return avg_loss, perplexity


# ============================================================
#  MAIN TRAINING FUNCTION
# ============================================================

def train(data_dir, tokenizer_path, checkpoint_dir, log_dir,
          device='cuda', max_tokens=None):
    """
    Main training function. Call this to train the Hindi model.

    Args:
        data_dir: directory with train.txt and val.txt
        tokenizer_path: path to hindi_sp.model
        checkpoint_dir: where to save checkpoints
        log_dir: where to save training logs
        device: 'cuda' for GPU, 'cpu' for CPU
        max_tokens: set a small number (e.g. 100000) for quick testing
    """
    print("=" * 60)
    print("  HINDI TRANSFORMER — TRAINING")
    print("=" * 60)

    # ===== STEP 1: Setup =====
    config = ModelConfig()
    print(f"\nConfig: {config}")

    # Create data loaders
    train_loader, val_loader = create_dataloaders(
        data_dir, tokenizer_path, config, max_tokens=max_tokens
    )

    # Build model
    print("\nBuilding model...")
    model = build_model_from_config(config)
    model = model.to(device)
    n_params = model.count_parameters()
    print(f"  Parameters: {n_params:,} (~{n_params/1e6:.1f}M)")

    # ===== STEP 2: Optimizer =====
    # ⚠️ VIVA: AdamW = Adam with decoupled Weight decay
    # - Adam tracks two things per parameter:
    #   1. First moment (m): running average of gradients (momentum)
    #   2. Second moment (v): running average of squared gradients (adaptive LR)
    # - Weight decay: slightly shrink all weights each step (regularization)
    #   Prevents weights from growing too large.
    # - betas=(0.9, 0.95): momentum smoothing factors
    #   0.9 = m averages over ~10 recent gradients
    #   0.95 = v averages over ~20 recent gradients
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        betas=(0.9, 0.95),
        weight_decay=0.1,
    )

    # ===== STEP 3: Resume from checkpoint if available =====
    start_step, start_epoch, start_loss = load_checkpoint(checkpoint_dir, model, optimizer, device)

    # ===== STEP 4: Mixed Precision (faster on modern GPUs) =====
    # ⚠️ VIVA: Mixed precision = use float16 for most operations, float32 for
    # critical ones (like loss computation). Float16 is 2× faster and uses
    # half the memory, but can overflow/underflow for very large/small values.
    # GradScaler handles this by scaling the loss to prevent underflow.
    use_amp = (device == 'cuda')
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

    # ===== STEP 5: Training loop =====
    model.train()
    global_step = start_step
    best_val_loss = float('inf')
    training_log = []

    # ⚠️ VIVA: We track the last loss OUTSIDE the training loop (not just as
    # a local variable created inside it). Why? If the loaded checkpoint
    # already satisfies start_epoch >= num_epochs (e.g. you resumed a run
    # that had already finished all its epochs), the
    # `for epoch in range(start_epoch, num_epochs)` loop below executes
    # ZERO times. A `loss` variable only ever assigned INSIDE that loop
    # would then not exist when we try to save a final checkpoint right
    # after the loop — that is exactly what caused the UnboundLocalError.
    # Seeding it from the resumed checkpoint (or 0.0 for a fresh run) means
    # there is always a valid value to save/report.
    last_train_loss = start_loss

    os.makedirs(log_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"Starting training from step {global_step}")
    print(f"  Device: {device}")
    print(f"  Mixed precision: {use_amp}")
    print(f"  Batch size: {config.batch_size}")
    print(f"  Max seq len: {config.max_seq_len}")
    print(f"  Tokens per batch: {config.batch_size * config.max_seq_len:,}")
    print(f"{'='*60}\n")

    start_time = time.time()

    for epoch in range(start_epoch, config.num_epochs):
        print(f"\n--- Epoch {epoch + 1}/{config.num_epochs} ---")

        for batch_idx, (input_ids, targets) in enumerate(train_loader):
            # Skip batches we've already processed (when resuming)
            if epoch == start_epoch and batch_idx < (start_step % len(train_loader)):
                continue

            # Move data to GPU
            input_ids = input_ids.to(device)
            targets = targets.to(device)

            # --- Update learning rate ---
            # ⚠️ VIVA: We manually set the LR each step (not using PyTorch's
            # built-in scheduler) because it's simpler to understand and
            # gives us full control. We modify the optimizer's param_groups.
            lr = get_lr(global_step, config)
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr

            # --- Forward pass with mixed precision ---
            # ⚠️ VIVA: autocast tells PyTorch to use float16 where safe.
            # Operations like matrix multiply use float16 (fast).
            # Operations like softmax use float32 (accurate).
            with torch.amp.autocast('cuda', enabled=use_amp):
                logits, loss, _ = model(input_ids, targets)

            # Record the latest loss value in a variable that stays defined
            # even after the loop finishes (see the comment above the loop
            # for why this matters when resuming an already-finished run).
            last_train_loss = loss.item()

            # --- Backward pass ---
            # 1. Scale the loss (for mixed precision stability)
            # 2. Compute gradients via backpropagation
            # 3. Unscale gradients back to float32
            # 4. Clip gradients to prevent explosions
            # 5. Update weights
            # 6. Update the scaler for next step
            # 7. Zero gradients for next step

            optimizer.zero_grad()         # Reset gradients from previous step

            scaler.scale(loss).backward() # Backward pass (compute gradients)

            # ⚠️ VIVA: Unscale before clipping so clip threshold is in real units
            scaler.unscale_(optimizer)

            # ⚠️ VIVA: Gradient clipping — if the total gradient norm exceeds
            # max_grad_norm, scale ALL gradients down proportionally.
            # This prevents any single bad batch from causing a huge update.
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)

            scaler.step(optimizer)        # Update weights
            scaler.update()               # Adjust scale factor for next step

            global_step += 1

            # --- Logging (every 100 steps) ---
            if global_step % 100 == 0:
                elapsed = time.time() - start_time
                tokens_per_sec = (global_step - start_step) * config.batch_size * config.max_seq_len / elapsed

                # ⚠️ VIVA: total_steps_planned is the full training length —
                # all epochs, not just the current one — so this percentage
                # reflects overall progress, not just progress within an epoch.
                total_steps_planned = config.num_epochs * len(train_loader)
                pct_done = global_step / total_steps_planned * 100

                log_entry = {
                    'step': global_step,
                    'epoch': epoch,
                    'train_loss': last_train_loss,
                    'lr': lr,
                    'tokens_per_sec': tokens_per_sec,
                }
                training_log.append(log_entry)

                print(f"  Step {global_step:>6d}/{total_steps_planned} ({pct_done:5.1f}%) | "
                      f"Loss: {last_train_loss:.4f} | "
                      f"LR: {lr:.2e} | "
                      f"Tok/s: {tokens_per_sec:,.0f}")

            # --- Validation (every eval_every steps) ---
            if global_step % config.eval_every == 0:
                val_loss, ppl = evaluate(model, val_loader, device)
                print(f"\n  📊 Validation @ step {global_step}: "
                      f"loss={val_loss:.4f}, perplexity={ppl:.2f}\n")

                # Track best model
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    save_checkpoint(model, optimizer, global_step, epoch,
                                    last_train_loss, config,
                                    os.path.join(checkpoint_dir, "best"))
                    print(f"  🏆 New best validation loss: {val_loss:.4f}")

                training_log.append({
                    'step': global_step,
                    'val_loss': val_loss,
                    'perplexity': ppl,
                })

            # --- Checkpoint (every checkpoint_every steps) ---
            if global_step % config.checkpoint_every == 0:
                save_checkpoint(model, optimizer, global_step, epoch,
                                last_train_loss, config, checkpoint_dir)

                # Also save the training log
                log_path = os.path.join(log_dir, "training_log.json")
                with open(log_path, 'w') as f:
                    json.dump(training_log, f, indent=2)

    # ===== Final save =====
    print("\n" + "=" * 60)
    if global_step > start_step:
        # We actually ran at least one training step this call — save a
        # final checkpoint reflecting that progress.
        print("Training complete!")
        save_checkpoint(model, optimizer, global_step, config.num_epochs,
                        last_train_loss, config, checkpoint_dir)
    else:
        # ⚠️ VIVA: This branch handles resuming a checkpoint that had
        # already finished all configured epochs (start_epoch >= num_epochs).
        # The training loop above then runs zero iterations, so there is
        # nothing new to checkpoint — we just report that and move on to
        # evaluation instead of crashing.
        print(f"Nothing to train: resumed checkpoint is already at epoch "
              f"{start_epoch}/{config.num_epochs} (step {start_step}). "
              f"Increase config.num_epochs, or point checkpoint_dir at a "
              f"fresh directory, to train further.")

    # Save final log
    log_path = os.path.join(log_dir, "training_log.json")
    with open(log_path, 'w') as f:
        json.dump(training_log, f, indent=2)
    print(f"Training log saved to {log_path}")

    # Final validation
    val_loss, ppl = evaluate(model, val_loader, device)
    print(f"\nFinal validation: loss={val_loss:.4f}, perplexity={ppl:.2f}")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Total steps: {global_step}")
    print("=" * 60)


# ============================================================
#  ENTRY POINT
# ============================================================

if __name__ == "__main__":
    # ===== PATHS — adjust these for your Colab setup =====
    # On Colab, your Google Drive is mounted at /content/drive/MyDrive/
    # Upload your data there and point these paths accordingly.

    # For LOCAL testing (small run):
    base_dir = os.path.join(os.path.dirname(__file__), '..')
    data_dir = os.path.join(base_dir, 'data')
    tokenizer_path = os.path.join(base_dir, 'tokenizer', 'hindi_sp.model')
    checkpoint_dir = os.path.join(base_dir, 'train', 'checkpoints')
    log_dir = os.path.join(base_dir, 'train', 'logs')

    # Detect device
    if torch.cuda.is_available():
        device = 'cuda'
        print(f"GPU: {torch.cuda.get_device_name()}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB")
    else:
        device = 'cpu'
        print("WARNING: No GPU detected! Training will be very slow.")

    # Run training
    # For a quick test: set max_tokens=100000
    # For real training: set max_tokens=None (use all data)
    train(
        data_dir=data_dir,
        tokenizer_path=tokenizer_path,
        checkpoint_dir=checkpoint_dir,
        log_dir=log_dir,
        device=device,
        max_tokens=None,  # Set to 100000 for quick testing
    )
