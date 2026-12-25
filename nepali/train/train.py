"""
WHAT: Training loop for the Nepali Transformer language model.
WHY:  Completely independent pipeline from Hindi — different data,
      tokenizer, and weights. Same architecture and training procedure.
HOW:  See hindi/train/train.py for detailed line-by-line explanations
      of every training concept (optimizer, scheduler, checkpointing, etc.)
"""

import torch
import torch.nn as nn
import os
import sys
import json
import time
import math

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from nepali.configs.model_config import ModelConfig
from nepali.model.transformer import TransformerLM, build_model_from_config
from nepali.train.dataset import create_dataloaders


def get_lr(step, config):
    """Linear warmup + cosine decay schedule."""
    max_lr = config.learning_rate
    warmup = config.warmup_steps
    if step < warmup:
        return max_lr * (step / warmup)
    else:
        min_lr = max_lr * 0.1
        total_steps = 100000
        progress = min((step - warmup) / (total_steps - warmup), 1.0)
        cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr + (max_lr - min_lr) * cosine_decay


def save_checkpoint(model, optimizer, step, epoch, train_loss, config, save_dir):
    """Save everything needed to resume training."""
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
    path = os.path.join(save_dir, f"checkpoint_step_{step}.pt")
    torch.save(checkpoint, path)
    latest_path = os.path.join(save_dir, "latest.pt")
    torch.save(checkpoint, latest_path)
    print(f"\n💾 Checkpoint saved: {path}")
    return path


def load_checkpoint(save_dir, model, optimizer=None, device='cpu'):
    """Load latest checkpoint and resume."""
    latest_path = os.path.join(save_dir, "latest.pt")
    if not os.path.exists(latest_path):
        print("No checkpoint found — starting from scratch.")
        return 0, 0, 0.0
    print(f"Loading checkpoint: {latest_path}")
    checkpoint = torch.load(latest_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    step = checkpoint['step']
    epoch = checkpoint['epoch']
    loss = checkpoint.get('train_loss', 0)
    print(f"  Resumed from step {step}, epoch {epoch}, loss={loss:.4f}")
    return step, epoch, loss


@torch.no_grad()
def evaluate(model, val_loader, device):
    """Compute validation loss and perplexity."""
    model.eval()
    total_loss = 0.0
    total_batches = 0
    for input_ids, targets in val_loader:
        input_ids = input_ids.to(device)
        targets = targets.to(device)
        _, loss, _ = model(input_ids, targets)
        total_loss += loss.item()
        total_batches += 1
    avg_loss = total_loss / max(total_batches, 1)
    perplexity = math.exp(avg_loss) if avg_loss < 20 else float('inf')
    model.train()
    return avg_loss, perplexity


def train(data_dir, tokenizer_path, checkpoint_dir, log_dir,
          device='cuda', max_tokens=None):
    """Main training function for the Nepali model."""
    print("=" * 60)
    print("  NEPALI TRANSFORMER — TRAINING")
    print("=" * 60)

    config = ModelConfig()
    print(f"\nConfig: {config}")

    train_loader, val_loader = create_dataloaders(
        data_dir, tokenizer_path, config, max_tokens=max_tokens
    )

    print("\nBuilding model...")
    model = build_model_from_config(config)
    model = model.to(device)
    n_params = model.count_parameters()
    print(f"  Parameters: {n_params:,} (~{n_params/1e6:.1f}M)")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        betas=(0.9, 0.95),
        weight_decay=0.1,
    )

    start_step, start_epoch, start_loss = load_checkpoint(checkpoint_dir, model, optimizer, device)

    use_amp = (device == 'cuda')
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

    model.train()
    global_step = start_step
    best_val_loss = float('inf')
    training_log = []
    # See hindi/train/train.py for why this is tracked outside the loop:
    # it avoids an UnboundLocalError if a resumed checkpoint already
    # satisfies start_epoch >= num_epochs, making the loop run zero times.
    last_train_loss = start_loss
    os.makedirs(log_dir, exist_ok=True)

    print(f"\nStarting Nepali training from step {global_step}")
    print(f"  Device: {device}, AMP: {use_amp}")
    start_time = time.time()

    for epoch in range(start_epoch, config.num_epochs):
        print(f"\n--- Epoch {epoch + 1}/{config.num_epochs} ---")

        for batch_idx, (input_ids, targets) in enumerate(train_loader):
            if epoch == start_epoch and batch_idx < (start_step % len(train_loader)):
                continue

            input_ids = input_ids.to(device)
            targets = targets.to(device)

            lr = get_lr(global_step, config)
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr

            with torch.amp.autocast('cuda', enabled=use_amp):
                logits, loss, _ = model(input_ids, targets)
            last_train_loss = loss.item()

            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
            scaler.step(optimizer)
            scaler.update()

            global_step += 1

            if global_step % 100 == 0:
                elapsed = time.time() - start_time
                tokens_per_sec = (global_step - start_step) * config.batch_size * config.max_seq_len / elapsed
                total_steps_planned = config.num_epochs * len(train_loader)
                pct_done = global_step / total_steps_planned * 100
                training_log.append({
                    'step': global_step, 'train_loss': last_train_loss,
                    'lr': lr, 'tokens_per_sec': tokens_per_sec,
                })
                print(f"  Step {global_step:>6d}/{total_steps_planned} ({pct_done:5.1f}%) | "
                      f"Loss: {last_train_loss:.4f} | "
                      f"LR: {lr:.2e} | Tok/s: {tokens_per_sec:,.0f}")

            if global_step % config.eval_every == 0:
                val_loss, ppl = evaluate(model, val_loader, device)
                print(f"\n  📊 Validation @ step {global_step}: "
                      f"loss={val_loss:.4f}, perplexity={ppl:.2f}\n")
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    save_checkpoint(model, optimizer, global_step, epoch,
                                    last_train_loss, config,
                                    os.path.join(checkpoint_dir, "best"))

            if global_step % config.checkpoint_every == 0:
                save_checkpoint(model, optimizer, global_step, epoch,
                                last_train_loss, config, checkpoint_dir)
                log_path = os.path.join(log_dir, "training_log.json")
                with open(log_path, 'w') as f:
                    json.dump(training_log, f, indent=2)

    # Final save
    if global_step > start_step:
        print("\nTraining complete!")
        save_checkpoint(model, optimizer, global_step, config.num_epochs,
                        last_train_loss, config, checkpoint_dir)
    else:
        print(f"\nNothing to train: resumed checkpoint is already at epoch "
              f"{start_epoch}/{config.num_epochs} (step {start_step}).")
    log_path = os.path.join(log_dir, "training_log.json")
    with open(log_path, 'w') as f:
        json.dump(training_log, f, indent=2)
    val_loss, ppl = evaluate(model, val_loader, device)
    print(f"Final validation: loss={val_loss:.4f}, perplexity={ppl:.2f}")


if __name__ == "__main__":
    base_dir = os.path.join(os.path.dirname(__file__), '..')
    data_dir = os.path.join(base_dir, 'data')
    tokenizer_path = os.path.join(base_dir, 'tokenizer', 'nepali_sp.model')
    checkpoint_dir = os.path.join(base_dir, 'train', 'checkpoints')
    log_dir = os.path.join(base_dir, 'train', 'logs')

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name()}")

    train(
        data_dir=data_dir,
        tokenizer_path=tokenizer_path,
        checkpoint_dir=checkpoint_dir,
        log_dir=log_dir,
        device=device,
        max_tokens=None,
    )
