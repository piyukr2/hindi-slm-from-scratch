"""
WHAT: Dataset class for Nepali model training.
WHY:  Same pipeline as Hindi — tokenize text, cut into chunks, serve batches.
      Completely independent: uses the NEPALI tokenizer and NEPALI data.
HOW:  See hindi/train/dataset.py for detailed explanations.
"""

import torch
from torch.utils.data import Dataset, DataLoader
import sentencepiece as spm
import os


class TextDataset(Dataset):
    """Loads text, tokenizes with SentencePiece, serves fixed-length chunks."""

    def __init__(self, text_file, tokenizer_path, max_seq_len, max_tokens=None):
        super().__init__()
        self.max_seq_len = max_seq_len

        # Load Nepali tokenizer
        self.sp = spm.SentencePieceProcessor()
        self.sp.load(tokenizer_path)
        print(f"Loaded tokenizer: {tokenizer_path}")
        print(f"  Vocab size: {self.sp.get_piece_size()}")

        # Read and tokenize
        print(f"Reading {text_file}...")
        with open(text_file, 'r', encoding='utf-8') as f:
            text = f.read()
        print(f"  Text length: {len(text):,} characters")

        print("Tokenizing...")
        all_token_ids = self.sp.encode(text)
        print(f"  Total tokens: {len(all_token_ids):,}")

        if max_tokens is not None and len(all_token_ids) > max_tokens:
            all_token_ids = all_token_ids[:max_tokens]
            print(f"  Capped to {max_tokens:,} tokens")

        # Cut into chunks
        n_chunks = len(all_token_ids) // max_seq_len
        total_tokens_used = n_chunks * max_seq_len
        all_token_ids = all_token_ids[:total_tokens_used]
        self.chunks = torch.tensor(all_token_ids, dtype=torch.long).view(n_chunks, max_seq_len)
        print(f"  Created {n_chunks:,} chunks of length {max_seq_len}")

    def __len__(self):
        return self.chunks.size(0)

    def __getitem__(self, idx):
        chunk = self.chunks[idx]
        return chunk, chunk


def create_dataloaders(data_dir, tokenizer_path, config, max_tokens=None):
    """Create train and validation DataLoaders for Nepali."""
    print("\n===== Creating Nepali Training DataLoader =====")
    train_dataset = TextDataset(
        text_file=os.path.join(data_dir, "train.txt"),
        tokenizer_path=tokenizer_path,
        max_seq_len=config.max_seq_len,
        max_tokens=max_tokens,
    )

    print("\n===== Creating Nepali Validation DataLoader =====")
    val_dataset = TextDataset(
        text_file=os.path.join(data_dir, "val.txt"),
        tokenizer_path=tokenizer_path,
        max_seq_len=config.max_seq_len,
        max_tokens=max_tokens // 10 if max_tokens else None,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
        drop_last=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
        drop_last=False,
    )

    print(f"\nTrain: {len(train_dataset):,} chunks → {len(train_loader):,} batches")
    print(f"Val:   {len(val_dataset):,} chunks → {len(val_loader):,} batches")
    return train_loader, val_loader
