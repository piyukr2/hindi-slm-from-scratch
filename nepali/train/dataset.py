"""
WHAT: Dataset class for Nepali model training.
WHY:  Same pipeline as Hindi — tokenize text, cut into chunks, serve batches.
      Completely independent: uses the NEPALI tokenizer and NEPALI data.
HOW:  See hindi/train/dataset.py for detailed explanations.
"""

import torch
from torch.utils.data import Dataset, DataLoader
import sentencepiece as spm
import numpy as np
import os

# ⚠️ VIVA: See hindi/train/dataset.py for the full explanation. Reading
# and tokenizing the WHOLE file in one call used to crash Colab with an
# out-of-memory error once our corpus grew large — a plain Python list
# of hundreds of millions of token-id integers takes 30+ bytes PER
# INTEGER (object overhead). Reading in fixed-size chunks and converting
# each chunk's ids to a compact numpy int32 array immediately keeps peak
# memory bounded by one chunk, not by the whole corpus.
READ_CHUNK_CHARS = 20_000_000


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

        # Read and tokenize IN CHUNKS (memory-efficient — see note above)
        print(f"Reading {text_file} in chunks of {READ_CHUNK_CHARS:,} characters...")
        token_id_arrays = []
        total_chars = 0
        total_tokens_so_far = 0
        chunk_num = 0
        with open(text_file, 'r', encoding='utf-8') as f:
            while True:
                text_chunk = f.read(READ_CHUNK_CHARS)
                if not text_chunk:
                    break
                total_chars += len(text_chunk)
                chunk_num += 1

                ids = self.sp.encode(text_chunk)
                token_id_arrays.append(np.array(ids, dtype=np.int32))
                total_tokens_so_far += len(ids)

                # Progress print — proves this CPU-only loop is still
                # working, since it can run silently for several minutes
                # on a multi-billion-character corpus.
                print(f"  Chunk {chunk_num}: {total_chars/1e6:,.0f}M chars read, "
                      f"{total_tokens_so_far/1e6:,.1f}M tokens so far")

                if max_tokens is not None and total_tokens_so_far >= max_tokens:
                    break

        print(f"  Text length: {total_chars:,} characters")

        all_token_ids = np.concatenate(token_id_arrays) if token_id_arrays else np.array([], dtype=np.int32)
        del token_id_arrays
        print(f"  Total tokens: {len(all_token_ids):,}")

        if max_tokens is not None and len(all_token_ids) > max_tokens:
            all_token_ids = all_token_ids[:max_tokens]
            print(f"  Capped to {max_tokens:,} tokens")

        # Cut into chunks
        n_chunks = len(all_token_ids) // max_seq_len
        total_tokens_used = n_chunks * max_seq_len
        all_token_ids = all_token_ids[:total_tokens_used]
        # ⚠️ VIVA: kept as int32 (not int64) to halve memory — __getitem__
        # casts to .long() per-example, not on the whole dataset at once.
        self.chunks = torch.from_numpy(all_token_ids.reshape(n_chunks, max_seq_len))
        print(f"  Created {n_chunks:,} chunks of length {max_seq_len}")

    def __len__(self):
        return self.chunks.size(0)

    def __getitem__(self, idx):
        chunk = self.chunks[idx].long()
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
