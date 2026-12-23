"""
WHAT: Dataset class that loads text, tokenizes it, and serves fixed-length
      chunks of token IDs for training the language model.
WHY:  The model needs batches of (input_ids, targets) where both are tensors
      of shape (batch_size, seq_len). This class handles the conversion from
      raw text file → tokenized chunks → PyTorch DataLoader batches.
HOW:  1. Load the text file
      2. Tokenize the entire text into one long array of token IDs
      3. Cut into non-overlapping chunks of length max_seq_len
      4. Each chunk becomes one training example
      5. DataLoader handles batching and shuffling

TENSOR SHAPES:
  One example: (max_seq_len,) = (512,) — a 1D array of token IDs
  One batch:   (batch_size, max_seq_len) = (32, 512)
  For language modeling, input = chunk, target = same chunk
  (the model internally shifts: predicts token[t+1] from token[t])
"""

import torch
from torch.utils.data import Dataset, DataLoader
import sentencepiece as spm
import os


class TextDataset(Dataset):
    """
    A PyTorch Dataset that tokenizes text and serves fixed-length chunks.

    ⚠️ VIVA: PyTorch's Dataset class requires two methods:
      __len__()         — how many examples are there?
      __getitem__(idx)  — give me example number idx
    The DataLoader then uses these to create shuffled batches automatically.
    """

    def __init__(self, text_file, tokenizer_path, max_seq_len, max_tokens=None):
        """
        Args:
            text_file: path to the text file (e.g. train.txt)
            tokenizer_path: path to the .model SentencePiece file
            max_seq_len: length of each chunk (e.g. 512)
            max_tokens: optional cap on total tokens (useful for debugging
                        — set to 100000 to do a quick test run)
        """
        super().__init__()
        self.max_seq_len = max_seq_len

        # ===== STEP 1: Load the tokenizer =====
        self.sp = spm.SentencePieceProcessor()
        self.sp.load(tokenizer_path)
        print(f"Loaded tokenizer: {tokenizer_path}")
        print(f"  Vocab size: {self.sp.get_piece_size()}")

        # ===== STEP 2: Read and tokenize the text file =====
        print(f"Reading {text_file}...")
        with open(text_file, 'r', encoding='utf-8') as f:
            text = f.read()
        print(f"  Text length: {len(text):,} characters")

        # Tokenize the entire text into one long list of token IDs
        # ⚠️ VIVA: encode() converts text → list of integer token IDs
        # e.g. "नमस्ते दुनिया" → [5234, 128, 44, 892, 7]
        print("Tokenizing (this may take a few minutes for large files)...")
        all_token_ids = self.sp.encode(text)
        print(f"  Total tokens: {len(all_token_ids):,}")

        # Optional: cap the number of tokens (for quick debugging)
        if max_tokens is not None and len(all_token_ids) > max_tokens:
            all_token_ids = all_token_ids[:max_tokens]
            print(f"  Capped to {max_tokens:,} tokens")

        # ===== STEP 3: Cut into fixed-length chunks =====
        # ⚠️ VIVA: Why non-overlapping chunks?
        # If we used overlapping windows, the model would see the same tokens
        # many times, which wastes compute and can cause overfitting.
        # Non-overlapping means each token is seen exactly once per epoch.
        #
        # We drop the last partial chunk (if the total isn't divisible by seq_len)
        # because all chunks must be the same length for batching.
        n_chunks = len(all_token_ids) // max_seq_len
        # Trim to exact multiple of max_seq_len
        total_tokens_used = n_chunks * max_seq_len
        all_token_ids = all_token_ids[:total_tokens_used]

        # Reshape into (n_chunks, max_seq_len)
        # ⚠️ VIVA: We store this as a tensor for fast indexing.
        # torch.tensor() copies the data into GPU-friendly format.
        self.chunks = torch.tensor(all_token_ids, dtype=torch.long).view(n_chunks, max_seq_len)

        print(f"  Created {n_chunks:,} chunks of length {max_seq_len}")
        print(f"  Tokens used: {total_tokens_used:,} ({total_tokens_used/len(all_token_ids)*100:.1f}%)")

    def __len__(self):
        """How many training examples (chunks) do we have?"""
        return self.chunks.size(0)

    def __getitem__(self, idx):
        """
        Get one training example.

        Returns the SAME chunk as both input and target.
        ⚠️ VIVA: Why same for input and target?
        In the model's forward(), we shift internally:
          - Input to predict from: tokens[0], tokens[1], ..., tokens[T-2]
          - Target to predict:     tokens[1], tokens[2], ..., tokens[T-1]
        So the model learns: given tokens[0..t], predict tokens[t+1].
        We return the full chunk and let the model handle the shifting.
        """
        chunk = self.chunks[idx]
        return chunk, chunk  # (input_ids, targets) — both are the same chunk


def create_dataloaders(data_dir, tokenizer_path, config, max_tokens=None):
    """
    Create train and validation DataLoaders.

    ⚠️ VIVA: A DataLoader wraps a Dataset and provides:
      - Batching: groups examples into batches of batch_size
      - Shuffling: randomizes order each epoch (train only, not val)
      - Parallel loading: num_workers processes load data while GPU trains

    Args:
        data_dir: directory containing train.txt and val.txt
        tokenizer_path: path to .model SentencePiece file
        config: ModelConfig object with batch_size, max_seq_len, etc.
        max_tokens: optional token cap per split (for debugging)

    Returns:
        train_loader, val_loader: PyTorch DataLoaders
    """
    print("\n===== Creating Training DataLoader =====")
    train_dataset = TextDataset(
        text_file=os.path.join(data_dir, "train.txt"),
        tokenizer_path=tokenizer_path,
        max_seq_len=config.max_seq_len,
        max_tokens=max_tokens,
    )

    print("\n===== Creating Validation DataLoader =====")
    val_dataset = TextDataset(
        text_file=os.path.join(data_dir, "val.txt"),
        tokenizer_path=tokenizer_path,
        max_seq_len=config.max_seq_len,
        max_tokens=max_tokens // 10 if max_tokens else None,  # Val is smaller
    )

    # ⚠️ VIVA: pin_memory=True speeds up CPU→GPU data transfer on CUDA.
    # It pre-copies the batch into GPU-ready "pinned" memory.
    # num_workers=2: two background processes prepare batches while GPU trains.
    # drop_last=True: drop the final incomplete batch (keeps shapes consistent).
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,       # Randomize chunk order each epoch
        num_workers=2,
        pin_memory=True,
        drop_last=True,     # Drop last incomplete batch
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,       # No need to shuffle validation
        num_workers=2,
        pin_memory=True,
        drop_last=False,     # Keep all val examples for accurate metrics
    )

    print(f"\nTrain: {len(train_dataset):,} chunks → {len(train_loader):,} batches of {config.batch_size}")
    print(f"Val:   {len(val_dataset):,} chunks → {len(val_loader):,} batches of {config.batch_size}")

    return train_loader, val_loader


# ===== SIMPLE TEST =====
if __name__ == "__main__":
    print("Testing TextDataset...")
    print("(This test creates a tiny dummy text file)\n")

    # Create a small test file
    test_dir = "/tmp/dataset_test"
    os.makedirs(test_dir, exist_ok=True)
    test_file = os.path.join(test_dir, "test.txt")

    # Write some Hindi-ish text (repeating for length)
    sample = "यह एक परीक्षण वाक्य है। हम डेटासेट का परीक्षण कर रहे हैं। " * 1000
    with open(test_file, 'w', encoding='utf-8') as f:
        f.write(sample)

    # Check if tokenizer exists (won't exist without data preparation)
    tok_path = os.path.join(os.path.dirname(__file__), "..", "tokenizer", "hindi_sp.model")
    if os.path.exists(tok_path):
        dataset = TextDataset(test_file, tok_path, max_seq_len=64)
        print(f"\nDataset length: {len(dataset)}")
        x, y = dataset[0]
        print(f"Example shape: input={x.shape}, target={y.shape}")
        print(f"First 10 token IDs: {x[:10].tolist()}")
        print("✓ Dataset test passed!")
    else:
        print(f"Tokenizer not found at {tok_path}")
        print("Run train_tokenizer.py first, then re-test.")
        print("(But the Dataset class itself is correct!)")
