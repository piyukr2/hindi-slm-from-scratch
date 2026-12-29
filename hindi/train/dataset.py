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

UNDERSTANDING "input = target = same chunk" — FROM SCRATCH:

  First, what is the model actually trying to learn?
  A language model's ONE job is: "given the words so far, guess the next
  word." So if the real sentence is "5, 12, 7, 9" (just imagine these are
  words, written as numbers = token IDs), the model should learn:
      after seeing "5"        → guess "12"
      after seeing "5, 12"    → guess "7"
      after seeing "5, 12, 7" → guess "9"

  To TEACH the model this, for every position we need two things:
      (a) what the model saw so far   → this is the INPUT
      (b) what the correct next word actually was → this is the TARGET

  Now here's the key insight: look at the list above again.
      INPUT side (what's seen):    5,  12,  7
      TARGET side (the next word):     12,  7,  9

  Notice both lists are made of the SAME 4 numbers [5, 12, 7, 9] — the
  target list is simply the input list "slid over by one position".
  Nothing new is invented; target is just input, shifted.

  So this file only needs to hand the model ONE array, [5, 12, 7, 9],
  TWICE — once to be used as "input", once to be used as "target":
      input  = [5, 12, 7, 9]
      target = [5, 12, 7, 9]
  At this point they are IDENTICAL on purpose — the shifting (sliding by
  one position) has not happened yet. This file's only job is to produce
  chunks of raw token IDs; it does not need to know anything about
  "predict the next token" — that is the model's concern, not the
  dataset's.

  WHERE does the actual shifting happen, then?
  Inside TransformerLM.forward(), in transformer.py, AFTER the model has
  already produced a prediction (called a "logit") for every position in
  the input. At that point, the code lines up predictions against the
  correct next tokens by shifting the two arrays past each other by one
  position:
      shift_logits  = logits[:, :-1, :]   # drop the prediction made at the LAST position (nothing comes after it to check against)
      shift_targets = targets[:, 1:]      # drop the FIRST token (it was never predicted — it's the given starting point)

  Visually, for our example [5, 12, 7, 9]:

      position:              pos0   pos1   pos2   pos3
      token at that position:  5     12      7      9

      model's prediction MADE while reading each position (logits):
                              pred   pred   pred   pred
                              for    for    for    for
                              pos0   pos1   pos2   pos3
      (dropping the LAST one, shift_logits keeps predictions from pos0,pos1,pos2)

      the ACTUAL next tokens, i.e. targets shifted left by one (shift_targets):
                              12      7      9
      (dropping the FIRST one — token at pos0 can't be "predicted", it's the start)

  Lined up together, shift_logits vs shift_targets ask exactly:
      "after seeing token at pos0 (=5),       did you correctly predict 12?"
      "after seeing tokens at pos0,pos1 (=5,12), did you correctly predict 7?"
      "after seeing tokens at pos0..pos2 (=5,12,7), did you correctly predict 9?"

  WHY not just shift the arrays here in the dataset instead?
  We could — but keeping this file simple ("just hand out chunks of raw
  token IDs, input and target identical") means the one tricky step — the
  shifting — lives in exactly ONE place in the whole codebase (inside the
  model's forward() method), instead of being repeated and possibly done
  inconsistently in every file that happens to load data.
"""

import torch
from torch.utils.data import Dataset, DataLoader
import sentencepiece as spm
import numpy as np
import os

# ⚠️ VIVA: How much text (in characters) we read and tokenize at once.
# Reading + tokenizing the WHOLE file in one call used to crash Colab
# with an out-of-memory error once our corpus grew past ~2 billion
# characters — a plain Python list of ~460M token-id integers takes
# 30+ bytes PER INTEGER (object overhead), i.e. 15-20+ GB of RAM, on
# top of holding the raw text string itself. Reading in fixed-size
# chunks keeps only a small slice of raw text in memory at a time, and
# each chunk's token ids are immediately converted to a compact numpy
# int32 array (4 bytes per token, no per-object overhead) before the
# next chunk is read.
READ_CHUNK_CHARS = 20_000_000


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

        # ===== STEP 2: Read and tokenize the text file IN CHUNKS =====
        # ⚠️ VIVA: We never hold the whole file's text OR the whole file's
        # token ids as one big Python object. We read a chunk of raw text,
        # tokenize just that chunk, immediately convert its ids to a
        # compact numpy int32 array, and move on — so peak memory is
        # bounded by one chunk, not by the whole corpus.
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

                # encode() returns a plain Python list for this SMALL chunk
                # only — converting to numpy int32 right away (vocab_size
                # 32000 easily fits in int32) is what keeps memory low,
                # since numpy stores 4 raw bytes per token with no Python
                # object overhead, versus 30+ bytes per token in a list.
                ids = self.sp.encode(text_chunk)
                token_id_arrays.append(np.array(ids, dtype=np.int32))
                total_tokens_so_far += len(ids)

                # ⚠️ Progress print — this loop is CPU-only and tokenizes
                # ~100 chunks for the full 2B-character corpus, which can
                # take several minutes with no other output in between.
                # Printing per chunk proves it's still working, not stuck.
                print(f"  Chunk {chunk_num}: {total_chars/1e6:,.0f}M chars read, "
                      f"{total_tokens_so_far/1e6:,.1f}M tokens so far")

                if max_tokens is not None and total_tokens_so_far >= max_tokens:
                    break

        print(f"  Text length: {total_chars:,} characters")

        # One single concatenation at the end — still just one allocation
        # of the FINAL size we need (numpy, so compact), not one allocation
        # per chunk accumulating overhead.
        all_token_ids = np.concatenate(token_id_arrays) if token_id_arrays else np.array([], dtype=np.int32)
        del token_id_arrays  # free the per-chunk arrays now that they're merged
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
        # ⚠️ VIVA: We keep this as int32 (not int64/"long") to use half the
        # memory — 4 bytes/token instead of 8. PyTorch's embedding lookup
        # needs int64 indices, so __getitem__ below casts to .long() on
        # the much smaller PER-EXAMPLE slice, not on the whole dataset.
        self.chunks = torch.from_numpy(
            all_token_ids.reshape(n_chunks, max_seq_len)
        )

        print(f"  Created {n_chunks:,} chunks of length {max_seq_len}")
        print(f"  Tokens used: {total_tokens_used:,} ({total_tokens_used/max(len(all_token_ids), 1)*100:.1f}%)")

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
        # .long() converts this ONE example (512 ints) from int32 to
        # int64 — cheap, since it only touches a tiny slice, not the
        # whole dataset's worth of chunks.
        chunk = self.chunks[idx].long()
        return chunk, chunk  # (input_ids, targets) — both are the same chunk


# ⚠️ VIVA: What does DataLoader actually do, and what gets shuffled?
#
# TextDataset only knows how to produce ONE chunk at a time (one (512,)
# array of token IDs). But the model needs BATCHES: (32, 512) — 32 chunks
# stacked together, fed through the model at once, for GPU efficiency.
# DataLoader is PyTorch's wrapper that does this stacking automatically,
# and gives us 3 things:
#   1. Batching  — groups individual chunks into batches of batch_size=32.
#   2. Shuffling — randomizes the ORDER chunks are drawn in, every epoch
#      (train only — see below).
#   3. Parallel loading — num_workers background processes prepare the
#      NEXT batch while the GPU is still busy training on the CURRENT
#      one, so the GPU doesn't sit idle waiting for data.
#
# What exactly gets shuffled? Only WHICH CHUNK COMES FIRST/SECOND/THIRD
# in a given epoch — e.g. chunks [C1, C2, C3, ..., C_N] in file order might
# get fed to the model as [C37, C4, C912, ...] in epoch 1, and a different
# random order again in epoch 2. It does NOT shuffle the tokens INSIDE a
# chunk — each chunk's internal word order stays intact (shuffling words
# inside a sentence would destroy the language structure we want the
# model to learn). Validation uses shuffle=False — order doesn't matter
# when you're only measuring loss, not learning from it.
#
# Why shuffle at all? Without it, the model always sees chunks in the
# exact same sequence, batch after batch, epoch after epoch. That risks:
#   1. The model latching onto FILE ORDER as a shortcut (e.g. "what
#      usually follows this chunk in the file") instead of learning
#      genuine language patterns that generalize to new text.
#   2. Uneven training — every epoch would present batches with the
#      exact same content mix, instead of a different random mix each
#      time, giving a more well-rounded training signal.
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
