"""
WHAT: Trains a SentencePiece tokenizer on Hindi text data.
WHY: We need to convert Hindi text into integer token IDs for the model.
     SentencePiece learns subword units (BPE) from our corpus — common
     words become single tokens, rare words get split into pieces.
HOW: 1. Feed our training text to SentencePiece
     2. It learns a vocabulary of subword units
     3. We get a .model file (for encoding/decoding) and .vocab file

The tokenizer is trained FROM SCRATCH on our Hindi data — no pretrained
tokenizer allowed per project rules.
"""

import sentencepiece as spm
import os
import json

# ===== CONFIGURATION =====
# ⚠️ VIVA: Each parameter explained

# Vocabulary size: how many unique tokens the model knows
# 32000 is standard for monolingual models (GPT-2 used 50257 for English)
# Bigger vocab = shorter sequences but larger embedding matrix
# Smaller vocab = longer sequences but smaller embeddings
# 32000 is a good balance for a single language
VOCAB_SIZE = 32000

# Model type: "bpe" = Byte Pair Encoding
# BPE merges the most frequent character pairs iteratively
# Alternative: "unigram" (assigns probabilities to subwords, prunes)
# BPE is simpler to understand and explain in viva
MODEL_TYPE = "bpe"

# Character coverage: what fraction of characters must be covered
# 0.9995 means keep 99.95% of character types from training data
# The remaining 0.05% (super rare chars) get mapped to <unk>
# For Devanagari this is fine — it filters out stray symbols
CHARACTER_COVERAGE = 0.9995

# Special tokens that have reserved IDs
# ⚠️ VIVA: These are essential for the language model:
# <pad> (id=0): padding token for batching sequences of different lengths
# <unk> (id=1): unknown token for characters not in vocabulary
# <bos> (id=2): beginning of sequence marker
# <eos> (id=3): end of sequence marker
PAD_ID = 0
UNK_ID = 1
BOS_ID = 2
EOS_ID = 3


def train_tokenizer(input_file, model_prefix, vocab_size=VOCAB_SIZE):
    """
    Train a SentencePiece BPE tokenizer.

    Args:
        input_file: path to training text (one document per line or plain text)
        model_prefix: output prefix — creates {prefix}.model and {prefix}.vocab
        vocab_size: number of tokens in the vocabulary
    """
    print(f"Training SentencePiece tokenizer...")
    print(f"  Input: {input_file}")
    print(f"  Vocab size: {vocab_size}")
    print(f"  Model type: {MODEL_TYPE}")

    # ⚠️ VIVA: This single call does all the work.
    # SentencePiece reads the text file, counts character pairs,
    # and iteratively merges the most frequent pairs until
    # the vocabulary reaches vocab_size.
    spm.SentencePieceTrainer.train(
        input=input_file,
        model_prefix=model_prefix,
        vocab_size=vocab_size,
        model_type=MODEL_TYPE,
        character_coverage=CHARACTER_COVERAGE,
        pad_id=PAD_ID,
        unk_id=UNK_ID,
        bos_id=BOS_ID,
        eos_id=EOS_ID,
        # ⚠️ VIVA: input_sentence_size limits how many lines to sample
        # for training. We use 5M lines max to keep training fast.
        # SentencePiece doesn't need ALL the data — a large sample suffices.
        input_sentence_size=5_000_000,
        shuffle_input_sentence=True,
        # Treat newlines as whitespace (don't create newline tokens)
        # This simplifies the vocabulary
        num_threads=4,
    )

    print(f"  Saved: {model_prefix}.model")
    print(f"  Saved: {model_prefix}.vocab")


def inspect_tokenizer(model_path):
    """
    Load a trained tokenizer and show examples of how it tokenizes text.
    This helps verify it works and is useful for the report.
    """
    # Load the trained model
    sp = spm.SentencePieceProcessor()
    sp.load(model_path)

    print(f"\n=== Tokenizer Inspection ===")
    print(f"Vocabulary size: {sp.get_piece_size()}")
    print(f"Special tokens:")
    print(f"  PAD (id={PAD_ID}): '{sp.id_to_piece(PAD_ID)}'")
    print(f"  UNK (id={UNK_ID}): '{sp.id_to_piece(UNK_ID)}'")
    print(f"  BOS (id={BOS_ID}): '{sp.id_to_piece(BOS_ID)}'")
    print(f"  EOS (id={EOS_ID}): '{sp.id_to_piece(EOS_ID)}'")

    # Test sentences — these should tokenize into reasonable pieces
    test_sentences = [
        "नमस्ते, मेरा नाम पीयूष है।",
        "भारत एक विविधताओं से भरा देश है।",
        "आज मौसम बहुत अच्छा है।",
        "प्रधानमंत्री ने नई योजना की घोषणा की।",
        "कंप्यूटर विज्ञान एक रोचक विषय है।",
    ]

    print(f"\n--- Tokenization Examples ---")
    for sent in test_sentences:
        # ⚠️ VIVA: encode_as_pieces shows the subword splits
        # This is how the model "sees" the text
        pieces = sp.encode_as_pieces(sent)
        ids = sp.encode_as_ids(sent)
        print(f"\nText:   {sent}")
        print(f"Pieces: {pieces}")
        print(f"IDs:    {ids}")
        print(f"Tokens: {len(ids)}")

    # Compute fertility: average tokens per word
    # ⚠️ VIVA: Fertility = total_tokens / total_words
    # Lower fertility = more efficient tokenization
    # Hindi fertility should be ~1.2-1.5 for a good tokenizer
    print(f"\n--- Fertility (tokens per word) ---")
    total_words = 0
    total_tokens = 0
    for sent in test_sentences:
        words = sent.split()
        tokens = sp.encode_as_ids(sent)
        total_words += len(words)
        total_tokens += len(tokens)
    fertility = total_tokens / total_words
    print(f"Average fertility: {fertility:.2f} tokens/word")

    # Show some vocabulary samples
    print(f"\n--- Vocabulary Samples ---")
    print("First 20 tokens (after special):")
    for i in range(4, 24):
        print(f"  id={i}: '{sp.id_to_piece(i)}'")

    print("\nTokens 1000-1010:")
    for i in range(1000, 1010):
        if i < sp.get_piece_size():
            print(f"  id={i}: '{sp.id_to_piece(i)}'")

    return sp


def compute_vocab_stats(model_path, test_file=None):
    """
    Compute vocabulary statistics for the report.
    """
    sp = spm.SentencePieceProcessor()
    sp.load(model_path)

    stats = {
        "vocab_size": sp.get_piece_size(),
        "model_type": MODEL_TYPE,
        "character_coverage": CHARACTER_COVERAGE,
    }

    if test_file and os.path.exists(test_file):
        print(f"\nComputing stats on {test_file}...")
        with open(test_file, 'r', encoding='utf-8') as f:
            text = f.read()

        # Tokenize the entire test set
        lines = text.strip().split('\n')
        total_tokens = 0
        total_chars = 0
        unk_count = 0

        for line in lines:
            ids = sp.encode_as_ids(line)
            total_tokens += len(ids)
            total_chars += len(line)
            unk_count += ids.count(UNK_ID)

        # ⚠️ VIVA: Average chars per token tells you how "compressed"
        # the tokenization is. For Devanagari, expect ~2-4 chars/token.
        stats["avg_chars_per_token"] = total_chars / max(total_tokens, 1)
        # ⚠️ VIVA: Unknown rate should be very low (<0.1%).
        # High unknown rate = vocabulary doesn't cover the language well.
        stats["unknown_rate"] = unk_count / max(total_tokens, 1)
        stats["total_test_tokens"] = total_tokens
        stats["total_test_chars"] = total_chars

        print(f"  Avg chars/token: {stats['avg_chars_per_token']:.2f}")
        print(f"  Unknown rate: {stats['unknown_rate']:.4%}")
        print(f"  Total tokens: {total_tokens}")

    return stats


if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(os.path.dirname(script_dir), "data")

    train_file = os.path.join(data_dir, "train.txt")
    model_prefix = os.path.join(script_dir, "hindi_sp")

    # Step 1: Train the tokenizer
    if os.path.exists(train_file):
        train_tokenizer(train_file, model_prefix)
    else:
        print(f"ERROR: {train_file} not found!")
        print("Run prepare_data.py first to create train.txt")
        exit(1)

    # Step 2: Inspect the tokenizer
    model_path = f"{model_prefix}.model"
    sp = inspect_tokenizer(model_path)

    # Step 3: Compute stats
    test_file = os.path.join(data_dir, "test.txt")
    stats = compute_vocab_stats(model_path, test_file)

    # Save stats
    stats_path = os.path.join(script_dir, "tokenizer_stats.json")
    with open(stats_path, 'w') as f:
        json.dump(stats, f, indent=2)
    print(f"\nStats saved to {stats_path}")
