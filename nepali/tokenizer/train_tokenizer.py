"""
WHAT: Trains a SentencePiece tokenizer on Nepali text data.
WHY: Nepali needs its OWN tokenizer — project requires completely
     independent pipelines for each language.
HOW: Same approach as Hindi, but trained on Nepali corpus.

⚠️ VIVA: Why can't we share tokenizers between Hindi and Nepali?
Even though both use Devanagari script, the WORDS are different.
A tokenizer trained on Hindi would poorly segment Nepali words
because the subword units were learned from Hindi word frequencies.
"""

import sentencepiece as spm
import os
import json

# Same config as Hindi — see hindi/tokenizer/train_tokenizer.py for
# detailed explanations of each parameter.
VOCAB_SIZE = 32000
MODEL_TYPE = "bpe"
CHARACTER_COVERAGE = 0.9995
PAD_ID = 0
UNK_ID = 1
BOS_ID = 2
EOS_ID = 3


def train_tokenizer(input_file, model_prefix, vocab_size=VOCAB_SIZE):
    """Train SentencePiece BPE tokenizer on Nepali data."""
    print(f"Training Nepali SentencePiece tokenizer...")
    print(f"  Input: {input_file}")
    print(f"  Vocab size: {vocab_size}")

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
        input_sentence_size=5_000_000,
        shuffle_input_sentence=True,
        num_threads=4,
    )
    print(f"  Saved: {model_prefix}.model and {model_prefix}.vocab")


def inspect_tokenizer(model_path):
    """Load and inspect the trained Nepali tokenizer."""
    sp = spm.SentencePieceProcessor()
    sp.load(model_path)

    print(f"\n=== Nepali Tokenizer Inspection ===")
    print(f"Vocabulary size: {sp.get_piece_size()}")

    # Nepali test sentences
    test_sentences = [
        "नमस्ते, मेरो नाम पीयूष हो।",
        "नेपाल एक सुन्दर देश हो।",
        "आज मौसम धेरै राम्रो छ।",
        "काठमाडौंमा नयाँ योजना सुरु भयो।",
        "कम्प्युटर विज्ञान एक रोचक विषय हो।",
    ]

    print(f"\n--- Tokenization Examples ---")
    total_words = 0
    total_tokens = 0
    for sent in test_sentences:
        pieces = sp.encode_as_pieces(sent)
        ids = sp.encode_as_ids(sent)
        print(f"\nText:   {sent}")
        print(f"Pieces: {pieces}")
        print(f"IDs:    {ids}")
        print(f"Tokens: {len(ids)}")
        total_words += len(sent.split())
        total_tokens += len(ids)

    print(f"\nAverage fertility: {total_tokens/total_words:.2f} tokens/word")

    print(f"\n--- Vocabulary Samples ---")
    print("First 20 tokens (after special):")
    for i in range(4, 24):
        print(f"  id={i}: '{sp.id_to_piece(i)}'")

    return sp


def compute_vocab_stats(model_path, test_file=None):
    """Compute tokenizer stats for the report."""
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

        lines = text.strip().split('\n')
        total_tokens = 0
        total_chars = 0
        unk_count = 0

        for line in lines:
            ids = sp.encode_as_ids(line)
            total_tokens += len(ids)
            total_chars += len(line)
            unk_count += ids.count(UNK_ID)

        stats["avg_chars_per_token"] = total_chars / max(total_tokens, 1)
        stats["unknown_rate"] = unk_count / max(total_tokens, 1)
        stats["total_test_tokens"] = total_tokens

        print(f"  Avg chars/token: {stats['avg_chars_per_token']:.2f}")
        print(f"  Unknown rate: {stats['unknown_rate']:.4%}")

    return stats


if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(os.path.dirname(script_dir), "data")

    train_file = os.path.join(data_dir, "train.txt")
    model_prefix = os.path.join(script_dir, "nepali_sp")

    if os.path.exists(train_file):
        train_tokenizer(train_file, model_prefix)
    else:
        print(f"ERROR: {train_file} not found!")
        print("Run prepare_data.py first to create train.txt")
        exit(1)

    model_path = f"{model_prefix}.model"
    sp = inspect_tokenizer(model_path)

    test_file = os.path.join(data_dir, "test.txt")
    stats = compute_vocab_stats(model_path, test_file)

    stats_path = os.path.join(script_dir, "tokenizer_stats.json")
    with open(stats_path, 'w') as f:
        json.dump(stats, f, indent=2)
    print(f"\nStats saved to {stats_path}")
