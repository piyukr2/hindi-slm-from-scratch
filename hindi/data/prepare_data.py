"""
WHAT: Downloads public Hindi datasets and combines them with scraped data
      into a single clean corpus, then splits into train/val/test.
WHY: We need ~500M tokens total. Public datasets provide the bulk (~80%),
     scraped data provides the required ≥20% manual collection.
HOW: 1. Download from Hugging Face (ai4bharat/sangraha, Wikipedia)
     2. Load our scraped data
     3. Clean everything uniformly
     4. Deduplicate
     5. Split into train (90%), val (5%), test (5%)
     6. Save as plain text files

Run this on Google Colab after uploading hindi_scraped.txt to your Drive.
"""

import os
import re
import json
import hashlib
from collections import Counter

# ⚠️ VIVA: Unicode normalization ensures that visually identical characters
# (which can be encoded differently) become the same bytes.
# Example: "क" can be stored as one codepoint or as "क" + combining mark.
import unicodedata

DEVANAGARI_RANGE = r'[\u0900-\u097F]'


def is_mostly_hindi(text, threshold=0.5):
    """Check if text is at least 50% Devanagari characters."""
    if len(text.strip()) == 0:
        return False
    non_space = text.replace(" ", "")
    if len(non_space) == 0:
        return False
    devanagari_count = len(re.findall(DEVANAGARI_RANGE, non_space))
    return (devanagari_count / len(non_space)) >= threshold


def normalize_text(text):
    """
    Normalize Unicode and clean whitespace.

    ⚠️ VIVA: NFC normalization = "Canonical Decomposition, then Canonical Composition"
    It ensures characters like "ऑ" are stored consistently.
    Without this, the same visual character might tokenize differently.
    """
    # NFC normalization
    text = unicodedata.normalize('NFC', text)
    # Replace multiple spaces with single space
    text = re.sub(r' +', ' ', text)
    # Replace multiple newlines with double newline (paragraph break)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


def clean_line(line):
    """Clean a single line of text."""
    line = line.strip()
    # Remove URLs
    line = re.sub(r'https?://\S+', '', line)
    line = re.sub(r'www\.\S+', '', line)
    # Remove HTML entities that survived
    line = re.sub(r'&[a-zA-Z]+;', '', line)
    # Remove excessive punctuation (more than 3 in a row)
    line = re.sub(r'([।!?.]){4,}', r'\1\1\1', line)
    return line.strip()


def deduplicate_lines(lines):
    """
    Remove exact duplicate lines.

    ⚠️ VIVA: We use a set of hashes instead of a set of strings
    to save memory. MD5 of each line = 16 bytes vs potentially
    hundreds of bytes for the line itself.
    """
    seen_hashes = set()
    unique_lines = []
    duplicates_removed = 0

    for line in lines:
        # Hash the line to check for duplicates
        line_hash = hashlib.md5(line.encode('utf-8')).hexdigest()
        if line_hash not in seen_hashes:
            seen_hashes.add(line_hash)
            unique_lines.append(line)
        else:
            duplicates_removed += 1

    print(f"  Removed {duplicates_removed} duplicate lines")
    return unique_lines


def load_huggingface_hindi(max_chars=None):
    """
    Load Hindi text from Hugging Face datasets.
    Uses the 'datasets' library (pip install datasets).

    We use ai4bharat/sangraha which is a large cleaned Hindi corpus,
    and Hindi Wikipedia for high-quality encyclopedic text.
    """
    from datasets import load_dataset

    all_text = []
    char_count = 0

    # Source 1: Hindi Wikipedia
    print("Loading Hindi Wikipedia...")
    try:
        wiki = load_dataset("wikimedia/wikipedia", "20231101.hi",
                           split="train", streaming=True)
        for i, example in enumerate(wiki):
            text = example.get('text', '')
            if text and is_mostly_hindi(text[:200]):
                cleaned = normalize_text(text)
                all_text.append(cleaned)
                char_count += len(cleaned)

            if max_chars and char_count >= max_chars:
                break
            if i % 10000 == 0:
                print(f"  Wiki: {i} articles, {char_count/1e6:.1f}M chars")
    except Exception as e:
        print(f"  Wikipedia loading failed: {e}")

    # Source 2: CulturaX Hindi (large web corpus)
    print("Loading CulturaX Hindi...")
    try:
        culturax = load_dataset("uonlp/CulturaX", "hi",
                               split="train", streaming=True)
        for i, example in enumerate(culturax):
            text = example.get('text', '')
            if text and is_mostly_hindi(text[:200]):
                cleaned = normalize_text(text)
                all_text.append(cleaned)
                char_count += len(cleaned)

            if max_chars and char_count >= max_chars:
                break
            if i % 50000 == 0:
                print(f"  CulturaX: {i} docs, {char_count/1e6:.1f}M chars")
    except Exception as e:
        print(f"  CulturaX loading failed: {e}")
        # Fallback: try OSCAR
        print("  Trying OSCAR as fallback...")
        try:
            oscar = load_dataset("oscar-corpus/OSCAR-2301", "hi",
                                split="train", streaming=True,
                                trust_remote_code=True)
            for i, example in enumerate(oscar):
                text = example.get('text', '')
                if text and is_mostly_hindi(text[:200]):
                    cleaned = normalize_text(text)
                    all_text.append(cleaned)
                    char_count += len(cleaned)

                if max_chars and char_count >= max_chars:
                    break
                if i % 50000 == 0:
                    print(f"  OSCAR: {i} docs, {char_count/1e6:.1f}M chars")
        except Exception as e2:
            print(f"  OSCAR also failed: {e2}")

    print(f"Total from HuggingFace: {len(all_text)} documents, {char_count/1e6:.1f}M chars")
    return all_text


def prepare_corpus(scraped_file, output_dir, max_total_chars=2_000_000_000):
    """
    Main pipeline: load data, clean, deduplicate, split, save.

    ⚠️ VIVA: We target ~2 billion characters because with SentencePiece
    tokenization, roughly 1 character ≈ 0.3-0.5 tokens for Devanagari.
    So 2B chars ≈ 600M-1000M tokens, giving us our ~500M target.
    """
    print("=== Hindi Data Preparation Pipeline ===\n")

    # Step 1: Load scraped data
    print("Step 1: Loading scraped data...")
    scraped_text = []
    if os.path.exists(scraped_file):
        with open(scraped_file, 'r', encoding='utf-8') as f:
            scraped_text = [line for line in f.read().split('\n\n') if line.strip()]
        print(f"  Loaded {len(scraped_text)} scraped documents")
    else:
        print(f"  WARNING: {scraped_file} not found. Run scrape_hindi.py first!")

    # Step 2: Load public datasets
    print("\nStep 2: Loading public datasets from Hugging Face...")
    # Calculate how much we need from HF based on scraped amount
    scraped_chars = sum(len(t) for t in scraped_text)
    # We want scraped to be ≥20%, so HF can be at most 80%
    # max HF chars = scraped_chars * 4 (since 20% scraped means 80% downloaded)
    hf_max = min(max_total_chars - scraped_chars, scraped_chars * 4)
    if hf_max < 0:
        hf_max = max_total_chars
    hf_text = load_huggingface_hindi(max_chars=hf_max)

    # Step 3: Combine all text
    print("\nStep 3: Combining and cleaning...")
    all_documents = scraped_text + hf_text

    # Clean each document
    cleaned_docs = []
    for doc in all_documents:
        lines = doc.split('\n')
        clean_lines = [clean_line(l) for l in lines]
        clean_lines = [l for l in clean_lines if l and len(l) >= 10 and is_mostly_hindi(l)]
        if clean_lines:
            cleaned_docs.append('\n'.join(clean_lines))

    print(f"  {len(cleaned_docs)} documents after cleaning")

    # Step 4: Deduplicate
    print("\nStep 4: Deduplicating...")
    # Flatten to lines, deduplicate, then rejoin
    all_lines = []
    for doc in cleaned_docs:
        all_lines.extend(doc.split('\n'))
    all_lines = deduplicate_lines(all_lines)

    # Step 5: Split into train/val/test
    # ⚠️ VIVA: We shuffle with a fixed seed for reproducibility.
    # Anyone running this code gets the same split.
    print("\nStep 5: Splitting into train/val/test...")
    import random
    random.seed(42)
    random.shuffle(all_lines)

    n = len(all_lines)
    # ⚠️ VIVA: 90/5/5 split is standard for language modeling.
    # Val set = tune hyperparameters. Test set = final evaluation only.
    train_end = int(0.90 * n)
    val_end = int(0.95 * n)

    train_lines = all_lines[:train_end]
    val_lines = all_lines[train_end:val_end]
    test_lines = all_lines[val_end:]

    # Step 6: Save
    print("\nStep 6: Saving splits...")
    os.makedirs(output_dir, exist_ok=True)

    for name, lines in [("train", train_lines), ("val", val_lines), ("test", test_lines)]:
        filepath = os.path.join(output_dir, f"{name}.txt")
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines))
        total_chars = sum(len(l) for l in lines)
        print(f"  {name}: {len(lines)} lines, {total_chars/1e6:.1f}M chars")

    # Step 7: Save statistics
    stats = {
        "total_documents": len(cleaned_docs),
        "total_lines": n,
        "scraped_documents": len(scraped_text),
        "scraped_fraction": len(scraped_text) / max(len(cleaned_docs), 1),
        "train_lines": len(train_lines),
        "val_lines": len(val_lines),
        "test_lines": len(test_lines),
        "total_chars": sum(len(l) for l in all_lines),
    }
    stats_path = os.path.join(output_dir, "dataset_stats.json")
    with open(stats_path, 'w') as f:
        json.dump(stats, f, indent=2)
    print(f"\n  Stats saved to {stats_path}")
    print(f"  Scraped fraction: {stats['scraped_fraction']:.1%}")

    return stats


if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    scraped_file = os.path.join(script_dir, "hindi_scraped.txt")
    output_dir = script_dir  # Save train/val/test.txt alongside

    prepare_corpus(scraped_file, output_dir)
