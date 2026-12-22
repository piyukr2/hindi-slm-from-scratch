"""
WHAT: Downloads public Nepali datasets and combines them with scraped data
      into a single clean corpus, then splits into train/val/test.
WHY: Same pipeline as Hindi, but for Nepali (our lower-resource language).
     Nepali has less data available, so we may fall short of 500M tokens.
     The project spec says: if you can't reach 500M, report the shortfall.
HOW: Same 6-step pipeline as Hindi's prepare_data.py.
"""

import os
import re
import json
import hashlib
import unicodedata

DEVANAGARI_RANGE = r'[\u0900-\u097F]'


def is_mostly_devanagari(text, threshold=0.5):
    """Check if text is at least 50% Devanagari characters."""
    if len(text.strip()) == 0:
        return False
    non_space = text.replace(" ", "")
    if len(non_space) == 0:
        return False
    devanagari_count = len(re.findall(DEVANAGARI_RANGE, non_space))
    return (devanagari_count / len(non_space)) >= threshold


def normalize_text(text):
    """NFC normalize and clean whitespace."""
    text = unicodedata.normalize('NFC', text)
    text = re.sub(r' +', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


def clean_line(line):
    """Clean a single line."""
    line = line.strip()
    line = re.sub(r'https?://\S+', '', line)
    line = re.sub(r'www\.\S+', '', line)
    line = re.sub(r'&[a-zA-Z]+;', '', line)
    line = re.sub(r'([।!?.]){4,}', r'\1\1\1', line)
    return line.strip()


def deduplicate_lines(lines):
    """Remove exact duplicate lines using hashing."""
    seen = set()
    unique = []
    dupes = 0
    for line in lines:
        h = hashlib.md5(line.encode('utf-8')).hexdigest()
        if h not in seen:
            seen.add(h)
            unique.append(line)
        else:
            dupes += 1
    print(f"  Removed {dupes} duplicate lines")
    return unique


def load_huggingface_nepali(max_chars=None):
    """
    Load Nepali text from Hugging Face.
    Nepali is lower-resource, so we try multiple sources:
    1. Nepali Wikipedia
    2. CulturaX Nepali
    3. cc100 Nepali (fallback)
    """
    from datasets import load_dataset

    all_text = []
    char_count = 0

    # Source 1: Nepali Wikipedia
    print("Loading Nepali Wikipedia...")
    try:
        wiki = load_dataset("wikimedia/wikipedia", "20231101.ne",
                           split="train", streaming=True)
        for i, example in enumerate(wiki):
            text = example.get('text', '')
            if text and is_mostly_devanagari(text[:200]):
                cleaned = normalize_text(text)
                all_text.append(cleaned)
                char_count += len(cleaned)
            if max_chars and char_count >= max_chars:
                break
            if i % 5000 == 0:
                print(f"  Wiki: {i} articles, {char_count/1e6:.1f}M chars")
    except Exception as e:
        print(f"  Wikipedia failed: {e}")

    # Source 2: CulturaX Nepali
    print("Loading CulturaX Nepali...")
    try:
        culturax = load_dataset("uonlp/CulturaX", "ne",
                               split="train", streaming=True)
        for i, example in enumerate(culturax):
            text = example.get('text', '')
            if text and is_mostly_devanagari(text[:200]):
                cleaned = normalize_text(text)
                all_text.append(cleaned)
                char_count += len(cleaned)
            if max_chars and char_count >= max_chars:
                break
            if i % 10000 == 0:
                print(f"  CulturaX: {i} docs, {char_count/1e6:.1f}M chars")
    except Exception as e:
        print(f"  CulturaX failed: {e}")

    # Source 3: cc100 Nepali (fallback)
    if max_chars and char_count < max_chars:
        print("Loading cc100 Nepali...")
        try:
            cc100 = load_dataset("cc100", "ne",
                                split="train", streaming=True)
            for i, example in enumerate(cc100):
                text = example.get('text', '')
                if text and is_mostly_devanagari(text[:200]):
                    cleaned = normalize_text(text)
                    all_text.append(cleaned)
                    char_count += len(cleaned)
                if max_chars and char_count >= max_chars:
                    break
                if i % 10000 == 0:
                    print(f"  cc100: {i} docs, {char_count/1e6:.1f}M chars")
        except Exception as e:
            print(f"  cc100 failed: {e}")

    print(f"Total from HuggingFace: {len(all_text)} docs, {char_count/1e6:.1f}M chars")
    return all_text


def prepare_corpus(scraped_file, output_dir, max_total_chars=2_000_000_000):
    """Main pipeline — same as Hindi but for Nepali."""
    print("=== Nepali Data Preparation Pipeline ===\n")

    # Step 1: Load scraped data
    print("Step 1: Loading scraped data...")
    scraped_text = []
    if os.path.exists(scraped_file):
        with open(scraped_file, 'r', encoding='utf-8') as f:
            scraped_text = [line for line in f.read().split('\n\n') if line.strip()]
        print(f"  Loaded {len(scraped_text)} scraped documents")
    else:
        print(f"  WARNING: {scraped_file} not found. Run scrape_nepali.py first!")

    # Step 2: Load public datasets
    print("\nStep 2: Loading public datasets...")
    scraped_chars = sum(len(t) for t in scraped_text)
    hf_max = min(max_total_chars - scraped_chars, scraped_chars * 4)
    if hf_max < 0:
        hf_max = max_total_chars
    hf_text = load_huggingface_nepali(max_chars=hf_max)

    # Step 3: Combine and clean
    print("\nStep 3: Combining and cleaning...")
    all_documents = scraped_text + hf_text
    cleaned_docs = []
    for doc in all_documents:
        lines = doc.split('\n')
        clean_lines = [clean_line(l) for l in lines]
        clean_lines = [l for l in clean_lines if l and len(l) >= 10 and is_mostly_devanagari(l)]
        if clean_lines:
            cleaned_docs.append('\n'.join(clean_lines))
    print(f"  {len(cleaned_docs)} documents after cleaning")

    # Step 4: Deduplicate
    print("\nStep 4: Deduplicating...")
    all_lines = []
    for doc in cleaned_docs:
        all_lines.extend(doc.split('\n'))
    all_lines = deduplicate_lines(all_lines)

    # Step 5: Split
    print("\nStep 5: Splitting train/val/test (90/5/5)...")
    import random
    random.seed(42)
    random.shuffle(all_lines)
    n = len(all_lines)
    train_end = int(0.90 * n)
    val_end = int(0.95 * n)
    train_lines = all_lines[:train_end]
    val_lines = all_lines[train_end:val_end]
    test_lines = all_lines[val_end:]

    # Step 6: Save
    print("\nStep 6: Saving...")
    os.makedirs(output_dir, exist_ok=True)
    for name, lines in [("train", train_lines), ("val", val_lines), ("test", test_lines)]:
        filepath = os.path.join(output_dir, f"{name}.txt")
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines))
        total_chars = sum(len(l) for l in lines)
        print(f"  {name}: {len(lines)} lines, {total_chars/1e6:.1f}M chars")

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
    print(f"\n  Stats: {stats_path}")
    print(f"  Scraped fraction: {stats['scraped_fraction']:.1%}")

    # ⚠️ VIVA: If Nepali data is less than expected, that's okay.
    # Nepali is a lower-resource language. Report the shortfall honestly.
    if stats['total_chars'] < 500_000_000:
        print(f"\n  NOTE: Total chars ({stats['total_chars']/1e6:.0f}M) may yield")
        print(f"  fewer than 500M tokens. This is expected for lower-resource Nepali.")
        print(f"  Document this shortfall in your report.")

    return stats


if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    scraped_file = os.path.join(script_dir, "nepali_scraped.txt")
    output_dir = script_dir
    prepare_corpus(scraped_file, output_dir)
