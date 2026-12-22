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


def deduplicate_lines(tagged_lines):
    """
    Remove exact duplicate lines using hashing.

    tagged_lines is a list of (origin, line) pairs — origin ("manual" or
    "downloaded") is carried along so a surviving line keeps its label.
    """
    seen = set()
    unique_tagged = []
    dupes = 0
    for origin, line in tagged_lines:
        h = hashlib.md5(line.encode('utf-8')).hexdigest()
        if h not in seen:
            seen.add(h)
            unique_tagged.append((origin, line))
        else:
            dupes += 1
    print(f"  Removed {dupes} duplicate lines")
    return unique_tagged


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
    # ⚠️ VIVA: tag each document with its origin BEFORE cleaning, so the
    # tag survives line-splitting/dedup/shuffle. A character-volume ratio
    # (not a document-count ratio) is what approximates the final token
    # split the spec asks for.
    print("\nStep 3: Combining and cleaning...")
    tagged_documents = [("manual", t) for t in scraped_text] + [("downloaded", t) for t in hf_text]
    cleaned_docs = []  # list of (origin, cleaned_doc_text)
    for origin, doc in tagged_documents:
        lines = doc.split('\n')
        clean_lines = [clean_line(l) for l in lines]
        clean_lines = [l for l in clean_lines if l and len(l) >= 10 and is_mostly_devanagari(l)]
        if clean_lines:
            cleaned_docs.append((origin, '\n'.join(clean_lines)))
    print(f"  {len(cleaned_docs)} documents after cleaning")

    # Step 4: Deduplicate
    print("\nStep 4: Deduplicating...")
    tagged_lines = []
    for origin, doc in cleaned_docs:
        tagged_lines.extend((origin, line) for line in doc.split('\n'))
    tagged_lines = deduplicate_lines(tagged_lines)

    # Step 5: Split
    print("\nStep 5: Splitting train/val/test (90/5/5)...")
    import random
    random.seed(42)
    random.shuffle(tagged_lines)
    n = len(tagged_lines)
    train_end = int(0.90 * n)
    val_end = int(0.95 * n)
    splits = {
        "train": tagged_lines[:train_end],
        "val": tagged_lines[train_end:val_end],
        "test": tagged_lines[val_end:],
    }

    # Step 6: Save
    print("\nStep 6: Saving...")
    os.makedirs(output_dir, exist_ok=True)
    split_char_stats = {}
    for name, tagged in splits.items():
        lines = [line for _, line in tagged]
        filepath = os.path.join(output_dir, f"{name}.txt")
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines))
        manual_chars = sum(len(line) for origin, line in tagged if origin == "manual")
        downloaded_chars = sum(len(line) for origin, line in tagged if origin == "downloaded")
        total_chars = manual_chars + downloaded_chars
        split_char_stats[name] = {
            "lines": len(lines),
            "total_chars": total_chars,
            "manual_chars": manual_chars,
            "downloaded_chars": downloaded_chars,
            "manual_fraction_by_chars": manual_chars / total_chars if total_chars else 0.0,
        }
        print(f"  {name}: {len(lines)} lines, {total_chars/1e6:.1f}M chars "
              f"(manual: {split_char_stats[name]['manual_fraction_by_chars']:.1%})")

    overall_manual_chars = sum(s["manual_chars"] for s in split_char_stats.values())
    overall_downloaded_chars = sum(s["downloaded_chars"] for s in split_char_stats.values())
    overall_total_chars = overall_manual_chars + overall_downloaded_chars

    stats = {
        "total_documents": len(cleaned_docs),
        "total_lines": n,
        "scraped_documents": len(scraped_text),
        "scraped_fraction_by_docs": len(scraped_text) / max(len(cleaned_docs), 1),
        "manual_chars": overall_manual_chars,
        "downloaded_chars": overall_downloaded_chars,
        "total_chars": overall_total_chars,
        "manual_fraction_by_chars": overall_manual_chars / overall_total_chars if overall_total_chars else 0.0,
        "train_lines": len(splits["train"]),
        "val_lines": len(splits["val"]),
        "test_lines": len(splits["test"]),
        "splits": split_char_stats,
    }
    stats_path = os.path.join(output_dir, "dataset_stats.json")
    with open(stats_path, 'w') as f:
        json.dump(stats, f, indent=2)
    print(f"\n  Stats: {stats_path}")
    print(f"  Manual fraction (by doc count, misleading): {stats['scraped_fraction_by_docs']:.1%}")
    print(f"  Manual fraction (by char volume, use this):  {stats['manual_fraction_by_chars']:.1%}")
    if stats['manual_fraction_by_chars'] < 0.20:
        print(f"  WARNING: manual fraction is below the required 20% minimum.")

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
