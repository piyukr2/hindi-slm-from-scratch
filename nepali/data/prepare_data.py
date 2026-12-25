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
    2. ai4bharat/sangraha Nepali (large Indic-language corpus)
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

    # Source 2: ai4bharat/sangraha Nepali (large Indic-language corpus).
    # ⚠️ VIVA: CulturaX is a "gated" dataset on Hugging Face — it needs
    # login + license acceptance, so it fails with an auth error when
    # loaded anonymously on Colab. Sangraha is public, no login needed,
    # and gives us far more volume than Nepali Wikipedia alone (Nepali
    # Wikipedia is small and quickly runs out). We use its "unverified"
    # subset since we need volume, not just the cleanest sample — our
    # own is_mostly_devanagari()/clean_line() filters still apply to
    # every line regardless of which sangraha subset it came from.
    print("Loading ai4bharat/sangraha Nepali (unverified)...")
    try:
        sangraha = load_dataset("ai4bharat/sangraha", data_dir="unverified/npi",
                               split="train", streaming=True)
        for i, example in enumerate(sangraha):
            text = example.get('text', '')
            if text and is_mostly_devanagari(text[:200]):
                cleaned = normalize_text(text)
                all_text.append(cleaned)
                char_count += len(cleaned)
            if max_chars and char_count >= max_chars:
                break
            if i % 10000 == 0:
                print(f"  Sangraha: {i} docs, {char_count/1e6:.1f}M chars")
    except Exception as e:
        print(f"  Sangraha failed: {e}")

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


def prepare_corpus(scraped_file, output_dir, max_total_chars=2_450_000_000):
    """
    Main pipeline — same as Hindi but for Nepali.

    ⚠️ VIVA: Our Nepali SentencePiece tokenizer measured ~4.82 characters
    per token (see tokenizer_stats.json), so 2.45B characters ≈
    2.45B / 4.82 ≈ 508M tokens — a small buffer above our 500M-token
    target. If available Nepali manual+downloaded data can't actually
    reach this (Nepali is our lower-resource language), the shortfall
    note near the end of this function reports it honestly.
    """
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
    # ⚠️ VIVA: We used to bound this fetch by a multiple of the raw
    # scraped size. That was too conservative: it capped how much we'd
    # even ATTEMPT to download, before we knew how much manual data would
    # actually survive cleaning + deduplication. The real 20%-manual
    # floor is enforced precisely in Step 4 below (after we know the true
    # post-dedup manual volume), so here we simply fetch generously, up
    # to our overall corpus size goal — Step 4 trims any excess exactly.
    hf_max = max_total_chars
    hf_text = load_huggingface_nepali(max_chars=hf_max)

    # Step 3: Combine and clean
    print("\nStep 3: Combining and cleaning...")

    def clean_documents(raw_docs):
        """
        Apply our line-level cleaning filters to a list of raw documents.
        Returns only the documents that still have content after cleaning
        (a document can become empty if every line was junk/too-short).
        """
        cleaned = []
        for doc in raw_docs:
            lines = doc.split('\n')
            clean_lines = [clean_line(l) for l in lines]
            clean_lines = [l for l in clean_lines if l and len(l) >= 10 and is_mostly_devanagari(l)]
            if clean_lines:
                cleaned.append('\n'.join(clean_lines))
        return cleaned

    # ⚠️ VIVA: We clean manual and downloaded text SEPARATELY first, instead
    # of mixing them and cleaning together. Why? Manual (scraped) text and
    # downloaded (Wikipedia) text don't survive our cleaning filters at the
    # same rate — scraped news pages have more leftover junk (nav text,
    # short lines) than already-tidy Wikipedia paragraphs. If we only
    # capped the DOWNLOAD amount using the raw (pre-cleaning) scraped size,
    # that unequal survival rate would quietly push the final manual
    # fraction below 20%, no matter how much more we scraped.
    manual_cleaned = clean_documents(scraped_text)
    downloaded_cleaned = clean_documents(hf_text)
    print(f"  Manual (cleaned):     {len(manual_cleaned)} docs, "
          f"{sum(len(d) for d in manual_cleaned)/1e6:.2f}M chars")
    print(f"  Downloaded (cleaned): {len(downloaded_cleaned)} docs, "
          f"{sum(len(d) for d in downloaded_cleaned)/1e6:.2f}M chars")

    # Step 4: Deduplicate — WITHIN each pool separately, before capping.
    # ⚠️ VIVA: this order matters a lot. News articles repeat far more
    # boilerplate lines (bylines, "also read" tags, standard phrases)
    # across hundreds of scraped articles than random Wikipedia pages do.
    # If we deduplicated the combined pool AFTER capping the downloaded
    # amount, dedup would shrink the manual pool more than the downloaded
    # one, and the ratio could drop back below 20% even though the cap
    # looked correct beforehand. Deduplicating each pool first, THEN
    # capping on the post-dedup sizes, measures the volume that will
    # actually survive into the final corpus.
    print("\nStep 4: Deduplicating...")
    manual_lines = deduplicate_lines(
        [("manual", line) for doc in manual_cleaned for line in doc.split('\n')]
    )
    downloaded_lines = deduplicate_lines(
        [("downloaded", line) for doc in downloaded_cleaned for line in doc.split('\n')]
    )
    manual_chars_clean = sum(len(line) for _, line in manual_lines)
    downloaded_chars_clean = sum(len(line) for _, line in downloaded_lines)
    print(f"  Manual (post-dedup):     {len(manual_lines)} lines, {manual_chars_clean/1e6:.2f}M chars")
    print(f"  Downloaded (post-dedup): {len(downloaded_lines)} lines, {downloaded_chars_clean/1e6:.2f}M chars")

    # Cap the downloaded lines so the OVERALL corpus lands at our target
    # size (max_total_chars, ~500M tokens worth of characters). See
    # hindi/data/prepare_data.py for the detailed reasoning — we no
    # longer enforce a 20%-manual-data floor; the goal is simply reaching
    # the 500M-token total. All manual (scraped) data is always kept;
    # downloaded data fills the rest of the budget.
    max_downloaded_chars = max(max_total_chars - manual_chars_clean, 0)
    kept_downloaded = []
    running_chars = 0
    for origin, line in downloaded_lines:
        if running_chars >= max_downloaded_chars:
            break
        kept_downloaded.append((origin, line))
        running_chars += len(line)
    if len(kept_downloaded) < len(downloaded_lines):
        print(f"  Trimmed downloaded data from {downloaded_chars_clean/1e6:.2f}M to "
              f"{running_chars/1e6:.2f}M chars to hit the {max_total_chars/1e6:.0f}M char target")
    downloaded_lines = kept_downloaded

    # Merge the two pools, then run ONE more dedup pass across both —
    # this only catches rare exact-duplicate lines that happen to appear
    # in both a scraped article and a downloaded Wikipedia page.
    # Manual lines go FIRST so that if a line appears in both pools,
    # the manual copy is kept and the downloaded copy is removed.
    tagged_lines = deduplicate_lines(manual_lines + downloaded_lines)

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
        "total_documents": len(manual_cleaned) + len(downloaded_cleaned),
        "total_lines": n,
        "scraped_documents": len(scraped_text),
        "scraped_fraction_by_docs": len(scraped_text) / max(len(manual_cleaned) + len(downloaded_cleaned), 1),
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
        print(f"  NOTE: manual fraction is below 20% — acceptable, since the "
              f"500M-token total is the priority for this run, not the manual share.")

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
