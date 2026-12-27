"""
WHAT: Generation-quality evaluation — BLEU, chrF/chrF++, ROUGE-L against
      held-out reference continuations, plus diversity diagnostics
      (repetition rate, Distinct-1, Distinct-2), at greedy decoding and
      temperatures 0.5 / 1.0 / 1.5.
WHY:  Perplexity (metrics.py) tells us how well the model predicts the NEXT
      token on average. It does NOT tell us whether a whole generated
      passage reads well or repeats itself. These metrics look at actual
      generated text instead of per-token probabilities.
HOW:  1. Take held-out chunks from test.txt, split each into a short
         PREFIX (the prompt) and the REFERENCE continuation (ground truth).
      2. Feed only the prefix to the model, let it generate a continuation
         of the same length (the HYPOTHESIS).
      3. Score hypothesis vs. reference with BLEU / chrF / ROUGE-L.
      4. Also score the hypotheses alone for diversity/repetition.

⚠️ VIVA: why each metric is/isn't informative for open-ended LM generation
    - BLEU: counts overlapping n-grams with ONE reference. Open-ended
      continuation has many equally valid wordings, so a fluent but
      differently-worded continuation gets unfairly penalized. BLEU is
      more informative here as a rough "did it stay on topic" signal than
      as an absolute quality score.
    - chrF/chrF++: character n-gram overlap instead of word n-grams. More
      forgiving of minor morphological differences (useful for Hindi,
      which inflects a lot), but has the same "only one reference" problem
      as BLEU.
    - ROUGE-L: longest common subsequence overlap. Rewards generations that
      preserve the reference's word ORDER somewhere inside them, which
      suits summarization-style tasks better than free continuation — so
      again treat it as a rough signal, not a verdict.
    - None of these three fully capture "did the model write good Hindi?"
      — that's exactly why the project also asks for diversity diagnostics
      and qualitative notes alongside them.

REQUIRES (install once per Colab session):
    !pip install sacrebleu rouge-score

HOW TO RUN (on Colab):
    import sys; sys.path.insert(0, PROJECT_DIR)
    from hindi.eval.generation_quality import run_generation_quality
    run_generation_quality(PROJECT_DIR)
"""

import os
import sys
import json

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import torch
import sentencepiece as spm
import sacrebleu
from rouge_score import rouge_scorer

from hindi.eval.generate import load_model_from_checkpoint
from hindi.train.dataset import TextDataset


# ============================================================
#  BUILD (PREFIX, REFERENCE) PAIRS FROM HELD-OUT TEST DATA
# ============================================================

def build_reference_pairs(test_file, tokenizer_path, max_seq_len,
                           prefix_tokens=20, continuation_tokens=40, n_examples=20):
    """
    Cut held-out test chunks into (prefix, reference) pairs.

    ⚠️ VIVA: We reuse TextDataset (the same class used for training) so the
    held-out chunks are tokenized identically to how the model was trained
    — no separate, inconsistent preprocessing path.

    Each test chunk of length max_seq_len is split:
        prefix    = chunk[:prefix_tokens]                                — the prompt we feed the model
        reference = chunk[prefix_tokens : prefix_tokens+continuation_tokens] — the "ground truth" continuation

    ⚠️ VIVA: continuation_tokens caps the reference (and therefore the
    generated hypothesis, which is made the SAME length — see
    generate_hypotheses) at a small, fixed length instead of using
    "everything left in the chunk" (which would be ~490 tokens). Why this
    matters: model.generate() has no KV-cache, so it reruns a full forward
    pass at EVERY new token — generation cost grows roughly with the
    SQUARE of the sequence length. 490-token generations, repeated for
    n_examples x 4 temperatures, would take hours on a CPU-only runtime.
    40 tokens is enough text to meaningfully compare with BLEU/chrF/ROUGE-L
    while keeping total runtime to a few minutes.

    Returns a list of dicts: {prefix_ids, prefix_text, reference_ids, reference_text}
    """
    dataset = TextDataset(test_file, tokenizer_path, max_seq_len)
    sp = dataset.sp

    n_examples = min(n_examples, len(dataset))
    pairs = []
    for i in range(n_examples):
        chunk, _ = dataset[i]
        prefix_ids = chunk[:prefix_tokens].tolist()
        reference_ids = chunk[prefix_tokens:prefix_tokens + continuation_tokens].tolist()

        pairs.append({
            "prefix_ids": prefix_ids,
            "prefix_text": sp.decode(prefix_ids),
            "reference_ids": reference_ids,
            "reference_text": sp.decode(reference_ids),
        })

    return pairs, sp


# ============================================================
#  GENERATE HYPOTHESES
# ============================================================

@torch.no_grad()
def generate_hypotheses(model, sp, pairs, device, temperature):
    """
    For every (prefix, reference) pair, generate a continuation of the SAME
    length as the reference (so BLEU/chrF/ROUGE-L compare like-for-like
    lengths) at the given decoding temperature.

    ⚠️ VIVA: temperature=0.0 means greedy decoding (see model.generate()).
    """
    hypotheses = []
    for pair in pairs:
        n_new = len(pair["reference_ids"])
        if n_new == 0:
            hypotheses.append("")
            continue

        input_tensor = torch.tensor([pair["prefix_ids"]], device=device)
        output = model.generate(input_tensor, max_new_tokens=n_new, temperature=temperature)

        # Keep only the NEWLY generated tokens (drop the prefix we fed in)
        generated_ids = output[0, len(pair["prefix_ids"]):].tolist()
        hypotheses.append(sp.decode(generated_ids))

    return hypotheses


# ============================================================
#  BLEU / chrF / chrF++ / ROUGE-L
# ============================================================

def compute_bleu_chrf_rouge(hypotheses, references):
    """
    Corpus-level BLEU-4 and chrF++ (via sacrebleu), plus average
    sentence-level ROUGE-L F1 (via rouge_score).

    ⚠️ VIVA: BLEU/chrF are CORPUS-level (one score for the whole set of
    hypotheses) because that's how they're defined — they pool n-gram
    counts across all sentences before computing the ratio. ROUGE-L here
    is reported as a simple AVERAGE of per-example scores, which is the
    common convention for ROUGE.
    """
    # sacrebleu expects: hypotheses = list[str], references = list[list[str]]
    # (list of reference LISTS, since sacrebleu supports multiple refs/example —
    # we only have one reference per example here).
    bleu = sacrebleu.corpus_bleu(hypotheses, [references])
    chrf = sacrebleu.corpus_chrf(hypotheses, [references])          # chrF
    chrf_pp = sacrebleu.corpus_chrf(hypotheses, [references], word_order=2)  # chrF++

    rouge = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=False)
    rouge_l_scores = [
        rouge.score(ref, hyp)['rougeL'].fmeasure
        for ref, hyp in zip(references, hypotheses)
    ]
    avg_rouge_l = sum(rouge_l_scores) / max(len(rouge_l_scores), 1)

    return {
        "bleu": bleu.score,
        "chrf": chrf.score,
        "chrf_plus_plus": chrf_pp.score,
        "rouge_l": avg_rouge_l * 100,  # report as a 0-100 scale like the others
    }


# ============================================================
#  DIVERSITY DIAGNOSTICS
# ============================================================

def compute_diversity_metrics(hypotheses, repeat_ngram_n=4):
    """
    Compute:
      - repetition rate: fraction of n-grams (default 4-grams) that are
        REPEATS of an n-gram already seen earlier in the SAME hypothesis.
      - Distinct-1 / Distinct-2: fraction of UNIQUE unigrams / bigrams
        across ALL generated hypotheses combined (not per-sentence).

    ⚠️ VIVA: We split on whitespace after sp.decode(), i.e. we measure
    diversity over whole WORDS, not subword tokens — this is what the
    spec means by "generated tokens" in a human-readable sense, and
    avoids rewarding the model for simply re-using the same subword piece
    inside different words.
    """
    all_words = []
    repeated_ngram_count = 0
    total_ngram_count = 0

    for text in hypotheses:
        words = text.split()
        all_words.extend(words)

        ngrams = [tuple(words[i:i + repeat_ngram_n])
                  for i in range(len(words) - repeat_ngram_n + 1)]
        seen = set()
        for ng in ngrams:
            if ng in seen:
                repeated_ngram_count += 1
            seen.add(ng)
        total_ngram_count += len(ngrams)

    repetition_rate = repeated_ngram_count / max(total_ngram_count, 1)

    unigrams = all_words
    bigrams = [tuple(all_words[i:i + 2]) for i in range(len(all_words) - 1)]

    distinct_1 = len(set(unigrams)) / max(len(unigrams), 1)
    distinct_2 = len(set(bigrams)) / max(len(bigrams), 1)

    return {
        "repetition_rate": repetition_rate,
        "distinct_1": distinct_1,
        "distinct_2": distinct_2,
    }


# ============================================================
#  QUALITATIVE NOTES TEMPLATE (manual — a human must fill this in)
# ============================================================

def write_qualitative_notes_template(samples, report_dir, n_samples=10):
    """
    ⚠️ VIVA: Coherence and "is this correct Hindi?" cannot be scored
    automatically with a simple metric — the project spec asks for
    QUALITATIVE notes, meaning a human (you) reads the outputs and writes
    a short judgment. This function just prepares a Markdown file with the
    prefix/reference/hypothesis triples laid out, with blank spaces for
    your written observations, so you don't have to re-copy outputs by hand.
    """
    path = os.path.join(report_dir, "hindi_qualitative_notes_template.md")
    os.makedirs(report_dir, exist_ok=True)

    lines = ["# Qualitative Generation Notes (fill in by hand)\n"]
    for i, s in enumerate(samples[:n_samples]):
        lines.append(f"## Example {i + 1}\n")
        lines.append(f"- Prefix: {s['prefix_text']}\n")
        lines.append(f"- Reference: {s['reference_text']}\n")
        lines.append(f"- Generated: {s['hypothesis_text']}\n")
        lines.append("- Your notes (coherence / fluency / correctness): _____\n")

    with open(path, 'w', encoding='utf-8') as f:
        f.write("\n".join(lines))

    print(f"\nQualitative notes template written to {path}")
    print("Open it and fill in your own judgment for each example.")
    return path


# ============================================================
#  MAIN ENTRY POINT
# ============================================================

def run_generation_quality(project_dir, checkpoint_path=None, device=None,
                            n_examples=20, prefix_tokens=20, continuation_tokens=40):
    """
    Runs the full generation-quality evaluation at greedy decoding and
    temperatures 0.5, 1.0, 1.5 (as required by the project spec), and
    saves everything to report/hindi_generation_quality.json.

    ⚠️ VIVA: n_examples=20 and continuation_tokens=40 keep total runtime
    small on a CPU-only runtime — see the comment in build_reference_pairs
    for why generation length matters so much more than example count. If
    you have a GPU runtime, both can safely be raised (e.g. n_examples=50,
    continuation_tokens=100) for a more precise estimate.
    """
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    if checkpoint_path is None:
        checkpoint_path = os.path.join(
            project_dir, 'hindi', 'train', 'checkpoints_full', 'best', 'latest.pt'
        )

    tokenizer_path = os.path.join(project_dir, 'hindi', 'tokenizer', 'hindi_sp.model')
    test_file = os.path.join(project_dir, 'hindi', 'data', 'test.txt')
    report_dir = os.path.join(project_dir, 'report')

    model = load_model_from_checkpoint(checkpoint_path, device=device)
    pairs, sp = build_reference_pairs(
        test_file, tokenizer_path, model.max_seq_len,
        prefix_tokens=prefix_tokens, continuation_tokens=continuation_tokens,
        n_examples=n_examples,
    )
    references = [p["reference_text"] for p in pairs]

    all_results = {}
    first_setting_samples = None  # used for the qualitative-notes template

    for label, temperature in [("greedy", 0.0), ("temp_0.5", 0.5),
                                ("temp_1.0", 1.0), ("temp_1.5", 1.5)]:
        print(f"\n{'=' * 60}\nDecoding setting: {label} (temperature={temperature})\n{'=' * 60}")

        hypotheses = generate_hypotheses(model, sp, pairs, device, temperature)

        bleu_chrf_rouge = compute_bleu_chrf_rouge(hypotheses, references)
        diversity = compute_diversity_metrics(hypotheses)

        print(f"  BLEU:      {bleu_chrf_rouge['bleu']:.2f}")
        print(f"  chrF:      {bleu_chrf_rouge['chrf']:.2f}")
        print(f"  chrF++:    {bleu_chrf_rouge['chrf_plus_plus']:.2f}")
        print(f"  ROUGE-L:   {bleu_chrf_rouge['rouge_l']:.2f}")
        print(f"  Repetition rate (4-gram): {diversity['repetition_rate']:.4f}")
        print(f"  Distinct-1: {diversity['distinct_1']:.4f}")
        print(f"  Distinct-2: {diversity['distinct_2']:.4f}")

        all_results[label] = {**bleu_chrf_rouge, **diversity}

        if first_setting_samples is None:
            # Save a few (prefix, reference, hypothesis) triples from the
            # FIRST setting (greedy) for the qualitative notes template.
            first_setting_samples = [
                {**p, "hypothesis_text": h} for p, h in zip(pairs, hypotheses)
            ]

    os.makedirs(report_dir, exist_ok=True)
    results_path = os.path.join(report_dir, "hindi_generation_quality.json")
    with open(results_path, 'w') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\nSaved all generation-quality results to {results_path}")

    write_qualitative_notes_template(first_setting_samples, report_dir)

    return all_results


if __name__ == "__main__":
    base_dir = os.path.join(os.path.dirname(__file__), '..', '..')
    run_generation_quality(os.path.abspath(base_dir))
