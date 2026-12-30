"""
WHAT: Downloads the FreedomIntelligence/alpaca-gpt4-hindi dataset from
      Hugging Face, picks a "reasoning-flavored" subset of up to 6,000 examples
      from it, formats each as an instruction-following prompt, and turns
      the result into tokenized (input_ids, targets) pairs ready for SFT.
WHY:  Our base model was only ever trained to "predict the next Hindi
      word" (pretraining). SFT teaches it a NEW behavior: "given an
      instruction, produce a helpful answer." To do that, we need data
      shaped like (instruction -> answer) pairs, not raw running text.
HOW:  1. Download the dataset, auto-detect its column names.
      2. Keep only examples whose instruction/input text contains a
         reasoning-indicator keyword (see REASONING_KEYWORDS below) —
         a simple, explainable heuristic, not a trained classifier.
      3. Format each kept example into one Hindi prompt template.
      4. Tokenize, then mask the loss so the model is only ever trained
         to predict the ANSWER portion, never the instruction it was
         already given (see SFTDataset.__init__ below for the details).

⚠️ VIVA: This dataset stores each example as a single-turn ShareGPT-style
CONVERSATION — columns ['conversations', 'id'], where 'conversations' is
a list of {'from': 'human'|'gpt', 'value': '...'} turns — rather than
flat instruction/output columns. _get_text_fields() below handles that
shape directly, plus a few common flat Alpaca-style patterns as a
fallback for other datasets. It prints the dataset's real column names
on every run, and raises a clear error listing the actual columns if
none of the known patterns match, so a new dataset's shape can be added
in one place.
"""

import os
import sys
import random

import torch
from torch.utils.data import Dataset
import sentencepiece as spm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))


# ============================================================
#  STEP 1-2: DOWNLOAD + FILTER A "REASONING-FLAVORED" SUBSET
# ============================================================

# ⚠️ VIVA: Why these specific Hindi words? They are common markers of a
# question that needs multi-step REASONING to answer (math, logic, cause-
# and-effect, step-by-step explanation) rather than a one-line fact lookup,
# translation, or creative-writing request. This is a simple keyword
# heuristic — not perfect, but easy to explain and easy to verify by hand.
REASONING_KEYWORDS = [
    "क्यों",        # "why"
    "कैसे",         # "how"
    "समझाइए",      # "explain" (formal)
    "समझाएं",      # "explain"
    "व्याख्या",     # "explanation"
    "कारण",        # "reason" / "cause"
    "तर्क",         # "logic" / "argument"
    "चरण",         # "step(s)"
    "हल करें",      # "solve"
    "हल कीजिए",     # "solve" (formal)
    "गणना करें",    # "calculate"
    "गणना कीजिए",   # "calculate" (formal)
    "अगर",         # "if" (if...then reasoning)
    "यदि",         # "if" (formal)
    "तुलना करें",    # "compare"
    "अंतर बताएं",    # "state the difference"
]


def _get_text_fields(example):
    """
    Pull (instruction, input_text, output) out of one raw dataset row,
    trying a few common Alpaca-style column-name patterns.

    Raises a clear error (listing the ACTUAL columns found) if none of
    the patterns match, instead of silently returning garbage.
    """
    keys = set(example.keys())

    if {'instruction', 'output'}.issubset(keys):
        return example.get('instruction', ''), example.get('input', ''), example.get('output', '')
    if {'prompt', 'response'}.issubset(keys):
        return example.get('prompt', ''), '', example.get('response', '')
    if {'question', 'answer'}.issubset(keys):
        return example.get('question', ''), '', example.get('answer', '')

    # ⚠️ VIVA: alpaca-gpt4-hindi actually stores each example as a
    # ShareGPT-style CONVERSATION, not flat instruction/output columns:
    # example['conversations'] is a list of turns, each a dict like
    # {'from': 'human', 'value': '...'} or {'from': 'gpt', 'value': '...'}.
    # We take the first human turn as the instruction and the first gpt
    # turn as the answer, since each example here is a single Q&A pair,
    # not a multi-turn chat.
    if 'conversations' in keys:
        turns = example['conversations'] or []
        human_turns = [t.get('value', '') for t in turns
                       if t.get('from') in ('human', 'user')]
        gpt_turns = [t.get('value', '') for t in turns
                     if t.get('from') in ('gpt', 'assistant', 'bot')]
        instruction = human_turns[0] if human_turns else ''
        output = gpt_turns[0] if gpt_turns else ''
        return instruction, '', output

    raise KeyError(
        f"sft_dataset.py doesn't recognize this dataset's columns: "
        f"{sorted(keys)}. Add a matching pattern to _get_text_fields()."
    )


def _is_reasoning_flavored(instruction, input_text):
    """True if the example's text contains at least one reasoning keyword."""
    combined = f"{instruction} {input_text}"
    return any(keyword in combined for keyword in REASONING_KEYWORDS)


def load_reasoning_subset(n_examples=3000, seed=42,
                           dataset_name="FreedomIntelligence/alpaca-gpt4-hindi"):
    """
    Download the dataset and return a list of up to `n_examples` dicts,
    each shaped {'instruction': ..., 'input': ..., 'output': ...},
    preferring reasoning-flavored examples (see REASONING_KEYWORDS).

    ⚠️ VIVA: If fewer than n_examples reasoning-flavored examples exist in
    the dataset, we "top up" with random OTHER examples so training still
    has a full n_examples set — a tiny reasoning-only dataset would be
    too small to finetune on meaningfully.
    """
    from datasets import load_dataset  # imported here so this file can be
                                        # read/tested without `datasets` installed

    print(f"Downloading '{dataset_name}' from Hugging Face...")
    raw = load_dataset(dataset_name, split='train')
    print(f"  Full dataset size: {len(raw)} examples")
    print(f"  Columns found: {raw.column_names}")

    reasoning_examples = []
    other_examples = []

    for example in raw:
        instruction, input_text, output = _get_text_fields(example)
        if not output.strip():
            continue  # skip examples with an empty answer — nothing to train on

        item = {'instruction': instruction, 'input': input_text, 'output': output}
        if _is_reasoning_flavored(instruction, input_text):
            reasoning_examples.append(item)
        else:
            other_examples.append(item)

    print(f"  Reasoning-flavored examples found: {len(reasoning_examples)}")

    rng = random.Random(seed)
    rng.shuffle(reasoning_examples)

    if len(reasoning_examples) < n_examples:
        shortfall = n_examples - len(reasoning_examples)
        print(f"  Only {len(reasoning_examples)} reasoning-flavored examples "
              f"available — topping up with {shortfall} random non-reasoning "
              f"examples to reach {n_examples} total.")
        rng.shuffle(other_examples)
        reasoning_examples.extend(other_examples[:shortfall])

    final_set = reasoning_examples[:n_examples]
    print(f"  Final SFT set size: {len(final_set)} examples")
    return final_set


# ============================================================
#  STEP 3-4: FORMAT + TOKENIZE INTO (input_ids, targets) PAIRS
# ============================================================

# ⚠️ VIVA: Two template variants — one for examples that have extra
# "input" context (e.g. a passage to read before answering), one for
# examples that are a standalone instruction. This mirrors the original
# English Alpaca prompt format, just with Hindi section headers.
PROMPT_WITH_INPUT = (
    "### निर्देश:\n{instruction}\n\n### इनपुट:\n{input}\n\n### उत्तर:\n"
)
PROMPT_NO_INPUT = (
    "### निर्देश:\n{instruction}\n\n### उत्तर:\n"
)


class SFTDataset(Dataset):
    """
    Turns a list of {'instruction', 'input', 'output'} dicts into fixed-
    length (input_ids, targets) tensor pairs, ready for the SAME
    TransformerLM.forward(input_ids, targets) used during pretraining.

    ⚠️ VIVA: Why can we reuse forward() unchanged for SFT?
    forward() already computes cross-entropy loss with
    ignore_index=self.pad_id (see transformer.py). So if we build our
    `targets` array with pad_id in every position we want to SKIP, the
    existing loss computation automatically does the right thing — we
    don't need to write any new loss code, just prepare the data
    correctly (see __init__ below).
    """

    def __init__(self, examples, tokenizer_path, max_len=320, pad_id=0, eos_id=3):
        self.sp = spm.SentencePieceProcessor()
        self.sp.load(tokenizer_path)

        self.input_ids_list = []
        self.target_ids_list = []

        skipped = 0
        for ex in examples:
            if ex['input'].strip():
                prompt_text = PROMPT_WITH_INPUT.format(
                    instruction=ex['instruction'], input=ex['input'])
            else:
                prompt_text = PROMPT_NO_INPUT.format(instruction=ex['instruction'])

            prompt_ids = self.sp.encode(prompt_text)
            # ⚠️ VIVA: we append eos_id after the answer so the model has a
            # chance to learn "the answer is now complete" — a clean signal
            # of where a response should end, even though model.generate()
            # (as currently written) doesn't stop early on seeing it.
            response_ids = self.sp.encode(ex['output']) + [eos_id]

            full_ids = prompt_ids + response_ids
            if len(full_ids) > max_len:
                # Simplicity over cleverness: just skip examples that don't
                # fit, rather than truncating mid-answer (which could cut
                # off the response and teach the model a broken pattern).
                skipped += 1
                continue

            # --- Build targets, masking the PROMPT portion ---
            # target[i] should be "the actual token that belongs at
            # position i" — exactly like pretraining's dataset.py, where
            # input and target were the same chunk. The one difference:
            # here we OVERWRITE the prompt positions with pad_id, so that
            # when forward() shifts and computes loss, every position
            # whose "correct next token" falls inside the prompt gets
            # ignored (ignore_index=pad_id) — the model is never trained
            # to predict the instruction it was already given, only the
            # answer that follows it.
            targets = [pad_id] * len(prompt_ids) + response_ids

            # Right-pad both arrays to a fixed length so every example in
            # a batch has the same size (simplest way to batch — no custom
            # collate function needed). Padding added at the END is safe
            # with CAUSAL attention: positions before the padding can
            # never "see" it, so it doesn't change their predictions.
            pad_len = max_len - len(full_ids)
            full_ids = full_ids + [pad_id] * pad_len
            targets = targets + [pad_id] * pad_len  # pad positions also ignored in loss

            self.input_ids_list.append(full_ids)
            self.target_ids_list.append(targets)

        print(f"SFTDataset: kept {len(self.input_ids_list)} examples, "
              f"skipped {skipped} that didn't fit in max_len={max_len}")

    def __len__(self):
        return len(self.input_ids_list)

    def __getitem__(self, idx):
        input_ids = torch.tensor(self.input_ids_list[idx], dtype=torch.long)
        targets = torch.tensor(self.target_ids_list[idx], dtype=torch.long)
        return input_ids, targets


def build_sft_dataset(tokenizer_path, n_examples=3000, max_len=320,
                       pad_id=0, eos_id=3, seed=42,
                       dataset_name="FreedomIntelligence/alpaca-gpt4-hindi"):
    """Convenience one-call entry point: download, filter, tokenize."""
    examples = load_reasoning_subset(n_examples=n_examples, seed=seed,
                                      dataset_name=dataset_name)
    return SFTDataset(examples, tokenizer_path, max_len=max_len,
                       pad_id=pad_id, eos_id=eos_id)
