"""
WHAT: Load the pretrained (best) Hindi checkpoint and generate text from
      a few held-out-style prompts, at several decoding temperatures.
WHY:  This is the quickest way to "look at" what pretraining actually learned
      — before trusting any number, read a few sentences it produces.
HOW:  1. Rebuild the model architecture from the checkpoint's saved config
      2. Load the learned weights into it
      3. Encode a prompt with the SentencePiece tokenizer
      4. Call model.generate() at greedy + a few temperatures
      5. Decode the resulting token ids back to Hindi text

HOW TO RUN (on Colab, with Drive mounted and PROJECT_DIR set, as in
colab_train_hindi.py Cell 1):
    import sys; sys.path.insert(0, PROJECT_DIR)
    from hindi.eval.generate import run_generation
    run_generation(PROJECT_DIR)
"""

import os
import sys
import torch
import sentencepiece as spm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from hindi.model.transformer import TransformerLM


def load_model_from_checkpoint(checkpoint_path, device='cuda'):
    """
    Rebuild a TransformerLM exactly as it was trained, then load its weights.

    ⚠️ VIVA: We don't hardcode d_model/n_heads/etc. here — we read them back
    out of the checkpoint's saved 'config' dict (see save_checkpoint() in
    train.py). This guarantees the architecture always matches the weights,
    even if configs/model_config.py changes later.
    """
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = checkpoint['config']

    model = TransformerLM(
        vocab_size=cfg['vocab_size'],
        d_model=cfg['d_model'],
        n_heads=cfg['n_heads'],
        n_layers=cfg['n_layers'],
        d_ff=cfg['d_ff'],
        max_seq_len=cfg['max_seq_len'],
        dropout=0.0,  # ⚠️ VIVA: always 0 at inference — dropout is a
                      # training-only regularizer. model.eval() would also
                      # disable it, but we set it explicitly for clarity.
        # ⚠️ save_checkpoint() in train.py never wrote 'pad_id' into its
        # saved config dict, so older checkpoints don't have the key.
        # It is always 0 for this project (see ModelConfig.pad_id) —
        # default to that instead of raising a KeyError.
        pad_id=cfg.get('pad_id', 0),
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()

    step = checkpoint.get('step', '?')
    print(f"Loaded checkpoint from step {step} ({checkpoint_path})")
    return model


def generate_samples(model, sp, prompts, device='cuda',
                      max_new_tokens=60, temperatures=(0.0, 0.5, 1.0, 1.5),
                      repetition_penalty=1.0):
    """
    For each prompt, generate a continuation at each temperature.

    ⚠️ VIVA: temperature=0.0 is handled specially inside model.generate()
    as greedy decoding (argmax) — no sampling randomness at all. The project
    spec (Phase 2) asks for greedy plus temperatures 0.5 / 1.0 / 1.5.

    repetition_penalty defaults to 1.0 (no effect), so existing Phase 2
    eval results stay reproducible. Pass e.g. 1.3 to see greedy decoding
    without its usual repeat-the-same-phrase looping — see the penalty
    explanation in TransformerLM.generate().

    Returns a list of dicts: {prompt, temperature, text}
    """
    results = []
    for prompt in prompts:
        input_ids = sp.encode(prompt)
        input_tensor = torch.tensor([input_ids], device=device)

        print(f"\n{'=' * 60}")
        print(f"PROMPT: {prompt}")
        print('=' * 60)

        for temp in temperatures:
            output = model.generate(
                input_tensor, max_new_tokens=max_new_tokens, temperature=temp,
                repetition_penalty=repetition_penalty,
            )
            text = sp.decode(output[0].tolist())
            label = "greedy" if temp == 0.0 else f"temp={temp}"
            print(f"[{label}]\n{text}\n")

            results.append({
                "prompt": prompt,
                "temperature": temp,
                "text": text,
            })

    return results


def run_generation(project_dir, checkpoint_path=None, device=None,
                    repetition_penalty=1.0):
    """
    Convenience entry point: loads the best checkpoint + tokenizer and
    generates from a fixed set of Hindi prompts.

    repetition_penalty defaults to 1.0 (no effect — matches the already-
    saved Phase 2 report). Pass e.g. 1.3 to try greedy decoding with the
    repeat-the-same-phrase loop suppressed.
    """
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    if checkpoint_path is None:
        # ⚠️ VIVA: 'best' is the checkpoint with the LOWEST validation loss
        # seen during training (see save_checkpoint calls in train.py's
        # evaluate() branch) — NOT necessarily the final training step.
        checkpoint_path = os.path.join(
            project_dir, 'hindi', 'train', 'checkpoints_full', 'best', 'latest.pt'
        )

    tokenizer_path = os.path.join(
        project_dir, 'hindi', 'tokenizer', 'hindi_sp.model'
    )

    model = load_model_from_checkpoint(checkpoint_path, device=device)

    sp = spm.SentencePieceProcessor()
    sp.load(tokenizer_path)

    # ⚠️ VIVA: These are short, natural Hindi sentence openings — the kind
    # of "held-out prefix" the spec asks for. Swap in actual held-out test
    # set lines for the report if you want prompts drawn directly from data.
    prompts = [
        "भारत एक",
        "आज का मौसम",
        "प्रधानमंत्री ने",
        "विज्ञान और तकनीक",
        "शिक्षा का महत्व",
    ]

    results = generate_samples(model, sp, prompts, device=device,
                                repetition_penalty=repetition_penalty)
    return results


if __name__ == "__main__":
    # Local smoke test (expects checkpoint + tokenizer to exist locally;
    # on Colab, call run_generation(PROJECT_DIR) instead — see docstring).
    base_dir = os.path.join(os.path.dirname(__file__), '..', '..')
    run_generation(os.path.abspath(base_dir))
