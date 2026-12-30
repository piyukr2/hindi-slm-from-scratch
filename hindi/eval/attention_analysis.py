"""
WHAT: Attention analysis for the pretrained Hindi model — heatmaps,
      per-head attention entropy, and mean attention distance, so we can
      see WHAT each head actually learned to look at.
WHY:  We implemented multi-head attention ourselves (model/attention.py),
      so unlike a black-box pretrained model we can inspect every attention
      weight it ever computes. This turns those weights into plots and
      numbers that are easy to discuss in the report / viva.
HOW:  1. Run the model on a few example Hindi sentences (forward pass only,
         no loss) — TransformerLM.forward() already returns a list of
         attention weights, one per layer, each (batch, n_heads, seq, seq).
      2. Heatmaps: for an early layer and a late layer, plot query-position
         vs. key-position attention weight per head, with a colorbar.
      3. Attention entropy: how "spread out" vs. "focused" each head's
         attention is.
      4. Mean attention distance: on average, how far back (in tokens)
         each head looks — low = local/positional head, high = long-range.

REQUIRES: matplotlib, seaborn (both preinstalled on Colab), AND a font that
          actually has Devanagari glyphs — matplotlib's default font does
          not, so Hindi text would otherwise render as empty boxes ("tofu").
          Install one once per Colab session, BEFORE running this file:
              !apt-get -qq install -y fonts-noto-core > /dev/null

HOW TO RUN (on Colab):
    import sys; sys.path.insert(0, PROJECT_DIR)
    from hindi.eval.attention_analysis import run_attention_analysis
    run_attention_analysis(PROJECT_DIR)
"""

import os
import sys
import json

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import seaborn as sns
import sentencepiece as spm

from hindi.eval.generate import load_model_from_checkpoint
from hindi.finetune.lora import load_lora_checkpoint


# ============================================================
#  DEVANAGARI FONT SETUP
# ============================================================

def list_available_fonts(keyword=None):
    """
    Diagnostic helper: prints every .ttf/.otf file matplotlib can actually
    find on this system (optionally filtered to names containing
    `keyword`). Call this directly if setup_devanagari_font() keeps
    failing, to see what font files really exist on the runtime, instead
    of guessing.

    ⚠️ VIVA: fm.findSystemFonts() walks the OS's font directories LIVE,
    every time it's called — unlike fm.fontManager.ttflist (matplotlib's
    cached list, built once at import time), so it always reflects fonts
    installed by apt earlier in the same session, no restart required.
    """
    all_fonts = fm.findSystemFonts(fontext='ttf') + fm.findSystemFonts(fontext='otf')
    if keyword:
        all_fonts = [p for p in all_fonts if keyword.lower() in os.path.basename(p).lower()]
    for p in sorted(set(all_fonts)):
        print(p)
    print(f"\n{len(set(all_fonts))} font file(s) found"
          + (f" matching '{keyword}'" if keyword else ""))
    return sorted(set(all_fonts))


def setup_devanagari_font():
    """
    Find an installed font that supports Devanagari script and return a
    matplotlib FontProperties object for it, to use ONLY on the Hindi
    tick labels in our heatmaps.

    ⚠️ VIVA: We deliberately do NOT set plt.rcParams['font.family'] to this
    font globally. That would make EVERYTHING use it, including the plain
    English title/axis labels — and punctuation characters like an em-dash
    (—) are often missing from a script-specific font like Noto Sans
    Devanagari, which can blank out or mis-render text that isn't even
    Devanagari. Instead we return a FontProperties object that callers
    pass explicitly only to the tick labels that actually contain Hindi
    text (see plot_attention_heatmap), leaving titles/labels on
    matplotlib's normal default font.

    ⚠️ VIVA: We search with fm.findSystemFonts() (matplotlib's OWN live
    filesystem scan) instead of guessing exact file paths with glob — a
    package's actual filenames/directories can differ from what you'd
    expect, so asking matplotlib directly is far more reliable. We then
    register the match with matplotlib.font_manager.addfont(), because
    matplotlib's cached FONT LIST (fm.fontManager.ttflist, as opposed to
    findSystemFonts' live scan) is normally built once at import time — a
    font installed by apt afterward won't be usable for rendering until we
    explicitly add it with addfont().
    """
    # Keywords are checked against the font FILENAME. "sansdevanagari"
    # before the generic "devanagari" so we prefer the Sans variant over
    # Serif when both are installed (purely cosmetic — both render fine).
    keywords = ["sansdevanagari", "devanagari", "lohit", "mangal", "freesans"]

    all_fonts = fm.findSystemFonts(fontext='ttf') + fm.findSystemFonts(fontext='otf')
    found_path = None
    for kw in keywords:
        matches = [p for p in all_fonts if kw in os.path.basename(p).lower().replace(' ', '')]
        if matches:
            found_path = matches[0]
            break

    if found_path is None:
        print("WARNING: no Devanagari-capable font found on this system — "
              "Hindi text in heatmaps will render as empty boxes.\n"
              "Fix: on Colab, run `!apt-get -qq install -y fonts-noto-core` "
              "in a cell, then call setup_devanagari_font() again (no "
              "restart needed — findSystemFonts() rescans the filesystem "
              "live). If it STILL fails after that, call "
              "list_available_fonts() and check whether ANY Devanagari "
              "font is actually present under a name these keywords miss.")
        return None

    fm.fontManager.addfont(found_path)
    font_prop = fm.FontProperties(fname=found_path)
    print(f"Using Devanagari font: {font_prop.get_name()} ({found_path})")
    return font_prop


# ============================================================
#  RUN THE MODEL AND COLLECT ATTENTION WEIGHTS
# ============================================================

@torch.no_grad()
def get_attention_for_sentence(model, sp, sentence, device):
    """
    Run one sentence through the model and return:
      - tokens: the subword pieces (for axis labels)
      - all_attn_weights: list of length n_layers, each tensor of shape
        (1, n_heads, seq_len, seq_len) — attn_weights[0, h, i, j] = how
        much query position i attends to key position j, in head h.

    ⚠️ VIVA: We truncate to max_seq_len just like generate() does — the
    model has no idea how to handle positions beyond its learned
    position-embedding table.
    """
    ids = sp.encode(sentence)[:model.max_seq_len]
    tokens = [sp.id_to_piece(i) for i in ids]

    input_tensor = torch.tensor([ids], device=device)
    model.eval()
    _, _, all_attn_weights = model(input_tensor)  # no targets -> no loss needed

    return tokens, all_attn_weights


# ============================================================
#  HEATMAPS
# ============================================================

def plot_attention_heatmap(attn_weights_layer, tokens, layer_idx, head_idx,
                            save_path, devanagari_font=None):
    """
    Plot one head's query-vs-key attention weights as a heatmap.

    Args:
        attn_weights_layer: (1, n_heads, seq_len, seq_len) for ONE layer
        tokens: list of subword strings, length seq_len (axis labels)
        layer_idx, head_idx: only used for the plot title / filename
        save_path: where to save the PNG
        devanagari_font: FontProperties from setup_devanagari_font(), or
            None. Applied ONLY to the tick labels (the actual Hindi
            tokens) — title/axis labels stay on matplotlib's default font.
    """
    # (1, n_heads, seq, seq) -> this head's (seq, seq) matrix
    weights = attn_weights_layer[0, head_idx].cpu().numpy()

    # ⚠️ VIVA: SentencePiece prefixes every token that starts a new word
    # with '▁' (U+2581, LOWER ONE EIGHTH BLOCK) — useful for the tokenizer,
    # but Noto Sans Devanagari (a script-specific font) has NO glyph for
    # it, so it would render as an invisible/missing box on every label.
    # We swap it for a plain space (which every font has) purely for
    # display — this only affects the heatmap's axis labels, not the
    # actual token IDs used anywhere else.
    display_tokens = [t.replace('▁', ' ') for t in tokens]

    plt.figure(figsize=(8, 7))
    ax = sns.heatmap(
        weights,
        xticklabels=display_tokens,
        yticklabels=display_tokens,
        cmap="viridis",
        cbar_kws={"label": "Attention weight"},  # ⚠️ spec requires a legend
    )
    # ⚠️ Plain ASCII hyphen, not an em-dash: a Devanagari-focused font can
    # be missing "fancy" punctuation glyphs, even though this text is in
    # the default font anyway (kept simple so it never depends on that).
    ax.set_title(f"Layer {layer_idx}, Head {head_idx} - Attention Weights")
    ax.set_xlabel("Key position (attended TO)")
    ax.set_ylabel("Query position (attending FROM)")

    # ⚠️ VIVA: rotation/fontsize are set in the SAME set_xticklabels /
    # set_yticklabels call as fontproperties, not a later plt.xticks() /
    # plt.yticks() call — some matplotlib versions rebuild tick-label Text
    # objects when you re-apply properties that way, which can silently
    # drop a fontproperties set earlier. Setting everything together
    # avoids depending on that ordering at all.
    xtick_kwargs = {"rotation": 90, "fontsize": 7}
    ytick_kwargs = {"rotation": 0, "fontsize": 7}
    if devanagari_font is not None:
        xtick_kwargs["fontproperties"] = devanagari_font
        ytick_kwargs["fontproperties"] = devanagari_font
    ax.set_xticklabels(ax.get_xticklabels(), **xtick_kwargs)
    ax.set_yticklabels(ax.get_yticklabels(), **ytick_kwargs)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  Saved heatmap: {save_path}")


# ============================================================
#  ATTENTION ENTROPY
# ============================================================

def compute_attention_entropy(attn_weights_layer, eps=1e-9):
    """
    Entropy of each query's attention distribution, averaged over all query
    positions and the batch.

    ⚠️ VIVA: Entropy H = -sum_j p_j * log(p_j). Higher entropy means the
    head spreads its attention over many positions ("diffuse"); lower
    entropy means it concentrates on a few positions ("focused" / "sharp").
    We add a tiny eps before log() so that masked-out positions, where
    p_j = 0 exactly, don't produce log(0) = -inf (0 * -inf is NaN, but
    0 * log(eps) is a harmless, vanishingly small negative number that
    still correctly contributes ~0 to the sum).

    Returns: 1D numpy array of length n_heads — average entropy per head.
    """
    p = attn_weights_layer  # (batch, n_heads, seq_len, seq_len)
    entropy_per_query = -(p * torch.log(p + eps)).sum(dim=-1)  # (batch, n_heads, seq_len)
    entropy_per_head = entropy_per_query.mean(dim=(0, 2))      # average over batch & query position
    return entropy_per_head.cpu().numpy()


# ============================================================
#  MEAN ATTENTION DISTANCE
# ============================================================

def compute_mean_attention_distance(attn_weights_layer):
    """
    For each query position i, the "attention distance" to key position j
    is (i - j) — how many tokens BACK the query looked (always >= 0 here,
    since causal masking means j <= i always).

    Mean attention distance for a head = the attention-weighted average of
    (i - j), averaged again over all query positions and the batch.

    ⚠️ VIVA: A head with mean distance ≈ 0-1 is mostly "local/positional"
    (looks at itself / the immediately preceding token). A head with a
    large mean distance mixes in information from far earlier in the
    sequence — a "long-range" / content-based head.

    Returns: 1D numpy array of length n_heads.
    """
    batch, n_heads, seq_len, _ = attn_weights_layer.shape
    device = attn_weights_layer.device

    # distance[i, j] = i - j, shape (seq_len, seq_len)
    positions = torch.arange(seq_len, device=device)
    distance = (positions.unsqueeze(1) - positions.unsqueeze(0)).clamp(min=0).float()

    # Weighted average distance per query: sum_j p[i,j] * distance[i,j]
    weighted_distance = (attn_weights_layer * distance).sum(dim=-1)  # (batch, n_heads, seq_len)
    mean_distance_per_head = weighted_distance.mean(dim=(0, 2))      # (n_heads,)
    return mean_distance_per_head.cpu().numpy()


# ============================================================
#  MAIN ENTRY POINT
# ============================================================

def _analyze_model_attention(model, sp, sentences, report_dir, early_layer,
                              late_layer, devanagari_font, label):
    """
    Shared core: runs heatmaps + entropy + mean attention distance for
    `model` (already loaded — pretrained OR pretrained+LoRA, caller's
    choice) and saves everything under report_dir, with filenames tagged
    by `label` ("pretrained" or "finetuned") so the two runs never
    overwrite each other.

    ⚠️ VIVA: this function doesn't care HOW the model was built — it only
    needs a TransformerLM (optionally LoRA-wrapped) whose forward() returns
    attention weights. That's what lets run_attention_analysis() (Phase 2,
    pretrained) and run_post_finetune_attention_analysis() (Phase 3,
    finetuned) share every heatmap/entropy/distance computation instead of
    duplicating it.
    """
    heatmap_dir = os.path.join(report_dir, f'attention_heatmaps_{label}')
    os.makedirs(heatmap_dir, exist_ok=True)

    n_layers = len(model.blocks)
    if late_layer is None:
        late_layer = n_layers - 1

    device = next(model.parameters()).device

    # ⚠️ VIVA: entropy/distance are averaged over MULTIPLE sentences to get
    # a more stable per-head/per-layer estimate than a single sentence would.
    entropy_all_sentences = []   # each item: (n_layers, n_heads) array
    distance_all_sentences = []

    for sent_idx, sentence in enumerate(sentences):
        tokens, all_attn_weights = get_attention_for_sentence(model, sp, sentence, device)
        print(f"\n[{label}] Sentence {sent_idx + 1}: {sentence}")
        print(f"  Tokens ({len(tokens)}): {tokens}")

        # --- Heatmaps: only for the FIRST sentence, early + late layer, all heads ---
        if sent_idx == 0:
            for layer_idx in (early_layer, late_layer):
                layer_weights = all_attn_weights[layer_idx]  # (1, n_heads, seq, seq)
                n_heads = layer_weights.shape[1]
                for head_idx in range(n_heads):
                    save_path = os.path.join(
                        heatmap_dir, f"layer{layer_idx}_head{head_idx}.png"
                    )
                    plot_attention_heatmap(layer_weights, tokens, layer_idx, head_idx,
                                            save_path, devanagari_font=devanagari_font)

        # --- Entropy & mean attention distance: every layer, this sentence ---
        entropy_this_sentence = np.stack([
            compute_attention_entropy(layer_w) for layer_w in all_attn_weights
        ])  # (n_layers, n_heads)
        distance_this_sentence = np.stack([
            compute_mean_attention_distance(layer_w) for layer_w in all_attn_weights
        ])  # (n_layers, n_heads)

        entropy_all_sentences.append(entropy_this_sentence)
        distance_all_sentences.append(distance_this_sentence)

    # Average over sentences -> final (n_layers, n_heads) summaries
    mean_entropy = np.mean(entropy_all_sentences, axis=0)
    mean_distance = np.mean(distance_all_sentences, axis=0)

    print(f"\n{'=' * 60}")
    print(f"  [{label}] ATTENTION ENTROPY (nats) — rows=layer, cols=head")
    print('=' * 60)
    print(mean_entropy)

    print(f"\n{'=' * 60}")
    print(f"  [{label}] MEAN ATTENTION DISTANCE (tokens) — rows=layer, cols=head")
    print('=' * 60)
    print(mean_distance)

    # Simple automated flag: this is a STARTING POINT for your written
    # discussion, not a substitute for it — read the numbers yourself too.
    local_threshold = 2.0  # tokens; heads below this look mostly at nearby positions
    for layer_idx in range(n_layers):
        for head_idx in range(mean_distance.shape[1]):
            kind = "local/positional" if mean_distance[layer_idx, head_idx] < local_threshold \
                else "long-range/content-based"
            print(f"  Layer {layer_idx} Head {head_idx}: "
                  f"distance={mean_distance[layer_idx, head_idx]:.2f}, "
                  f"entropy={mean_entropy[layer_idx, head_idx]:.2f} -> {kind}")

    # Bar plot: mean attention distance per head, grouped by layer
    plt.figure(figsize=(10, 5))
    n_heads = mean_distance.shape[1]
    x = np.arange(n_heads)
    width = 0.8 / n_layers
    for layer_idx in range(n_layers):
        plt.bar(x + layer_idx * width, mean_distance[layer_idx], width=width,
                label=f"Layer {layer_idx}")
    plt.xlabel("Head index")
    plt.ylabel("Mean attention distance (tokens)")
    plt.title(f"Mean Attention Distance per Head and Layer ({label})")
    plt.xticks(x + width * n_layers / 2, [str(h) for h in range(n_heads)])
    plt.legend(fontsize=7, ncol=2)
    plt.tight_layout()
    distance_plot_path = os.path.join(report_dir, f"hindi_attention_distance_{label}.png")
    plt.savefig(distance_plot_path, dpi=150)
    plt.close()
    print(f"\nSaved mean-attention-distance plot to {distance_plot_path}")

    # Save raw numbers for the report
    summary = {
        "label": label,
        "n_layers": n_layers,
        "n_heads": int(mean_distance.shape[1]),
        "early_layer": early_layer,
        "late_layer": late_layer,
        "mean_entropy_by_layer_head": mean_entropy.tolist(),
        "mean_distance_by_layer_head": mean_distance.tolist(),
    }
    summary_path = os.path.join(report_dir, f"hindi_attention_summary_{label}.json")
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"Saved attention summary to {summary_path}")

    return summary


def run_attention_analysis(project_dir, checkpoint_path=None, device=None,
                            sentences=None, early_layer=0, late_layer=None):
    """
    Phase 2 (pretrained model): heatmaps (early + late layer, all heads)
    plus entropy and mean attention distance (every layer, every head) on
    a few example Hindi sentences, saved under report/ tagged "pretrained".
    """
    devanagari_font = setup_devanagari_font()

    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    if checkpoint_path is None:
        checkpoint_path = os.path.join(
            project_dir, 'hindi', 'train', 'checkpoints_full', 'best', 'latest.pt'
        )

    tokenizer_path = os.path.join(project_dir, 'hindi', 'tokenizer', 'hindi_sp.model')
    report_dir = os.path.join(project_dir, 'report')

    model = load_model_from_checkpoint(checkpoint_path, device=device)

    sp = spm.SentencePieceProcessor()
    sp.load(tokenizer_path)

    if sentences is None:
        sentences = [
            "भारत एक विविधताओं से भरा देश है।",
            "प्रधानमंत्री ने आज एक नई योजना की घोषणा की।",
        ]

    return _analyze_model_attention(model, sp, sentences, report_dir,
                                     early_layer, late_layer, devanagari_font,
                                     label="pretrained")


def run_post_finetune_attention_analysis(project_dir, lora_checkpoint_path=None,
                                          pretrained_checkpoint_path=None,
                                          device=None, sentences=None,
                                          early_layer=0, late_layer=None):
    """
    Phase 3 (post-finetune): identical analysis, but on the pretrained
    model with the BEST LoRA adapter (picked by validation loss in Cell 31)
    applied on top. Saved under report/ tagged "finetuned". Also writes a
    pretrained-vs-finetuned comparison (see compare_pretrained_vs_finetuned
    below) if the pretrained summary already exists.

    ⚠️ VIVA: we rebuild the base model fresh from the PRETRAINED checkpoint
    and apply the saved LoRA weights on top with load_lora_checkpoint() —
    we do NOT reuse the in-memory `sft_model` from training, so this
    function works standalone in a later cell/session too.
    """
    devanagari_font = setup_devanagari_font()

    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    if pretrained_checkpoint_path is None:
        pretrained_checkpoint_path = os.path.join(
            project_dir, 'hindi', 'train', 'checkpoints_full', 'best', 'latest.pt'
        )
    if lora_checkpoint_path is None:
        lora_checkpoint_path = os.path.join(
            project_dir, 'hindi', 'finetune', 'checkpoints', 'lora_r16.pt'
        )

    tokenizer_path = os.path.join(project_dir, 'hindi', 'tokenizer', 'hindi_sp.model')
    report_dir = os.path.join(project_dir, 'report')

    model = load_model_from_checkpoint(pretrained_checkpoint_path, device=device)
    model = load_lora_checkpoint(model, lora_checkpoint_path, device=device)

    sp = spm.SentencePieceProcessor()
    sp.load(tokenizer_path)

    if sentences is None:
        sentences = [
            "भारत एक विविधताओं से भरा देश है।",
            "प्रधानमंत्री ने आज एक नई योजना की घोषणा की।",
        ]

    summary = _analyze_model_attention(model, sp, sentences, report_dir,
                                        early_layer, late_layer, devanagari_font,
                                        label="finetuned")

    # ⚠️ VIVA: the ORIGINAL Phase 2 run (before this file added the
    # "_pretrained" suffix) saved its summary as the unsuffixed
    # "hindi_attention_summary.json" — we check the new name first, then
    # fall back to that old one, so you don't have to rerun Phase 2 on
    # Colab just to get the comparison.
    candidate_paths = [
        os.path.join(report_dir, "hindi_attention_summary_pretrained.json"),
        os.path.join(report_dir, "hindi_attention_summary.json"),
    ]
    pretrained_summary_path = next((p for p in candidate_paths if os.path.exists(p)), None)

    if pretrained_summary_path is not None:
        with open(pretrained_summary_path) as f:
            pretrained_summary = json.load(f)
        compare_pretrained_vs_finetuned(pretrained_summary, summary, report_dir)
    else:
        print(f"\nNote: no pretrained attention summary found at "
              f"{candidate_paths} — run run_attention_analysis() first if "
              "you want a pretrained-vs-finetuned comparison plot, not "
              "just the finetuned numbers.")

    return summary


def compare_pretrained_vs_finetuned(pretrained_summary, finetuned_summary, report_dir):
    """
    Side-by-side comparison of mean attention distance per head, for the
    LATE layer (where finetuning-driven changes tend to show up most),
    pretrained vs. finetuned. Saves a grouped bar chart plus a JSON diff.

    ⚠️ VIVA: we compare the LATE layer specifically because it's closest to
    the output head — if LoRA finetuning (on W_Q/W_V) changed how the
    model uses context to make its next-token decision, a late layer is
    the most likely place to see it. Early layers tend to stay fairly
    generic across finetuning.
    """
    late_layer = pretrained_summary["late_layer"]
    pre_distance = np.array(pretrained_summary["mean_distance_by_layer_head"])[late_layer]
    fine_distance = np.array(finetuned_summary["mean_distance_by_layer_head"])[late_layer]
    pre_entropy = np.array(pretrained_summary["mean_entropy_by_layer_head"])[late_layer]
    fine_entropy = np.array(finetuned_summary["mean_entropy_by_layer_head"])[late_layer]

    n_heads = len(pre_distance)
    x = np.arange(n_heads)
    width = 0.35

    plt.figure(figsize=(9, 5))
    plt.bar(x - width / 2, pre_distance, width=width, label="Pretrained")
    plt.bar(x + width / 2, fine_distance, width=width, label="Finetuned (LoRA)")
    plt.xlabel("Head index")
    plt.ylabel("Mean attention distance (tokens)")
    plt.title(f"Layer {late_layer}: Mean Attention Distance, Pretrained vs. Finetuned")
    plt.xticks(x, [str(h) for h in range(n_heads)])
    plt.legend()
    plt.tight_layout()
    plot_path = os.path.join(report_dir, "hindi_attention_comparison.png")
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"\nSaved pretrained-vs-finetuned comparison plot to {plot_path}")

    comparison = {
        "late_layer": late_layer,
        "distance_pretrained": pre_distance.tolist(),
        "distance_finetuned": fine_distance.tolist(),
        "distance_change": (fine_distance - pre_distance).tolist(),
        "entropy_pretrained": pre_entropy.tolist(),
        "entropy_finetuned": fine_entropy.tolist(),
        "entropy_change": (fine_entropy - pre_entropy).tolist(),
    }
    comparison_path = os.path.join(report_dir, "hindi_attention_comparison.json")
    with open(comparison_path, 'w') as f:
        json.dump(comparison, f, indent=2)
    print(f"Saved pretrained-vs-finetuned comparison numbers to {comparison_path}")

    print(f"\n{'=' * 60}")
    print(f"  LAYER {late_layer}: DISTANCE CHANGE (finetuned - pretrained)")
    print('=' * 60)
    for h in range(n_heads):
        print(f"  Head {h}: {pre_distance[h]:.2f} -> {fine_distance[h]:.2f} "
              f"(Δ={fine_distance[h] - pre_distance[h]:+.2f})")

    return comparison


if __name__ == "__main__":
    base_dir = os.path.join(os.path.dirname(__file__), '..', '..')
    run_attention_analysis(os.path.abspath(base_dir))
