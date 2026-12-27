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
import glob

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import seaborn as sns
import sentencepiece as spm

from hindi.eval.generate import load_model_from_checkpoint


# ============================================================
#  DEVANAGARI FONT SETUP
# ============================================================

def setup_devanagari_font():
    """
    Find an installed font that supports Devanagari script and tell
    matplotlib to use it for all text, so Hindi tokens render correctly
    on the heatmap axes instead of as empty boxes.

    ⚠️ VIVA: We register the font file directly with
    matplotlib.font_manager.addfont() instead of just setting
    plt.rcParams['font.family'] to a name. Why? Matplotlib builds its list
    of known fonts ONCE, the first time it's imported in a process. A font
    installed by apt AFTER that (e.g. in the same Colab session) won't be
    in that list yet unless we explicitly add it — addfont() does this
    without needing to restart Python.
    """
    search_patterns = [
        "/usr/share/fonts/**/NotoSansDevanagari*.ttf",
        "/usr/share/fonts/**/Lohit-Devanagari*.ttf",
        "/usr/share/fonts/**/Mangal*.ttf",
        "/usr/share/fonts/**/FreeSans*.ttf",  # FreeSans covers Devanagari too
    ]

    found_path = None
    for pattern in search_patterns:
        matches = glob.glob(pattern, recursive=True)
        if matches:
            found_path = matches[0]
            break

    if found_path is None:
        print("WARNING: no Devanagari-capable font found on this system — "
              "Hindi text in heatmaps will render as empty boxes.\n"
              "Fix: on Colab, run `!apt-get -qq install -y fonts-noto-core` "
              "in a cell, then re-run this function (no restart needed).")
        return

    fm.fontManager.addfont(found_path)
    font_name = fm.FontProperties(fname=found_path).get_name()
    plt.rcParams['font.family'] = font_name
    print(f"Using Devanagari font: {font_name} ({found_path})")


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

def plot_attention_heatmap(attn_weights_layer, tokens, layer_idx, head_idx, save_path):
    """
    Plot one head's query-vs-key attention weights as a heatmap.

    Args:
        attn_weights_layer: (1, n_heads, seq_len, seq_len) for ONE layer
        tokens: list of subword strings, length seq_len (axis labels)
        layer_idx, head_idx: only used for the plot title / filename
        save_path: where to save the PNG
    """
    # (1, n_heads, seq, seq) -> this head's (seq, seq) matrix
    weights = attn_weights_layer[0, head_idx].cpu().numpy()

    plt.figure(figsize=(8, 7))
    ax = sns.heatmap(
        weights,
        xticklabels=tokens,
        yticklabels=tokens,
        cmap="viridis",
        cbar_kws={"label": "Attention weight"},  # ⚠️ spec requires a legend
    )
    ax.set_title(f"Layer {layer_idx}, Head {head_idx} — Attention Weights")
    ax.set_xlabel("Key position (attended TO)")
    ax.set_ylabel("Query position (attending FROM)")
    plt.xticks(rotation=90, fontsize=7)
    plt.yticks(rotation=0, fontsize=7)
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

def run_attention_analysis(project_dir, checkpoint_path=None, device=None,
                            sentences=None, early_layer=0, late_layer=None):
    """
    Runs heatmaps (early + late layer, all heads) plus entropy and mean
    attention distance (every layer, every head) on a few example Hindi
    sentences, and saves everything under report/.
    """
    setup_devanagari_font()

    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    if checkpoint_path is None:
        checkpoint_path = os.path.join(
            project_dir, 'hindi', 'train', 'checkpoints_full', 'best', 'latest.pt'
        )

    tokenizer_path = os.path.join(project_dir, 'hindi', 'tokenizer', 'hindi_sp.model')
    report_dir = os.path.join(project_dir, 'report')
    heatmap_dir = os.path.join(report_dir, 'attention_heatmaps')
    os.makedirs(heatmap_dir, exist_ok=True)

    model = load_model_from_checkpoint(checkpoint_path, device=device)
    n_layers = len(model.blocks)
    if late_layer is None:
        late_layer = n_layers - 1

    sp = spm.SentencePieceProcessor()
    sp.load(tokenizer_path)

    if sentences is None:
        sentences = [
            "भारत एक विविधताओं से भरा देश है।",
            "प्रधानमंत्री ने आज एक नई योजना की घोषणा की।",
        ]

    # ⚠️ VIVA: entropy/distance are averaged over MULTIPLE sentences to get
    # a more stable per-head/per-layer estimate than a single sentence would.
    entropy_all_sentences = []   # each item: (n_layers, n_heads) array
    distance_all_sentences = []

    for sent_idx, sentence in enumerate(sentences):
        tokens, all_attn_weights = get_attention_for_sentence(model, sp, sentence, device)
        print(f"\nSentence {sent_idx + 1}: {sentence}")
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
                    plot_attention_heatmap(layer_weights, tokens, layer_idx, head_idx, save_path)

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
    print("  ATTENTION ENTROPY (nats) — rows=layer, cols=head")
    print('=' * 60)
    print(mean_entropy)

    print(f"\n{'=' * 60}")
    print("  MEAN ATTENTION DISTANCE (tokens) — rows=layer, cols=head")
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
    plt.title("Mean Attention Distance per Head and Layer")
    plt.xticks(x + width * n_layers / 2, [str(h) for h in range(n_heads)])
    plt.legend(fontsize=7, ncol=2)
    plt.tight_layout()
    distance_plot_path = os.path.join(report_dir, "hindi_attention_distance.png")
    plt.savefig(distance_plot_path, dpi=150)
    plt.close()
    print(f"\nSaved mean-attention-distance plot to {distance_plot_path}")

    # Save raw numbers for the report
    summary = {
        "n_layers": n_layers,
        "n_heads": int(mean_distance.shape[1]),
        "early_layer": early_layer,
        "late_layer": late_layer,
        "mean_entropy_by_layer_head": mean_entropy.tolist(),
        "mean_distance_by_layer_head": mean_distance.tolist(),
    }
    summary_path = os.path.join(report_dir, "hindi_attention_summary.json")
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"Saved attention summary to {summary_path}")

    return summary


if __name__ == "__main__":
    base_dir = os.path.join(os.path.dirname(__file__), '..', '..')
    run_attention_analysis(os.path.abspath(base_dir))
