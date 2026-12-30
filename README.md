# Hindi Transformer LM — Built from Scratch

A ~26.7M-parameter decoder-only Transformer language model for Hindi, implemented
from scratch in PyTorch — tokenizer, architecture, training loop, LoRA
finetuning, and evaluation suite, with no `nn.Transformer*` modules and no
HuggingFace model classes.

This project was originally scoped against a university course's LM/agents
assignment, but is maintained here as a standalone portfolio project: a
complete, working, from-scratch LLM pipeline, with honest evaluation
(including where it falls short) rather than a polished-looking demo.

## What's in here

- A GPT-style decoder-only Transformer, with every component — token/position
  embeddings, multi-head causal self-attention, the feed-forward block,
  pre-norm residual connections, a weight-tied output head — written by hand
  in PyTorch primitives (`nn.Linear`, `nn.Embedding`, `nn.LayerNorm`, `nn.Dropout`).
- A SentencePiece tokenizer trained from scratch on the project's own corpus.
- A full pretraining run (~56.8K steps) with checkpoint/optimizer/scheduler
  resume support.
- A LoRA supervised-finetuning pipeline, including a 3-way rank comparison
  (r=4/8/16) picked by held-out validation loss.
- An evaluation suite: perplexity/bits-per-byte, BLEU/chrF/chrF++/ROUGE-L,
  diversity diagnostics, and self-implemented attention analysis (heatmaps,
  entropy, mean attention distance) — run both before and after finetuning.
- A [plain-language architecture walkthrough](docs/architecture/index.html)
  explaining every tensor shape and design decision, shape-by-shape.

## Architecture

| Hyperparameter | Value |
|---|---|
| `d_model` (width) | 384 |
| `n_heads` | 6 (`d_k` = 64) |
| `n_layers` | 8 |
| `d_ff` (feed-forward width) | 1536 (4× `d_model`) |
| `vocab_size` | 32,000 |
| `max_seq_len` | 512 |
| `dropout` | 0.1 |
| Positional encoding | learned absolute |
| Output head | tied with token embedding |
| **Total parameters** | **~26.7M** |

Full design rationale (why pre-norm, why 384 over 512, why tied embeddings,
how attention shapes flow through the model) is in
[`docs/architecture/index.html`](docs/architecture/index.html).

## Data & tokenizer

- **Corpus**: ~2.2B characters (~512M tokens across train/val/test) of Hindi
  text — 141,419 manually scraped documents (~7.5% of total characters) merged
  with Hindi Wikipedia and `ai4bharat/sangraha` from Hugging Face, NFC-normalized
  and deduplicated.
- **Splits**: train / val / test, ~6.48M / 360K / 360K lines respectively.
- **Tokenizer**: SentencePiece BPE, 32,000-token vocabulary, trained from
  scratch on the train split (no pretrained tokenizer used). 1.23 tokens/word
  average fertility, 0.18% unknown-token rate on held-out text, 4.25 characters/token.
- **Data + tokenizer files**: [Google Drive folder](https://drive.google.com/drive/folders/1LXqAq9xqI8gn1f3Jmp-odmJf5D7_kzML?usp=sharing)
  (train/val/test.txt, dataset stats) · [Tokenizer files](https://drive.google.com/drive/folders/1SXvX44mc2jUbXrmIMYdMABplzLdqqqmn?usp=sharing)
  (`hindi_sp.model`, `.vocab`, tokenizer stats)

## Pretraining

Trained with AdamW, 2 epochs, linear warmup over 2,000 steps, gradient
clipping at 1.0, checkpointing and validation every 1,000 steps. Ran to step
56,798; best validation checkpoint at **step 56,000**.

- **Pretrained checkpoint**: [`best/latest.pt`](https://drive.google.com/file/d/1D9ekgKpDr8n-h5h0Uslr4f2-dU138P0K/view?usp=sharing)
  (includes model weights, optimizer state, scheduler state, training step, config)

## Evaluation (pretrained model)

**Intrinsic metrics** (test set, first 2M tokens):

| Metric | Value |
|---|---|
| Cross-entropy loss | 3.9504 nats |
| Perplexity (PPL) | 51.95 |
| Bits-per-byte (BPB) | 0.5227 |

**Generation quality**, greedy and at temperatures 0.5/1.0/1.5, scored against
held-out reference continuations:

| Decoding | BLEU | chrF | chrF++ | ROUGE-L | Repetition rate (4-gram) | Distinct-1 | Distinct-2 |
|---|---|---|---|---|---|---|---|
| Greedy (temp=0.0) | 1.30 | 15.19 | 13.09 | 0.00 | 0.449 | 0.247 | 0.464 |
| temp=0.5 | 0.44 | 14.48 | 12.79 | 0.00 | 0.088 | 0.394 | 0.774 |
| temp=1.0 | 0.55 | 17.65 | 15.10 | 0.00 | 0.003 | 0.653 | 0.968 |
| temp=1.5 | 0.13 | 15.43 | 12.28 | 0.00 | 0.000 | 0.894 | 1.000 |

**Honest read of these numbers**: greedy decoding is noticeably repetitive
(44.9% repeated 4-grams) — a well-known failure mode of small LMs under
greedy decoding, not a bug. BLEU and ROUGE-L are close to zero across the
board; both are n-gram-overlap metrics against a *single* reference
continuation, which is a poor fit for open-ended generation where many
different continuations are equally valid — chrF (character-level) is more
informative here. `generate()` was later given an optional
`repetition_penalty` parameter as a lightweight, no-retraining mitigation for
the greedy-decoding repeat loop.

## LoRA finetuning

LoRA adapters (rank `r`, `alpha = 2r`) were added to `W_Q` and `W_V` in every
attention block, with the pretrained base model kept entirely frozen — only
the small low-rank correction matrices are trained. Finetuned on a
reasoning-flavored subset of `FreedomIntelligence/alpaca-gpt4-hindi`
(3,000 examples, 1,800 after an 90/10 train/val split and length filtering).

Three ranks were compared by **held-out validation loss** (not training loss,
which would unfairly favor higher rank just for having more capacity to
memorize a small training set):

| Rank (r) | alpha | Final validation loss |
|---|---|---|
| 4 | 8 | 3.6260 |
| 8 | 16 | 3.6069 |
| **16** | **32** | **3.5867** (best) |

- **Best LoRA checkpoint (r=16)**: [`lora_r16.pt`](https://drive.google.com/file/d/1UvAoFt6CS3NzRpINiJqKOby4OWoLDayg/view?usp=sharing)

**Honest read**: validation loss improves only modestly across epochs
(3.638 → 3.605 → 3.587) and generations remain repetitive post-finetune. This
is expected given the small finetuning set (1,800 training examples) relative
to the task — the comparison methodology (val-loss-based rank selection) is
the main thing being demonstrated here, not a dramatic quality jump.

## Attention analysis

Multi-head attention was implemented from scratch specifically so every
attention weight is inspectable. For both the pretrained and the best-LoRA
finetuned model, heatmaps (early layer 0 and late layer 7, all 6 heads),
per-head attention entropy, and mean attention distance were computed on
held-out Hindi sentences.

**Every head specializes differently, even within one layer** — mean attention
distance across all 8 layers × 6 heads (pretrained model), ranging from
heads that barely look past the previous token to heads that average over
3 tokens back:

![Mean attention distance per head and layer](report/hindi_attention_distance.png)

**Contrast between a local head and a long-range head** (both post-finetune,
same held-out sentence "भारत एक विविधताओं से भरा देश है।" — "India is a country
full of diversities"): Layer 0 Head 4 attends mostly to nearby/diagonal
positions (a local/positional head), while Layer 7 Head 2 consistently
anchors almost all of its attention back to the first token of the sentence
regardless of query position (a long-range, content-independent "attention
sink" pattern):

<table>
<tr>
<td><img src="report/attention_heatmaps_finetuned/layer0_head4.png" alt="Layer 0 Head 4 attention heatmap (local/positional)" width="420"></td>
<td><img src="report/attention_heatmaps_finetuned/layer7_head2.png" alt="Layer 7 Head 2 attention heatmap (long-range, attention-sink)" width="420"></td>
</tr>
</table>

**What finetuning changed**: comparing layer 7 (closest to the output head)
pretrained vs. finetuned, head-by-head:

![Mean attention distance, pretrained vs finetuned, layer 7](report/hindi_attention_comparison.png)

**Finding**: both models show a mix of local/positional heads (mean attention
distance < 2 tokens) and long-range/content-based heads across all 8 layers.
LoRA finetuning produced small, mixed shifts in mean attention distance
(roughly ±0.1–0.3 tokens per head) rather than a dramatic restructuring —
consistent with LoRA being a small, low-rank correction on top of a frozen
base model, not a full retrain. Interestingly, Layer 7 Head 2 (the
attention-sink head shown above) is also the head that shifted the *most*
(+0.27 tokens) — finetuning made its already-strong sink behavior slightly
stronger.

## Repository structure

```
SLM_project/
├── README.md                      # this file
├── SLM_pretraining.ipynb          # Colab notebook — runs the whole pipeline
├── docs/architecture/index.html   # plain-language architecture walkthrough
├── report/                        # evaluation outputs (JSON summaries, plots)
└── hindi/
    ├── configs/                   # ModelConfig (hyperparameters)
    ├── data/                      # scraping + corpus prep scripts
    ├── tokenizer/                 # SentencePiece training script
    ├── model/                     # attention, feed-forward, Transformer block/model
    ├── train/                     # training loop, dataset loader, checkpointing
    ├── finetune/                  # LoRA implementation, SFT dataset, training
    └── eval/                      # generation, metrics, generation-quality, attention analysis
```

## How to reproduce

Open [`SLM_pretraining.ipynb`](SLM_pretraining.ipynb) in Google Colab. Cells
are organized so you don't have to rerun the expensive stages (data prep,
tokenizer training, pretraining) — their outputs already exist on Drive.

1. **Mount Drive + install deps** — always run first.
2. **Sync code from GitHub** — pulls the latest code from this repo into the
   Drive-mounted project folder.
3. **Verify GPU and data** — sanity check.
4. *(Skip — already done)* Data preparation, tokenizer training, pretraining.
   These cells are gated behind a guard cell so they don't run by accident
   and overwrite the existing checkpoints/tokenizer.
5. **Run generation** / **Phase 2 evaluation cells** (perplexity/BPB,
   generation quality, attention analysis) — CPU-only is fine, these are
   inference-only.
6. **Phase 3: LoRA rank comparison** — trains and compares ranks 4/8/16
   (needs GPU for reasonable runtime; CPU works but is slow).
7. **Phase 3: Post-finetune attention analysis** — reuses the saved best LoRA
   checkpoint; CPU is fine here too.

## Known limitations

This is a small model (~26.7M params) trained on a modest corpus (~512M
tokens) on free/low-cost Colab compute — not a production LLM, and the
results are reported here without inflating them:

- Greedy decoding is noticeably repetitive; sampling at moderate temperature
  (0.5–1.0) produces more varied but less factually coherent text.
- BLEU/ROUGE-L scores are low because they're a poor fit for open-ended
  generation evaluated against a single reference — chrF and the diversity
  diagnostics are more informative here.
- The LoRA finetuning set is small (1,800 training examples after splitting),
  so finetuning gains are modest rather than dramatic.
- The attention-analysis conclusions are based on a small number of example
  sentences, intended to be illustrative (and reproducible) rather than a
  large-scale probing study.
