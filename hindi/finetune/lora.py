"""
WHAT: LoRA (Low-Rank Adaptation) — a cheap way to finetune a pretrained
      model without touching most of its original weights.
WHY:  Full finetuning updates EVERY weight in the model. LoRA instead
      freezes the pretrained weights completely and learns a tiny
      "correction" on top of a few chosen matrices (here: W_Q and W_V in
      each attention block). This correction has far fewer parameters,
      so it trains faster, needs less memory, and is very unlikely to
      overfit on a small finetuning set like our 3,000 SFT examples.
HOW:  For a frozen weight matrix W (shape d_out x d_in), LoRA adds:
          ΔW = B @ A
      where A is (r, d_in) and B is (d_out, r), with r (the "rank") much
      smaller than d_in/d_out. Only A and B are trained; W never changes.
      The layer's output becomes:
          output = W @ x  +  scaling * (B @ A) @ x
                 = original_frozen_output + scaling * lora_correction

⚠️ VIVA: Why initialize B to all zeros?
  At the very start of finetuning, B=0 makes (B @ A) = 0 exactly, so the
  model's output is IDENTICAL to the pretrained model before any LoRA
  training happens. Finetuning then gradually "nudges" the output away
  from the pretrained behavior, instead of starting from a random,
  untrained correction that would initially make outputs worse.

⚠️ VIVA: Why not merge (B @ A) into W for inference?
  Using (W + scaling*(B @ A)) as one merged matrix would give the exact
  same output — but we keep them as two separate matmuls, added together,
  on purpose:
    1. Transparency: lora_A/lora_B stay visible as their own parameters,
       so it's easy to point at exactly what finetuning changed.
    2. Tiny checkpoints: save_lora_checkpoint() only saves lora_A/lora_B
       (a few hundred KB), not a modified copy of the whole base model.
    3. Swappable adapters: W never changes, so the same frozen base model
       can reuse a different LoRA adapter, or none at all, with no
       "unmerge" step needed first.
    4. The extra matmul this costs is negligible at this model's size —
       merging is a real production-inference optimization, but isn't
       worth the complexity here.

⚠️ VIVA: What rank (r) does this project actually use?
  This module doesn't hardcode one — `r` is a free parameter (default
  r=8 below is just this class's generic default, used when no caller
  specifies one). train_sft.py's run_sft() is called once per candidate
  rank (r=4, 8, 16, each with alpha=2r so scaling=alpha/r stays constant
  across all three) and the three are compared by HELD-OUT VALIDATION
  LOSS, not training loss — training loss would unfairly favor the
  higher-rank adapter just for having more capacity to memorize a small
  SFT set, not for generalizing better. r=16 came out lowest
  (val loss 3.5867 vs. 3.6069 for r=8 and 3.6260 for r=4) and is the
  checkpoint (lora_r16.pt) actually used for this project's reported
  results and attention analysis.
"""

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    """
    Wraps an existing nn.Linear layer with a LoRA correction.

    The ORIGINAL linear layer (passed in as `base_linear`) keeps its
    pretrained weights untouched — this class never modifies them. Only
    the two small new matrices `lora_A` and `lora_B` are meant to be
    trained (see freeze_non_lora_parameters() below, which must be called
    separately to actually mark everything else as frozen).
    """

    def __init__(self, base_linear, r=8, alpha=None, dropout=0.0):
        super().__init__()
        assert isinstance(base_linear, nn.Linear), \
            "LoRALinear can only wrap an nn.Linear layer"

        self.base = base_linear  # the original, pretrained Linear(d_in, d_model)

        # ⚠️ VIVA: nn.Linear stores its weight as shape (out_features, in_features)
        d_out, d_in = self.base.weight.shape

        self.r = r
        # alpha controls the STRENGTH of the LoRA correction once learned.
        # alpha = r (our default) is a common, simple choice — it makes
        # scaling = alpha / r = 1, so the correction isn't artificially
        # shrunk or amplified beyond what A and B themselves learn.
        self.alpha = alpha if alpha is not None else r
        self.scaling = self.alpha / self.r

        # The two small learned matrices. r=8 here means each is tiny
        # compared to the original (d_model, d_model) = (384, 384) matrix:
        #   lora_A: (8, 384) =  3,072 params
        #   lora_B: (384, 8) =  3,072 params
        #   total per matrix: 6,144 params, vs 147,456 for full finetuning
        #   of that same matrix — about 4% of the cost.
        #
        # ⚠️ VIVA: device=self.base.weight.device matters because
        # apply_lora_to_attention() is called AFTER the pretrained model
        # has already been moved to GPU (model.to(device) happens during
        # checkpoint loading). A brand-new nn.Parameter defaults to CPU —
        # without this, lora_A/lora_B would sit on the CPU while every
        # other tensor in the model is on CUDA, and the matmul in
        # forward() below would crash with a device-mismatch error.
        base_device = self.base.weight.device
        self.lora_A = nn.Parameter(torch.zeros(r, d_in, device=base_device))
        self.lora_B = nn.Parameter(torch.zeros(d_out, r, device=base_device))

        # A gets a small random init (so it has SOME useful starting
        # direction to learn from); B starts at all zeros (see docstring
        # above for why).
        nn.init.kaiming_uniform_(self.lora_A, a=5 ** 0.5)
        nn.init.zeros_(self.lora_B)

        # Dropout applied only to the LoRA path, not the frozen base path —
        # a standard LoRA detail that adds a small amount of regularization
        # to the part that's actually being trained.
        self.lora_dropout = nn.Dropout(dropout)

    def forward(self, x):
        # The frozen, pretrained computation — unchanged from before LoRA.
        base_out = self.base(x)

        # The learned correction: x -> (r-dimensional bottleneck) -> back to d_out
        # x @ A^T has shape (..., r); then @ B^T brings it back to (..., d_out)
        lora_out = self.lora_dropout(x) @ self.lora_A.t() @ self.lora_B.t()

        # ⚠️ VIVA: We add base_out + correction here rather than merging
        # (B @ A) into self.base.weight once and doing a single matmul.
        # See the module docstring above ("Why not merge...") for why.
        return base_out + self.scaling * lora_out


def apply_lora_to_attention(model, r=8, alpha=None, dropout=0.0,
                             target_matrices=('W_Q', 'W_V')):
    """
    Replace W_Q and W_V in every Transformer block's attention with a
    LoRALinear wrapper around the existing (pretrained) weights.

    ⚠️ VIVA: Why only W_Q and W_V, not also W_K and W_O?
    The original LoRA paper found W_Q + W_V gives most of the benefit of
    adapting attention, at a fraction of the parameter cost of adapting
    all four matrices. Since our model is already tiny, this keeps the
    LoRA-trainable parameter count very small and simple to reason about.
    """
    for block in model.blocks:
        attn = block.attention
        for name in target_matrices:
            original_linear = getattr(attn, name)
            setattr(attn, name, LoRALinear(original_linear, r=r, alpha=alpha,
                                            dropout=dropout))
    return model


def freeze_non_lora_parameters(model):
    """
    Mark every parameter EXCEPT the LoRA matrices (lora_A, lora_B) as
    non-trainable.

    ⚠️ VIVA: Must be called AFTER apply_lora_to_attention(), since that
    function is what creates the lora_A/lora_B parameters in the first
    place — calling this first would have nothing LoRA-related to spare.
    """
    for name, param in model.named_parameters():
        if 'lora_' not in name:
            param.requires_grad = False


def get_lora_parameters(model):
    """Return only the trainable LoRA parameters, for the optimizer."""
    return [p for name, p in model.named_parameters() if 'lora_' in name]


def count_trainable_parameters(model):
    """How many parameters will actually be updated during SFT."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_lora_checkpoint(model, path, r, alpha, target_matrices, step=None):
    """
    Save ONLY the small LoRA weights (not the whole ~26.7M-parameter base
    model) — this checkpoint file should be a few hundred KB, not 100MB+.
    """
    lora_state = {
        name: tensor for name, tensor in model.state_dict().items()
        if 'lora_' in name
    }
    torch.save({
        'lora_state_dict': lora_state,
        'r': r,
        'alpha': alpha,
        'target_matrices': target_matrices,
        'step': step,
    }, path)
    print(f"Saved LoRA checkpoint ({len(lora_state)} tensors) to {path}")


def load_lora_checkpoint(model, path, device='cpu'):
    """
    Re-apply LoRA to `model` (a freshly-loaded PRETRAINED base model, with
    no LoRA applied yet) using the settings saved in the checkpoint, then
    load the trained LoRA weights into it.
    """
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    apply_lora_to_attention(
        model,
        r=checkpoint['r'],
        alpha=checkpoint['alpha'],
        target_matrices=checkpoint['target_matrices'],
    )
    model.load_state_dict(checkpoint['lora_state_dict'], strict=False)
    model = model.to(device)
    print(f"Loaded LoRA checkpoint from step {checkpoint.get('step', '?')} ({path})")
    return model
