"""Mistral Small 4's attention temperature: what transformers computes from a config, and Mistral's own setting.

transformers' Mistral4Attention multiplies its softmax scale by mscale(factor, mscale_all_dim)² whenever the config
sets `mscale_all_dim` (`yarn_apply_mscale`), and its rotary embedding scales cos and sin by `attention_factor`. With
the Hub config (factor 128, mscale 1.0, mscale_all_dim 1.0) every attention logit comes out 2.206 times larger than
Mistral's own stack makes it: params.json says `apply_scale: false`, and vLLM and SGLang serve the release with no
factor. Here that setting is "native", and what a checkpoint's config gives is "config".

Two ways to get native:
- on a loaded model, `apply(model, "native")` (the eval does this; the spike's `no_mscale` variant is the same change);
- in a checkpoint's config, `native_rope_parameters()`: `mscale_all_dim: 0.0` and `attention_factor: 1.0`, both.
  With `mscale_all_dim: 0` alone, transformers falls back to attention_factor = mscale(factor) = 1.485 on cos and
  sin, so the RoPE half of each logit is still 2.206 times larger. That is the fix Mistral used for Medium 3.5's
  dense attention, and it does not carry over to MLA.

Everything above `apply` is plain Python and imports nothing heavy.
"""

from __future__ import annotations

import math

SCALES = ("config", "native")
# What the checkpoint's config gave, kept on each module so that apply(model, "config") restores it.
_CONFIG_SCALING = "_ocr_config_scaling"
_CONFIG_COS_SIN = "_ocr_config_cos_sin"


def yarn_mscale(scale: float, mscale: float = 1.0) -> float:
    """transformers' yarn_get_mscale: 0.1 * mscale * ln(scale) + 1, and 1 for scale <= 1."""
    return 1.0 if scale <= 1 else 0.1 * mscale * math.log(scale) + 1.0


def text_rope_parameters(config: dict) -> dict:
    """The text tower's rope_parameters from a config.json dict (composite or text-only)."""
    text = config.get("text_config", config)
    return dict(text.get("rope_parameters") or text.get("rope_scaling") or {})


def predicted(rope_parameters: dict) -> dict:
    """The factors transformers 5.2x derives from `rope_parameters` for Mistral 4 attention, relative to native.

    softmax  what yarn_apply_mscale multiplies qk_head_dim**-0.5 by
    cos_sin  the rotary embedding's attention_scaling (_compute_yarn_parameters)
    nope     the resulting factor on the no-RoPE part of each attention logit (= softmax)
    rope     the resulting factor on the RoPE part (= softmax * cos_sin²)
    """
    rope_type = rope_parameters.get("rope_type") or rope_parameters.get("type") or "default"
    if rope_type == "default":
        return {"rope_type": rope_type, "softmax": 1.0, "cos_sin": 1.0, "nope": 1.0, "rope": 1.0}
    factor = float(rope_parameters["factor"])
    mscale = rope_parameters.get("mscale")
    mscale_all_dim = rope_parameters.get("mscale_all_dim")
    softmax = yarn_mscale(factor, float(mscale_all_dim)) ** 2 if mscale_all_dim else 1.0
    cos_sin = rope_parameters.get("attention_factor")
    if cos_sin is None:
        if mscale and mscale_all_dim:
            cos_sin = yarn_mscale(factor, float(mscale)) / yarn_mscale(factor, float(mscale_all_dim))
        else:
            cos_sin = yarn_mscale(factor)
    cos_sin = float(cos_sin)
    return {"rope_type": rope_type, "softmax": softmax, "cos_sin": cos_sin, "nope": softmax,
            "rope": softmax * cos_sin**2}


def is_native(rope_parameters: dict, tolerance: float = 1e-9) -> bool:
    factors = predicted(rope_parameters)
    return abs(factors["nope"] - 1.0) <= tolerance and abs(factors["rope"] - 1.0) <= tolerance


def native_rope_parameters(rope_parameters: dict) -> dict:
    """The same rope_parameters with Mistral's own temperature: no softmax factor and unscaled cos/sin."""
    native = dict(rope_parameters)
    native["mscale_all_dim"] = 0.0
    native["attention_factor"] = 1.0
    return native


def apply(model, scale: str) -> dict:
    """Set every Mistral 4 attention of a loaded model to `scale`.

    native  softmax scale qk_head_dim**-0.5 and cos/sin unscaled, whatever the config says
    config  what the checkpoint's config gave (restores an earlier "native")

    Pixtral's attention is left alone. Raises when the model has no Mistral 4 attention or rotary module, so a
    renamed class never passes silently. The forward reads both values at call time, so no reload is needed.
    """
    if scale not in SCALES:
        raise ValueError(f"unknown attention scale {scale!r}; choose from {SCALES}")
    attention = rotary = 0
    softmax = cos_sin = None
    for module in model.modules():
        kind = type(module).__name__
        if kind == "Mistral4Attention" and hasattr(module, "qk_head_dim") and hasattr(module, "scaling"):
            if not hasattr(module, _CONFIG_SCALING):
                setattr(module, _CONFIG_SCALING, module.scaling)
            module.scaling = module.qk_head_dim**-0.5 if scale == "native" else getattr(module, _CONFIG_SCALING)
            softmax = module.scaling * module.qk_head_dim**0.5
            attention += 1
        elif kind == "Mistral4RotaryEmbedding" and hasattr(module, "attention_scaling"):
            if not hasattr(module, _CONFIG_COS_SIN):
                setattr(module, _CONFIG_COS_SIN, module.attention_scaling)
            module.attention_scaling = 1.0 if scale == "native" else getattr(module, _CONFIG_COS_SIN)
            cos_sin = float(module.attention_scaling)
            rotary += 1
    if not attention or not rotary:
        raise RuntimeError(f"found {attention} Mistral4Attention and {rotary} Mistral4RotaryEmbedding modules; "
                           "the attention-scale switch only knows transformers' Mistral 4 classes")
    return {"scale": scale, "attention_modules": attention, "rotary_modules": rotary,
            "softmax": round(softmax, 6), "cos_sin": round(cos_sin, 6)}
