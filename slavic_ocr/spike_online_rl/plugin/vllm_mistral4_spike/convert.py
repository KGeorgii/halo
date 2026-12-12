"""Pure helpers for serving a transformers-format Mistral 4 text tower with vLLM's DeepSeek-V3 code.

No vLLM or torch import here, so these run and get tested anywhere: tensors are only sliced, and numpy arrays slice
the same way torch tensors do.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Iterator
from typing import Any

# transformers 5 keeps a layer's routed experts as two 3-D banks, in F.linear convention:
#   mlp.experts.gate_up_proj [E, 2M, H]  (the M gate rows, then the M up rows)    mlp.experts.down_proj [E, H, M]
# vLLM's DeepSeek loader takes experts one at a time (experts.{e}.gate_proj.weight, ...), as DeepSeek checkpoints
# store them. Halo pushes the banks under these same names during a sync, so the split runs on every update too.
FUSED_EXPERT_BANK = re.compile(r"^(?P<prefix>.+\.mlp\.experts)\.(?P<bank>gate_up_proj|down_proj)$")

# The rope_parameters keys vLLM's DeepSeek rotary embedding and MLA scale read. Everything else is dropped.
DEEPSEEK_ROPE_KEYS = (
    "rope_type",
    "rope_theta",
    "factor",
    "original_max_position_embeddings",
    "beta_fast",
    "beta_slow",
    "mscale",
    "mscale_all_dim",
)


def split_fused_experts(weights: Iterable[tuple[str, Any]]) -> Iterator[tuple[str, Any]]:
    """Yield per-expert (name, tensor) pairs for fused expert banks; pass every other weight through unchanged."""
    for name, tensor in weights:
        match = FUSED_EXPERT_BANK.match(name)
        if match is None:
            yield name, tensor
            continue
        prefix, shape = match["prefix"], tuple(tensor.shape)
        if len(shape) != 3:
            raise ValueError(f"{name}: expected a 3-D expert bank, got shape {shape}")
        if match["bank"] == "gate_up_proj":
            if shape[1] % 2:
                raise ValueError(f"{name}: gate_up_proj needs an even row count, got {shape}")
            half = shape[1] // 2
            for expert in range(shape[0]):
                yield f"{prefix}.{expert}.gate_proj.weight", tensor[expert, :half]
                yield f"{prefix}.{expert}.up_proj.weight", tensor[expert, half:]
        else:
            for expert in range(shape[0]):
                yield f"{prefix}.{expert}.down_proj.weight", tensor[expert]


def yarn_mscale(scale: float, mscale: float) -> float:
    return 1.0 if scale <= 1 else 0.1 * mscale * math.log(scale) + 1.0


def deepseek_rope_view(rope_parameters: dict | None) -> tuple[dict, dict | None, list[str]]:
    """Translate transformers' Mistral 4 `rope_parameters` into what vLLM's DeepSeek-V2/V3 code reads.

    Returns (rope_parameters, llama_4_scaling, notes).

    - `partial_rotary_factor` is dropped. transformers multiplies it into head_dim (qk_nope + qk_rope) to get the
      rotary width, while vLLM's DeepSeek attention already passes qk_rope_head_dim as the head size; keeping the
      factor would rotate only half of the rotary dimensions.
    - `llama_4_scaling_beta` with `original_max_position_embeddings` becomes vLLM's `llama_4_scaling` dict, the
      config key vLLM's DeepSeek model reads for the logarithmic query scale.
    - `attention_factor` is dropped. Set to 1.0 it makes vLLM pick `deepseek_llama_scaling`, which skips the mscale²
      softmax factor that transformers' Mistral4Attention applies whenever mscale_all_dim is set. Without it vLLM
      uses `deepseek_yarn` and scales cos/sin by mscale(mscale) / mscale(mscale_all_dim), which is what transformers
      derives when no attention_factor is given; a note flags a value that disagrees with that ratio.
    """
    params = dict(rope_parameters or {})
    notes: list[str] = []
    if "rope_type" not in params and "type" in params:
        params["rope_type"] = params.pop("type")

    llama_4_scaling = None
    beta = params.get("llama_4_scaling_beta")
    if beta is not None:
        original = params.get("original_max_position_embeddings")
        if original is None:
            raise ValueError("rope_parameters has llama_4_scaling_beta but no original_max_position_embeddings")
        llama_4_scaling = {"original_max_position_embeddings": int(original), "beta": float(beta)}

    attention_factor = params.get("attention_factor")
    if attention_factor is not None and params.get("rope_type", "default") != "default":
        factor = float(params.get("factor", 1.0))
        ratio = yarn_mscale(factor, float(params.get("mscale", 1.0))) / yarn_mscale(
            factor, float(params.get("mscale_all_dim", 0.0))
        )
        if abs(float(attention_factor) - ratio) > 1e-6:
            notes.append(
                f"attention_factor={attention_factor} differs from the mscale ratio {ratio:.6f} vLLM's deepseek_yarn "
                "applies to cos/sin: expect a parity gap"
            )

    dropped = sorted(set(params) - set(DEEPSEEK_ROPE_KEYS))
    if dropped:
        notes.append(f"rope_parameters keys left out of vLLM's DeepSeek view: {dropped}")
    view = {key: params[key] for key in DEEPSEEK_ROPE_KEYS if key in params}
    return view, llama_4_scaling, notes
