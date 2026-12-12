"""Mistral 4 text tower for vLLM, built on vLLM's own DeepSeek-V3 implementation.

These are the classes vLLM already uses to serve the Mistral-native release of Mistral Small 4
(`MistralLarge3ForCausalLM` is a `DeepseekV3ForCausalLM` with a name map). What a transformers-format checkpoint,
and so a Halo export, needs on top is a config view and per-expert weights. vLLM 0.32.0 registers no
Mistral4ForCausalLM, so the composite Mistral3ForConditionalGeneration finds no class for that text tower;
serve one with
    LLM(model=..., hf_overrides={"text_config": {"architectures": ["SpikeMistral4ForCausalLM"]}})
"""

from __future__ import annotations

import logging
from collections.abc import Iterable

import torch
from vllm.config import VllmConfig
from vllm.model_executor.models.deepseek_v2 import DeepseekV3ForCausalLM

from .convert import deepseek_rope_view, split_fused_experts

logger = logging.getLogger(__name__)
_CONVERTED = "_spike_deepseek_view"


def _set(config, name: str, value) -> None:
    try:
        setattr(config, name, value)
    except Exception:  # noqa: BLE001 - a strict config class may refuse an undeclared attribute
        object.__setattr__(config, name, value)


class SpikeMistral4ForCausalLM(DeepseekV3ForCausalLM):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        config = vllm_config.model_config.hf_config
        if not getattr(config, _CONVERTED, False):  # once per process: the view drops the keys it reads
            rope, llama_4_scaling, notes = deepseek_rope_view(config.rope_parameters)
            _set(config, "rope_parameters", rope)
            _set(config, "llama_4_scaling", llama_4_scaling)
            _set(config, _CONVERTED, True)
            for note in notes:
                logger.warning("SpikeMistral4ForCausalLM: %s", note)
            logger.info(
                "SpikeMistral4ForCausalLM: rope_parameters=%s llama_4_scaling=%s use_mla=%s",
                rope,
                llama_4_scaling,
                vllm_config.model_config.use_mla,
            )
        super().__init__(vllm_config=vllm_config, prefix=prefix)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        return super().load_weights(split_fused_experts(weights))
