"""vLLM plugin for the online-RL spike on Mistral Small 4 (see spike_online_rl/README.md).

vLLM loads it in every process through the `vllm.general_plugins` entry point declared in the dist-info folder next
to this package, so nothing gets pip-installed: the folder only has to be on PYTHONPATH. It registers three things,
and none of them changes vLLM unless a run asks for it:

- `SpikeMistral4ForCausalLM`, a text-tower class for transformers-format Mistral 4, used only when a config's
  text_config names it (the `adapter` routes pass that through hf_overrides);
- the `spike_disk` weight-transfer backend, used only with WeightTransferConfig(backend="spike_disk");
- with SPIKE_MISTRAL4_MLA=1, vLLM's MLA switch for the `mistral4` model type. vLLM 0.32.0 turns MLA on by
  model_type and lists the DeepSeek family, not Mistral 4, whose attention is the same.
"""

from __future__ import annotations

import logging
import os

ARCHITECTURE = "SpikeMistral4ForCausalLM"
ENGINE = "spike_disk"
MLA_ENV = "SPIKE_MISTRAL4_MLA"
ENTRY_POINT = "mistral4_spike"

logger = logging.getLogger(__name__)
_registered = False


def register() -> None:
    global _registered
    if _registered:
        return
    _registered = True

    from vllm import ModelRegistry

    if ARCHITECTURE not in ModelRegistry.get_supported_archs():
        ModelRegistry.register_model(ARCHITECTURE, "vllm_mistral4_spike.model:SpikeMistral4ForCausalLM")

    from vllm.distributed.weight_transfer import WeightTransferEngineFactory

    try:
        WeightTransferEngineFactory.register_engine(
            ENGINE, "vllm_mistral4_spike.disk_engine", "DiskWeightTransferEngine"
        )
    except ValueError:  # already registered in this process
        pass

    if os.environ.get(MLA_ENV) == "1":
        _treat_mistral4_as_mla()


def _treat_mistral4_as_mla() -> None:
    from vllm.transformers_utils import model_arch_config_convertor as convertor

    base = convertor.ModelArchConfigConvertorBase
    original = base.is_deepseek_mla
    if getattr(original, "_spike_mistral4", False):
        return

    def is_deepseek_mla(self) -> bool:
        if getattr(self.hf_text_config, "model_type", None) == "mistral4":
            return getattr(self.hf_text_config, "kv_lora_rank", None) is not None
        return original(self)

    is_deepseek_mla._spike_mistral4 = True
    base.is_deepseek_mla = is_deepseek_mla
    logger.info("vllm_mistral4_spike: mistral4 text configs now use MLA")
