"""The serving routes the spike compares. Plain data, importable without vLLM."""

from __future__ import annotations

ADAPTER_ARCHITECTURE = "SpikeMistral4ForCausalLM"

ROUTES: dict[str, dict] = {
    "transformers": {
        "model_impl": "transformers",
        "mla": True,
        "parallel": "tp",
        "text_architecture": None,
        "about": "vLLM's generic Transformers backend: transformers' own Mistral 4 code on vLLM kernels, no model "
        "code of ours. MLA on, so its MLA fuser shards attention by head; Mistral 4's TP plan covers only the MLPs. "
        "Fails to load under tensor parallelism on vLLM 0.32.0 (the Pixtral vision tower's attention is sharded but "
        "its forward keeps all 16 heads); transformers_pp avoids that.",
    },
    "adapter": {
        "model_impl": "auto",
        "mla": True,
        "parallel": "tp",
        "text_architecture": ADAPTER_ARCHITECTURE,
        "about": "vLLM's native DeepSeek-V3 classes, which already serve the Mistral-native release, fed "
        "transformers names and config through the spike plugin. MLA on.",
    },
    "adapter_mha": {
        "model_impl": "auto",
        "mla": False,
        "parallel": "tp",
        "text_architecture": ADAPTER_ARCHITECTURE,
        "about": "The adapter with plain multi-head attention in place of MLA: fewer moving parts, 25x the KV cache.",
    },
    "transformers_pp": {
        "model_impl": "transformers",
        "mla": False,
        "parallel": "pp",
        "text_architecture": None,
        "about": "The Transformers backend split into pipeline stages, so no layer is sharded: closest to "
        "transformers itself, slowest to generate.",
    },
}

DEFAULT_ROUTES = ("adapter",)  # `transformers` fails to load under TP on vLLM 0.32.0 (run 20261202-165257)
