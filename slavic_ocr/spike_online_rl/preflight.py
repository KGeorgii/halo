"""Cheap CPU checks in the vLLM image, run before any GPU job starts.

They catch what would otherwise surface minutes into a billed 8-GPU job: the plugin doesn't load, the adapter or
the disk weight-transfer backend doesn't import against this vLLM, or this image's transformers can't read the
checkpoint config.
"""

from __future__ import annotations

import json
import os
import sys
import traceback
from collections.abc import Callable
from pathlib import Path

HALO_PATCH_DIR = "/opt/vllm_patches"
LLM_METHODS = ("init_weight_transfer_engine", "start_weight_update", "update_weights", "finish_weight_update",
               "collective_rpc")


def _versions() -> str:
    found = []
    for module in ("vllm", "torch", "transformers"):
        found.append(f"{module} {__import__(module).__version__}")
    return ", ".join(found)


def _entry_point() -> str:
    from importlib.metadata import entry_points

    values = [entry.value for entry in entry_points(group="vllm.general_plugins")]
    if "vllm_mistral4_spike:register" not in values:
        raise RuntimeError(f"vllm.general_plugins has {values}; PYTHONPATH={os.environ.get('PYTHONPATH')}")
    return f"vllm.general_plugins: {values}"


def _register() -> str:
    import vllm_mistral4_spike
    from vllm import ModelRegistry

    vllm_mistral4_spike.register()
    if vllm_mistral4_spike.ARCHITECTURE not in ModelRegistry.get_supported_archs():
        raise RuntimeError(f"{vllm_mistral4_spike.ARCHITECTURE} is not in vLLM's model registry")
    return f"{vllm_mistral4_spike.ARCHITECTURE} registered"


def _adapter() -> str:
    from vllm_mistral4_spike.model import SpikeMistral4ForCausalLM

    return " -> ".join(cls.__name__ for cls in SpikeMistral4ForCausalLM.__mro__[:4])


def _disk_engine() -> str:
    from vllm_mistral4_spike.disk_engine import DiskWeightTransferEngine

    return DiskWeightTransferEngine.__mro__[1].__name__


def _halo_patches() -> str:
    hooked = any(type(finder).__name__ == "_PatchOnImport" for finder in sys.meta_path)
    present = os.path.isdir(HALO_PATCH_DIR)
    if not (hooked and present):
        return f"WARNING: Halo's vLLM patches not active (dir present: {present}, hook installed: {hooked})"
    return f"{HALO_PATCH_DIR} on the path, import hook installed"


def _config(model_dir: str) -> Callable[[], str]:
    def check() -> str:
        from transformers import AutoConfig

        config = AutoConfig.from_pretrained(model_dir)
        text = config.get_text_config()
        if text.model_type != "mistral4":
            raise RuntimeError(f"text tower model_type is {text.model_type!r}, expected 'mistral4'")
        return (f"{type(config).__name__} / {type(text).__name__}: {text.num_hidden_layers} layers, "
                f"{text.n_routed_experts} experts, kv_lora_rank {text.kv_lora_rank}, "
                f"rope_parameters {dict(text.rope_parameters or {})}")

    return check


def _adapter_view(model_dir: str) -> Callable[[], str]:
    def check() -> str:
        from transformers import AutoConfig
        from vllm_mistral4_spike.convert import deepseek_rope_view

        text = AutoConfig.from_pretrained(model_dir).get_text_config()
        view, llama_4_scaling, notes = deepseek_rope_view(text.rope_parameters)
        if llama_4_scaling is None:
            raise RuntimeError("no llama_4_scaling_beta in rope_parameters: the adapter would drop the query scale")
        return f"rope {view}; llama_4_scaling {llama_4_scaling}; notes {notes}"

    return check


def _mla_switch(model_dir: str) -> Callable[[], str]:
    def check() -> str:
        import vllm_mistral4_spike
        from transformers import AutoConfig
        from vllm.transformers_utils.model_arch_config_convertor import ModelArchConfigConvertorBase

        os.environ[vllm_mistral4_spike.MLA_ENV] = "1"
        vllm_mistral4_spike._treat_mistral4_as_mla()
        config = AutoConfig.from_pretrained(model_dir)
        convertor = ModelArchConfigConvertorBase(config, config.get_text_config())
        if not convertor.is_deepseek_mla():
            raise RuntimeError("the MLA switch did not take: vLLM still sees mistral4 as plain attention")
        return f"is_deepseek_mla True, KV head size {convertor.get_head_size()}"

    return check


def _transformers_backend() -> str:
    import vllm.model_executor.models.transformers as backend

    return backend.__name__


def _llm_methods() -> str:
    from vllm import LLM

    missing = [name for name in LLM_METHODS if not hasattr(LLM, name)]
    if missing:
        raise RuntimeError(f"vllm.LLM lacks {missing}")
    return "LLM has " + ", ".join(LLM_METHODS)


def _project() -> str:
    import ocr_eval.metrics  # noqa: F401
    import spike_online_rl.vllm_runner  # noqa: F401

    return "ocr_eval and spike_online_rl import"


def run(model_dir: str) -> dict:
    report: dict = {"ok": True, "checks": []}
    checks: list[tuple[str, Callable[[], str]]] = [
        ("interpreter", lambda: f"{sys.executable} (Python {sys.version.split()[0]})"),
        ("versions", _versions),
        ("plugin entry point", _entry_point),
        ("plugin registers", _register),
        ("adapter class imports", _adapter),
        ("disk weight-transfer backend imports", _disk_engine),
        ("Halo's vLLM patches", _halo_patches),
        ("this image's transformers reads the checkpoint config", _config(model_dir)),
        ("adapter view of rope_parameters", _adapter_view(model_dir)),
        ("MLA switch on the real config", _mla_switch(model_dir)),
        ("Transformers backend imports", _transformers_backend),
        ("offline weight-update API", _llm_methods),
        ("project imports", _project),
    ]
    for name, check in checks:
        try:
            report["checks"].append({"check": name, "ok": True, "detail": check()})
        except Exception as error:  # noqa: BLE001 - report every failure, not just the first
            report["ok"] = False
            report["checks"].append({"check": name, "ok": False, "detail": f"{type(error).__name__}: {error}",
                                     "traceback": traceback.format_exc()[-3000:]})
    return report


def render(report: dict) -> str:
    lines = [f"preflight: {'OK' if report['ok'] else 'FAILED'}"]
    for check in report["checks"]:
        lines.append(f"  [{'ok' if check['ok'] else 'FAIL'}] {check['check']}: {check['detail']}")
        if not check["ok"]:
            lines += ["      " + line for line in check["traceback"].strip().splitlines()[-6:]]
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    """python -m spike_online_rl.preflight <model_dir> <report.json>, on the vLLM image's own Python."""
    model_dir, out = argv
    report = run(model_dir)
    Path(out).write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
    print(render(report), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
