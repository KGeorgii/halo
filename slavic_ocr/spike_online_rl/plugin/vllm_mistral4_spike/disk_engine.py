"""A weight-transfer backend that reads checkpoint tensors from disk on every worker.

It runs the same worker-side lifecycle as vLLM's NCCL backend, the one Halo's online GRPO drives:
start_weight_update opens a layerwise reload, each update_weights call hands (hub name, tensor) pairs to the model's
own load_weights, and finish_weight_update finalizes the reload. Only the transport differs (safetensors files in
place of an NCCL broadcast), so a run exercises the names and loaders a Halo sync would. `scales` multiplies chosen
tensors on the way in (0.0 zeroes one), which checks that an update lands and that resending the original restores
the model.
"""

from __future__ import annotations

import contextlib
import json
from dataclasses import dataclass, field
from pathlib import Path

from vllm.distributed.weight_transfer.base import (
    WeightTransferEngine,
    WeightTransferInitInfo,
    WeightTransferUpdateInfo,
)


@dataclass
class DiskInitInfo(WeightTransferInitInfo):
    checkpoint_dir: str


@dataclass
class DiskUpdateInfo(WeightTransferUpdateInfo):
    names: list[str]
    scales: dict[str, float] = field(default_factory=dict)


def _no_mtp_check():
    """The NCCL engine loads inside this context; older vLLM builds do not have it."""
    try:
        from vllm.model_executor.model_loader.mtp_validation import disable_mtp_completeness_check
    except ImportError:
        return contextlib.nullcontext()
    return disable_mtp_completeness_check()


class DiskWeightTransferEngine(WeightTransferEngine[DiskInitInfo, DiskUpdateInfo]):
    init_info_cls = DiskInitInfo
    update_info_cls = DiskUpdateInfo

    def __init__(self, config, vllm_config, device, model) -> None:
        super().__init__(config, vllm_config, device, model)
        self.checkpoint_dir: Path | None = None
        self.weight_map: dict[str, str] = {}

    def init_transfer_engine(self, init_info: DiskInitInfo) -> None:
        root = Path(init_info.checkpoint_dir)
        index = root / "model.safetensors.index.json"
        if index.is_file():
            self.weight_map = json.loads(index.read_text())["weight_map"]
        else:
            from safetensors import safe_open

            with safe_open(str(root / "model.safetensors"), framework="pt") as handle:
                self.weight_map = dict.fromkeys(handle.keys(), "model.safetensors")
        self.checkpoint_dir = root

    def start_weight_update(self) -> None:
        from vllm.model_executor.model_loader.reload import initialize_layerwise_reload

        initialize_layerwise_reload(self.model)

    def finish_weight_update(self) -> None:
        from vllm.model_executor.model_loader.reload import finalize_layerwise_reload

        finalize_layerwise_reload(self.model, self.model_config)

    def receive_weights(self, update_info: DiskUpdateInfo) -> None:
        from safetensors import safe_open

        if self.checkpoint_dir is None:
            raise RuntimeError("spike_disk weight transfer not initialized: call init_weight_transfer_engine first")
        unknown = [name for name in update_info.names if name not in self.weight_map]
        if unknown:
            raise KeyError(f"{len(unknown)} names are not in the checkpoint index, e.g. {unknown[:3]}")
        with contextlib.ExitStack() as stack, _no_mtp_check():
            handles: dict[str, object] = {}
            for name in update_info.names:  # in the order given, as a trainer would send them
                filename = self.weight_map[name]
                if filename not in handles:
                    path = str(self.checkpoint_dir / filename)
                    handles[filename] = stack.enter_context(safe_open(path, framework="pt", device="cpu"))
                tensor = handles[filename].get_tensor(name)
                scale = update_info.scales.get(name)
                if scale is not None:
                    tensor = tensor * scale
                self.model.load_weights([(name, tensor)])

    def shutdown(self) -> None:
        self.checkpoint_dir = None
        self.weight_map = {}
