#!/usr/bin/env python
"""Gather what the Hugging Face eval job needs from the Modal Volume into ./hf_eval (run from the project folder).

    python hf/stage_from_modal.py

hf_eval/ then holds:
  ocr/ocr_eval/        this project's eval code (score.py, metrics.py, attention_scale.py, prompting.py)
  data/items.jsonl     the pilot's 326 test pages, as eval_adapter scored them (data/images/ if they are files)
  adapter/             sft-lora-1's adapter_config.json and adapter_model.safetensors
  SOURCE_REVISION      the Hub commit the Modal BF16 copy was converted from, so the job converts the same one
  run_eval_job.sh      what the job runs
Nothing is uploaded here; hf/submit_hf_eval.sh does that, to a private bucket.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

VOLUME = "halo-runs"
ROOT = "/mnt/halo"  # where the Volume is mounted in the Modal jobs
ITEMS = "/sft/pilot-test/items.jsonl"
ADAPTER = "/checkpoints/sft-lora-1"
REVISION = "/models/Mistral-Small-4-119B-BF16/SOURCE_REVISION"
OUT = Path("hf_eval")


def get(remote: str, local: Path) -> None:
    local.parent.mkdir(parents=True, exist_ok=True)
    print(f"modal volume get {VOLUME} {remote} -> {local}", flush=True)
    subprocess.run(["modal", "volume", "get", "--force", VOLUME, remote, str(local)], check=True)


def adapter_dir() -> str:
    """Where the trained adapter is on the Volume, found the way score.py's resolve_adapter finds it for
    --adapter /mnt/halo/checkpoints/sft-lora-1: the folder itself if it holds adapter_config.json, otherwise its
    newest checkpoint-* that does. So the HF job scores the same adapter as seed 0."""
    def ls(remote: str) -> str:
        return subprocess.run(["modal", "volume", "ls", VOLUME, remote], capture_output=True, text=True,
                              check=True).stdout

    listing = ls(ADAPTER)
    if "adapter_config.json" in listing:
        return ADAPTER
    steps = sorted({int(step) for step in re.findall(r"checkpoint-(\d+)", listing)}, reverse=True)
    for step in steps:
        folder = f"{ADAPTER}/checkpoint-{step}"
        if "adapter_config.json" in ls(folder):
            return folder
    sys.exit(f"No adapter_config.json in {ADAPTER} or its checkpoint-* folders. What is there:\n{listing}")


def is_inline(value) -> bool:
    return not isinstance(value, str) or value.startswith("data:") or len(value) > 4096


def main() -> None:
    if not Path("ocr_eval/score.py").is_file():
        sys.exit("Run this from the project folder (the one with ocr_eval/ and modal_app.py).")
    # hf_eval/ is kept between runs, so a rerun after an error skips the page images it already has
    shutil.rmtree(OUT / "ocr", ignore_errors=True)
    shutil.copytree("ocr_eval", OUT / "ocr" / "ocr_eval", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(Path(__file__).with_name("run_eval_job.sh"), OUT / "run_eval_job.sh")

    get(REVISION, OUT / "SOURCE_REVISION")
    print("BF16 copy was converted from:", (OUT / "SOURCE_REVISION").read_text().strip())
    adapter = adapter_dir()
    print("Adapter (as seed 0 used it):", adapter, flush=True)
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        get(f"{adapter}/{name}", OUT / "adapter" / name)

    items_path = OUT / "data" / "items.jsonl"
    get(ITEMS, items_path)  # always the original, so image paths are rewritten from the Volume's
    items = [json.loads(line) for line in items_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    on_volume = [item for item in items if not is_inline(item["image"])]
    if on_volume:  # images stored as files on the Volume: fetch each, point the item at its local copy
        print(f"{len(on_volume)} items name an image file; fetching them", flush=True)
        for index, item in enumerate(on_volume):
            path = item["image"]
            remote = path[len(ROOT):] if path.startswith(ROOT + "/") else f"{Path(ITEMS).parent}/{path}"
            local = f"images/{index:04d}-{Path(path).name}"
            if not (OUT / "data" / local).is_file() or not (OUT / "data" / local).stat().st_size:
                get(remote, OUT / "data" / local)
            item["image"] = local
        items_path.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in items),
                              encoding="utf-8")
    size = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file()) / 1e6
    print(f"\n{len(items)} items (seed 0 scored 326); hf_eval/ holds {size:.0f} MB. Next: bash hf/submit_hf_eval.sh")


if __name__ == "__main__":
    main()
