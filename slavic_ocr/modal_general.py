"""General-ability check on Modal: the base model and the OCR adapter on MMLU, Belebele (English and nine Slavic
languages) and GSM8K, in one GPU job, under Mistral's attention temperature (ocr_eval/general.py says what it scores).

    modal run modal_general.py::general_dry_run                # CPU, a few minutes: data loads, one prompt per task
    modal run --detach modal_general.py::general_check         # 8 GPUs, about an hour
    modal volume get halo-runs /results/general-check.json .

Uses the same app, image, Volume and GPU setting (OCR_GPU) as modal_app.py.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

# Inside the container this file sits in /root, and modal_app.py is in the project copy at /root/ocr.
if Path("/root/ocr/modal_app.py").is_file() and "/root/ocr" not in sys.path:
    sys.path.insert(0, "/root/ocr")

from modal_app import (BF16_DIR, GPU, PROJECT, TRAIN_OUTPUT, VOLUME_ROOT, _prepare_dirs, _require_weights, app,
                       hf_secret, image, volume)


def _command(adapter: str, out: str, extra: list[str]) -> list[str]:
    return ["python", f"{PROJECT}/ocr_eval/general.py", "--model", BF16_DIR, "--adapter", adapter, "--out", out,
            *extra]


@app.function(image=image, volumes={VOLUME_ROOT: volume}, secrets=[hf_secret], cpu=4.0, memory=16 * 1024,
              timeout=1800)
def general_dry_run(adapter: str = TRAIN_OUTPUT) -> None:
    """Downloads the three datasets, prints one rendered prompt per task and the letter tokens. No GPU."""
    _prepare_dirs()
    _require_weights()
    command = _command(adapter, "/tmp/unused.json", ["--dry_run"])
    print("$", " ".join(command), flush=True)
    code = subprocess.run(command, cwd=PROJECT, check=False).returncode
    volume.commit()  # keeps the downloaded datasets in the Volume's HF cache for the real run
    if code:
        raise SystemExit(f"Dry run failed with exit code {code}")


@app.function(image=image, gpu=GPU, volumes={VOLUME_ROOT: volume}, secrets=[hf_secret], timeout=3 * 3600)
def general_check(adapter: str = TRAIN_OUTPUT, out_name: str = "general-check.json", mmlu: int = 500,
                  belebele_per_lang: int = 60, gsm8k: int = 160, tasks: str = "mmlu,belebele,gsm8k",
                  seed: int = 0) -> dict:
    """Base first, then the adapter merged into it, on the same sampled items. Stops after 3 hours."""
    _prepare_dirs()
    _require_weights()
    out = Path(VOLUME_ROOT, "results", out_name)
    command = _command(adapter, str(out), ["--tasks", tasks, "--mmlu", str(mmlu), "--belebele_per_lang",
                                           str(belebele_per_lang), "--gsm8k", str(gsm8k), "--seed", str(seed)])
    print("$", " ".join(command), flush=True)
    code = subprocess.run(command, cwd=PROJECT, check=False).returncode
    volume.commit()
    if code:
        raise SystemExit(f"General check failed with exit code {code}")
    report = json.loads(out.read_text(encoding="utf-8"))
    summaries = {task: data["summary"] for task, data in report["tasks"].items()}
    print(json.dumps(summaries, indent=1, ensure_ascii=False))
    print(f"Results on the Volume: /results/{out_name}")
    return summaries
