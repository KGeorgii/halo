"""Public benchmarks on Modal: Small 4, the adapter and Mistral OCR on pages nobody in this project transcribed.

  churro  CHURRO-DS's printed test pages in Bulgarian, Czech, Polish and Slovenian (about 120), scored with CHURRO's
          own measure beside its leaderboard (bench/churro_metric.py)
  ru18    Levchenko's public sample of 18th-century Russian print (98 pages), scored beside the twelve models whose
          outputs it publishes

Both live as one pilot run on the halo-runs Volume, /pilot/bench/ (bench/build.py says how). The steps:

    modal run modal_bench.py::fetch                    # CPU, a few minutes: pages, ground truth, eval_items.jsonl
    modal run modal_bench.py::read_api                 # Mistral OCR and Small 4 through the API, about 10 minutes
    modal run --detach modal_app.py::eval_adapter --data /mnt/halo/pilot/bench/eval_items.jsonl \\
        --compare-base --out-name bench.json --max-new-tokens 4096      # 8 GPUs, about 1.5 hours
    modal run modal_bench.py::compare                  # the tables: /pilot/bench/comparison.md

`read_api` and the eval can run at the same time; `compare` reads whatever is there, so it can also be run early.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import modal

VOLUME_ROOT = "/mnt/halo"
PROJECT = "/root/ocr"
HERE = Path(__file__).parent
IGNORE = ["results", "pilot_runs", "**/__pycache__", "**/*.jpg", ".git", "*.zip", "*.patch", ".venv", "venv", ".env",
          "**/.env"]
RUN = f"{VOLUME_ROOT}/pilot/bench"
RESULTS = f"{VOLUME_ROOT}/results"

app = modal.App("halo-ocr-bench")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
hf_secret = modal.Secret.from_name("huggingface-secret")
mistral_secret = modal.Secret.from_name("mistral-api", required_keys=["MISTRAL_API_KEY"])

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("datasets>=3.0", "huggingface_hub>=0.24", "pillow>=10", "numpy>=1.26", "requests>=2.31")
    .env({"HF_HOME": f"{VOLUME_ROOT}/hf"})
    .add_local_dir(HERE, remote_path=PROJECT, ignore=IGNORE)
)


def _project() -> None:
    if PROJECT not in sys.path:
        sys.path.insert(0, PROJECT)


def _fetch_ru18(run: Path) -> tuple[list[dict], list[dict]]:
    import io
    import tempfile
    import urllib.request
    import zipfile

    from bench.build import RU18_ZIP, ru18_items

    with urllib.request.urlopen(RU18_ZIP, timeout=600) as response:
        archive = zipfile.ZipFile(io.BytesIO(response.read()))
    with tempfile.TemporaryDirectory() as scratch:
        wanted = [name for name in archive.namelist()
                  if "/public/data/images/" in name or "/public/data/json/" in name]
        archive.extractall(scratch, members=wanted)
        data_dirs = list(Path(scratch).glob("*/public/data"))
        if len(data_dirs) != 1:
            raise RuntimeError(f"unexpected archive layout: {data_dirs}")
        return ru18_items(data_dirs[0], run)


def _fetch_churro(run: Path, split: str, revision: str) -> tuple[list[dict], str]:
    from datasets import Image, load_dataset
    from huggingface_hub import HfApi

    from bench.build import CHURRO_DATASET, churro_item, is_slavic_print

    sha = revision or HfApi().dataset_info(CHURRO_DATASET).sha
    dataset = load_dataset(CHURRO_DATASET, split=split, revision=sha, cache_dir="/tmp/hf-datasets")
    chosen = dataset.filter(lambda language, kind: is_slavic_print({"main_language": language, "document_type": kind}),
                            input_columns=["main_language", "document_type"])
    chosen = chosen.cast_column("image", Image(decode=False))  # the stored bytes, not a decoded PIL image
    items = [churro_item(row, run, rank) for rank, row in enumerate(chosen)]
    return items, sha


@app.function(image=image, volumes={VOLUME_ROOT: volume}, secrets=[hf_secret], cpu=4.0, memory=16384, timeout=7200)
def fetch(benchmarks: str = "churro,ru18", churro_split: str = "test", churro_revision: str = "") -> dict:
    """Both benchmarks onto the Volume under /pilot/bench/ (bench/build.py). A rerun rewrites the items; page ids
    don't change, so API readings already made still count."""
    _project()
    from bench.build import CHURRO_DATASET, RU18_COMMIT, RU18_REPO, write_run

    run = Path(RUN)
    run.mkdir(parents=True, exist_ok=True)
    wanted = {name.strip() for name in benchmarks.split(",") if name.strip()}
    unknown = wanted - {"churro", "ru18"}
    if unknown:
        raise SystemExit(f"unknown benchmarks {sorted(unknown)}: give churro, ru18 or both")
    items, others, manifest = [], [], {"fetched": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())}
    if "churro" in wanted:
        churro, sha = _fetch_churro(run, churro_split, churro_revision)
        items += churro
        manifest["churro"] = {"dataset": CHURRO_DATASET, "split": churro_split, "revision": sha}
        print(f"[fetch] CHURRO-DS: {len(churro)} printed Slavic pages", flush=True)
    if "ru18" in wanted:
        ru18, outputs = _fetch_ru18(run)
        items += ru18
        others += outputs
        manifest["ru18"] = {"repository": RU18_REPO, "commit": RU18_COMMIT}
        print(f"[fetch] 18th-century Russian: {len(ru18)} pages, {len(outputs)} outputs of other models", flush=True)
    if wanted != {"churro", "ru18"}:  # keep the other benchmark's items and outputs when fetching only one
        from pilot.store import read_all, read_jsonl

        items += [item for item in read_all(run / "items") if item["bench"] not in wanted]
        others += [row for row in (read_jsonl(run / "others.jsonl") if (run / "others.jsonl").is_file() else [])
                   if "ru18" not in wanted]
    summary = write_run(run, items, others, manifest)
    volume.commit()
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return summary


@app.function(image=image, volumes={VOLUME_ROOT: volume}, secrets=[mistral_secret], cpu=2.0, memory=4096,
              timeout=3 * 3600)
def read_one(system: str, workers: int) -> dict:
    _project()
    from pilot.runs import run_api

    return run_api(Path(RUN), system, os.environ["MISTRAL_API_KEY"], workers=workers, commit=volume.commit)


@app.local_entrypoint()
def read_api(workers: int = 8) -> None:
    """Mistral OCR and Small 4 through the API on every benchmark page, both at once; a rerun reads only what's
    missing."""
    for summary in read_one.starmap([("ocr", workers), ("small4", workers)]):
        print(json.dumps(summary, ensure_ascii=False))


@app.function(image=image, volumes={VOLUME_ROOT: volume}, cpu=4.0, memory=8192, timeout=3600)
def compare(results: str = "bench.json") -> str:
    """The comparison tables from the API readings and the eval's results file (/results/<results>), written to
    /pilot/bench/comparison.md, comparison.json and comparison-pages.csv."""
    _project()
    from bench.compare import compare as build
    from bench.compare import render

    volume.reload()
    report = build(Path(RUN), Path(RESULTS, results))
    volume.commit()
    markdown = render(report)
    print(markdown)
    print("Files on the Volume: /pilot/bench/comparison.md, comparison.json, comparison-pages.csv")
    return markdown
