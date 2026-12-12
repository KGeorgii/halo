"""Modal jobs for the Mistral Small 4 OCR project on Halo 1.3.0 (the release the competition branch starts from).

Run from the folder that holds this file, in this order:
    modal run modal_app.py::convert_weights     # FP8 Hub release -> BF16 copy on the Volume (CPU only)
    modal run modal_app.py::inspect_template    # how Small 4's own chat template renders a training row (CPU only)
    modal run modal_app.py::smoke_train         # 12 LoRA steps on image rows at EP8 (8 GPUs)
    modal run modal_app.py::smoke_eval          # base vs adapter on the 16 smoke eval items (8 GPUs)

The real run, after modal_pilot.py's training harvest, build_sft and build_test (README, sections 5 and 6):
    modal run --detach modal_app.py::train --data-run train      # LoRA on the built rows (8 GPUs)
    modal run --detach modal_app.py::eval_adapter                # the adapter on the test pages (8 GPUs)

The attention temperature (ocr_eval/attention_scale.py), before any real training run:
    modal run modal_app.py::attention_scale                       # what the config gives, measured in this image
    modal run modal_app.py::smoke_eval --adapter "" --attn-scale config,native   # the base under both
    modal run modal_app.py::attention_scale --action write-native # train and score with Mistral's own setting
    modal run modal_app.py::attention_scale --action restore      # back to the Hub config

GPUs: H100:8 by default; OCR_GPU=H200:8 modal run ... switches every GPU job. Both use Halo's Hopper image.
The jobs run the Halo code baked into the image at /workspace, not a checkout: nothing here changes Halo.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import modal

HALO_VERSION = "1.3.0"
GPU = os.environ.get("OCR_GPU", "H100:8")
NPROC = int(GPU.split(":")[1]) if ":" in GPU else 1
IMAGE_TAG = f"public.ecr.aws/whitecircle/halo:{'blackwell' if GPU.upper().startswith('B') else 'hopper'}-{HALO_VERSION}"

MODEL_ID = "mistralai/Mistral-Small-4-119B-2603"
VOLUME_ROOT = "/mnt/halo"
BF16_DIR = f"{VOLUME_ROOT}/models/Mistral-Small-4-119B-BF16"
SMOKE_OUTPUT = f"{VOLUME_ROOT}/checkpoints/smoke-lora"
PROJECT = "/root/ocr"  # this folder, inside the container
HALO = "/workspace"  # Halo 1.3.0, inside the image

app = modal.App("halo-ocr-mistral4")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
hf_secret = modal.Secret.from_name("huggingface-secret")

image = (
    modal.Image.from_registry(IMAGE_TAG)
    .entrypoint([])  # drop the NGC entrypoint script, which Modal does not need
    # Matters only on Modal's legacy image builder (see Halo's human-docs/modal.md); harmless on 2025.06+.
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12'")
    .env(
        {
            "PYTHONPATH": HALO,
            "HALO_ROOT": HALO,
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": f"{VOLUME_ROOT}/hf",
            "HF_DATASETS_CACHE": f"{VOLUME_ROOT}/hf/datasets",
            "TMPDIR": f"{VOLUME_ROOT}/tmp",
            "HALO_DATA_ROOT": VOLUME_ROOT,
        }
    )
    .add_local_dir(Path(__file__).parent, remote_path=PROJECT,
                   ignore=["results", "**/__pycache__", "**/*.jpg", ".git", ".venv", "venv", ".env", "**/.env"])
)


def _prepare_dirs() -> None:
    for sub in ("hf/datasets", "tmp", "models", "checkpoints", "results"):
        Path(VOLUME_ROOT, sub).mkdir(parents=True, exist_ok=True)


def _require_weights() -> None:
    if not Path(BF16_DIR, "config.json").is_file():
        raise SystemExit(f"No BF16 checkpoint at {BF16_DIR}: run `modal run modal_app.py::convert_weights` first.")


# What a training start that failed before its first checkpoint can leave in output_dir: the filled config (which
# `train` wrote there until Dec 10) and Halo's log.
FAILED_START = frozenset({"train_config.yaml", "log"})


def _clear_failed_start(output_dir: Path) -> list[str]:
    """Halo refuses an output_dir that isn't empty. Remove one that holds only what a failed start left behind
    (FAILED_START) and return those names; refuse one that holds anything else, such as checkpoints or an adapter."""
    if not output_dir.is_dir():
        return []
    names = sorted(path.name for path in output_dir.iterdir())
    if set(names) - FAILED_START:
        raise SystemExit(f"{output_dir} already holds {', '.join(names)}. Pass --output-dir for a new run (and the "
                         "same path to eval_adapter as --adapter), or move this one aside first.")
    shutil.rmtree(output_dir)
    return names


@app.function(image=image, volumes={VOLUME_ROOT: volume}, secrets=[hf_secret], cpu=8.0, memory=64 * 1024,
              timeout=8 * 3600)
def convert_weights(model_id: str = MODEL_ID, revision: str = "") -> str:
    """Dequantize the FP8 release once, shard by shard, with Halo's own converter (about 240 GB of BF16 out)."""
    from huggingface_hub import model_info

    _prepare_dirs()
    out = Path(BF16_DIR)
    if (out / "config.json").is_file():  # the converter writes config.json last, so its presence means done
        print(f"Already converted: {out} ({(out / 'SOURCE_REVISION').read_text().strip()})")
        return str(out)
    if out.exists():  # an interrupted run: keep it aside rather than convert on top of it
        out.rename(out.with_name(f"{out.name}.partial-{int(time.time())}"))

    revision = revision or model_info(model_id).sha  # pin the exact Hub commit, for the writeup
    command = ["python", "scripts/before_training/convert_mistral4_bf16.py", "--model_id", model_id,
               "--revision", revision, "--output_dir", str(out)]
    print("$", " ".join(command), flush=True)
    started = time.time()
    code = subprocess.run(command, cwd=HALO, check=False).returncode
    if code == 0:
        (out / "SOURCE_REVISION").write_text(f"{model_id}@{revision}\n")
    volume.commit()
    if code:
        raise SystemExit(f"Conversion failed with exit code {code}")
    print(f"Converted {model_id}@{revision} in {(time.time() - started) / 60:.0f} min -> {out}")
    return str(out)


@app.function(image=image, volumes={VOLUME_ROOT: volume}, cpu=4.0, memory=16 * 1024, timeout=1800)
def inspect_template() -> None:
    """Render one training row and the eval prompt with Small 4's own processor template, and check that the
    assistant's text starts right after [/INST], where the config's assistant_message_template expects it."""
    from transformers import AutoProcessor

    _require_weights()
    processor = AutoProcessor.from_pretrained(BF16_DIR)
    with open(f"{PROJECT}/data/smoke/train.jsonl", encoding="utf-8") as handle:
        row = json.loads(handle.readline())
    conversation = json.loads(row["prompt"])
    for message in conversation:
        if isinstance(message["content"], list):
            for part in message["content"]:
                part.pop("image", None)  # a placeholder renders the same tokens; the pixels don't matter here
    effort = row["reasoning_effort"]
    training_text = processor.apply_chat_template(conversation, tokenize=False, reasoning_effort=effort)
    eval_text = processor.apply_chat_template(conversation[:-1], tokenize=False, add_generation_prompt=True,
                                              reasoning_effort=effort)
    print("=== training row ===\n" + training_text)
    print("=== eval prompt ===\n" + eval_text)
    answer = conversation[-1]["content"]
    print("assistant text follows [/INST] directly:", f"[/INST]{answer}" in training_text)
    print("eval prompt is the training row's prefix:", training_text.startswith(eval_text))


@app.function(image=image, volumes={VOLUME_ROOT: volume}, cpu=4.0, memory=16 * 1024, timeout=900)
def attention_scale(action: str = "show") -> None:
    """Show the attention temperature the BF16 copy's config gives in this image's transformers (with any Halo code
    that touches the YaRN scale), or rewrite config.json to Mistral's own setting (write-native) and back (restore).
    Only config.json changes."""
    if action not in ("show", "write-native", "restore"):
        raise SystemExit(f"--action must be show, write-native or restore, not {action!r}")
    _require_weights()
    if action != "show":
        volume.reload()
    command = ["python", f"{PROJECT}/tools/attention_scale.py", action, BF16_DIR]
    if action == "show":
        command += ["--halo_root", HALO]
    code = subprocess.run(command, cwd=PROJECT, check=False).returncode
    if action != "show":
        volume.commit()
    if code:
        raise SystemExit(f"attention_scale.py {action} exited with {code}")


@app.function(image=image, gpu=GPU, volumes={VOLUME_ROOT: volume}, secrets=[hf_secret], timeout=2 * 3600)
def smoke_train(
    max_steps: int = 12, config: str = "configs/smoke_sft_lora.yaml", output_dir: str = SMOKE_OUTPUT
) -> dict:
    """A short LoRA run on image rows: does Halo's VLM path run at EP8 on the full model, and in how much memory."""
    _prepare_dirs()
    _require_weights()
    command = ["torchrun", f"--nproc_per_node={NPROC}", "scripts/training/sft.py", f"{PROJECT}/{config}",
               f"--output_dir={output_dir}", f"--max_steps={max_steps}", f"--save_steps={max_steps}",
               "--report_to=none"]
    print("$ HALO_EP_SHARED_OVERLAP=1", " ".join(command), flush=True)
    started = time.time()
    code = subprocess.run(command, cwd=HALO, env={**os.environ, "HALO_EP_SHARED_OVERLAP": "1"}, check=False).returncode
    minutes = (time.time() - started) / 60
    volume.commit()

    log = Path(output_dir, "log", "run.log")
    lines = log.read_text(errors="replace").splitlines() if log.is_file() else []
    keys = ("'loss'", "loss=", "GiB", "tok/s", "trainable", "Traceback", "Error", "OutOfMemory")
    result = {"returncode": code, "minutes": round(minutes, 1), "gpu": GPU, "log": str(log),
              "highlights": [line for line in lines if any(key in line for key in keys)][-40:]}
    print(json.dumps(result, indent=1, ensure_ascii=False))
    if code:
        raise SystemExit(f"Training failed with exit code {code}; full log on the Volume at {log}")
    return result


@app.function(image=image, gpu=GPU, volumes={VOLUME_ROOT: volume}, secrets=[hf_secret], timeout=2 * 3600)
def smoke_eval(adapter: str = SMOKE_OUTPUT, data: str = "data/smoke/eval.jsonl", batch_size: int = 8,
               attn_scale: str = "config", out_name: str = "smoke-eval.json") -> dict:
    """The project's own eval command on the base model and the smoke adapter, in one process. Also measures how
    fast transformers generates with the 119B model, which decides how big the real eval set can be.
    attn_scale "config,native" scores each model twice: as the config sets attention, and as Mistral serves it."""
    _prepare_dirs()
    _require_weights()
    out = Path(VOLUME_ROOT, "results", out_name)
    command = ["python", f"{PROJECT}/ocr_eval/score.py", "--model", BF16_DIR, "--data", f"{PROJECT}/{data}",
               "--out", str(out), "--batch_size", str(batch_size), "--max_new_tokens", "512",
               "--attn_scale", attn_scale]
    if adapter:
        command += ["--adapter", adapter, "--compare_base"]
    print("$", " ".join(command), flush=True)
    code = subprocess.run(command, cwd=PROJECT, check=False).returncode
    volume.commit()
    if code:
        raise SystemExit(f"Scoring failed with exit code {code}")
    report = json.loads(out.read_text(encoding="utf-8"))
    summaries = {name: run["summary"] for name, run in report["runs"].items()}
    print(json.dumps(summaries, indent=1, ensure_ascii=False))
    return summaries


TRAIN_OUTPUT = f"{VOLUME_ROOT}/checkpoints/sft-lora-1"


def _commit_every(seconds: float):
    """Commit the Volume from a background thread while a long job writes checkpoints, so a lost container keeps
    the epochs it finished. Returns the stop function."""
    import threading

    stop = threading.Event()

    def loop() -> None:
        while not stop.wait(seconds):
            try:
                volume.commit()
            except Exception as error:  # noqa: BLE001 - the final commit after the job still runs
                print(f"[train] periodic commit failed: {error}", flush=True)

    threading.Thread(target=loop, daemon=True).start()
    return stop.set


@app.function(image=image, gpu=GPU, volumes={VOLUME_ROOT: volume}, secrets=[hf_secret], timeout=5 * 3600)
def train(data_run: str = "train", config: str = "configs/sft_lora.yaml", output_dir: str = TRAIN_OUTPUT,
          epochs: float = 0, languages: str = "") -> dict:
    """The real LoRA run on the rows modal_pilot.py::build_sft wrote under /sft/<data_run>/. The config's dataset
    list is filled from that build's stats.json (one file per language; `languages` picks some, comma-separated).
    Halo refuses an output_dir that isn't empty, so the filled config is written beside it (<output_dir>.yaml) and
    copied in as train_config.yaml once training succeeds; what a failed start left in output_dir is cleared first,
    and a directory with checkpoints or an adapter in it is refused, never touched. Stops after 5 hours (about $160
    on 8x H100 at list price); checkpoints are saved each epoch and committed every 10 minutes."""
    import sys

    import yaml

    _prepare_dirs()
    _require_weights()
    sys.path.insert(0, PROJECT)
    from pilot.sft import training_config

    stats_path = Path(VOLUME_ROOT, "sft", data_run, "stats.json")
    if not stats_path.is_file():
        raise SystemExit(f"No {stats_path}: run `modal run modal_pilot.py::build_sft --run-name {data_run}` first")
    template = yaml.safe_load(Path(PROJECT, config).read_text(encoding="utf-8"))
    try:
        settings = training_config(template, json.loads(stats_path.read_text(encoding="utf-8")), output_dir,
                                   epochs=epochs, languages=languages)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    out = Path(output_dir)
    cleared = _clear_failed_start(out)
    if cleared:
        print(f"[train] cleared what a failed start left in {out}: {', '.join(cleared)}", flush=True)
    filled = out.with_name(f"{out.name}.yaml")
    filled.parent.mkdir(parents=True, exist_ok=True)
    filled.write_text(yaml.safe_dump(settings, allow_unicode=True, sort_keys=False), encoding="utf-8")
    volume.commit()
    print(f"[train] {len(settings['dataset'])} files: {', '.join(Path(p).stem for p in settings['dataset'])}; "
          f"{settings['num_train_epochs']} epochs; config {filled}", flush=True)

    command = ["torchrun", f"--nproc_per_node={NPROC}", "scripts/training/sft.py", str(filled), "--report_to=none"]
    print("$ HALO_EP_SHARED_OVERLAP=1", " ".join(command), flush=True)
    started = time.time()
    stop_commits = _commit_every(600)
    try:
        env = {**os.environ, "HALO_EP_SHARED_OVERLAP": "1"}
        code = subprocess.run(command, cwd=HALO, env=env, check=False).returncode
    finally:
        stop_commits()
    minutes = (time.time() - started) / 60
    volume.commit()

    log = Path(output_dir, "log", "run.log")
    lines = log.read_text(errors="replace").splitlines() if log.is_file() else []
    keys = ("'loss'", "train_runtime", "peak_allocated_gb", "Traceback", "Error", "OutOfMemory", "Saved PEFT")
    result = {"returncode": code, "minutes": round(minutes, 1), "gpu": GPU, "log": str(log),
              "checkpoints": sorted(p.name for p in Path(output_dir).glob("checkpoint-*")),
              "highlights": [line[:400] for line in lines if any(key in line for key in keys)][-30:]}
    print(json.dumps(result, indent=1, ensure_ascii=False))
    if code:
        raise SystemExit(f"Training failed with exit code {code}; full log on the Volume at {log}")
    shutil.copyfile(filled, out / "train_config.yaml")  # the adapter's folder says how it was trained
    volume.commit()
    return result


@app.function(image=image, gpu=GPU, volumes={VOLUME_ROOT: volume}, secrets=[hf_secret], timeout=4 * 3600)
def eval_adapter(adapter: str = TRAIN_OUTPUT, data: str = f"{VOLUME_ROOT}/sft/pilot-test/items.jsonl",
                 out_name: str = "", max_new_tokens: int = 2560, batch_size: int = 8,
                 compare_base: bool = False, loop_guard: bool = True, seed: int = 0, limit: int = 0) -> dict:
    """The project's eval command on whole test pages under Mistral's attention temperature: by default the adapter
    alone on the test items (modal_pilot.py::build_test), since the API's Small 4 and Mistral OCR are already
    scored on the same pages. `compare_base` scores the base model first, which doubles the time. An empty adapter
    scores the base alone. `loop_guard` (on unless --no-loop-guard) makes an output that has repeated one short unit
    for 256 tokens move on (ocr_eval/score.py, LOOP_WINDOW); the first eval, on Dec 10, ran without it. `seed` is
    passed to score.py (the repeats the manifest asks for), and the results go to /results/test-seed<seed>.json
    unless `out_name` says otherwise; `limit` scores only the first N items, for a quick check.
    Stops after 4 hours. `OCR_GPU=H200:4` runs it on 4 GPUs: score.py splits the model by layers (device_map auto),
    so the GPUs take turns and 4 do about the same work as 8."""
    _prepare_dirs()
    _require_weights()
    if not Path(data).is_file():
        raise SystemExit(f"No {data}: run `modal run modal_pilot.py::build_test` first")
    out_name = out_name or f"test-seed{seed}.json"
    out = Path(VOLUME_ROOT, "results", out_name)
    command = ["python", f"{PROJECT}/ocr_eval/score.py", "--model", BF16_DIR, "--data", data, "--out", str(out),
               "--batch_size", str(batch_size), "--max_new_tokens", str(max_new_tokens), "--attn_scale", "native",
               "--seed", str(seed)]
    if limit:
        command += ["--limit", str(limit)]
    if loop_guard:
        command.append("--loop_guard")
    if adapter:
        command += ["--adapter", adapter] + (["--compare_base"] if compare_base else [])
    print("$", " ".join(command), flush=True)
    code = subprocess.run(command, cwd=PROJECT, check=False).returncode
    volume.commit()
    if code:
        raise SystemExit(f"Scoring failed with exit code {code}")
    report = json.loads(out.read_text(encoding="utf-8"))
    summaries = {name: run["summary"] for name, run in report["runs"].items()}
    print(json.dumps(summaries, indent=1, ensure_ascii=False))
    print(f"Results on the Volume: /results/{out_name}")
    return summaries
