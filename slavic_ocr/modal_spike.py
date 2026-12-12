"""Online-RL feasibility spike for Mistral Small 4 on Modal. What it tests and why: spike_online_rl/README.md.

Run from this folder, after `modal run modal_app.py::convert_weights` has put the BF16 checkpoint on the Volume:
    modal run modal_spike.py                          # reference + the adapter route, with variants
    modal run modal_spike.py --routes adapter,transformers_pp   # more routes; the reference is cached
    modal run modal_spike.py --sync quick             # a shorter weight-sync check
    modal run modal_spike.py --no-eager               # CUDA graphs: realistic speed, slower start
    modal run modal_spike.py --variants "" --reference-variants ""   # no A/B variants, base forwards only
    modal run modal_spike.py --compare-only --run 20261202-165257     # re-render a finished run's report, CPU only
    SPIKE_GPU=H200:4 modal run modal_spike.py         # 4 GPUs per job (tensor parallel 4)

Order: preflight (CPU checks of the vLLM image; nothing on GPUs starts if it fails) -> build_probes (CPU) ->
reference (transformers) and one vLLM job per route, in parallel -> compare (CPU). Everything lands on the Volume under
spike/runs/<run>/, and the report is also saved to results/ here.

In the vLLM image, Modal runs on a Python of its own (add_python), and vLLM runs in a child process on the image's
Python with Halo's patches, so Modal's runtime and vLLM's environment never share an interpreter.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:  # local runs; inside the containers the project is on PYTHONPATH
    sys.path.insert(0, str(ROOT))

from spike_online_rl.reference import VARIANTS as REFERENCE_VARIANTS  # noqa: E402
from spike_online_rl.routes import DEFAULT_ROUTES, ROUTES  # noqa: E402
from spike_online_rl.vllm_runner import VARIANTS as ROUTE_VARIANTS  # noqa: E402

SPIKE_BUILD = "2026-12-03g"  # printed at launch, so a run of an older copy shows at once
if modal.is_local():
    print(f"[spike] modal_spike.py build {SPIKE_BUILD}", flush=True)

HALO_VERSION = "1.3.0"
GPU = os.environ.get("SPIKE_GPU", "H100:8")
GPUS = int(GPU.split(":")[1]) if ":" in GPU else 1
ARCH = "blackwell" if GPU.upper().startswith("B") else "hopper"
TRAIN_IMAGE = f"public.ecr.aws/whitecircle/halo:{ARCH}-{HALO_VERSION}"
VLLM_IMAGE = os.environ.get("SPIKE_VLLM_IMAGE", f"public.ecr.aws/whitecircle/halo:vllm-0.32.0-{HALO_VERSION}")

VOLUME_ROOT = "/mnt/halo"
BF16_DIR = f"{VOLUME_ROOT}/models/Mistral-Small-4-119B-BF16"
SPIKE_ROOT = f"{VOLUME_ROOT}/spike"
PROJECT = "/root/ocr"  # the project folder, inside the containers
HALO = "/workspace"  # Halo, inside the training image
EVAL_DATA = f"{PROJECT}/data/smoke/eval.jsonl"
IGNORE = ["results", "**/__pycache__", "**/*.jpg", ".git", ".ruff_cache"]
SYNC_SCOPES = ("none", "quick", "standard", "full")

app = modal.App("halo-ocr-online-rl-spike")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)

# Matters only on Modal's legacy image builder (see Halo's human-docs/modal.md); harmless on 2025.06+.
MODAL_RUNTIME_DEPS = "pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12'"

train_image = (
    modal.Image.from_registry(TRAIN_IMAGE)
    .entrypoint([])
    .run_commands(MODAL_RUNTIME_DEPS)
    .env({"PYTHONPATH": f"{PROJECT}:{HALO}", "HF_HOME": f"{VOLUME_ROOT}/hf",
          "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_dir(ROOT, remote_path=PROJECT, ignore=IGNORE)
)

# Halo's vLLM image (Halo's Dockerfile.vllm) is upstream vllm/vllm-openai plus Halo's weight-sync patches. Modal's
# runtime could not start on that image's Python (its own packages went missing), so Modal gets a Python of its own
# (add_python, installed under /usr/local) and vLLM runs in a child process on the image's Python, found at build time.
MODAL_PYTHON = "3.12"
VLLM_PYTHON_FILE = "/opt/spike_vllm_python"
VLLM_PYTHON_CANDIDATES = ("/usr/bin/python3", "/usr/bin/python3.12", "/opt/venv/bin/python3")
FIND_VLLM_PYTHON = (
    f"for p in {' '.join(VLLM_PYTHON_CANDIDATES)}; do "
    'if [ -x "$p" ] && "$p" -c "import importlib.util as u, sys; sys.exit(0 if u.find_spec(\'vllm\') else 1)"; '
    f'then echo "$p" > {VLLM_PYTHON_FILE}; break; fi; done; '
    f'test -s {VLLM_PYTHON_FILE} && echo "vLLM runs on $(cat {VLLM_PYTHON_FILE})"'
)
# The image's own PYTHONPATH (Dockerfile.vllm), which loads Halo's vLLM patches through its sitecustomize. It goes on
# the vLLM process's path only, behind ours: the plugin folder holds the package and the dist-info whose entry point
# makes vLLM load it in every process.
HALO_VLLM_PYTHONPATH = "/opt/vllm_patches:/opt/nccl_compat"

vllm_image = (
    modal.Image.from_registry(VLLM_IMAGE, add_python=MODAL_PYTHON)
    .entrypoint([])  # the image's is `vllm serve`
    .run_commands(FIND_VLLM_PYTHON)
    .env({"PYTHONPATH": PROJECT, "HF_HOME": f"{VOLUME_ROOT}/hf"})
    .add_local_dir(ROOT, remote_path=PROJECT, ignore=IGNORE)
)

compare_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("numpy")
    .env({"PYTHONPATH": PROJECT})
    .add_local_dir(ROOT, remote_path=PROJECT, ignore=IGNORE)
)


def _run_dir(run: str) -> Path:
    return Path(SPIKE_ROOT, "runs", run)


def _names(text: str, allowed: tuple[str, ...], flag: str) -> tuple[str, ...]:
    names = tuple(name.strip() for name in (text or "").split(",") if name.strip())
    unknown = [name for name in names if name not in allowed]
    if unknown:
        raise SystemExit(f"{flag}: unknown {unknown}; choose from {allowed}, or pass an empty string for none")
    return names


def _cached_reference(probes_hash: str, variants: tuple[str, ...] = ()) -> Path:
    """One cache file per probe set and set of reference variants (the base scores are in every one)."""
    suffix = "".join(f"-{name}" for name in sorted(variants))
    return Path(SPIKE_ROOT, "cache", f"reference-{probes_hash}{suffix}.json")


def _require_weights() -> None:
    if not Path(BF16_DIR, "model.safetensors.index.json").is_file():
        raise SystemExit(f"No BF16 checkpoint at {BF16_DIR}: run `modal run modal_app.py::convert_weights` first.")


def _eval_items() -> tuple[list[dict], dict]:
    from ocr_eval.score import load_items, to_pil

    items = load_items(EVAL_DATA, "test", 0)
    base = Path(EVAL_DATA).parent
    return items, {item["id"]: to_pil(item["image"], base) for item in items}


def _vllm_python() -> str:
    return Path(VLLM_PYTHON_FILE).read_text().strip()


def _vllm_env() -> dict:
    """The environment of the vLLM process: the image's Python with our plugin, the project and Halo's patches."""
    env = {key: value for key, value in os.environ.items() if key != "PYTHONHOME"}
    env["PYTHONPATH"] = ":".join([f"{PROJECT}/spike_online_rl/plugin", PROJECT, HALO_VLLM_PYTHONPATH])
    env["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"  # collective_rpc with our own functions
    return env


def _commit() -> None:
    try:
        volume.commit()
    except Exception as error:  # noqa: BLE001 - the next commit retries
        print(f"[spike] Volume commit failed: {error!r}", flush=True)


def _run_vllm_process(command: list[str], commit_every: float = 120.0) -> int:
    """Run a command on the image's own Python, streaming its output, and commit the Volume while it runs."""
    print("[spike] " + " ".join(command), flush=True)
    process = subprocess.Popen(command, env=_vllm_env(), cwd=PROJECT)
    while True:
        try:
            code = process.wait(timeout=commit_every)
            break
        except subprocess.TimeoutExpired:
            _commit()
    _commit()
    return code


@app.function(image=vllm_image, volumes={VOLUME_ROOT: volume}, cpu=4.0, memory=16 * 1024, timeout=900)
def preflight() -> dict:
    """CPU checks of the vLLM image (plugin, adapter, disk backend, this image's transformers on our config)."""
    _require_weights()
    out = Path("/tmp/spike-preflight.json")
    python = _vllm_python()
    command = [python, "-m", "spike_online_rl.preflight", BF16_DIR, str(out)]
    try:
        done = subprocess.run(command, env=_vllm_env(), cwd=PROJECT, capture_output=True, text=True, timeout=600)
        code, output = done.returncode, (done.stderr or "") + (done.stdout or "")
    except subprocess.TimeoutExpired as error:
        code, output = None, f"timed out after {error.timeout}s"
    if out.is_file():
        report = json.loads(out.read_text(encoding="utf-8"))
    else:
        tail = "\n".join(output.strip().splitlines()[-20:])
        report = {"ok": False, "checks": [{"check": "preflight process", "ok": False,
                                           "detail": f"exit code {code}, no report written", "traceback": tail}]}
    report["checks"].insert(0, {"check": "vLLM process interpreter", "ok": True, "detail": python})
    return report


@app.function(image=train_image, volumes={VOLUME_ROOT: volume}, cpu=4.0, memory=16 * 1024, timeout=1800)
def build_probes(run: str, reference_variants: str = "") -> dict:
    """Render the probe turns with Small 4's own processor and tokenize them once, for every job to share."""
    from transformers import AutoProcessor

    from spike_online_rl import probes

    _require_weights()
    processor = AutoProcessor.from_pretrained(BF16_DIR)
    config = json.loads(Path(BF16_DIR, "config.json").read_text())
    items, images = _eval_items()
    doc = probes.build(processor, items, images, config)
    run_dir = _run_dir(run)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "probes.json").write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    volume.commit()
    probes_hash = doc["meta"]["hash"]
    cached = _cached_reference(probes_hash, _names(reference_variants, REFERENCE_VARIANTS, "--reference-variants"))
    return {"run": run, "hash": probes_hash, "cached_reference": cached.is_file(),
            "scale_step": doc["meta"]["scale_step"], "probes": probes.summary(doc)}


@app.function(image=train_image, gpu=GPU, volumes={VOLUME_ROOT: volume}, timeout=2 * 3600)
def reference(run: str, variants: str = "") -> dict:
    """Per-token log-probs of every probe under transformers, the trainer's reference, then once per variant on the
    same loaded model. Cached by probe hash and variant set."""
    from spike_online_rl import reference as reference_lib

    _require_weights()
    volume.reload()
    names = _names(variants, REFERENCE_VARIANTS, "--reference-variants")
    doc = json.loads((_run_dir(run) / "probes.json").read_text(encoding="utf-8"))
    _, images = _eval_items()
    result = reference_lib.score(BF16_DIR, doc, images, names)
    text = json.dumps(result)
    cache = _cached_reference(doc["meta"]["hash"], names)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(text)
    (_run_dir(run) / "reference.json").write_text(text)
    volume.commit()
    return {"env": result["env"], "timing": result["timing"],
            "variants": {name: {key: entry.get(key) for key in ("applied", "seconds", "probe_errors")}
                         | ({"error": entry["error"].strip().splitlines()[-1]} if entry.get("error") else {})
                         for name, entry in result.get("variants", {}).items()}}


@app.function(image=vllm_image, gpu=GPU, volumes={VOLUME_ROOT: volume}, timeout=2 * 3600)
def serve_route(run: str, route: str, sync: str = "standard", eager: bool = True,
                variants: str = ",".join(ROUTE_VARIANTS)) -> dict:
    """One route in vLLM: load the BF16 checkpoint, score the probes, push weights, measure rollout speed."""
    _require_weights()
    volume.reload()
    run_dir = _run_dir(run)
    out = run_dir / f"route-{route}.json"
    code = _run_vllm_process([
        _vllm_python(), "-m", "spike_online_rl.vllm_runner", route, BF16_DIR, str(run_dir / "probes.json"),
        EVAL_DATA, str(out), "--gpus", str(GPUS), "--sync", sync, "--eager" if eager else "--no-eager",
        "--variants", ",".join(_names(variants, ROUTE_VARIANTS, "--variants")),
    ])
    if not out.is_file():
        return {"exit_code": code, "error": "the vLLM process wrote no result; its log is above"}
    doc = json.loads(out.read_text(encoding="utf-8"))
    return {"exit_code": code} | {name: {"ok": stage.get("ok"), "seconds": stage.get("seconds")}
                                  for name, stage in doc["stages"].items()}


@app.function(image=compare_image, volumes={VOLUME_ROOT: volume}, timeout=900)
def compare(run: str, routes: str, reference_variants: str = "") -> str:
    from spike_online_rl import parity

    volume.reload()
    run_dir = _run_dir(run)
    if not (run_dir / "probes.json").is_file():
        return f"# Online-RL serving spike: run {run}\n\nNo such run on the Volume (no {run_dir}/probes.json).\n"
    probes_doc = json.loads((run_dir / "probes.json").read_text(encoding="utf-8"))
    probes_hash = probes_doc["meta"]["hash"]
    wanted = _names(reference_variants, REFERENCE_VARIANTS, "--reference-variants")
    candidates = [run_dir / "reference.json", _cached_reference(probes_hash, wanted), _cached_reference(probes_hash)]
    reference_path = next((path for path in candidates if path.is_file()), candidates[0])
    if not reference_path.is_file():
        return f"# Online-RL serving spike: run {run}\n\nNo reference log-probs: the reference job did not finish.\n"
    reference_doc = json.loads(reference_path.read_text(encoding="utf-8"))
    results = {}
    for route in routes.split(","):
        path = run_dir / f"route-{route}.json"
        results[route] = (parity.compare_route(reference_doc, json.loads(path.read_text(encoding="utf-8")),
                                               probes_doc)
                          if path.is_file() else {"route": route, "verdict": "NO RESULT (the job wrote nothing)"})
    report = parity.render_report(run, results, probes_doc, reference_doc)
    (run_dir / "report.md").write_text(report, encoding="utf-8")
    (run_dir / "report.json").write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
    volume.commit()
    return report


@app.local_entrypoint()
def main(routes: str = ",".join(DEFAULT_ROUTES), sync: str = "standard", eager: bool = True, run: str = "",
         rerun_reference: bool = False, variants: str = ",".join(ROUTE_VARIANTS),
         reference_variants: str = ",".join(REFERENCE_VARIANTS), compare_only: bool = False) -> None:
    names = [name.strip() for name in routes.split(",") if name.strip()]
    unknown = [name for name in names if name not in ROUTES]
    if unknown or not names:
        raise SystemExit(f"Unknown routes {unknown}; choose from {sorted(ROUTES)}")
    if sync not in SYNC_SCOPES:
        raise SystemExit(f"--sync must be one of {SYNC_SCOPES}")
    route_variants = ",".join(_names(variants, ROUTE_VARIANTS, "--variants"))
    ref_variants = ",".join(_names(reference_variants, REFERENCE_VARIANTS, "--reference-variants"))

    if compare_only:
        if not run:
            raise SystemExit("--compare-only needs --run <run>, the folder name under spike/runs/ on the Volume")
        print(f"[spike] re-rendering run {run} from the Volume (no GPU job)", flush=True)
        _save_report(run, compare.remote(run, ",".join(names), ref_variants))
        return

    run = run or time.strftime("%Y%m%d-%H%M%S")
    print(f"[spike] run {run}: routes {names}, sync {sync}, {GPU} per job, "
          f"{'eager' if eager else 'CUDA graphs'}; variants: vLLM [{route_variants}], "
          f"transformers [{ref_variants}]", flush=True)

    from spike_online_rl.preflight import render

    checked = preflight.remote()
    print(render(checked), flush=True)
    if not checked["ok"]:
        raise SystemExit("[spike] preflight failed: no GPU job started. Send me the lines above.")

    info = build_probes.remote(run, ref_variants)
    print(json.dumps(info, indent=1, ensure_ascii=False), flush=True)
    calls = {}
    if rerun_reference or not info["cached_reference"]:
        calls["reference"] = reference.spawn(run, ref_variants)
    else:
        print("[spike] reusing the cached reference log-probs", flush=True)
    for name in names:
        calls[name] = serve_route.spawn(run, name, sync, eager, route_variants)
    for name, call in calls.items():
        try:
            print(f"[spike] {name} done: {json.dumps(call.get(), ensure_ascii=False)}", flush=True)
        except Exception as error:  # noqa: BLE001 - report what the others found anyway
            print(f"[spike] {name} failed: {error!r}", flush=True)

    _save_report(run, compare.remote(run, ",".join(names), ref_variants))


def _save_report(run: str, report: str) -> None:
    print(report)
    out = ROOT / "results" / f"spike-{run}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report, encoding="utf-8")
    print(f"[spike] report saved to {out}; raw results on the Volume under spike/runs/{run}/", flush=True)
