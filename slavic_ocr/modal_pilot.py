"""Overnight pilot for Slavic OCR on Modal: about 100 Wikisource pages per language (15 codes from 12 wikis), read
by Mistral OCR and Small 4 through the API and by the open-weights base model in transformers under both attention
temperatures, then one report.

Once:
    modal secret create mistral-api MISTRAL_API_KEY=...
    export WIKI_CONTACT="you@example.org"   # Wikimedia asks API clients for a contact in the User-Agent
    # the BF16 weights must be on the Volume: modal run modal_app.py::convert_weights

A short check first: 2 pages per language through every step, about 40 minutes:
    modal run modal_pilot.py --smoke

The night (--detach keeps it running when the laptop sleeps or disconnects):
    modal run --detach modal_pilot.py --run-name pilot

In the morning (the report is also rebuilt every 30 minutes while the night runs):
    modal volume get halo-runs /pilot/pilot/report.md .
    modal volume get halo-runs /pilot/pilot/examples.md .
    modal volume get halo-runs /pilot/pilot/items.csv .

The same command again resumes: pages, API reads and GPU reads already on the Volume are kept. Rebuild the report
alone with `modal run modal_pilot.py::report --run-name pilot`.

A training set from other books than the pilot's, read by both API readers (no GPU), then Halo SFT rows:
    modal run --detach modal_pilot.py --run-name train --exclude-run pilot --pages-per-lang 300 --skip-gpu \\
        --api-workers 8 --seed 1 --langs be,cs,hr,mk,pl,ru,ru-old,sk,sl,sr,uk
    modal run modal_pilot.py::build_sft --run-name train

Where the pilot took nearly every book a wiki has (Serbian, Croatian, Slovene), give half of those books to training,
then resume the harvest for them (the pilot's other books stay out, and build_test follows the same split):
    modal run modal_pilot.py::move_books --test-run pilot --train-run train --langs sr,hr,sl
    modal run --detach modal_pilot.py --run-name train --exclude-run pilot --pages-per-lang 300 --skip-gpu \\
        --api-workers 8 --seed 1 --langs sr,hr,sl
Two of the Slovene books that moved are not faithful print transcriptions (pilot/sft.py, excluded-book), so the
training set leaves them out by name:
    modal run modal_pilot.py::build_sft --run-name train --exclude "celarstvo dajnko,jenko vaje"

What it does (the code is in pilot/):
  1. harvest   one CPU container per wiki, 6 at a time: validated or proofread pages, labeled by language
  2. read      at the same time: Mistral OCR and Small 4 through the API (CPU containers), and the base model on
               GPU shards (PILOT_GPU, default H100:8), every page under Mistral's attention temperature and every
               third page under the Hub config's as well. Languages go in turn, so a short night is still even.
  3. report    report.md (CER and letter metrics per language and reader, paired comparisons, pages to check),
               examples.md, items.csv, report.json

Spend: each GPU shard stops --gpu-hours after it starts, model load included, and a watchdog ends a shard that
stalls for 75 minutes. The ceiling is shards x (hours + 0.4) x the node's hourly price (8x H100 at Modal's list rate
is about $32 an hour); a shard that runs out of pages stops early. The API part costs a few dollars.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import modal

HALO_VERSION = "1.3.0"  # keep in step with modal_app.py and the Halo release your base_commit is on
GPU = os.environ.get("PILOT_GPU", "H100:8")
GPU_IMAGE_TAG = (f"public.ecr.aws/whitecircle/halo:{'blackwell' if GPU.upper().startswith('B') else 'hopper'}"
                 f"-{HALO_VERSION}")
VOLUME_ROOT = "/mnt/halo"
BF16_DIR = f"{VOLUME_ROOT}/models/Mistral-Small-4-119B-BF16"  # written by modal_app.py::convert_weights
PROJECT = "/root/ocr"
HALO = "/workspace"
HERE = Path(__file__).parent
IGNORE = ["results", "pilot_runs", "**/__pycache__", "**/*.jpg", ".git", "*.zip", "*.patch", ".venv", "venv", ".env",
          "**/.env"]
SYSTEMS = ("small4", "ocr")
# Modal's list price per GPU-hour (modal.com/pricing, late 2026), for the cost ceiling printed at the start
GPU_PRICE = {"H100": 3.95, "H200": 4.54, "B200": 6.25, "A100-80GB": 2.50}

app = modal.App("halo-ocr-pilot")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
hf_secret = modal.Secret.from_name("huggingface-secret")
mistral_secret = modal.Secret.from_name("mistral-api", required_keys=["MISTRAL_API_KEY"])

cpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("requests>=2.31", "beautifulsoup4>=4.12", "lxml>=5", "pillow>=10", "numpy>=1.26")
    .add_local_dir(HERE, remote_path=PROJECT, ignore=IGNORE)
)
gpu_image = (
    modal.Image.from_registry(GPU_IMAGE_TAG)
    .entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12'")
    .env({"PYTHONPATH": HALO, "HALO_ROOT": HALO, "CUDA_DEVICE_MAX_CONNECTIONS": "1",
          "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "HF_HOME": f"{VOLUME_ROOT}/hf",
          "HF_DATASETS_CACHE": f"{VOLUME_ROOT}/hf/datasets", "TMPDIR": f"{VOLUME_ROOT}/tmp",
          "HALO_DATA_ROOT": VOLUME_ROOT})  # the same environment as modal_app.py's jobs
    .add_local_dir(HERE, remote_path=PROJECT, ignore=IGNORE)
)


def _run_dir(run_name: str) -> Path:
    if not run_name or "/" in run_name or run_name.startswith("."):
        raise ValueError(f"bad run name {run_name!r}")
    return Path(VOLUME_ROOT, "pilot", run_name)


def _project() -> None:
    if PROJECT not in sys.path:
        sys.path.insert(0, PROJECT)


@app.function(image=cpu_image, volumes={VOLUME_ROOT: volume}, cpu=1.0, memory=2048, timeout=3 * 3600,
              max_containers=6)
def harvest_wiki(run_name: str, wiki: str, codes: list[str], per_code: int, contact: str, seed: int = 0,
                 hours: float = 2.0, exclude_run: str = "") -> dict:
    _project()
    import requests

    from pilot.sft import held_out_series
    from pilot.wikisource import harvest

    held_out = held_out_series(_run_dir(exclude_run), wiki) if exclude_run else frozenset()
    agent = f"halo-ocr-pilot/0.1 (OCR evaluation for a research hackathon; {contact}) requests/{requests.__version__}"
    return harvest(wiki, tuple(codes), per_code, _run_dir(run_name), user_agent=agent, seed=seed, hours=hours,
                   exclude_series=held_out, commit=volume.commit)


@app.function(image=cpu_image, volumes={VOLUME_ROOT: volume}, secrets=[mistral_secret], cpu=2.0, memory=4096,
              timeout=12 * 3600)
def api_system(run_name: str, system: str, workers: int, deadline: float) -> dict:
    _project()
    from pilot.runs import run_api

    return run_api(_run_dir(run_name), system, os.environ["MISTRAL_API_KEY"], workers=workers, deadline=deadline,
                   commit=volume.commit)


@app.function(image=gpu_image, gpu=GPU, volumes={VOLUME_ROOT: volume}, secrets=[hf_secret], timeout=13 * 3600)
def gpu_shard(run_name: str, shard: int, shards: int, deadline: float, ab_every: int, batch_size: int) -> dict:
    _project()
    from ocr_eval import attention_scale
    from pilot.runs import run_shard

    config_path = Path(BF16_DIR, "config.json")
    if not config_path.is_file():
        raise RuntimeError(f"No BF16 checkpoint at {BF16_DIR}: run `modal run modal_app.py::convert_weights` first")
    rope = attention_scale.text_rope_parameters(json.loads(config_path.read_text()))
    if ab_every and attention_scale.is_native(rope):
        print(f"[gpu:{shard}] {config_path} is set to the native temperature (attention_scale write-native), so "
              "config reads would repeat the native ones: skipping them. Restore it for the A/B.", flush=True)
        ab_every = 0
    Path(VOLUME_ROOT, "tmp").mkdir(parents=True, exist_ok=True)
    return run_shard(_run_dir(run_name), BF16_DIR, shard, shards, deadline, ab_every=ab_every,
                     batch_size=batch_size, commit=volume.commit)


@app.function(image=cpu_image, volumes={VOLUME_ROOT: volume}, cpu=4.0, memory=8192, timeout=3600)
def report(run_name: str) -> str:
    """Rebuild report.md, report.json, items.csv and examples.md from what is on the Volume."""
    _project()
    from pilot.report import build

    run = _run_dir(run_name)
    if not (run / "items").is_dir():
        raise RuntimeError(f"nothing harvested under {run}")
    built = build(run, workers=4)
    volume.commit()
    text = (run / "report.md").read_text(encoding="utf-8")
    print(text)
    print(f"[report] built in {built['seconds']} s; files under /pilot/{run_name}/ on the halo-runs Volume")
    return text


def _progress(run: Path, name: str) -> int:
    """Pages a reader has read so far (failed reads left out), across all its files."""
    from pilot.store import read_all

    kind, which = name.split(":")
    rows = read_all(run / "api", which) if kind == "api" else read_all(run / "gpu", f"shard{which}")
    return sum(1 for row in rows if row.get("error") is None)


@app.function(image=cpu_image, volumes={VOLUME_ROOT: volume}, cpu=4.0, memory=8192, timeout=23 * 3600)
def orchestrate(run_name: str, langs: list[str], pages_per_lang: int, gpu_shards: int, gpu_hours: float,
                ab_every: int, systems: list[str], api_workers: int, batch_size: int, contact: str, seed: int,
                skip_harvest: bool, force: bool = False, report_every: float = 1800, exclude_run: str = "") -> dict:
    """Harvest, then start the readers and wait for them, rebuilding the report every half hour.

    Its state (the calls it started, the deadlines, a heartbeat) lives in orchestrator.json: if Modal restarts this
    container, the restarted call picks up the readers already running instead of starting them twice, and a second
    orchestrator for the same run refuses to start while the first one is alive (its heartbeat is under 10 minutes
    old, or it is still harvesting); `force` overrides that.

    `exclude_run` names a run whose books the harvest leaves out entirely, so that run stays a clean test set."""
    _project()
    from pilot.report import build
    from pilot.runs import load_items
    from pilot.wikisource import wikis_for

    run = _run_dir(run_name)
    if exclude_run and (exclude_run == run_name or not (_run_dir(exclude_run) / "items").is_dir()):
        raise RuntimeError(f"--exclude-run {exclude_run}: needs another run with pages under "
                           f"/pilot/{exclude_run}/items on the Volume")
    run.mkdir(parents=True, exist_ok=True)
    log_path, state_path = run / "orchestrator.log", run / "orchestrator.json"

    def log(message: str) -> None:
        line = f"{time.strftime('%H:%M:%S', time.gmtime())} {message}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    me = modal.current_function_call_id()
    state = json.loads(state_path.read_text()) if state_path.is_file() else {}
    age = time.time() - state.get("heartbeat", 0)
    alive = not state.get("finished") and (age < 600 or time.time() < state.get("harvest_until", 0))
    if state.get("call") not in (None, me) and alive and not force:
        raise RuntimeError(f"another orchestrator ({state['call']}) may still be running this run (heartbeat "
                           f"{age:.0f} s ago). Check `modal app list`; if nothing is running, rerun with --force.")
    restarted = state.get("call") == me
    if not restarted:
        state = {"call": me, "calls": {}, "harvested": False, "finished": False}

    def save() -> None:
        state["heartbeat"] = time.time()
        state_path.write_text(json.dumps(state, indent=1), encoding="utf-8")
        volume.commit()

    save()
    settings = {"started": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()), "langs": langs,
                "pages_per_lang": pages_per_lang, "gpu": GPU, "gpu_shards": gpu_shards, "gpu_hours": gpu_hours,
                "ab_every": ab_every, "systems": systems, "api_workers": api_workers, "batch_size": batch_size,
                "seed": seed, "exclude_run": exclude_run, "halo_image": GPU_IMAGE_TAG, "restarted": restarted}
    with (run / "settings.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(settings) + "\n")
    log(f"run {run_name}{' (restarted by Modal)' if restarted else ''}: {json.dumps(settings)}")

    if not skip_harvest and not state["harvested"]:
        state["harvest_until"] = time.time() + 3.5 * 3600  # no heartbeat while harvesting: hold the lock this long
        save()
        wikis = wikis_for(langs)
        log(f"harvesting {pages_per_lang} pages per code from {len(wikis)} wikis"
            f"{f', leaving out every book in {exclude_run}' if exclude_run else ''}")
        jobs = [(run_name, wiki, list(codes), pages_per_lang, contact, seed, 2.0, exclude_run)
                for wiki, codes in wikis.items()]
        for (wiki, _), result in zip(wikis.items(), harvest_wiki.starmap(jobs, return_exceptions=True), strict=True):
            if isinstance(result, BaseException):
                log(f"harvest {wiki} failed: {type(result).__name__}: {str(result)[:300]}")
            else:
                log(f"harvest {wiki}: {result['pages']} in {result['minutes']} min")
        state["harvested"], state["harvest_until"] = True, 0
        save()
    volume.reload()
    items = load_items(run)
    if not items:
        raise RuntimeError(f"no pages under {run}/items; see the harvest lines above")
    counts: dict[str, int] = {}
    for item in items:
        counts[item["lang"]] = counts.get(item["lang"], 0) + 1
    log(f"{len(items)} pages: {counts}")

    state.setdefault("gpu_deadline", time.time() + gpu_hours * 3600)
    state.setdefault("api_deadline", time.time() + 10 * 3600)
    gpu_deadline, api_deadline = state["gpu_deadline"], state["api_deadline"]
    launchers = {f"api:{system}": (api_system, (run_name, system, api_workers, api_deadline)) for system in systems}
    launchers |= {f"gpu:{shard}": (gpu_shard, (run_name, shard, gpu_shards, gpu_deadline, ab_every, batch_size))
                  for shard in range(gpu_shards)}
    calls, progress_at_start, retried, results = {}, {}, set(), {}
    for name, (function, args) in launchers.items():
        progress_at_start[name] = _progress(run, name)
        if name in state["calls"]:
            calls[name] = modal.FunctionCall.from_id(state["calls"][name])
            log(f"picked up {name} ({state['calls'][name]})")
        else:
            calls[name] = function.spawn(*args)
            state["calls"][name] = calls[name].object_id
            log(f"started {name}")
    save()

    last_report = time.time()
    while len(results) < len(calls):
        for name, call in list(calls.items()):
            if name in results:
                continue
            try:
                results[name] = call.get(timeout=0)
                log(f"{name} finished: {json.dumps(results[name])}")
            except TimeoutError:  # still running (a call that hit its own timeout raises Modal's, not this one)
                continue
            except Exception as error:  # noqa: BLE001 - one reader failing must not end the night
                message = f"{type(error).__name__}: {str(error)[:400]}"
                volume.reload()
                progressed = _progress(run, name) > progress_at_start[name]
                time_left = (gpu_deadline if name.startswith("gpu") else api_deadline) - time.time()
                if name not in retried and progressed and time_left > 1800:
                    function, args = launchers[name]
                    retried.add(name)
                    progress_at_start[name] = _progress(run, name)
                    calls[name] = function.spawn(*args)
                    state["calls"][name] = calls[name].object_id
                    log(f"{name} failed after making progress ({message}); started it once more")
                else:
                    results[name] = {"error": message}
                    log(f"{name} failed: {message}")
        if time.time() - last_report > report_every and len(results) < len(calls):
            try:
                volume.reload()
                built = build(run, workers=4)
                log(f"report rebuilt in {built['seconds']} s")
            except Exception as error:  # noqa: BLE001 - the final report retries
                log(f"report failed: {type(error).__name__}: {error}")
            last_report = time.time()
        save()
        if len(results) < len(calls):
            time.sleep(60)

    volume.reload()
    built = build(run, workers=4)
    projection = {}
    for name, result in results.items():
        per_read = result.get("seconds_per_read") if isinstance(result, dict) else None
        if name.startswith("gpu") and per_read:
            projection[name] = f"{per_read} s per read: about {3600 / per_read:.0f} reads per shard-hour"
    state["finished"] = True
    log(f"done. report: /pilot/{run_name}/report.md ({built['seconds']} s); {json.dumps(projection)}")
    save()
    return {"run": run_name, "results": results, "projection": projection,
            "report": (run / "report.md").read_text(encoding="utf-8")}


@app.function(image=gpu_image, volumes={VOLUME_ROOT: volume}, cpu=8.0, memory=32 * 1024, timeout=4 * 3600)
def build_sft(run_name: str, val_share: float = 0.05, max_tokens: int = 4096, seed: int = 0,
              exclude: str = "") -> dict:
    """Halo SFT rows from a harvested and read run, under /sft/<run_name>/ on the Volume (see pilot/sft.py). Runs in
    the Halo image on CPU only, so it can count each row's tokens with the model's own processor. `exclude` leaves
    whole books out, comma-separated series names, e.g. --exclude "celarstvo dajnko,jenko vaje"."""
    _project()
    from pilot.sft import build, processor_token_counter

    run = _run_dir(run_name)
    if not (run / "items").is_dir():
        raise RuntimeError(f"nothing harvested under {run}")
    if not Path(BF16_DIR, "config.json").is_file():
        raise RuntimeError(f"No BF16 checkpoint at {BF16_DIR}: run `modal run modal_app.py::convert_weights` first")
    out = Path(VOLUME_ROOT, "sft", run_name)
    books = tuple(name.strip() for name in exclude.split(",") if name.strip())
    try:
        summary = build(run, out, val_share=val_share, max_tokens=max_tokens, seed=seed,
                        count_tokens=processor_token_counter(BF16_DIR), exclude=books, workers=8)
    except ValueError as error:
        raise RuntimeError(str(error)) from error
    volume.commit()
    print(json.dumps(summary, indent=1, ensure_ascii=False))
    return summary


@app.function(image=cpu_image, volumes={VOLUME_ROOT: volume}, cpu=4.0, memory=8192, timeout=3600)
def move_books(test_run: str = "pilot", train_run: str = "train", langs: str = "sr,hr,sl", share: float = 0.5,
               seed: int = 0) -> dict:
    """Give about half of the test run's books in `langs` to the training run, whole books only (pilot/sft.py,
    move_books). The choice is written once to /pilot/<test_run>/split.json; the harvest with --exclude-run and
    build_test follow it. Run it before resuming the training run's harvest for those languages."""
    _project()
    from pilot.sft import move_books as move

    codes = [code.strip() for code in langs.split(",") if code.strip()]
    if not codes or test_run == train_run:
        raise RuntimeError("give the languages to move, and two different runs")
    result = move(_run_dir(test_run), _run_dir(train_run), codes, share=share, seed=seed, workers=4)
    volume.commit()
    print(json.dumps(result, indent=1, ensure_ascii=False))
    return result


@app.function(image=cpu_image, volumes={VOLUME_ROOT: volume}, cpu=4.0, memory=8192, timeout=3600)
def build_test(run_name: str = "pilot", per_lang: int = 30, seed: int = 0) -> dict:
    """Scoring items from a run's trusted pages (the training rules), up to `per_lang` per language (0: all), for
    modal_app.py::eval_adapter: /sft/<run_name>-test/items.jsonl on the Volume (pilot/sft.py, test_items)."""
    _project()
    from pilot.sft import test_items

    run = _run_dir(run_name)
    if not (run / "items").is_dir():
        raise RuntimeError(f"nothing harvested under {run}")
    result = test_items(run, Path(VOLUME_ROOT, "sft", f"{run_name}-test", "items.jsonl"), per_lang=per_lang,
                        seed=seed, workers=4)
    volume.commit()
    print(json.dumps(result, indent=1, ensure_ascii=False))
    return result


@app.local_entrypoint()
def main(run_name: str = "", langs: str = "", pages_per_lang: int = 100, gpu_shards: int = 2,
         gpu_hours: float = 6.0, ab_every: int = 3, systems: str = "small4,ocr", api_workers: int = 4,
         batch_size: int = 8, seed: int = 0, smoke: bool = False, skip_harvest: bool = False,
         skip_api: bool = False, skip_gpu: bool = False, force: bool = False, exclude_run: str = "") -> None:
    sys.path.insert(0, str(HERE))
    from pilot.wikisource import wikis_for

    if smoke:
        run_name = run_name or time.strftime("smoke-%Y%m%d-%H%M")
        pages_per_lang, gpu_shards, gpu_hours = 2, 1, 1.0
    run_name = run_name or time.strftime("night-%Y%m%d")
    codes = [code.strip() for code in langs.split(",") if code.strip()]
    wikis = wikis_for(codes)  # raises on an unknown code
    chosen = [] if skip_api else [s.strip() for s in systems.split(",") if s.strip()]
    if set(chosen) - set(SYSTEMS):
        raise SystemExit(f"--systems takes {', '.join(SYSTEMS)}")
    contact = os.environ.get("WIKI_CONTACT", "").strip()
    if not skip_harvest and "@" not in contact and "://" not in contact:
        raise SystemExit("Set WIKI_CONTACT to an email address or a URL: Wikimedia asks every API client for one "
                         "(https://meta.wikimedia.org/wiki/User-Agent_policy).")
    shards = 0 if skip_gpu else gpu_shards
    if shards and not 0.5 <= gpu_hours <= 12:
        raise SystemExit("--gpu-hours must be between 0.5 and 12 (each GPU job is cut off at 13 hours)")
    kind, _, count = GPU.partition(":")
    price = GPU_PRICE.get(kind.upper(), 0) * int(count or 1)
    ceiling = f" (at most about ${shards * (gpu_hours + 0.4) * price:.0f} at list price)" if shards and price else ""
    local = (f"{shards} GPU shard(s) on {GPU} for up to {gpu_hours} h each{ceiling}"
             f"{f'; the config temperature too on 1 page in {ab_every}' if ab_every else ''}") if shards else "no GPU"
    print(f"run {run_name}: {pages_per_lang} pages per code, {sum(len(c) for c in wikis.values())} codes from "
          f"{len(wikis)} wikis; API {', '.join(chosen) or 'off'}; {local}.")
    if shards * int(count or 1) > 10:
        print(f"Note: {shards} shards need {shards * int(count or 1)} GPUs at once. Modal's Starter plan allows 10, "
              "so there the second shard waits for the first; use --gpu-shards 1 on Starter.")
    if exclude_run:
        if exclude_run == run_name:
            raise SystemExit("--exclude-run must name another run")
        print(f"Leaving out every book that {exclude_run} took a page from, so {exclude_run} stays a test set.")
    print(f"Files: /pilot/{run_name}/ on the halo-runs Volume. Rerun the same command to resume.")
    result = orchestrate.remote(run_name, codes, pages_per_lang, shards, gpu_hours, ab_every, chosen, api_workers,
                                batch_size, contact, seed, skip_harvest, force, exclude_run=exclude_run)
    print(result["report"])
    for name, line in result["projection"].items():
        print(f"{name}: {line}")
