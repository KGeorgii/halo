"""The pilot's readers: Mistral OCR and Small 4 through the API, and the open-weights base model in transformers under
both attention temperatures (ocr_eval/attention_scale.py).

Every reader appends one JSONL row per page as it goes and skips the pages it already has, so a rerun resumes, and a
run cut short still covers every language about equally: pages go out by language in turn.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

from pilot.store import new_file, read_all

SCALES = ("native", "config")


def load_items(run_dir: Path) -> list[dict]:
    """Every harvested page once, in harvest order within its language. References harvested before a cleaning rule
    existed get it here (pilot/wikisource.py, clean_reference), so every reader is scored against the same text."""
    from pilot.wikisource import clean_reference

    unique = {item["id"]: item for item in read_all(run_dir / "items")}
    for item in unique.values():
        cleaned = clean_reference(item["text"])
        if cleaned != item["text"]:
            item["text"], item["chars"] = cleaned, len(" ".join(cleaned.split()))
    return sorted(unique.values(), key=lambda item: (item["lang"], item.get("rank", 0), item["id"]))


def by_language(items: list[dict]) -> dict[str, list[dict]]:
    """Each language's items in harvest order (validated and most varied first)."""
    grouped: dict[str, list[dict]] = defaultdict(list)
    for item in sorted(items, key=lambda item: (item.get("rank", 0), item["id"])):
        grouped[item["lang"]].append(item)
    return dict(sorted(grouped.items()))


def interleave(items: list[dict]) -> list[dict]:
    """The first item of every language, then the second of every language, and so on."""
    groups = list(by_language(items).values())
    order, depth = [], 0
    while True:
        layer = [rows[depth] for rows in groups if len(rows) > depth]
        if not layer:
            return order
        order += layer
        depth += 1


def _append(handle, row: dict) -> None:
    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    handle.flush()


# --- Mistral API -----------------------------------------------------------------------------------------------------

_PERMANENT = re.compile(r"HTTP 4(?!29)\d\d")  # a client error other than rate limiting: retrying won't help


def run_api(run_dir: Path, system: str, key: str, *, workers: int = 4, max_tokens: int = 4096,
            deadline: float | None = None, commit=lambda: None, log=print) -> dict:
    """One API system on every harvested page, into run_dir/api/<system>.<token>.jsonl. Pages that failed are
    retried on a rerun. Stops early when the first 20 calls all fail, which means a bad key or model name, not bad
    pages."""
    from baselines.mistral_api_baseline import SYSTEMS, as_data_uri

    call, model = SYSTEMS[system]
    options = {"max_tokens": max_tokens} if system == "small4" else {}
    done = {row["id"] for row in read_all(run_dir / "api", system) if row.get("error") is None}
    out = new_file(run_dir / "api", system)
    todo = [item for item in interleave(load_items(run_dir)) if item["id"] not in done]
    log(f"[api:{system}] {len(todo)} pages to read, {len(done)} already read, {workers} workers")
    if not todo:
        return {"system": system, "model": model, "planned": 0}
    counts: Counter = Counter()
    stop = threading.Event()
    started = time.time()

    def read(item: dict) -> dict:
        row = {"id": item["id"], "lang": item["lang"], "system": system, "model": model}
        if stop.is_set() or (deadline and time.time() > deadline):
            return row | {"skipped": True}
        began = time.time()
        for attempt in range(4):
            try:
                image = as_data_uri(item["image"], run_dir)
                text, usage = call(item, image, key, model, **options)
                return row | {"prediction": text, "usage": usage, "truncated": usage.get("finish_reason") == "length",
                              "seconds": round(time.time() - began, 1), "error": None}
            except Exception as error:  # noqa: BLE001 - recorded on the row; a rerun tries the page again
                message = f"{type(error).__name__}: {error}"[:500]
                if attempt < 3 and not _PERMANENT.search(message) and not stop.is_set():
                    time.sleep(30 * (attempt + 1))
                    continue
                return row | {"prediction": None, "seconds": round(time.time() - began, 1), "error": message}
        raise AssertionError("unreachable")

    try:
        with out.open("a", encoding="utf-8") as handle, ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(read, item) for item in todo]
            for future in as_completed(futures):
                row = future.result()
                if row.get("skipped"):
                    counts["skipped"] += 1
                    continue
                _append(handle, row)
                counts["error" if row["error"] else "read"] += 1
                if counts["read"] == 0 and counts["error"] >= 20 and not stop.is_set():
                    stop.set()
                    log(f"[api:{system}] the first 20 calls all failed; stopping. Last error: {row['error']}")
                if (counts["read"] + counts["error"]) % 25 == 0:
                    commit()
                    rate = (counts["read"] + counts["error"]) / max(1.0, time.time() - started) * 3600
                    log(f"[api:{system}] {dict(counts)} of {len(todo)}, {rate:.0f} pages/h")
    finally:
        commit()
    summary = {"system": system, "model": model, "planned": len(todo), **counts,
               "minutes": round((time.time() - started) / 60, 1)}
    log(f"[api:{system}] done: {summary}")
    if stop.is_set():
        raise RuntimeError(f"api:{system}: every call failed; check MISTRAL_API_KEY and the model name ({model})")
    return summary


# --- open weights through transformers -------------------------------------------------------------------------------

def plan(items: list[dict], shards: int, ab_every: int) -> list[list[tuple[dict, str]]]:
    """Every shard's (item, scale) tasks in the order it runs them.

    All pages are read under the native temperature; every `ab_every`-th page of each language (0 = none) is read
    under the config's as well, right after its native read, so even a short night leaves paired pages. Pages go out
    by language in turn and to whichever shard has the fewest characters so far, which keeps shards even."""
    units = []
    for lang, rows in by_language(items).items():
        for rank, item in enumerate(rows):
            scales = ["native"] + (["config"] if ab_every and rank % ab_every == 0 else [])
            units.append((rank, lang, item, scales))
    units.sort(key=lambda unit: (unit[0], unit[1]))
    load = [0] * shards
    tasks: list[list[tuple[dict, str]]] = [[] for _ in range(shards)]
    for _, _, item, scales in units:
        shard = min(range(shards), key=lambda index: load[index])
        tasks[shard] += [(item, scale) for scale in scales]
        load[shard] += len(scales) * int(item.get("chars") or len(item["text"]))
    return tasks


def done_tasks(run_dir: Path) -> set[tuple[str, str]]:
    return {(row["id"], row["scale"]) for row in read_all(run_dir / "gpu") if row.get("error") is None}


class Watchdog:
    """Ends the process when no batch has finished for `stall` seconds or the deadline is long past, so a hung GPU
    job stops costing money. The rows already written are kept."""

    def __init__(self, deadline: float, stall: float = 75 * 60, grace: float = 20 * 60, log=print):
        self.deadline, self.stall, self.grace, self.log = deadline, stall, grace, log
        self.last = time.time()
        threading.Thread(target=self._watch, daemon=True).start()

    def beat(self) -> None:
        self.last = time.time()

    def _watch(self) -> None:
        while True:
            time.sleep(60)
            now = time.time()
            if now - self.last > self.stall or now > self.deadline + self.grace:
                self.log(f"[watchdog] no progress for {(now - self.last) / 60:.0f} min or past the deadline; exiting")
                os._exit(3)


def run_shard(run_dir: Path, model_path: str, shard: int, shards: int, deadline: float, *, ab_every: int = 3,
              batch_size: int = 8, window: int = 0, max_new_cap: int = 4096, commit=lambda: None,
              log=print) -> dict:
    """Read this shard's tasks with the base model until they are done or the deadline nears, into
    run_dir/gpu/shard<k>.<token>.jsonl.

    Tasks run in windows of `window` (default six batches): within a window, one temperature at a time and pages of
    similar length together.
    A batch may write at most 1.25 times its longest reference in tokens, plus 64 (and never more than max_new_cap):
    a page read that much longer than its reference is wrong anyway, and a looping page would hold up its batch.
    Out of memory, a batch is split in two."""
    import torch
    import transformers
    from transformers import AutoModelForImageTextToText, AutoProcessor

    from ocr_eval import attention_scale
    from ocr_eval.score import to_pil, transcribe

    started = time.time()
    window = window or 6 * batch_size
    watchdog = Watchdog(deadline, log=log)
    items = load_items(run_dir)
    done = done_tasks(run_dir)
    tasks = [task for task in plan(items, shards, ab_every)[shard] if (task[0]["id"], task[1]) not in done]
    log(f"[gpu:{shard}] {len(tasks)} tasks to run, deadline in {(deadline - time.time()) / 3600:.1f} h")
    out = new_file(run_dir / "gpu", f"shard{shard}")
    if not tasks:
        return {"shard": shard, "planned": 0}
    if time.time() + 1800 > deadline:  # a shard that waited in Modal's queue (GPU limit) until the night was over
        log(f"[gpu:{shard}] under 30 minutes left before the deadline: not loading the model")
        return {"shard": shard, "planned": len(tasks), "finished": False, "started_too_late": True}

    processor = AutoProcessor.from_pretrained(model_path)
    model = AutoModelForImageTextToText.from_pretrained(model_path, dtype=torch.bfloat16, device_map="auto")
    model.eval()
    watchdog.beat()
    scales = {scale: attention_scale.apply(model, scale) for scale in ("native", "config")}
    current = "config"
    meta = {"shard": shard, "shards": shards, "model": model_path, "load_seconds": round(time.time() - started),
            "torch": torch.__version__, "transformers": transformers.__version__,
            "gpus": [torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())],
            "scales": scales, "batch_size": batch_size, "ab_every": ab_every}
    out.with_name(out.name.replace(".jsonl", ".meta.json")).write_text(json.dumps(meta, indent=1), encoding="utf-8")
    log(f"[gpu:{shard}] loaded in {meta['load_seconds']} s on {len(meta['gpus'])} GPUs; scales {scales}")

    tokenizer = processor.tokenizer
    reference_tokens: dict[str, int] = {}

    def ref_tokens(item: dict) -> int:
        if item["id"] not in reference_tokens:
            try:
                count = len(tokenizer(item["text"], add_special_tokens=False)["input_ids"])
            except Exception:  # noqa: BLE001 - a tokenizer without __call__ (mistral-common): count another way
                try:
                    count = len(tokenizer.encode(item["text"], add_special_tokens=False))
                except Exception:  # noqa: BLE001 - two characters per token overestimates Slavic text slightly
                    count = len(item["text"]) // 2
            reference_tokens[item["id"]] = count
        return reference_tokens[item["id"]]

    counts: Counter = Counter()
    batch_times: list[float] = []
    batch_number = 0

    def run_batch(batch: list[dict], scale: str, handle) -> None:
        nonlocal current, batch_number
        if scale != current:
            attention_scale.apply(model, scale)
            current = scale
        max_new = min(max_new_cap, int(1.25 * max(ref_tokens(item) for item in batch)) + 64)
        began, error = time.time(), None
        try:
            images = [to_pil(item["image"], run_dir) for item in batch]
            texts, cut, timing = transcribe(model, processor, images,
                                            SimpleNamespace(batch_size=len(batch), max_new_tokens=max_new,
                                                            temperature=0.0))
        except Exception as failure:  # noqa: BLE001 - split the batch to find the page, then record it
            if isinstance(failure, torch.cuda.OutOfMemoryError):
                torch.cuda.empty_cache()
            if len(batch) > 1:
                log(f"[gpu:{shard}] {type(failure).__name__} at batch size {len(batch)}; splitting")
                half = len(batch) // 2
                run_batch(batch[:half], scale, handle)
                run_batch(batch[half:], scale, handle)
                return
            error = f"{type(failure).__name__}: {failure}"[:300]
            texts, cut, timing = [None], [False], {"seconds": 0, "generated_tokens": 0}
        batch_number += 1
        batch_times.append(time.time() - began)
        for item, text, truncated in zip(batch, texts, cut, strict=True):
            _append(handle, {"id": item["id"], "lang": item["lang"], "scale": scale, "prediction": text,
                             "truncated": truncated, "max_new_tokens": max_new, "error": error, "shard": shard,
                             "batch": f"{out.stem}-{batch_number}", "batch_size": len(batch),
                             "batch_seconds": timing["seconds"], "batch_tokens": timing["generated_tokens"]})
            counts["error" if error else scale] += 1
        commit()
        watchdog.beat()
        if counts["error"] >= 8 and not any(counts[name] for name in SCALES):
            raise RuntimeError(f"gpu:{shard}: the first {counts['error']} reads all failed; last error: {error}")

    finished = True
    try:
        with out.open("a", encoding="utf-8") as handle:
            for start in range(0, len(tasks), window):
                chunk = tasks[start : start + window]
                for scale in SCALES:
                    pages = sorted((item for item, which in chunk if which == scale), key=ref_tokens)
                    for first in range(0, len(pages), batch_size):
                        expected = 1.3 * max(batch_times[-5:]) if batch_times else 900
                        if time.time() + expected > deadline:
                            finished = False
                            break
                        run_batch(pages[first : first + batch_size], scale, handle)
                    if not finished:
                        break
                if not finished:
                    break
                elapsed = time.time() - started
                total = sum(counts.values())
                log(f"[gpu:{shard}] {total}/{len(tasks)} reads {dict(counts)} in {elapsed / 60:.0f} min, "
                    f"{elapsed / max(1, total):.0f} s per read including the load")
    finally:
        commit()
    summary = {"shard": shard, "planned": len(tasks), **counts, "finished": finished,
               "minutes": round((time.time() - started) / 60, 1),
               "seconds_per_read": round(sum(batch_times) / max(1, sum(counts.values())), 1)}
    log(f"[gpu:{shard}] {'done' if finished else 'stopped at the deadline'}: {summary}")
    return summary
