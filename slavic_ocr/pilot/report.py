#!/usr/bin/env python
"""The pilot's report: what was read, how well, and which pages to look at.

    python pilot/report.py <run_dir>    # writes report.md, report.json, items.csv and examples.md into <run_dir>

Readers: api:ocr (Mistral OCR), api:small4 (Small 4 through the API), local:native and local:config (the open
weights in transformers under Mistral's attention temperature and under the Hub config's). Scores use
ocr_eval/metrics.py, the same as the eval. Rebuilding is cheap: scores are cached in <run_dir>/report/scores.json.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ocr_eval import metrics  # noqa: E402
from pilot.runs import load_items  # noqa: E402
from pilot.store import files, read_jsonl, stem_of  # noqa: E402

READERS = ("api:ocr", "api:small4", "local:native", "local:config")
PAIRS = (("local:config", "local:native", "attention temperature: config → native"),
         ("api:small4", "local:native", "served Small 4 → local native"),
         ("api:ocr", "api:small4", "Mistral OCR → Small 4 (API)"))
SUSPECT_CER = 0.25
_HYPHEN_BREAK = re.compile(r"(\w)[-‐‑¬](?:[ \t]*\n\s*|[ \t]+)(?=\w)")
_METRICS_VERSION = hashlib.sha1(Path(metrics.__file__).read_bytes()).hexdigest()[:12]


def relax(text: str) -> str:
    """Words hyphenated across a line break joined: wikis differ on whether their transcriptions keep them."""
    return _HYPHEN_BREAK.sub(r"\1", text or "")


def collect(run_dir: Path) -> dict[str, dict[str, dict]]:
    """reader -> page id -> its latest row; a row with a prediction is never replaced by a failed one."""
    readers: dict[str, dict[str, dict]] = {}

    def keep(name: str, row: dict) -> None:
        table = readers.setdefault(name, {})
        old = table.get(row["id"])
        if old is None or row.get("error") is None or old.get("error") is not None:
            table[row["id"]] = row

    for path in files(run_dir / "api"):
        for row in read_jsonl(path):
            keep(f"api:{stem_of(path)}", row)
    for path in files(run_dir / "gpu"):
        for row in read_jsonl(path):
            keep(f"local:{row['scale']}", row)
    return {name: readers[name] for name in sorted(readers, key=lambda n: (READERS + (n,)).index(n))}


def _score_job(job: tuple[str, str, str, str | None, str | None]) -> tuple[str, dict]:
    key, reference, prediction, lang, anchor = job
    counts = metrics.score_item(reference, prediction, lang)
    ref, hyp = metrics.normalize(relax(reference)), metrics.normalize(relax(prediction))
    result = {"counts": counts, "relaxed_edits": metrics.edit_distance(ref, hyp), "relaxed_ref": len(ref)}
    if anchor is not None:  # how far this output is from the served model's output on the same page
        a, b = metrics.normalize(anchor), metrics.normalize(prediction)
        result["to_anchor"] = metrics.edit_distance(a, b) / max(1, len(a))
    return key, result


def score(run_dir: Path, items: dict[str, dict], readers: dict[str, dict[str, dict]],
          workers: int | None = None) -> dict[str, dict[str, dict]]:
    """reader -> page id -> counts, relaxed CER parts and (for local readers) the distance to api:small4's output."""
    cache_path = run_dir / "report" / "scores.json"
    cache = {}
    if cache_path.is_file():
        stored = json.loads(cache_path.read_text(encoding="utf-8"))
        if stored.get("metrics") == _METRICS_VERSION:
            cache = stored["scores"]
    anchors = readers.get("api:small4", {})
    jobs, keys = [], {}
    for reader, rows in readers.items():
        for page_id, row in rows.items():
            item = items.get(page_id)
            if item is None or row.get("prediction") is None:
                continue
            anchor = anchors.get(page_id, {}).get("prediction") if reader.startswith("local:") else None
            digest = hashlib.sha1("\0".join([item["text"], row["prediction"], anchor or ""]).encode()).hexdigest()
            key = f"{reader}|{page_id}|{digest[:16]}"
            keys[(reader, page_id)] = key
            if key not in cache:
                jobs.append((key, item["text"], row["prediction"], item["lang"], anchor))
    if jobs:
        workers = workers or min(8, os.cpu_count() or 1)
        if workers > 1 and len(jobs) > 32:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                cache.update(pool.map(_score_job, jobs, chunksize=16))
        else:
            cache.update(map(_score_job, jobs))
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        live = set(keys.values())
        cache = {key: value for key, value in cache.items() if key in live}
        cache_path.write_text(json.dumps({"metrics": _METRICS_VERSION, "scores": cache}), encoding="utf-8")
    scores: dict[str, dict[str, dict]] = defaultdict(dict)
    for (reader, page_id), key in keys.items():
        scores[reader][page_id] = cache[key]
    return dict(scores)


def _cer(entries: list[dict], relaxed: bool = False) -> float | None:
    if relaxed:
        edits, ref = sum(e["relaxed_edits"] for e in entries), sum(e["relaxed_ref"] for e in entries)
    else:
        edits, ref = sum(e["counts"]["edits"] for e in entries), sum(e["counts"]["ref_chars"] for e in entries)
    return edits / ref if ref else None


def paired(a: list[dict], b: list[dict], resamples: int = 2000, seed: int = 0) -> dict:
    """CER of two readers on the same pages, the difference B − A and its 95% bootstrap interval over pages."""
    edits = np.array([[x["counts"]["edits"], y["counts"]["edits"], x["counts"]["ref_chars"]]
                      for x, y in zip(a, b, strict=True)], dtype=np.float64)
    if len(edits) == 0 or edits[:, 2].sum() == 0:
        return {"pages": len(edits)}
    cer_a, cer_b = edits[:, 0].sum() / edits[:, 2].sum(), edits[:, 1].sum() / edits[:, 2].sum()
    item_a, item_b = edits[:, 0] / np.maximum(edits[:, 2], 1), edits[:, 1] / np.maximum(edits[:, 2], 1)
    result = {"pages": len(edits), "cer_a": round(cer_a, 6), "cer_b": round(cer_b, 6),
              "delta": round(cer_b - cer_a, 6), "b_better": int((item_b < item_a - 1e-3).sum()),
              "b_worse": int((item_b > item_a + 1e-3).sum())}
    if len(edits) >= 2:
        picks = np.random.default_rng(seed).integers(0, len(edits), size=(resamples, len(edits)))
        sums = edits[picks].sum(axis=1)
        deltas = (sums[:, 1] - sums[:, 0]) / np.maximum(sums[:, 2], 1)
        low, high = np.percentile(deltas, [2.5, 97.5])
        result["ci95"] = [round(float(low), 6), round(float(high), 6)]
    return result


def build(run_dir: Path, workers: int | None = None) -> dict:
    run_dir = Path(run_dir)
    started = time.time()
    item_list = load_items(run_dir)
    items = {item["id"]: item for item in item_list}
    langs = sorted({item["lang"] for item in item_list})
    readers = collect(run_dir)
    scores = score(run_dir, items, readers, workers)

    coverage = {}
    for lang in langs:
        pages = [item for item in item_list if item["lang"] == lang]
        coverage[lang] = {
            "pages": len(pages), "files": len({p["work"] for p in pages}),
            "series": len({p.get("series") or p["work"] for p in pages}),
            "validated": sum(p.get("quality") == 4 for p in pages),
            "chars_per_page": round(float(np.mean([p["chars"] for p in pages]))) if pages else 0,
            "read": {reader: sum(1 for r in rows.values() if items.get(r["id"], {}).get("lang") == lang
                                 and r.get("error") is None) for reader, rows in readers.items()},
            "failed": {reader: sum(1 for r in rows.values() if items.get(r["id"], {}).get("lang") == lang
                                   and r.get("error") is not None) for reader, rows in readers.items()},
            "truncated": {reader: sum(1 for r in rows.values() if items.get(r["id"], {}).get("lang") == lang
                                      and r.get("truncated")) for reader, rows in readers.items()},
        }

    summaries = {}
    for reader, by_id in scores.items():
        scored = [(items[page_id]["lang"], entry["counts"]) for page_id, entry in by_id.items()]
        summary = metrics.aggregate(scored)
        summary["cer_ci95"] = metrics.bootstrap_cer([counts for _, counts in scored])
        summary["relaxed_cer"] = _cer(list(by_id.values()), relaxed=True)
        for lang, stats in summary["by_lang"].items():
            entries = [entry for page_id, entry in by_id.items() if items[page_id]["lang"] == lang]
            stats["relaxed_cer"] = _cer(entries, relaxed=True)
            stats["cer_ci95"] = metrics.bootstrap_cer([entry["counts"] for entry in entries])
        relaxed = [stats["relaxed_cer"] for stats in summary["by_lang"].values() if stats["relaxed_cer"] is not None]
        summary["macro_relaxed_cer"] = float(np.mean(relaxed)) if relaxed else None
        summaries[reader] = summary

    comparisons = []
    for name_a, name_b, label in PAIRS:
        if name_a not in scores or name_b not in scores:
            continue
        common = sorted(set(scores[name_a]) & set(scores[name_b]))
        rows = [{"lang": "all", **paired([scores[name_a][i] for i in common], [scores[name_b][i] for i in common])}]
        for lang in langs:
            ids = [i for i in common if items[i]["lang"] == lang]
            if ids:
                rows.append({"lang": lang, **paired([scores[name_a][i] for i in ids],
                                                    [scores[name_b][i] for i in ids])})
        comparisons.append({"a": name_a, "b": name_b, "label": label, "rows": rows})

    agreement = {}
    for reader in ("local:native", "local:config"):
        distances = [entry["to_anchor"] for entry in scores.get(reader, {}).values() if "to_anchor" in entry]
        if distances:
            agreement[reader] = {"pages": len(distances), "identical": int(sum(d == 0 for d in distances)),
                                 "mean_distance": round(float(np.mean(distances)), 6),
                                 "median_distance": round(float(np.median(distances)), 6)}

    suspects, latin_in_reference = [], Counter()
    for page_id, item in items.items():
        cers = {}
        for reader, by_id in scores.items():
            entry = by_id.get(page_id)
            if entry:
                cers[reader] = entry["counts"]["edits"] / max(1, entry["counts"]["ref_chars"])
        if len(cers) >= 2 and min(cers.values()) > SUSPECT_CER:
            best = min(cers, key=cers.get)
            suspects.append({"id": page_id, "lang": item["lang"], "best_cer": round(cers[best], 4), "best": best,
                             "chars": item["chars"], "title": item["title"], "url": item["url"]})
        if metrics.latin_in_cyrillic(metrics.normalize(item["text"])):
            latin_in_reference[item["lang"]] += 1
    suspects.sort(key=lambda s: -s["best_cer"])

    harvest = {path.stem: json.loads(path.read_text(encoding="utf-8"))
               for path in sorted((run_dir / "harvest").glob("*.json"))}
    throughput = {}
    for reader, rows in readers.items():
        good = [row for row in rows.values() if row.get("error") is None]
        if reader.startswith("local:"):
            batches = {row["batch"]: row for row in good if row.get("batch")}
            seconds = sum(row["batch_seconds"] for row in batches.values())
            tokens = sum(row["batch_tokens"] for row in batches.values())
            throughput[reader] = {"reads": len(good), "batches": len(batches),
                                  "seconds_per_read": round(seconds / max(1, len(good)), 1),
                                  "tokens_per_second": round(tokens / seconds, 1) if seconds else None}
        else:
            seconds = [row["seconds"] for row in good if row.get("seconds") is not None]
            usage = Counter()
            for row in good:
                usage.update({k: v for k, v in (row.get("usage") or {}).items() if isinstance(v, (int, float))})
            throughput[reader] = {"reads": len(good), "median_seconds": float(np.median(seconds)) if seconds else None,
                                  "usage": dict(usage)}
    meta = {path.stem: json.loads(path.read_text(encoding="utf-8"))
            for path in sorted((run_dir / "gpu").glob("*.meta.json"))}

    report = {"run": run_dir.name, "generated": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
              "pages": len(items), "languages": langs, "coverage": coverage, "readers": summaries,
              "comparisons": comparisons, "agreement": agreement, "suspects": suspects,
              "latin_in_reference": dict(latin_in_reference), "harvest": harvest, "throughput": throughput,
              "gpu_meta": meta}
    (run_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    _write_csv(run_dir / "items.csv", item_list, readers, scores)
    (run_dir / "report.md").write_text(_markdown(report), encoding="utf-8")
    (run_dir / "examples.md").write_text(_examples(items, readers, scores, langs), encoding="utf-8")
    report["seconds"] = round(time.time() - started, 1)
    return report


def _write_csv(path: Path, item_list: list[dict], readers: dict, scores: dict) -> None:
    names = [name for name in READERS if name in readers]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "lang", "wiki", "title", "url", "chars", "quality"]
                        + [f"{name} {field}" for name in names for field in ("cer", "cer*", "truncated", "error")])
        for item in sorted(item_list, key=lambda it: it["id"]):
            row = [item["id"], item["lang"], item["wiki"], item["title"], item["url"], item["chars"], item["quality"]]
            for name in names:
                entry, read = scores.get(name, {}).get(item["id"]), readers[name].get(item["id"], {})
                counts = entry["counts"] if entry else None
                row += [round(counts["edits"] / max(1, counts["ref_chars"]), 4) if counts else "",
                        round(entry["relaxed_edits"] / max(1, entry["relaxed_ref"]), 4) if entry else "",
                        read.get("truncated", ""), read.get("error") or ""]
            writer.writerow(row)


def _f(value, digits: int = 3) -> str:
    return "–" if value is None else f"{value:.{digits}f}"


def _pct(value) -> str:
    return "–" if value is None else f"{100 * value:.1f}%"


def _table(header: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def _markdown(report: dict) -> str:
    readers = [name for name in READERS if name in report["readers"]]
    langs = report["languages"]
    out = [f"# Slavic OCR pilot: {report['run']}", "",
           f"Built {report['generated']} from {report['pages']} Wikisource pages in {len(langs)} languages. "
           "CER is the character error rate after the eval's normalization; lower is better. CER* also joins words "
           "hyphenated across a line break, in the reference and the output, because some wikis join them and the "
           "scans don't. Each reader is scored on the pages it read (n); the paired table compares readers on the "
           "same pages.", ""]

    out += ["## Coverage", ""]
    rows = []
    for lang in langs:
        cov = report["coverage"][lang]
        rows.append([lang, cov["pages"], cov["files"], cov["series"], cov["validated"], cov["chars_per_page"]]
                    + [f"{cov['read'].get(r, 0)}" + (f" ({cov['failed'][r]} failed)" if cov["failed"].get(r) else "")
                       for r in readers])
    out += [_table(["lang", "pages", "files", "series", "validated", "chars/page"] + readers, rows), ""]

    for relaxed in (False, True):
        key = "relaxed_cer" if relaxed else "cer"
        out += [f"## {'CER*' if relaxed else 'CER'} by language", ""]
        rows = []
        for lang in langs:
            row = [lang]
            for reader in readers:
                stats = report["readers"][reader]["by_lang"].get(lang)
                row.append(f"{_f(stats[key])} ({stats['items']})" if stats else "–")
            rows.append(row)
        rows.append(["**macro**"] + [_f(report["readers"][r]["macro_relaxed_cer" if relaxed else "macro_cer"])
                                     for r in readers])
        rows.append(["**all pages**"] + [_f(report["readers"][r][key]) for r in readers])
        out += [_table(["lang"] + readers, rows), ""]
        if not relaxed:
            intervals = []
            for r in readers:
                low_high = ", ".join(_f(v) for v in report["readers"][r]["cer_ci95"] or [])
                intervals.append(f"{r} {_f(report['readers'][r]['cer'])} [{low_high}]")
            out += ["95% intervals over pages, all languages: " + "; ".join(intervals), ""]

    if report["comparisons"]:
        out += ["## Same pages, two readers", "",
                "B − A below zero means B reads better. The interval resamples pages.", ""]
        rows = []
        for comparison in report["comparisons"]:
            for row in comparison["rows"]:
                if "delta" not in row:
                    continue
                if row["lang"] != "all" and comparison["a"] != "local:config":
                    continue  # per-language rows only for the attention A/B
                rows.append([comparison["label"] if row["lang"] == "all" else "", row["lang"], row["pages"],
                             _f(row["cer_a"]), _f(row["cer_b"]), f"{row['delta']:+.3f}",
                             "[" + ", ".join(f"{v:+.3f}" for v in row.get("ci95", [])) + "]",
                             f"{row['b_better']} / {row['b_worse']}"])
        out += [_table(["A → B", "lang", "pages", "CER A", "CER B", "B − A", "95% CI", "B better / worse"], rows), ""]

    if report["agreement"]:
        out += ["## Which local temperature reads like the served model?", "",
                "Distance is the edit distance between the local output and api:small4's on the same page, over the "
                "length of api:small4's. Greedy decoding of the same weights should give near-identical text.", ""]
        rows = [[reader, a["pages"], f"{a['identical']} ({a['identical'] / a['pages']:.0%})", _f(a["mean_distance"]),
                 _f(a["median_distance"])] for reader, a in report["agreement"].items()]
        out += [_table(["reader", "pages", "identical", "mean distance", "median distance"], rows), ""]

    out += ["## Letters", "",
            "kept / swapped / dropped: the tracked letters of each language (ocr_eval/metrics.py), reproduced, "
            "replaced by a normalizing form, or deleted. Per 1k: insertions per 1,000 output characters; script: "
            "letters read in the wrong script per 1,000 reference characters.", ""]
    for reader in readers:
        rows = []
        for lang in langs:
            s = report["readers"][reader]["by_lang"].get(lang)
            if not s:
                continue
            rows.append([lang, s["tracked_letters"], _pct(s["kept_rate"]), _pct(s["swapped_rate"]),
                         _pct(s["dropped_rate"]), _f(s["foreign_per_1k"], 2), _f(s["archaic_per_1k"], 2),
                         _f(s["hypercorrected_per_1k"], 2), _f(s["script_swapped_per_1k"], 2),
                         _pct(s["yo_kept_rate"]), _f(s["yo_added_per_1k"], 2)])
        out += [f"**{reader}**", "", _table(["lang", "tracked", "kept", "swapped", "dropped", "foreign/1k",
                                              "archaic/1k", "hypercorr./1k", "script/1k", "ё kept", "ё added/1k"],
                                             rows), ""]

    out += ["## Pages to check", "",
            f"Every reader's CER above {SUSPECT_CER}: the transcription may not match the scan (another edition, "
            "another page, an editor's addition), or the page is unreadable. "
            f"{len(report['suspects'])} pages{'; the worst 30:' if report['suspects'] else '.'}", ""]
    if report["suspects"]:
        out += [_table(["page", "lang", "best CER", "best reader", "chars", "title"],
                       [[s["id"], s["lang"], _f(s["best_cer"]), s["best"], s["chars"], f"[{s['title']}]({s['url']})"]
                        for s in report["suspects"][:30]]), ""]
    if report["latin_in_reference"]:
        out += ["References with Latin letters inside Cyrillic words (should be none): "
                + ", ".join(f"{lang} {n}" for lang, n in sorted(report["latin_in_reference"].items())), ""]

    out += ["## Run notes", ""]
    rows = []
    for wiki, h in report["harvest"].items():
        skips = sorted(((k.split(":", 1)[1], v) for k, v in h["stats"].items() if k.startswith(("skip:", "error:"))),
                       key=lambda kv: -kv[1])[:5]
        rows.append([wiki, ", ".join(f"{c} {n}/{h['target']}" for c, n in h["pages"].items()), h["minutes"],
                     ", ".join(f"{k} {v}" for k, v in skips)])
    out += [_table(["wiki", "pages", "minutes", "most common skips"], rows), ""]
    rows = []
    for reader, t in report["throughput"].items():
        failed = sum(report["coverage"][lang]["failed"].get(reader, 0) for lang in langs)
        truncated = sum(report["coverage"][lang]["truncated"].get(reader, 0) for lang in langs)
        speed = (f"{t['seconds_per_read']} s per page, {_f(t['tokens_per_second'], 1)} tokens/s in {t['batches']} "
                 "batches") if reader.startswith("local:") else f"median {_f(t['median_seconds'], 1)} s per page"
        rows.append([reader, t["reads"], failed, truncated, speed])
    out += [_table(["reader", "read", "failed", "truncated", "speed"], rows), ""]
    for name, meta in report["gpu_meta"].items():
        config = meta["scales"].get("config", {})
        out += [f"- {name.split('.')[0]} ({name.split('.')[1] if '.' in name else ''}): {len(meta['gpus'])}× "
                f"{meta['gpus'][0] if meta['gpus'] else '?'}, transformers {meta['transformers']}, loaded in "
                f"{meta['load_seconds']} s, batch size {meta['batch_size']}; the config temperature multiplies the "
                f"softmax scale by {config.get('softmax')} and cos/sin by {config.get('cos_sin')} (native: 1 and 1)"]
    return "\n".join(out) + "\n"


def _examples(items: dict, readers: dict, scores: dict, langs: list[str], chars: int = 700) -> str:
    """For each language, the page at the median CER of the best-covered reader, beside every reader's output."""
    out = ["# Examples: one page per language at the median CER", ""]
    pick = next((r for r in ("local:native", "api:small4", "api:ocr", "local:config") if r in scores), None)
    if pick is None:
        return "\n".join(out + ["Nothing read yet."]) + "\n"
    for lang in langs:
        ranked = sorted((entry["counts"]["edits"] / max(1, entry["counts"]["ref_chars"]), page_id)
                        for page_id, entry in scores[pick].items() if items[page_id]["lang"] == lang)
        if not ranked:
            continue
        cer, page_id = ranked[len(ranked) // 2]
        item = items[page_id]
        out += [f"## {lang}: {page_id} ({pick} CER {cer:.3f})", "", f"[{item['title']}]({item['url']})", "",
                "reference:", "```", item["text"][:chars], "```"]
        for reader in readers:
            row = readers[reader].get(page_id)
            if row and row.get("prediction") is not None:
                entry = scores.get(reader, {}).get(page_id)
                value = entry["counts"]["edits"] / max(1, entry["counts"]["ref_chars"]) if entry else None
                out += [f"{reader} (CER {_f(value)}):", "```", row["prediction"][:chars], "```"]
        out.append("")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    built = build(Path(sys.argv[1]))
    print(f"wrote report.md, report.json, items.csv and examples.md to {sys.argv[1]} in {built['seconds']} s")
