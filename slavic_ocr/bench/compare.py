"""Small 4, the adapter and Mistral OCR on the two benchmarks (bench/build.py), each scored with the benchmark's own
measure and with this project's CER, on the pages that all four of our readers read.

Readers: Small 4 and Mistral OCR through the API (pilot/runs.py, run_api, as in the pilot), and Small 4 and the adapter
run locally by ocr_eval/score.py (`eval_adapter --compare-base`). On CHURRO, the leaderboard's published scores for
a few other systems are shown beside ours; they come from Churro's benchmark_results.json at the commit
bench/churro_metric.py adapts, on the same test pages. On the 18th-century Russian sample, the twelve models whose
outputs the sample publishes are scored by this file's code, the same way as ours.
"""

from __future__ import annotations

import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from bench import churro_metric
from ocr_eval import metrics
from pilot.report import collect, relax
from pilot.store import read_all, read_jsonl

OURS = {  # label -> where its outputs are: an API reader in the run, or a run name in the eval's results file
    "Small 4 (API)": ("api", "api:small4"),
    "Small 4 (local)": ("eval", "base@native"),
    "Adapter": ("eval", "adapter@native"),
    "Mistral OCR (API)": ("api", "api:ocr"),
}
CHURRO_LANGS = ("bg", "cs", "pl", "sl")
# Letters and marks the Civil font dropped in Peter I's reform (1708-1710): a reader that adds them to an 18th-century
# page "over-historicizes" it (Levchenko 2025 counts these as its archaic insertion rate).
PRE_PETRINE = frozenset("ѧѫѩѭѯѱѡѻꙋѹѿꙑѥꙗѕѦѪѨѬѮѰѠѺꙊѸѾꙐѤꙖЅ\u0483\u0484\u0485\u0486\u0487")
# Printed-page normalized Levenshtein similarity x 100, per language: Churro's benchmark_results.json at commit
# 23c3ac65781443b18d87c8cdac5f77445c3319e6 (github.com/stanford-oval/Churro), CHURRO-DS test split.
CHURRO_PUBLISHED = {
    "Gemini 3 Flash": {"bg": 96.9, "cs": 97.8, "pl": 89.4, "sl": 97.7},
    "Gemini 3 Pro": {"bg": 96.9, "cs": 97.9, "pl": 88.0, "sl": 94.8},
    "Churro (3B, trained on CHURRO-DS)": {"bg": 96.1, "cs": 95.6, "pl": 81.6, "sl": 97.6},
    "GPT-5.4": {"bg": 95.8, "cs": 97.3, "pl": 82.8, "sl": 97.0},
    "Gemini 2.5 Pro": {"bg": 93.4, "cs": 95.6, "pl": 80.3, "sl": 97.4},
    "Claude Opus 4.5": {"bg": 91.3, "cs": 94.4, "pl": 76.8, "sl": 97.7},
    "Mistral OCR 3 (mistral-ocr-2512)": {"bg": 94.1, "cs": 91.7, "pl": 69.7, "sl": 95.4},
}


def _lower(text: str) -> str:
    return (text or "").lower()


def load(run_dir: Path, results_path: Path) -> tuple[list[dict], dict[str, dict[str, str]]]:
    """The benchmark items, and reader label -> page id -> prediction for ours and the sample's other models.
    Items are read as fetched (no Wikisource cleaning)."""
    items = sorted(read_all(run_dir / "items"), key=lambda item: (item["bench"], item["lang"], item["rank"]))
    outputs: dict[str, dict[str, str]] = defaultdict(dict)
    api = collect(run_dir)
    runs = json.loads(results_path.read_text(encoding="utf-8"))["runs"] if results_path.is_file() else {}
    for label, (kind, name) in OURS.items():
        if kind == "api":
            for page_id, row in api.get(name, {}).items():
                if row.get("prediction") is not None:
                    outputs[label][page_id] = row["prediction"]
        else:
            for row in runs.get(name, {}).get("items", []):
                outputs[label][row["id"]] = row["prediction"]
    others = run_dir / "others.jsonl"
    for row in read_jsonl(others) if others.is_file() else []:
        outputs[row["model"]][row["id"]] = row["prediction"]
    return items, dict(outputs)


def page_scores(item: dict, prediction: str) -> dict:
    """Everything the tables need for one reader on one page."""
    plain = metrics.score_item(item["text"], prediction, item["lang"])
    relaxed_ref, relaxed_hyp = relax(item["text"]), relax(prediction)
    star = metrics.score_item(relaxed_ref, relaxed_hyp, item["lang"])
    folded = metrics.score_item(_lower(relaxed_ref), _lower(relaxed_hyp), None)
    row = {"edits": plain["edits"], "ref_chars": plain["ref_chars"], "edits_star": star["edits"],
           "ref_chars_star": star["ref_chars"], "edits_folded": folded["edits"], "counts": star}
    if item["bench"] == "churro":
        row["nls"] = 100 * churro_metric.similarity(prediction, item["churro_gold"])
    printed = Counter(char for char in item["text"] if char in PRE_PETRINE)
    written = Counter(char for char in prediction or "" if char in PRE_PETRINE)
    row["pre_petrine_added"] = sum(max(0, count - printed[char]) for char, count in written.items())
    row["hyp_chars"] = plain.get("hyp_chars", 0)
    return row


def _cer(rows: list[dict], edits: str = "edits", chars: str = "ref_chars") -> float | None:
    total = sum(row[chars] for row in rows)
    return sum(row[edits] for row in rows) / total if total else None


def _paired(pages: list[str], scores: dict, a: str, b: str, value, n: int = 4000, seed: int = 0) -> list[float]:
    """95% interval of value(a) - value(b) over pages resampled with replacement."""
    rng = random.Random(seed)
    diffs = []
    for _ in range(n):
        sample = [pages[rng.randrange(len(pages))] for _ in pages]
        diffs.append(value([scores[a][p] for p in sample]) - value([scores[b][p] for p in sample]))
    diffs.sort()
    return [round(diffs[int(0.025 * n)], 4), round(diffs[int(0.975 * n) - 1], 4)]


def compare(run_dir: Path, results_path: Path) -> dict:
    items, outputs = load(run_dir, results_path)
    ours = [label for label in OURS if outputs.get(label)]
    report: dict = {"run": str(run_dir), "results": str(results_path), "readers": ours, "benchmarks": {}}
    per_page_rows = []
    for bench in ("churro", "ru18"):
        bench_items = [item for item in items if item["bench"] == bench]
        if not bench_items:
            continue
        others = sorted(label for label in outputs if label not in OURS
                        and all(item["id"] in outputs[label] for item in bench_items)) if bench == "ru18" else []
        readers = ours + others
        # the pages every one of our readers has an output for; missing ones are counted, not scored as empty
        pages = [item for item in bench_items if all(item["id"] in outputs[label] for label in ours)]
        scores = {label: {item["id"]: page_scores(item, outputs[label][item["id"]]) for item in pages}
                  for label in readers}
        table: dict = {"pages": len(pages), "pages_fetched": len(bench_items),
                       "missing": {label: sum(item["id"] not in outputs.get(label, {}) for item in bench_items)
                                   for label in ours}, "readers": {}}
        langs = sorted({item["lang"] for item in pages})
        for label in readers:
            rows = [scores[label][item["id"]] for item in pages]
            letters = metrics.summarize(sum((Counter(row["counts"]) for row in rows), Counter()))
            entry = {"cer": _cer(rows), "cer_star": _cer(rows, "edits_star", "ref_chars_star"),
                     "cer_star_folded": _cer(rows, "edits_folded", "ref_chars_star"),
                     "kept_rate": letters["kept_rate"],
                     "pre_petrine_per_1k": 1000 * sum(row["pre_petrine_added"] for row in rows)
                     / max(1, sum(row["hyp_chars"] for row in rows)),
                     "hypercorrected_per_1k": letters["hypercorrected_per_1k"], "by_lang": {}}
            for lang in langs:
                lang_rows = [scores[label][item["id"]] for item in pages if item["lang"] == lang]
                entry["by_lang"][lang] = {"pages": len(lang_rows), "cer": _cer(lang_rows),
                                          "cer_star": _cer(lang_rows, "edits_star", "ref_chars_star")}
                if bench == "churro":
                    entry["by_lang"][lang]["nls"] = sum(row["nls"] for row in lang_rows) / len(lang_rows)
            if bench == "churro":
                entry["nls_macro"] = sum(entry["by_lang"][lang]["nls"] for lang in langs) / len(langs)
            table["readers"][label] = entry
        page_ids = [item["id"] for item in pages]
        if "Adapter" in scores:
            table["adapter_minus"] = {}
            for other in ("Small 4 (local)", "Small 4 (API)", "Mistral OCR (API)"):
                if other not in scores:
                    continue
                diff = {"cer_star": _paired(page_ids, scores, "Adapter", other,
                                            lambda rows: _cer(rows, "edits_star", "ref_chars_star"))}
                if bench == "churro":
                    diff["nls"] = _paired(page_ids, scores, "Adapter", other,
                                          lambda rows: sum(row["nls"] for row in rows) / len(rows))
                table["adapter_minus"][other] = diff
        report["benchmarks"][bench] = table
        for item in pages:
            for label in readers:
                score = scores[label][item["id"]]
                cer = round(score["edits"] / score["ref_chars"], 4) if score["ref_chars"] else None
                nls = round(score["nls"], 2) if "nls" in score else None
                per_page_rows.append({"bench": bench, "id": item["id"], "lang": item["lang"], "reader": label,
                                      "ref_chars": score["ref_chars"], "cer": cer, "nls": nls, "title": item["title"]})
    if "churro" in report["benchmarks"]:
        report["benchmarks"]["churro"]["published"] = {
            name: scores | {"macro": sum(scores.values()) / len(scores)} for name, scores in CHURRO_PUBLISHED.items()}
    (run_dir / "comparison.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    with (run_dir / "comparison-pages.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["bench", "id", "lang", "reader", "ref_chars", "cer", "nls", "title"])
        writer.writeheader()
        writer.writerows(per_page_rows)
    markdown = render(report)
    (run_dir / "comparison.md").write_text(markdown, encoding="utf-8")
    return report


def _pct(value: float | None, digits: int = 1) -> str:
    return "–" if value is None else f"{100 * value:.{digits}f}%"


def _interval(pair: list[float], scale: float = 100, unit: str = " pts") -> str:
    return f"[{scale * pair[0]:+.1f}, {scale * pair[1]:+.1f}]{unit}"


def render(report: dict) -> str:
    out = ["# Benchmarks: Small 4, the adapter and Mistral OCR", ""]
    churro = report["benchmarks"].get("churro")
    if churro:
        langs = [lang for lang in CHURRO_LANGS if any(lang in r["by_lang"] for r in churro["readers"].values())]
        out += ["## CHURRO-DS, printed Slavic test pages", "",
                (f"{churro['pages']} pages scored ({churro['pages_fetched']} fetched). Score: CHURRO's normalized "
                 "Levenshtein similarity x 100, averaged over pages (higher is better); the last column is the mean "
                 "of the four languages. Published rows are the CHURRO leaderboard's, on the same test split."), "",
                "| reader | " + " | ".join(langs) + " | mean |", "|---|" + "---|" * (len(langs) + 1)]
        for label, entry in churro["readers"].items():
            cells = [f"{entry['by_lang'][lang]['nls']:.1f}" if lang in entry["by_lang"] else "–" for lang in langs]
            out.append(f"| **{label}** | " + " | ".join(cells) + f" | **{entry['nls_macro']:.1f}** |")
        for name, scores in churro.get("published", {}).items():
            cells = [f"{scores[lang]:.1f}" for lang in langs]
            out.append(f"| {name} (published) | " + " | ".join(cells) + f" | {scores['macro']:.1f} |")
        out += ["", "Pages per language: " + ", ".join(
            f"{lang} {next(iter(churro['readers'].values()))['by_lang'][lang]['pages']}" for lang in langs), ""]
        out += ["This project's CER on the same pages (CER* joins words hyphenated across a line break):", "",
                "| reader | " + " | ".join(langs) + " | all (CER) | all (CER*) |", "|---|" + "---|" * (len(langs) + 2)]
        for label, entry in churro["readers"].items():
            cells = [_pct(entry["by_lang"][lang]["cer"]) if lang in entry["by_lang"] else "–" for lang in langs]
            out.append(f"| {label} | " + " | ".join(cells) + f" | {_pct(entry['cer'])} | {_pct(entry['cer_star'])} |")
        for other, diff in churro.get("adapter_minus", {}).items():
            out.append(f"\nAdapter minus {other}: similarity {_interval(diff['nls'], 1)}, "
                       f"CER* {_interval(diff['cer_star'])} (95% intervals over pages).")
        out.append("")
    ru18 = report["benchmarks"].get("ru18")
    if ru18:
        out += ["## 18th-century Russian (Levchenko 2025, public sample)", "",
                (f"{ru18['pages']} pages ({ru18['pages_fetched']} fetched), printed 1752-1801 in the Civil font. The "
                 "ground truth is diplomatic, so CER counts line-end hyphens; CER* joins hyphenated words in both "
                 "texts; the folded column also ignores case. Old letters kept: ѣ, і, ѳ and ѵ reproduced. "
                 "Pre-Petrine letters added: letters and titlo marks the Civil font no longer printed (ѧ, ѫ, ѡ, ѯ, "
                 "ѱ, ѹ, ѿ, ѕ and the like) written beyond what the page has, per 1,000 output characters. Every row "
                 "is scored by this project's code on the same pages; the sample's twelve models ran with the "
                 "author's prompts."), "",
                "| reader | CER | CER* | CER*, case folded | old letters kept | pre-Petrine letters added per 1k |",
                "|---|---|---|---|---|---|"]
        for label, entry in sorted(ru18["readers"].items(), key=lambda kv: kv[1]["cer_star"]):
            name = f"**{label}**" if label in OURS else label
            archaic = f"{entry['pre_petrine_per_1k']:.2f}"
            out.append(f"| {name} | {_pct(entry['cer'], 2)} | {_pct(entry['cer_star'], 2)} | "
                       f"{_pct(entry['cer_star_folded'], 2)} | {_pct(entry['kept_rate'])} | {archaic} |")
        for other, diff in ru18.get("adapter_minus", {}).items():
            out.append(f"\nAdapter minus {other}: CER* {_interval(diff['cer_star'])} (95% interval over pages).")
        out.append("")
    missing = {bench: table["missing"] for bench, table in report["benchmarks"].items()
               if any(table["missing"].values())}
    if missing:
        out += [f"Pages without an output (left out of every row): {json.dumps(missing)}", ""]
    return "\n".join(out)
