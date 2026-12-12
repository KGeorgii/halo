"""Which letters of an old spelling each model keeps on the benchmark pages, from the eval's results file
(ocr_eval/score.py with --compare_base, bench.json):

    python -m bench.letters /mnt/halo/results/bench.json

For each language, the letters chosen in LETTERS that the page prints, and how many of them each model writes at the
same place in its output (ocr_eval/metrics.align), with what it writes most often instead. A page counts only if every
model's output aligns with it (metrics.MAX_ALIGNMENT_CELLS), so all models are scored on the same letters. For each
language it also counts words hyphenated across a line break: diplomatic ground truth keeps the hyphen, and
Wikisource, the adapter's training text, joins the word. Last, it counts the outputs that contain markdown (a
heading, an image link or bold text), which the prompt asks the models not to write.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from ocr_eval import metrics

LETTERS = {"bg": "ѣѫ", "cs": "w", "pl": "ſ", "sl": "ſę", "ru-old": "ѣіъ"}
LABELS = {"base@native": "Small 4", "adapter@native": "Adapter"}
HYPHENATED = re.compile(r"\w[-¬‐⸗]\s*\n\s*\w")
MARKDOWN = re.compile(r"(?m)^#{1,6} |!\[[^\]]*\]\(|\*\*\w")
DROPPED = "nothing"


def tally(runs: dict[str, list[dict]]) -> dict:
    """{"letters": {lang: {letter: {"printed": n, "kept": {run: n}, "instead": {run: Counter}}}},
    "hyphens": {lang: {"reference": n, run: n}}, "skipped": {lang: pages left out}, "markdown": {run: pages},
    "pages": n}"""
    by_id = {name: {item["id"]: item for item in items} for name, items in runs.items()}
    names = list(by_id)
    letters: dict[str, dict[str, dict]] = {}
    hyphens: dict[str, Counter] = {}
    skipped: Counter = Counter()
    markdown: Counter = Counter()
    pages = 0
    for page_id, item in by_id[names[0]].items():
        if any(page_id not in by_id[name] for name in names):
            continue
        pages += 1
        lang = item["lang"]
        counts = hyphens.setdefault(lang, Counter())
        counts["reference"] += len(HYPHENATED.findall(item["reference"]))
        for name in names:
            prediction = by_id[name][page_id]["prediction"]
            counts[name] += len(HYPHENATED.findall(prediction))
            markdown[name] += bool(MARKDOWN.search(prediction))
        chosen = LETTERS.get(lang)
        if not chosen:
            continue
        ref = metrics.normalize(item["reference"])
        outputs = {name: metrics.normalize(by_id[name][page_id]["prediction"]) for name in names}
        if any(len(ref) * len(output) > metrics.MAX_ALIGNMENT_CELLS for output in outputs.values()):
            skipped[lang] += 1
            continue
        table = letters.setdefault(lang, {})
        for char in ref:
            if char in chosen:
                entry = table.setdefault(char, {"printed": 0, "kept": Counter(), "instead": {n: Counter() for n in names}})
                entry["printed"] += 1
        for name, output in outputs.items():
            for ref_i, out_j in metrics.align(ref, output)[0]:
                if ref_i is None or ref[ref_i] not in chosen:
                    continue
                written = output[out_j] if out_j is not None else DROPPED
                entry = table[ref[ref_i]]
                if written == ref[ref_i]:
                    entry["kept"][name] += 1
                else:
                    entry["instead"][name][written] += 1
    return {"names": names, "letters": letters, "hyphens": hyphens, "skipped": skipped, "markdown": markdown,
            "pages": pages}


def render(report: dict) -> str:
    names = report["names"]
    labels = [LABELS.get(name, name) for name in names]
    lines = ["| Language | Letter | Printed | " + " | ".join(labels) + " |", "|---|---|---|" + "---|" * len(names)]
    for lang, table in sorted(report["letters"].items()):
        for char in LETTERS[lang]:
            if char not in table:
                continue
            entry = table[char]
            cells = []
            for name in names:
                share = entry["kept"][name] / entry["printed"]
                instead = ", ".join(f"{written} {count}" for written, count in entry["instead"][name].most_common(2))
                cells.append(f"{100 * share:.0f}%" + (f" (instead: {instead})" if instead else ""))
            lines.append(f"| {lang} | {char} | {entry['printed']:,} | " + " | ".join(cells) + " |")
    skipped = ", ".join(f"{lang} {count}" for lang, count in sorted(report["skipped"].items()))
    lines += ["", "Pages too long to align, left out of the letter counts: " + (skipped or "none") + "."]
    lines += ["", "Words hyphenated across a line break, in the ground truth and in each output:", ""]
    for lang, counts in sorted(report["hyphens"].items()):
        lines.append(f"- {lang}: ground truth {counts['reference']:,}; "
                     + "; ".join(f"{label} {counts[name]:,}" for name, label in zip(names, labels, strict=True)))
    lines += ["", f"Outputs with markdown, of {report['pages']} pages: "
              + "; ".join(f"{label} {report['markdown'][name]}" for name, label in zip(names, labels, strict=True))
              + "."]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("results", type=Path, help="the eval's results file, with base@native and adapter@native")
    args = parser.parse_args()
    data = json.loads(args.results.read_text(encoding="utf-8"))
    print(render(tally({name: run["items"] for name, run in data["runs"].items()})), end="")


if __name__ == "__main__":
    main()
