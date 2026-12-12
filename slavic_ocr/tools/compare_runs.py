#!/usr/bin/env python
"""Compare transcription runs on the same items: CER against the ground truth, and how close each run's output is
to one anchor run's output.

The anchor is usually Small 4 through the Mistral API, which runs Mistral's own stack. The transformers forward
whose greedy output sits closest to it is the one that computes what Mistral serves.

    python tools/compare_runs.py results/smoke-eval.json results/api-baselines.json --anchor small4
    python tools/compare_runs.py results/smoke-eval.json results/api-baselines.json --anchor small4 --show 3

Reads score.py outputs (runs under "runs") and baselines/mistral_api_baseline.py outputs (one entry per system).
Only items every run scored are compared. A name used in two files gets the file's stem as a prefix.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ocr_eval import metrics  # noqa: E402


def load_runs(path: Path) -> dict[str, dict[str, dict]]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    runs = doc["runs"] if isinstance(doc.get("runs"), dict) else doc
    return {name: {item["id"]: item for item in run["items"]}
            for name, run in runs.items() if isinstance(run, dict) and isinstance(run.get("items"), list)}


def gather(paths: list[Path]) -> dict[str, dict[str, dict]]:
    found: dict[str, dict[str, dict]] = {}
    for path in paths:
        for name, items in load_runs(path).items():
            found[f"{path.stem}:{name}" if name in found else name] = items
    return found


def compare(runs: dict[str, dict[str, dict]], anchor: str | None) -> tuple[list[str], list[dict]]:
    ids = sorted(set.intersection(*(set(items) for items in runs.values())))
    if not ids:
        raise SystemExit("the runs share no item ids")
    rows = []
    for name, items in runs.items():
        scored = [metrics.score_item(items[i]["reference"], items[i]["prediction"] or "", items[i].get("lang"))
                  for i in ids]
        edits, chars = sum(s["edits"] for s in scored), sum(s["ref_chars"] for s in scored)
        row = {"run": name, "items": len(ids), "cer": edits / chars if chars else None,
               "ci95": metrics.bootstrap_cer(scored),
               "truncated": sum(bool(items[i].get("truncated")) for i in ids)}
        if anchor:
            same = distance = length = 0
            per_item = []
            for i in ids:
                theirs = metrics.normalize(runs[anchor][i]["prediction"] or "")
                mine = metrics.normalize(items[i]["prediction"] or "")
                gap = metrics.edit_distance(theirs, mine)
                same += gap == 0
                distance += gap
                length += max(1, len(theirs))
                per_item.append((gap / max(1, len(theirs)), i))
            row |= {"same_as_anchor": same / len(ids), "distance_to_anchor": distance / length,
                    "farthest": sorted(per_item, reverse=True)}
        rows.append(row)
    return ids, rows


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{100 * value:.2f}%"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--anchor", default=None, help="run whose outputs the others are compared with")
    parser.add_argument("--show", type=int, default=0, help="print this many items where each run is farthest "
                                                            "from the anchor")
    args = parser.parse_args(argv)
    runs = gather(args.files)
    if args.anchor and args.anchor not in runs:
        raise SystemExit(f"no run named {args.anchor!r}; runs: {sorted(runs)}")
    ids, rows = compare(runs, args.anchor)
    print(f"{len(ids)} items scored by all {len(runs)} runs")
    header = "| run | CER | 95% CI | truncated |" + (" same output as anchor | distance to anchor |"
                                                       if args.anchor else "")
    print(header)
    print("|" + "---|" * (header.count("|") - 1))
    for row in rows:
        ci = "n/a" if not row["ci95"] else f"{_pct(row['ci95'][0])} to {_pct(row['ci95'][1])}"
        line = f"| {row['run']} | {_pct(row['cer'])} | {ci} | {row['truncated']} |"
        if args.anchor:
            line += f" {_pct(row['same_as_anchor'])} | {_pct(row['distance_to_anchor'])} |"
        print(line)
    if args.anchor and args.show:
        for row in rows:
            if row["run"] == args.anchor:
                continue
            print(f"\n## {row['run']}: farthest from {args.anchor}")
            for gap, item_id in row["farthest"][: args.show]:
                print(f"- {item_id} ({_pct(gap)} apart)")
                print(f"  {args.anchor}: {runs[args.anchor][item_id]['prediction'][:160]!r}")
                print(f"  {row['run']}: {runs[row['run']][item_id]['prediction'][:160]!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
