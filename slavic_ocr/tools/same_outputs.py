#!/usr/bin/env python
"""Do two score.py result files give the same transcriptions? Compares each run that both files hold, item by item
(by id, over the items both scored), and prints how many predictions match exactly and the CER of each run on those
items. Used to check that a run on other GPUs reproduces an earlier one before paying for a full eval.

Two runs on the same GPUs already differ on some pages: BF16 sums on GPUs are not bit-for-bit repeatable, and one
early difference changes the rest of a greedy output. So expect some pages to differ, and judge by the CER.

    python tools/same_outputs.py results/test-seed0.json results/test-seed1.json
"""

from __future__ import annotations

import json
import sys


def main(first: str, second: str) -> int:
    a, b = (json.load(open(path, encoding="utf-8")) for path in (first, second))
    for name in sorted(set(a["runs"]) & set(b["runs"])):
        left = {item["id"]: item for item in a["runs"][name]["items"]}
        right = {item["id"]: item for item in b["runs"][name]["items"]}
        shared = [key for key in left if key in right]
        same = sum(left[key]["prediction"] == right[key]["prediction"] for key in shared)
        mean = lambda items: sum(i["cer"] or 0 for i in items) / max(len(items), 1)  # noqa: E731
        print(f"{name}: {same}/{len(shared)} predictions identical; mean item CER "
              f"{mean([left[k] for k in shared]):.4f} vs {mean([right[k] for k in shared]):.4f}")
        for key in shared:
            if left[key]["prediction"] != right[key]["prediction"]:
                print(f"  differs: {key} (CER {left[key]['cer']} vs {right[key]['cer']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(*sys.argv[1:3]))
