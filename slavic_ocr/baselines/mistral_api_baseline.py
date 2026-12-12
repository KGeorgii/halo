#!/usr/bin/env python
"""Baselines from the Mistral API on the same items and metrics as ocr_eval/score.py.

  small4   Mistral Small 4 through chat completions (mistral-small-2603), the same prompt and reasoning off
  ocr      Mistral OCR (mistral-ocr-latest) through the OCR endpoint; its markdown is reduced to plain text

Standard library only. Needs MISTRAL_API_KEY. These numbers inform the writeup and the choice of task; the judged
eval is ocr_eval/score.py on open weights.

    MISTRAL_API_KEY=... python baselines/mistral_api_baseline.py --data data/smoke/eval.jsonl --systems small4 ocr
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ocr_eval import metrics  # noqa: E402
from ocr_eval.prompting import INSTRUCTION, REASONING_EFFORT, SYSTEM_PROMPT  # noqa: E402

API = "https://api.mistral.ai/v1"


def post(path: str, payload: dict, key: str, retries: int = 5) -> dict:
    body = json.dumps(payload).encode("utf-8")
    for attempt in range(retries):
        request = urllib.request.Request(f"{API}/{path}", data=body, method="POST", headers={
            "Authorization": f"Bearer {key}", "Content-Type": "application/json", "Accept": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=180) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", "replace")[:300]
            if error.code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                time.sleep(2 ** attempt * 2)
                continue
            raise RuntimeError(f"{path}: HTTP {error.code}: {detail}") from None
        except urllib.error.URLError:
            if attempt < retries - 1:
                time.sleep(2 ** attempt * 2)
                continue
            raise
    raise RuntimeError("unreachable")


def as_data_uri(value: str, base_dir: Path) -> str:
    if value.startswith("data:"):
        return value
    path = Path(value) if Path(value).is_absolute() else base_dir / value
    if path.is_file():
        mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
        return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")
    return "data:image/jpeg;base64," + value  # already base64


def text_of(content) -> str:
    if isinstance(content, str):
        return content
    return "".join(chunk.get("text", "") for chunk in content or [] if chunk.get("type") == "text")


def small4(item: dict, image: str, key: str, model: str, max_tokens: int = 2048) -> tuple[str, dict]:
    response = post("chat/completions", {
        "model": model,
        "temperature": 0,
        "max_tokens": max_tokens,
        "reasoning_effort": REASONING_EFFORT,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": [{"type": "image_url", "image_url": image},
                                         {"type": "text", "text": INSTRUCTION}]},
        ],
    }, key)
    choice = response["choices"][0]
    return text_of(choice["message"]["content"]).strip(), response.get("usage", {}) | {
        "finish_reason": choice.get("finish_reason")}


_MARKDOWN = [
    (re.compile(r"!\[[^\]]*\]\([^)]*\)"), ""),  # image references
    (re.compile(r"^\s{0,3}#{1,6}\s*", re.M), ""),  # headings
    (re.compile(r"(\*\*|__)(.+?)\1"), r"\2"),  # bold
    (re.compile(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])"), r"\1"),  # italics
    (re.compile(r"^\s*>\s?", re.M), ""),  # quotes
]


def plain(markdown: str) -> str:
    for pattern, replacement in _MARKDOWN:
        markdown = pattern.sub(replacement, markdown)
    return markdown.strip()


def ocr(item: dict, image: str, key: str, model: str) -> tuple[str, dict]:
    response = post("ocr", {"model": model, "document": {"type": "image_url", "image_url": image}}, key)
    pages = response.get("pages", [])
    return plain("\n".join(page.get("markdown", "") for page in pages)), response.get("usage_info", {})


SYSTEMS = {"small4": (small4, "mistral-small-2603"), "ocr": (ocr, "mistral-ocr-4-1")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, help="JSONL of items with `text` and `image` (same as score.py)")
    parser.add_argument("--systems", nargs="+", default=["small4", "ocr"], choices=sorted(SYSTEMS))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", default="results/api-baselines.json")
    args = parser.parse_args()
    key = os.environ.get("MISTRAL_API_KEY") or sys.exit("Set MISTRAL_API_KEY")

    with open(args.data, encoding="utf-8") as handle:
        items = [json.loads(line) for line in handle if line.strip()]
    items = items[: args.limit] if args.limit else items
    images = [as_data_uri(item["image"], Path(args.data).parent) for item in items]

    report = {}
    for system in args.systems:
        call, model = SYSTEMS[system]
        started = time.time()
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(lambda pair: call(pair[0], pair[1], key, model), zip(items, images)))
        scored = [(item.get("lang"), metrics.score_item(item["text"], text, item.get("lang")))
                  for item, (text, _) in zip(items, results)]
        truncated = [usage.get("finish_reason") == "length" for _, usage in results]
        summary = metrics.aggregate(scored) | {
            "cer_ci95": metrics.bootstrap_cer([counts for _, counts in scored]), "truncated_items": sum(truncated),
            "model": model, "seconds": round(time.time() - started, 1)}
        report[system] = {"summary": summary, "items": [
            {"id": item.get("id"), "lang": item.get("lang"), "reference": item["text"], "prediction": text,
             "truncated": cut, "usage": usage}
            for item, (text, usage), cut in zip(items, results, truncated)]}
        headline = {k: v for k, v in summary.items() if k != "by_lang"}
        print(f"RESULT {system} " + json.dumps(headline, ensure_ascii=False))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
