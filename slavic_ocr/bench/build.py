"""Two public benchmarks laid out as a pilot run (items/, images/), so the API readers (pilot/runs.py, run_api) and the
eval (ocr_eval/score.py, through eval_items.jsonl) read them the way they read Wikisource pages.

  churro  CHURRO-DS (Semnani et al., EMNLP 2025; Hugging Face stanford-oval/churro-dataset), the printed test pages
          of its four Slavic languages: Bulgarian, Czech, Polish, Slovenian, about 30 each. Research use only: the
          pages stay on the Volume, outside this repository.
  ru18    The public sample of Levchenko's 18th-century Russian benchmark (LM4DH 2025; github.com/mary-lev/
          historical-ocr-analysis): 98 pages printed 1752-1801 in the Civil font, diplomatic ground truth (old letters,
          line breaks and line-end hyphens kept), and twelve models' full-page outputs, which the comparison scores
          alongside ours. Fetched at a fixed commit; not redistributed.

Pages are stored as RGB JPEGs with the longer side at most MAX_EDGE pixels: CHURRO's harness sends providers at most
2,500 pixels a side, so every reader here sees what its leaderboard's readers saw.
"""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

from bench.churro_metric import gold_text
from pilot.wikisource import prepare_image

MAX_EDGE = 2500
CHURRO_DATASET = "stanford-oval/churro-dataset"
CHURRO_LANGS = {"Bulgarian": "bg", "Czech": "cs", "Polish": "pl", "Slovenian": "sl"}
RU18_REPO = "mary-lev/historical-ocr-analysis"
RU18_COMMIT = "299e613cce1d57358e71b0c9d0319a5170058350"
RU18_ZIP = f"https://github.com/{RU18_REPO}/archive/{RU18_COMMIT}.zip"


def short_id(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]


def _image_bytes(image) -> bytes:
    """A PIL image (as the datasets library gives it) or raw bytes, as bytes for prepare_image."""
    if isinstance(image, (bytes, bytearray)):
        return bytes(image)
    if isinstance(image, dict) and image.get("bytes"):
        return image["bytes"]
    out = io.BytesIO()
    image.convert("RGB").save(out, format="PNG")
    return out.getvalue()


def _save_image(run_dir: Path, page_id: str, image) -> tuple[str, tuple[int, int]]:
    data, size = prepare_image(_image_bytes(image), MAX_EDGE)
    relative = f"images/{page_id}.jpg"
    path = run_dir / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return relative, size


def is_slavic_print(row: dict) -> bool:
    return (row.get("main_language") in CHURRO_LANGS
            and str(row.get("document_type", "")).strip().casefold().startswith("print"))


def churro_item(row: dict, run_dir: Path, rank: int) -> dict:
    """One CHURRO-DS row (a printed Slavic test page) as a pilot item, its image written under run_dir/images."""
    page_id = f"churro-{short_id(str(row['example_id']))}"
    relative, size = _save_image(run_dir, page_id, row["image"])
    text = gold_text(row["cleaned_transcription"])
    return {"id": page_id, "bench": "churro", "lang": CHURRO_LANGS[row["main_language"]], "rank": rank,
            "title": f"{row.get('dataset_id', '')}: {row['example_id']}", "url": None, "source_id": row["example_id"],
            "source_dataset": row.get("dataset_id"), "churro_gold": row["cleaned_transcription"], "text": text,
            "chars": len(" ".join(text.split())), "image": relative, "image_size": list(size)}


def ru18_items(data_dir: Path, run_dir: Path) -> tuple[list[dict], list[dict]]:
    """The sample's pages (data_dir is the repository's public/data) as pilot items, and the twelve models' outputs
    on them as rows {id, model, prediction}. A page without its image is left out."""
    items, others = [], []
    for rank, path in enumerate(sorted((data_dir / "json").glob("*_ocr_results.json"))):
        record = json.loads(path.read_text(encoding="utf-8"))
        info = record["document_info"]
        source = data_dir / "images" / f"{info['document_id']}.jpeg"
        if not source.is_file():
            continue
        page_id = f"ru18-{info['document_id']}"
        relative, size = _save_image(run_dir, page_id, source.read_bytes())
        text = info["ground_truth"]
        items.append({"id": page_id, "bench": "ru18", "lang": "ru-old", "rank": rank,
                      "title": f"Levchenko 2025 sample: {info['document_id']}", "url": None,
                      "source_id": info["document_id"], "text": text, "chars": len(" ".join(text.split())),
                      "image": relative, "image_size": list(size)})
        for model, modes in sorted(record.get("ocr_models", {}).items()):
            lines = (modes.get("fullpage") or {}).get("lines") or []
            if lines:
                others.append({"id": page_id, "model": model,
                               "prediction": "\n".join(line.get("extracted_text") or "" for line in lines)})
    return items, others


def write_run(run_dir: Path, items: list[dict], others: list[dict], manifest: dict) -> dict:
    """items/<bench>.jsonl, others.jsonl, eval_items.jsonl (absolute image paths, for ocr_eval/score.py) and
    manifest.json. Rewrites them whole, so a second fetch replaces the first."""
    (run_dir / "items").mkdir(parents=True, exist_ok=True)
    for bench in sorted({item["bench"] for item in items}):
        rows = [item for item in items if item["bench"] == bench]
        (run_dir / "items" / f"{bench}.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    (run_dir / "others.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in others), encoding="utf-8")
    eval_rows = [{"id": item["id"], "lang": item["lang"], "text": item["text"], "image": str(run_dir / item["image"])}
                 for item in items]
    (run_dir / "eval_items.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in eval_rows), encoding="utf-8")
    counts: dict[str, dict[str, int]] = {}
    for item in items:
        counts.setdefault(item["bench"], {}).setdefault(item["lang"], 0)
        counts[item["bench"]][item["lang"]] += 1
    summary = manifest | {"pages": counts, "other_models": sorted({row["model"] for row in others}),
                          "eval_items": str(run_dir / "eval_items.jsonl")}
    (run_dir / "manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    return summary
