"""Builds the Hugging Face release folders on the Modal Volume, from what the runs left there. Uploads nothing.

    modal run modal_release.py::build_release
    modal volume get halo-runs /release ./release-out

/release/model/   adapter_model.safetensors and adapter_config.json (base_model_name_or_path set to the Hub id)
/release/data/    sft/train/<lang>.jsonl and sft/val.jsonl: the rows as trained, each with `source_url`
                  test/items.jsonl and test/images/: the 326 test pages, `image` relative to items.jsonl
/release/summary.json   counts, sizes, and how many rows have no source_url

The Volume keeps the runs' working names (night1, train1, sft-lora-1), so the paths below use them.
"""

from __future__ import annotations

import base64
import csv
import json
import re
import shutil
import sys
from pathlib import Path
from urllib.parse import quote

# Inside the container this file sits in /root, and modal_app.py is in the project copy at /root/ocr.
if Path("/root/ocr/modal_app.py").is_file() and "/root/ocr" not in sys.path:
    sys.path.insert(0, "/root/ocr")

from modal_app import VOLUME_ROOT, app, image, volume

ROOT = Path(VOLUME_ROOT)
SFT = ROOT / "sft" / "train1"                      # training rows as trained
TEST_ITEMS = ROOT / "sft" / "night1-test" / "items.jsonl"
HARVESTS = [ROOT / "pilot" / "train1", ROOT / "pilot" / "night1"]
ADAPTER = ROOT / "checkpoints" / "sft-lora-1"
OUT = ROOT / "release"
BASE_MODEL = "mistralai/Mistral-Small-4-119B-2603"


def adapter_dir() -> Path:
    """The folder itself if it holds adapter_config.json, otherwise its newest checkpoint-* that does: the same
    adapter that every eval scored."""
    if (ADAPTER / "adapter_config.json").is_file():
        return ADAPTER
    steps = sorted((int(m.group(1)), p) for p in ADAPTER.glob("checkpoint-*")
                   if (m := re.fullmatch(r"checkpoint-(\d+)", p.name)) and (p / "adapter_config.json").is_file())
    if not steps:
        raise SystemExit(f"No adapter_config.json in {ADAPTER} or its checkpoint-* folders")
    return steps[-1][1]


def harvest_items() -> dict[str, dict]:
    """Every harvested page record (id, lang, title, and url where the harvest kept it), from both harvests."""
    found: dict[str, dict] = {}
    for run in HARVESTS:
        for path in sorted((run / "items").rglob("*")):
            if path.suffix == ".jsonl":
                records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
            elif path.suffix == ".json":
                data = json.loads(path.read_text(encoding="utf-8"))
                records = data if isinstance(data, list) else [data]
            else:
                continue
            for record in records:
                if isinstance(record, dict) and "id" in record:
                    found.setdefault(record["id"], record)
    return found


def page_url(item: dict) -> str:
    """The page's Wikisource address: the harvest's own url if it kept one, else built from wiki and title."""
    if str(item.get("url", "")).startswith("https://"):
        return item["url"]
    title = item.get("title")
    if not title:
        return ""
    wiki = item.get("wiki") or str(item.get("lang", "")).split("-")[0]   # ru-old is on the Russian wiki
    wiki = wiki.split(".")[0]
    return f"https://{wiki}.wikisource.org/wiki/{quote(title.replace(' ', '_'), safe='/:')}"


def csv_urls() -> dict[str, str]:
    path = SFT / "pages.csv"
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8", newline="") as handle:
        return {row["id"]: row["url"] for row in csv.DictReader(handle) if row.get("url", "").startswith("https://")}


@app.function(image=image, volumes={VOLUME_ROOT: volume}, cpu=4.0, memory=16 * 1024, timeout=3600)
def build_release() -> dict:
    volume.reload()
    if OUT.exists():
        shutil.rmtree(OUT)
    model_out, data_out = OUT / "model", OUT / "data"
    model_out.mkdir(parents=True)

    adapter = adapter_dir()
    shutil.copy(adapter / "adapter_model.safetensors", model_out / "adapter_model.safetensors")
    config = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
    config["base_model_name_or_path"] = BASE_MODEL
    (model_out / "adapter_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    items = harvest_items()
    from_csv = csv_urls()

    def url_for(page_id: str) -> str:
        return from_csv.get(page_id) or (page_url(items[page_id]) if page_id in items else "")

    summary = {"adapter_from": str(adapter), "harvest_records": len(items), "sft": {}, "missing_url": {}}
    sources = sorted((SFT / "train").glob("*.jsonl")) + [SFT / "val.jsonl"]
    for source in sources:
        target = data_out / "sft" / source.relative_to(SFT)
        target.parent.mkdir(parents=True, exist_ok=True)
        rows = missing = 0
        with source.open(encoding="utf-8") as read, target.open("w", encoding="utf-8") as write:
            for line in read:
                if not line.strip():
                    continue
                row = json.loads(line)
                row["source_url"] = url_for(row["id"])
                missing += not row["source_url"]
                rows += 1
                write.write(json.dumps(row, ensure_ascii=False) + "\n")
        name = str(source.relative_to(SFT))
        summary["sft"][name] = rows
        summary["missing_url"][name] = missing

    test_dir = data_out / "test"
    (test_dir / "images").mkdir(parents=True)
    tests = [json.loads(line) for line in TEST_ITEMS.read_text(encoding="utf-8").splitlines() if line.strip()]
    missing = 0
    with (test_dir / "items.jsonl").open("w", encoding="utf-8") as write:
        for index, item in enumerate(tests):
            value = item["image"]
            if value.startswith("data:"):
                header, payload = value.split(",", 1)
                suffix = ".png" if "png" in header else ".jpg"
                local = f"images/{index:04d}{suffix}"
                (test_dir / local).write_bytes(base64.b64decode(payload))
            else:
                path = Path(value) if value.startswith("/") else TEST_ITEMS.parent / value
                local = f"images/{index:04d}-{path.name}"
                shutil.copy(path, test_dir / local)
            url = url_for(item["id"])
            missing += not url
            write.write(json.dumps({"id": item["id"], "lang": item["lang"], "image": local, "text": item["text"],
                                    "source_url": url}, ensure_ascii=False) + "\n")
    summary["test"] = len(tests)
    summary["missing_url"]["test/items.jsonl"] = missing
    summary["megabytes"] = {
        part: round(sum(f.stat().st_size for f in (OUT / part).rglob("*") if f.is_file()) / 1e6, 1)
        for part in ("model", "data")}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    volume.commit()
    print(json.dumps(summary, indent=1, ensure_ascii=False))
    return summary
