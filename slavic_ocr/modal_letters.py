"""Mistral OCR's own-letters-kept rate on the 326 test pages, from the API reads the pilot already holds.
Scored with the same code as score.py (metrics.score_item and metrics.aggregate). Small 4 through the API is scored
too, as a check against the numbers the writeup already gives. CPU only, no API calls.

    modal run modal_letters.py::api_letters
"""
import json
import sys
from pathlib import Path

# Inside the container this file sits in /root, and modal_app.py is in the project copy at /root/ocr.
if Path("/root/ocr/modal_app.py").is_file() and "/root/ocr" not in sys.path:
    sys.path.insert(0, "/root/ocr")

from modal_app import VOLUME_ROOT, app, image, volume  # noqa: E402

TEST_ITEMS = f"{VOLUME_ROOT}/sft/night1-test/items.jsonl"
PILOT_RUN = f"{VOLUME_ROOT}/pilot/night1"


@app.function(image=image, volumes={VOLUME_ROOT: volume}, cpu=4.0, memory=16 * 1024, timeout=1800)
def api_letters() -> dict:
    if "/root/ocr" not in sys.path:
        sys.path.insert(0, "/root/ocr")
    from ocr_eval import metrics
    from pilot.report import collect

    items = [json.loads(line) for line in open(TEST_ITEMS, encoding="utf-8") if line.strip()]
    readers = collect(Path(PILOT_RUN))
    print("readers:", {name: len(rows) for name, rows in readers.items()})
    out = {}
    for reader in ("api:ocr", "api:small4"):
        rows = readers.get(reader, {})
        missing = 0
        scored = []
        for item in items:
            row = rows.get(item["id"])
            prediction = row.get("prediction") if row and row.get("error") is None else None
            if not prediction:
                missing += 1
                prediction = ""
            scored.append((item["lang"], metrics.score_item(item["text"], prediction, item["lang"])))
        summary = metrics.aggregate(scored)
        out[reader] = {"items": len(items), "missing": missing, "cer": summary["cer"],
                       "kept_rate": summary["kept_rate"],
                       "kept_by_lang": {lang: s.get("kept_rate") for lang, s in summary["by_lang"].items()}}
        print("RESULT", reader, json.dumps(out[reader]), flush=True)
    return out

