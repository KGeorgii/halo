"""Halo SFT rows from a harvested run that the API readers have read.

A page goes into training only when its reference can be trusted, by the same rules as the test set:
  modernized    ru only: the reference has no pre-1918 letters while a reader printed at least five, so the reference
                is a modern-spelling transcription of an old print
  mixed-script  the reference has Latin letters inside Cyrillic words
  all-fail      at least two readers read the page and every one is above 25% CER: the text doesn't match the scan
  length        the readers' median output is under 70% or over 140% of the reference's length
  no-reader     no reader has read the page, so none of the above can be checked
  no-image      the page's image is missing
  too-long      the row (page image and transcription) does not fit the training sequence length
  excluded-book the page's book was left out by name (build's `exclude`), for what the rules above can't see: a
                transcription in another alphabet than the print's (Dajnko's Čelarstvo, 1831, is printed in the
                Dajnčica alphabet and transcribed in modern letters), or a manuscript

Whole series (the books and journals that series_key groups) go to training or to validation, never to both.

Writes under out_dir:
  train/<lang>.jsonl  Halo SFT rows: `prompt` (the conversation as a JSON string, the page inline as a data URI),
                      `reasoning_effort`, `id` and `lang`; one file per language, so a config can pick and weight them
  val.jsonl           the same rows for the held-out series
  val_items.jsonl     the held-out pages as scoring items for ocr_eval/score.py (`image` is the page's file path)
  pages.csv           every page: its split, why it was left out, its tokens
  stats.json          counts per language and the size of each file

test_items writes scoring items from another run's trusted pages (the pilot's: the test set), and training_config fills
a Halo config's dataset list from stats.json (modal_app.py::train).

move_books gives part of the test run's books to training, for languages whose wikis have hardly any other proofread
books (Serbian, Croatian, Slovene): whole books, chosen once and kept in the test run's split.json, which the harvest
(held_out_series) and test_items then follow.
"""

from __future__ import annotations

import base64
import csv
import json
import random
import shutil
import statistics
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from ocr_eval import metrics
from ocr_eval.prompting import REASONING_EFFORT, chat_messages
from pilot.report import collect, score
from pilot.runs import load_items
from pilot.store import new_file
from pilot.wikisource import series_key, series_of_run

SPLIT = "split.json"
OLD_LETTERS = frozenset("ѣѢіІѳѲѵѴ")
FAIL_CER = 0.25
LENGTH_RANGE = (0.7, 1.4)
LENGTH_READERS = ("api:ocr", "api:small4", "local:native")
API_READERS = ("api:ocr", "api:small4")


def page_reasons(item: dict, entries: dict[str, dict], texts: dict[str, str]) -> list[str]:
    """Why a page can't serve as a training target. `entries` are its scores by reader (pilot.report.score), `texts`
    the API readers' transcriptions."""
    if not entries:
        return ["no-reader"]
    reference = metrics.normalize(item["text"])
    reasons = []
    if item["lang"] == "ru" and not OLD_LETTERS.intersection(reference):
        printed = [sum(char in OLD_LETTERS for char in metrics.normalize(text)) for text in texts.values() if text]
        if max(printed, default=0) >= 5:
            reasons.append("modernized")
    if metrics.latin_in_cyrillic(reference) > 0:
        reasons.append("mixed-script")
    cers = [entry["counts"]["edits"] / max(1, entry["counts"]["ref_chars"]) for entry in entries.values()]
    if len(cers) >= 2 and min(cers) > FAIL_CER:
        reasons.append("all-fail")
    ratios = [entry["counts"]["hyp_chars"] / max(1, entry["counts"]["ref_chars"])
              for reader, entry in entries.items() if reader in LENGTH_READERS]
    if ratios and not LENGTH_RANGE[0] <= statistics.median(ratios) <= LENGTH_RANGE[1]:
        reasons.append("length")
    return reasons


def split_series(items: list[dict], val_share: float, seed: int) -> set[str]:
    """Ids of the pages held out for validation: per language, whole series in a seeded order until they hold about
    `val_share` of its pages, skipping a series that would overshoot by more than double. At least two series stay in
    training, so a language with fewer than three series keeps them all."""
    held: set[str] = set()
    by_lang: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for item in items:
        by_lang[item["lang"]][series_key(item["title"])].append(item["id"])
    for lang, groups in sorted(by_lang.items()):
        if val_share <= 0 or len(groups) < 3:
            continue
        names = sorted(groups)
        random.Random(f"{seed}-{lang}").shuffle(names)
        target = max(1, round(val_share * sum(len(ids) for ids in groups.values())))
        taken, chosen = 0, 0
        for name in names:
            if taken >= target or chosen == len(groups) - 2:
                break
            if taken + len(groups[name]) <= 2 * target:
                held.update(groups[name])
                taken += len(groups[name])
                chosen += 1
        if not chosen:  # every series is bigger than twice the target: hold out the smallest
            smallest = min(names, key=lambda name: len(groups[name]))
            held.update(groups[smallest])
    return held


def data_uri(path: Path) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def target_text(item: dict) -> str:
    """The transcription a row teaches: the cleaned reference in NFC, line breaks kept."""
    return unicodedata.normalize("NFC", item["text"]).strip()


def sft_row(item: dict, image_uri: str) -> dict:
    """One Halo SFT row, in the format of tools/make_smoke_data.py: the eval's own prompt, then the transcription."""
    conversation = chat_messages({"type": "image", "image": image_uri}, target_text(item))
    return {"id": item["id"], "lang": item["lang"], "reasoning_effort": REASONING_EFFORT,
            "prompt": json.dumps(conversation, ensure_ascii=False)}


def processor_token_counter(model_dir: str):
    """Counts a row's tokens as the model sees them: the eval prompt with the page (the processor's own image
    tokens), the transcription, and the end-of-sequence token. Image tokens depend only on the page's size, so each
    size goes through the processor once."""
    from PIL import Image
    from transformers import AutoProcessor

    from ocr_eval.score import render_prompt

    processor = AutoProcessor.from_pretrained(model_dir)
    prompt = render_prompt(processor)
    prompt_tokens: dict[tuple[int, int], int] = {}

    def count(image_path: Path, answer: str) -> int:
        with Image.open(image_path) as opened:
            image = opened.convert("RGB")
        if image.size not in prompt_tokens:
            encoded = processor(text=[prompt], images=[[image]], return_tensors="pt")
            prompt_tokens[image.size] = int(encoded["input_ids"].shape[1])
        answer_tokens = len(processor.tokenizer(answer, add_special_tokens=False)["input_ids"])
        return prompt_tokens[image.size] + answer_tokens + 1

    return count


def assess(run_dir: Path, *, workers: int = 4, log=print) -> tuple[dict[str, dict], dict[str, list[str]]]:
    """Every page of a run and why it can't be trusted (page_reasons, plus a missing image); an empty list means
    the page is fine."""
    items = {item["id"]: item for item in load_items(run_dir)}
    readers = collect(run_dir)
    scores = score(run_dir, items, readers, workers=workers)
    log(f"[sft] {len(items)} pages; readers: {', '.join(f'{name} {len(rows)}' for name, rows in readers.items())}")
    reasons: dict[str, list[str]] = {}
    for page_id, item in sorted(items.items()):
        entries = {reader: by_page[page_id] for reader, by_page in scores.items() if page_id in by_page}
        texts = {}
        for reader in API_READERS:
            row = readers.get(reader, {}).get(page_id)
            if row and row.get("error") is None and row.get("prediction"):
                texts[reader] = row["prediction"]
        reasons[page_id] = page_reasons(item, entries, texts)
        if not (run_dir / item["image"]).is_file():
            reasons[page_id].append("no-image")
    return items, reasons


def test_items(run_dir: Path, out_path: Path, *, per_lang: int = 30, seed: int = 0, workers: int = 4,
               log=print) -> dict:
    """Scoring items for ocr_eval/score.py from a run's trusted pages (the training rules), up to `per_lang` per
    language (0: all) in a seeded order; `image` is the page's file path. Books that move_books gave to training are
    left out. For the pilot harvest, this is the test set."""
    items, reasons = assess(run_dir, workers=workers, log=log)
    moved = moved_series(run_dir)
    pools: dict[str, list[dict]] = defaultdict(list)
    left_out = Counter()
    for page_id, item in sorted(items.items()):
        if series_key(item["title"]) in moved.get(item["lang"], set()):
            left_out[item["lang"]] += 1
        elif not reasons[page_id]:
            pools[item["lang"]].append(item)
    counts = {}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        for lang, pool in sorted(pools.items()):
            random.Random(f"{seed}-{lang}").shuffle(pool)
            picked = pool[:per_lang] if per_lang else pool
            counts[lang] = len(picked)
            for item in picked:
                handle.write(json.dumps({"id": item["id"], "lang": lang, "text": target_text(item),
                                         "image": str(run_dir / item["image"])}, ensure_ascii=False) + "\n")
    result = {"out": str(out_path), "items": sum(counts.values()), "languages": counts,
              "trusted": {lang: len(pool) for lang, pool in sorted(pools.items())}, "per_lang": per_lang,
              "seed": seed, "moved_to_training": dict(sorted(left_out.items()))}
    log(f"[sft] {result['items']} test items under {out_path}")
    return result


def moved_series(run_dir: Path) -> dict[str, set[str]]:
    """The books (series) of a test run that move_books gave to training, per language; empty without a split."""
    path = run_dir / SPLIT
    if not path.is_file():
        return {}
    return {lang: set(names) for lang, names in json.loads(path.read_text(encoding="utf-8"))["series"].items()}


def held_out_series(run_dir: Path, wiki: str) -> frozenset[str]:
    """The series a harvest for another run must skip on this wiki: every book of the test run, except those that
    move_books gave to training."""
    moved = set().union(*moved_series(run_dir).values())
    return frozenset(series_of_run(run_dir / "items", wiki) - moved)


def choose_books(items: dict[str, dict], reasons: dict[str, list[str]], langs: list[str], share: float,
                 seed: int) -> dict[str, list[str]]:
    """Per language, whole series in a seeded order until they hold about `share` of its trusted pages, skipping a
    series that would overshoot by more than a quarter. The test keeps at least one book, so a language with a single
    book moves nothing."""
    trusted: dict[str, Counter] = defaultdict(Counter)
    for page_id, item in items.items():
        if item["lang"] in langs and not reasons[page_id]:
            trusted[item["lang"]][series_key(item["title"])] += 1
    chosen = {}
    for lang in sorted(set(langs)):
        counts = trusted.get(lang, Counter())
        names = sorted(counts)
        random.Random(f"{seed}-{lang}-books").shuffle(names)
        target = share * sum(counts.values())
        picked, taken = [], 0
        for name in names:
            if taken >= target or len(picked) >= len(names) - 1:
                break
            if taken + counts[name] <= 1.25 * target:
                picked.append(name)
                taken += counts[name]
        chosen[lang] = sorted(picked)
    return chosen


def move_books(test_run: Path, train_run: Path, langs: list[str], *, share: float = 0.5, seed: int = 0,
               workers: int = 4, log=print) -> dict:
    """Give whole books of the test run to training for `langs` (choose_books), once: the choice is written to
    test_run/split.json and reused on every later call, which then only copies what is missing. Their pages are
    copied into train_run with their images and successful API reads, so the harvester counts them toward its
    quota and does not take them again, and build_sft trusts or drops them by the usual rules."""
    split_path = test_run / SPLIT
    items, reasons = assess(test_run, workers=workers, log=log)
    if split_path.is_file():
        split = json.loads(split_path.read_text(encoding="utf-8"))
        if split["train_run"] != train_run.name:
            raise ValueError(f"{split_path} gives books to {split['train_run']}, not {train_run.name}")
        missing = sorted(set(langs) - set(split["series"]))
        if missing:
            raise ValueError(f"{split_path} was written for {', '.join(split['langs'])}; to add "
                             f"{', '.join(missing)}, delete it and move all of them in one call")
    else:
        split = {"train_run": train_run.name, "langs": sorted(set(langs)), "share": share, "seed": seed,
                 "series": choose_books(items, reasons, langs, share, seed)}
    books = {lang: set(names) for lang, names in split["series"].items()}
    moving = {page_id: item for page_id, item in sorted(items.items())
              if series_key(item["title"]) in books.get(item["lang"], set())}

    present = {item["id"] for item in load_items(train_run)} if (train_run / "items").is_dir() else set()
    new = [item for page_id, item in moving.items() if page_id not in present]
    by_wiki: dict[str, list[dict]] = defaultdict(list)
    for item in new:
        by_wiki[item["wiki"].split(".")[0]].append(item)
    for wiki, rows in sorted(by_wiki.items()):
        with new_file(train_run / "items", wiki).open("w", encoding="utf-8") as handle:
            for item in rows:
                handle.write(json.dumps(item | {"moved_from": test_run.name}, ensure_ascii=False) + "\n")
    (train_run / "images").mkdir(parents=True, exist_ok=True)
    for item in new:
        shutil.copyfile(test_run / item["image"], train_run / item["image"])
    new_ids = {item["id"] for item in new}
    copied_reads = {}
    for reader, rows in collect(test_run).items():
        if not reader.startswith("api:"):
            continue
        picked = [row for page_id, row in sorted(rows.items()) if page_id in new_ids and row.get("error") is None]
        if picked:
            with new_file(train_run / "api", reader.split(":", 1)[1]).open("w", encoding="utf-8") as handle:
                for row in picked:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        copied_reads[reader] = len(picked)

    trusted_left = Counter(item["lang"] for page_id, item in items.items()
                           if not reasons[page_id] and page_id not in moving and item["lang"] in books)
    split["pages_moved"] = dict(sorted(Counter(item["lang"] for item in moving.values()).items()))
    split["trusted_pages_kept_for_test"] = dict(sorted(trusted_left.items()))
    split_path.write_text(json.dumps(split, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"[sft] moved {split['pages_moved']} pages of {test_run.name} to {train_run.name}; copied {len(new)} pages "
        f"now and their reads {copied_reads}")
    return split | {"copied_pages": len(new), "copied_reads": copied_reads}


def training_config(template: dict, stats: dict, output_dir: str, *, epochs: float = 0,
                    languages: str = "") -> dict:
    """The config a training run uses: the template with `dataset` set to the build's per-language files (stats.json
    from build; `languages` picks some, comma-separated), `output_dir`, and `epochs` if given. Refuses a build whose
    rows may be longer than the config's max_length, since the VLM collator rejects an over-length row."""
    datasets = list(stats.get("datasets") or [])
    if languages:
        wanted = {code.strip() for code in languages.split(",") if code.strip()}
        unknown = wanted - {Path(path).stem for path in datasets}
        if unknown:
            raise ValueError(f"no training rows for {', '.join(sorted(unknown))} in this build")
        datasets = [path for path in datasets if Path(path).stem in wanted]
    if not datasets:
        raise ValueError("the build has no training rows")
    built_for = stats.get("max_tokens")
    if built_for is None or built_for > template.get("max_length", 0):
        raise ValueError(f"rows were checked against max_tokens={built_for}, but the config's max_length is "
                         f"{template.get('max_length')}: rebuild with --max-tokens {template.get('max_length')}")
    config = dict(template, dataset=datasets, output_dir=output_dir)
    if epochs:
        config["num_train_epochs"] = epochs
    return config


def build(run_dir: Path, out_dir: Path, *, val_share: float = 0.05, max_tokens: int = 4096, seed: int = 0,
          count_tokens=None, exclude: tuple[str, ...] = (), workers: int = 4, log=print) -> dict:
    """Write the training set (see the module docstring) and return its stats. `count_tokens(image_path, answer)`
    gives a row's length; without it no row is checked against `max_tokens`. `exclude` names books to leave out
    whole, as series names or page titles (series_key: "celarstvo dajnko", "Stran:Celarstvo Dajnko 1831.djvu/70");
    a name that matches no page of the run is an error, so a typo can't leave a book in."""
    started = time.time()
    items, reasons = assess(run_dir, workers=workers, log=log)
    excluded = {series_key(name) for name in exclude if name.strip()}
    missing = sorted(excluded - {series_key(item["title"]) for item in items.values()})
    if missing:
        raise ValueError(f"no page of {', '.join(repr(name) for name in missing)} in {run_dir}: name a book as its "
                         "series (the first three words of the file name, without digits), e.g. 'celarstvo dajnko'")
    for page_id, item in items.items():
        if series_key(item["title"]) in excluded:
            reasons[page_id].append("excluded-book")
    tokens: dict[str, int] = {}
    for done, (page_id, item) in enumerate(sorted(items.items()), 1):
        if not reasons[page_id] and count_tokens is not None:
            tokens[page_id] = count_tokens(run_dir / item["image"], target_text(item))
            if tokens[page_id] > max_tokens:
                reasons[page_id].append("too-long")
        if done % 500 == 0:
            log(f"[sft] checked {done}/{len(items)} pages")

    kept = [item for page_id, item in sorted(items.items()) if not reasons[page_id]]
    held = split_series(kept, val_share, seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_dir = out_dir / "train"
    train_dir.mkdir(exist_ok=True)
    for stale in train_dir.glob("*.jsonl"):  # a rebuild with other settings must not leave a language behind
        stale.unlink()

    handles = {}
    with (out_dir / "val.jsonl").open("w", encoding="utf-8") as val_rows, \
            (out_dir / "val_items.jsonl").open("w", encoding="utf-8") as val_items:
        for item in kept:
            image = run_dir / item["image"]
            row = json.dumps(sft_row(item, data_uri(image)), ensure_ascii=False) + "\n"
            if item["id"] in held:
                val_rows.write(row)
                val_items.write(json.dumps({"id": item["id"], "lang": item["lang"], "text": target_text(item),
                                            "image": str(image)}, ensure_ascii=False) + "\n")
            else:
                if item["lang"] not in handles:
                    handles[item["lang"]] = (train_dir / f"{item['lang']}.jsonl").open("w", encoding="utf-8")
                handles[item["lang"]].write(row)
    for handle in handles.values():
        handle.close()

    with (out_dir / "pages.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "lang", "series", "split", "left_out_for", "tokens", "chars", "url"])
        for page_id, item in sorted(items.items()):
            split = "left-out" if reasons[page_id] else ("val" if page_id in held else "train")
            writer.writerow([page_id, item["lang"], series_key(item["title"]), split, " ".join(reasons[page_id]),
                             tokens.get(page_id, ""), item.get("chars", ""), item.get("url", "")])

    per_lang = {}
    for lang in sorted({item["lang"] for item in items.values()}):
        ids = [page_id for page_id, item in items.items() if item["lang"] == lang]
        train = [page_id for page_id in ids if not reasons[page_id] and page_id not in held]
        val = [page_id for page_id in ids if not reasons[page_id] and page_id in held]
        counted = [tokens[page_id] for page_id in train + val if page_id in tokens]
        per_lang[lang] = {
            "pages": len(ids), "train": len(train), "val": len(val),
            "train_series": len({series_key(items[page_id]["title"]) for page_id in train}),
            "val_series": len({series_key(items[page_id]["title"]) for page_id in val}),
            "left_out": dict(Counter(reason for page_id in ids for reason in reasons[page_id])),
            "tokens_median": int(statistics.median(counted)) if counted else None,
            "tokens_max": max(counted) if counted else None}
    files = sorted(train_dir.glob("*.jsonl"))
    stats = {"run": str(run_dir), "out": str(out_dir), "pages": len(items),
             "train": sum(lang["train"] for lang in per_lang.values()),
             "val": sum(lang["val"] for lang in per_lang.values()),
             "max_tokens": max_tokens if count_tokens is not None else None, "val_share": val_share, "seed": seed,
             "excluded_series": sorted(excluded), "languages": per_lang, "datasets": [str(path) for path in files],
             "megabytes": {path.name: round(path.stat().st_size / 2**20, 1)
                           for path in [*files, out_dir / "val.jsonl", out_dir / "val_items.jsonl"]},
             "seconds": round(time.time() - started, 1)}
    (out_dir / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"[sft] {stats['train']} training rows and {stats['val']} validation rows in {stats['seconds']} s under "
        f"{out_dir}")
    return stats
