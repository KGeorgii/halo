#!/usr/bin/env python
"""Small 4 and the adapter on fresh Wikisource pages: proofread pages from books that are in neither the training
set nor the test set, chosen and scored by the same rules as the test set.

Lives in slavic_ocr/ and runs from the fork's root. Four steps; only `job` costs GPU money.

  pages    Harvest proofread pages from every wiki, leaving out each book (series) that has a page in the released
           dataset (kgeorgii/wikisource-slavic-ocr: sft/train, sft/val, test). Mistral OCR and Small 4 read them
           through the API, and the test set's trust rules (pilot/sft.py, page_reasons) drop pages whose reference
           doesn't match the scan. Up to --per-lang trusted pages per language go into <out>/upload/.
           Local, CPU only. Needs WIKI_CONTACT and MISTRAL_API_KEY. The API reads cost well under $1.
  upload   <out>/upload/ to a PRIVATE Hugging Face dataset repo of yours, so the GPU job can read the pages.
  job      One Hugging Face Job: a clean copy of the public fork, then ocr_eval/score.py with the submission's eval
           settings (native attention temperature, loop guard, 2,560 new tokens, batch 8, seed 0), base and adapter
           in one process, on the fresh pages. The results file goes back to the same private repo.
  report   Downloads the results and prints CER, own letters kept and a paired 95% interval for the difference.

    export WIKI_CONTACT="you@example.org"
    read -rs MISTRAL_API_KEY && export MISTRAL_API_KEY
    python slavic_ocr/fresh_check.py pages --out fresh
    python slavic_ocr/fresh_check.py upload --out fresh
    hf jobs hardware                                   # check the h200x8 price
    python slavic_ocr/fresh_check.py job               # streams the log; Ctrl-C cancels the job
    python slavic_ocr/fresh_check.py report --out fresh
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
from collections import Counter
from pathlib import Path
from urllib.parse import unquote, urlparse

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

DATASET = "kgeorgii/wikisource-slavic-ocr"
ADAPTER = "kgeorgii/Mistral-Small-4-Slavic-OCR-LoRA"
BASE = "mistralai/Mistral-Small-4-119B-2603"
FRESH_REPO = "kgeorgii/slavic-ocr-fresh-check"
LANGS = "be,cs,hr,mk,pl,ru,ru-old,sk,sl,sr,uk"
IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
RESULTS = "results/fresh-seed0.json"


def used_series() -> tuple[dict[str, set[str]], int]:
    """wiki subdomain -> the series of every page in the released training, validation and test sets."""
    from huggingface_hub import HfApi, hf_hub_download

    from pilot.wikisource import series_key

    files = [name for name in HfApi().list_repo_files(DATASET, repo_type="dataset")
             if name.endswith(".jsonl") and (name.startswith("sft/") or name == "test/items.jsonl")]
    series: dict[str, set[str]] = {}
    pages = 0
    for name in files:
        print(f"[fresh] reading {name} for the books already used", flush=True)
        path = hf_hub_download(DATASET, name, repo_type="dataset")
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                url = json.loads(line).get("source_url") or ""
                parsed = urlparse(url)
                if not parsed.netloc.endswith("wikisource.org") or "/wiki/" not in parsed.path:
                    raise SystemExit(f"{name}: a row without a Wikisource source_url ({url!r}); stopping, so no "
                                     "used book can slip through")
                wiki = parsed.netloc.split(".")[0]
                title = unquote(parsed.path.split("/wiki/", 1)[1]).replace("_", " ")
                series.setdefault(wiki, set()).add(series_key(title))
                pages += 1
    return series, pages


def cmd_pages(args) -> None:
    contact = os.environ.get("WIKI_CONTACT", "").strip()
    if "@" not in contact and "://" not in contact:
        raise SystemExit("Set WIKI_CONTACT to an email address or a URL: Wikimedia asks every API client for one.")
    key = os.environ.get("MISTRAL_API_KEY", "").strip()
    if not key:
        raise SystemExit("Set MISTRAL_API_KEY (read -rs MISTRAL_API_KEY && export MISTRAL_API_KEY): the API readers "
                         "apply the test set's trust rules.")
    from pilot.runs import run_api
    from pilot.sft import test_items
    from pilot.wikisource import harvest, wikis_for

    out = Path(args.out).resolve()
    run = out / "run"
    codes = [code.strip() for code in args.langs.split(",") if code.strip()]
    series, pages = used_series()
    print(f"[fresh] {pages} released pages; books left out per wiki: "
          + ", ".join(f"{wiki} {len(names)}" for wiki, names in sorted(series.items())), flush=True)
    user_agent = f"slavic-ocr-fresh-check/1.0 ({contact})"
    for wiki, wiki_codes in wikis_for(codes).items():
        harvest(wiki, tuple(c for c in wiki_codes if c in codes), args.per_lang * args.oversample, run,
                user_agent=user_agent, seed=args.seed, hours=args.hours,
                exclude_series=frozenset(series.get(wiki, set())))
    for system in ("ocr", "small4"):
        run_api(run, system, key, workers=4)
    picked = out / "picked.jsonl"
    result = test_items(run, picked, per_lang=args.per_lang, seed=args.seed)

    upload = out / "upload"
    if upload.exists():
        shutil.rmtree(upload)
    (upload / "images").mkdir(parents=True)
    harvested = {}
    for path in sorted((run / "items").glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                harvested[row["id"]] = row
    rows = [json.loads(line) for line in picked.read_text(encoding="utf-8").splitlines() if line.strip()]
    with (upload / "items.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            local = f"images/{row['id']}.jpg"
            shutil.copy(row["image"], upload / local)
            source = harvested[row["id"]]
            if source["series"] in series.get(source["wiki"].split(".")[0], set()):
                raise SystemExit(f"{row['id']} is from a used book; stopping")
            handle.write(json.dumps({"id": row["id"], "lang": row["lang"], "text": row["text"], "image": local,
                                     "source_url": source["url"], "series": source["series"]},
                                    ensure_ascii=False) + "\n")
    manifest = {"dataset_excluded": DATASET, "released_pages": pages, "seed": args.seed,
                "per_lang": args.per_lang, "pages": len(rows), "languages": result["languages"],
                "trusted": result["trusted"], "books": len({json.loads(l)["series"] for l in
                                                            (upload / "items.jsonl").read_text().splitlines()})}
    (upload / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=1))
    print(f"[fresh] {len(rows)} pages in {upload}. Look at a few before uploading.")


def cmd_upload(args) -> None:
    from huggingface_hub import HfApi

    upload = Path(args.out) / "upload"
    if not (upload / "items.jsonl").is_file():
        raise SystemExit(f"nothing to upload in {upload}: run `pages` first")
    api = HfApi()
    api.create_repo(args.repo, repo_type="dataset", private=True, exist_ok=True)
    if not api.repo_info(args.repo, repo_type="dataset").private:
        raise SystemExit(f"{args.repo} is public; this step only writes to a private repo")
    api.upload_folder(folder_path=str(upload), repo_id=args.repo, repo_type="dataset", path_in_repo="pages")
    print(f"[fresh] uploaded {upload} to the private dataset {args.repo}")


JOB_SCRIPT = r"""
set -euo pipefail
nvidia-smi --query-gpu=name,memory.total --format=csv | cat
mkdir -p job && cd job
python - <<'PY'
import json, os, tarfile, urllib.request
repo, ref = os.environ["FORK_REPO"], os.environ["FORK_REF"]
req = urllib.request.Request(f"https://api.github.com/repos/{repo}/commits/{ref}",
                             headers={"Accept": "application/vnd.github+json", "User-Agent": "fresh-check"})
sha = json.load(urllib.request.urlopen(req))["sha"]
urllib.request.urlretrieve(f"https://codeload.github.com/{repo}/tar.gz/{sha}", "src.tar.gz")
with tarfile.open("src.tar.gz") as tar:
    top = tar.getmembers()[0].name.split("/")[0]
    tar.extractall(".", filter="data")
os.rename(top, "src")
print(f"[fresh] {repo}@{ref} = {sha}", flush=True)
PY
cd src
unset PYTHONPATH
export HALO_ROOT="$PWD"
hf download "$FRESH_REPO" --repo-type dataset --include 'pages/*' --local-dir data/fresh
echo "[fresh] $(wc -l < data/fresh/pages/items.jsonl) pages"
start=$(date +%s)
python slavic_ocr/ocr_eval/score.py --model "$BASE" --adapter "$ADAPTER" --compare_base \
    --data data/fresh/pages/items.jsonl --attn_scale native --loop_guard --max_new_tokens 2560 --batch_size 8 \
    --seed 0 --out "$RESULTS"
echo "[fresh] scored in $(( ($(date +%s) - start) / 60 )) min"
python -c "from huggingface_hub import HfApi; HfApi().upload_file(path_or_fileobj='$RESULTS', path_in_repo='$RESULTS', repo_id='$FRESH_REPO', repo_type='dataset')"
echo "[fresh] results uploaded to $FRESH_REPO/$RESULTS"
"""


def cmd_job(args) -> None:
    from huggingface_hub import cancel_job, fetch_job_logs, get_token, inspect_job, run_job

    token = get_token()
    if not token:
        raise SystemExit("No saved Hugging Face token: run `hf auth login` first.")
    job = run_job(image=IMAGE, command=["bash", "-c", JOB_SCRIPT],
                  env={"FORK_REPO": args.fork, "FORK_REF": args.ref, "FRESH_REPO": args.repo, "BASE": BASE,
                       "ADAPTER": ADAPTER, "RESULTS": RESULTS},
                  secrets={"HF_TOKEN": token}, flavor=args.flavor, timeout=args.timeout)
    print(f"[fresh] job {job.id} on {args.flavor}, timeout {args.timeout}: {job.url}", flush=True)
    try:
        for line in fetch_job_logs(job_id=job.id, follow=True):
            print(line, flush=True)
    except KeyboardInterrupt:
        cancel_job(job_id=job.id)
        raise SystemExit(f"[fresh] cancelled job {job.id}")
    print(f"[fresh] job status: {inspect_job(job_id=job.id).status}", flush=True)


def cmd_report(args) -> None:
    from huggingface_hub import hf_hub_download

    from ocr_eval import metrics

    path = Path(args.results) if args.results else Path(hf_hub_download(args.repo, RESULTS, repo_type="dataset"))
    runs = json.loads(path.read_text(encoding="utf-8"))["runs"]
    base, adapter = runs["base@native"]["items"], runs["adapter@native"]["items"]
    assert [row["id"] for row in base] == [row["id"] for row in adapter]
    if args.out:
        Path(args.out).mkdir(parents=True, exist_ok=True)
        shutil.copy(path, Path(args.out) / "fresh-seed0.json")
    counts = {name: [metrics.score_item(row["reference"], row["prediction"], row["lang"]) for row in rows]
              for name, rows in (("Small 4", base), ("Adapter", adapter))}

    def cer(rows):
        return sum(r["edits"] for r in rows) / sum(r["ref_chars"] for r in rows)

    rng = random.Random(0)
    n = len(base)
    diffs = []
    for _ in range(4000):
        pick = [rng.randrange(n) for _ in range(n)]
        diffs.append(cer([counts["Adapter"][i] for i in pick]) - cer([counts["Small 4"][i] for i in pick]))
    diffs.sort()
    langs = Counter(row["lang"] for row in base)
    print(f"{n} fresh pages, {len(langs)} language codes: " + ", ".join(f"{k} {v}" for k, v in sorted(langs.items())))
    for name, rows in counts.items():
        total = metrics.summarize(sum((Counter(r) for r in rows), Counter()))
        kept = "–" if total["kept_rate"] is None else f"{100 * total['kept_rate']:.1f}%"
        print(f"{name:8s} CER {100 * cer(rows):.2f}%   own letters kept {kept}")
    better = sum(a["edits"] / a["ref_chars"] < b["edits"] / b["ref_chars"]
                 for a, b in zip(counts["Adapter"], counts["Small 4"]))
    worse = sum(a["edits"] / a["ref_chars"] > b["edits"] / b["ref_chars"]
                for a, b in zip(counts["Adapter"], counts["Small 4"]))
    print(f"Adapter minus Small 4: {100 * (cer(counts['Adapter']) - cer(counts['Small 4'])):+.2f} points, paired 95% "
          f"interval over pages {100 * diffs[100]:+.2f} to {100 * diffs[3899]:+.2f}")
    print(f"The adapter reads {better} pages better, {worse} worse, {n - better - worse} the same.")
    for lang in sorted(langs):
        idx = [i for i, row in enumerate(base) if row["lang"] == lang]
        print(f"  {lang:7s} {len(idx):2d} pages  Small 4 {100 * cer([counts['Small 4'][i] for i in idx]):6.2f}%  "
              f"adapter {100 * cer([counts['Adapter'][i] for i in idx]):6.2f}%")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    pages = sub.add_parser("pages")
    pages.add_argument("--out", default="fresh")
    pages.add_argument("--langs", default=LANGS)
    pages.add_argument("--per-lang", type=int, default=4, help="trusted pages kept per language code")
    pages.add_argument("--oversample", type=int, default=3, help="pages harvested per kept page, for the filters")
    pages.add_argument("--seed", type=int, default=7)
    pages.add_argument("--hours", type=float, default=0.5, help="harvest time limit per wiki")
    upload = sub.add_parser("upload")
    upload.add_argument("--out", default="fresh")
    upload.add_argument("--repo", default=FRESH_REPO)
    job = sub.add_parser("job")
    job.add_argument("--repo", default=FRESH_REPO)
    job.add_argument("--fork", default="KGeorgii/halo")
    job.add_argument("--ref", default="work")
    job.add_argument("--flavor", default="h200x8")
    job.add_argument("--timeout", default="80m")
    report = sub.add_parser("report")
    report.add_argument("--repo", default=FRESH_REPO)
    report.add_argument("--results", default="", help="a local results file instead of the repo's")
    report.add_argument("--out", default="", help="also keep a copy of the results here")
    args = parser.parse_args()
    {"pages": cmd_pages, "upload": cmd_upload, "job": cmd_job, "report": cmd_report}[args.command](args)


if __name__ == "__main__":
    main()
