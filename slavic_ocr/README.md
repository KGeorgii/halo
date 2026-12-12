# Lost in transliteration: Fine-tuning Mistral Small 4 for Slavic languages OCR (Halo, ft-mistral)

A rank-16 LoRA adapter for Mistral Small 4 that transcribes pages in Slavic languages as printed: it keeps each
language's own letters (the pre-1918 Russian ѣ, і, ѳ and ѵ, Belarusian ў, Slovak ĺ, ŕ and ô, Serbian ђ and ћ) and
does not modernize spelling. Trained with Halo 1.3.0 SFT on proofread Wikisource pages in 9 language codes, for the
Halo Competition's Mistral post-training track. Everything here ran on Modal, except eval seeds 1 and 2, which ran
on Hugging Face Jobs (`hf/`).

- Writeup: https://huggingface.co/spaces/kgeorgii/lost-in-transliteration
- Adapter: https://huggingface.co/kgeorgii/Mistral-Small-4-Slavic-OCR-LoRA
- Dataset (training rows and the 326 test pages): https://huggingface.co/datasets/kgeorgii/wikisource-slavic-ocr

On the 326 test pages, from books the training set does not contain, CER falls from 5.29% to 2.67% (eval seed 0;
`results/test-seed0.json`, with seeds 1 and 2 beside it). Mistral OCR reads the same pages at 2.73%. The adapter keeps
90.0% of each language's own letters, against 84.4% for Small 4 and 94.2% for Mistral OCR.

The eval command, from the root of this repository (8 GPUs; the first run converts the FP8 release to BF16, which
needs about 240 GB of disk):

```bash
hf download kgeorgii/wikisource-slavic-ocr --repo-type dataset --include 'test/*' --local-dir data
python slavic_ocr/ocr_eval/score.py --model mistralai/Mistral-Small-4-119B-2603 \
    --adapter kgeorgii/Mistral-Small-4-Slavic-OCR-LoRA --compare_base --data data/test/items.jsonl \
    --attn_scale native --loop_guard --max_new_tokens 2560 --batch_size 8 --seed 0
```

Training from the published rows: `slavic_ocr/configs/sft_lora_release.yaml` (its header downloads them). The
sections below are the working notes in the order the project ran, from the smoke test to the benchmarks.

## What Halo 1.3.0 does with Mistral Small 4 (read from the `competition` branch)

| Question | Answer | Where |
| --- | --- | --- |
| Checkpoint | The Hub release stores the language model in FP8; convert once to BF16 (~240 GB) | `human-docs/cookbooks/halo-mistral4-moe-cookbook.md` |
| Image training | Loads the whole model (Pixtral + Mistral4 MoE). Rows with images go through the VLM path: SFT, DPO, KTO, SMPO | `human-docs/models.md` → Multimodal checkpoints |
| Image training tested on Small 4? | No. EP with images is GPU-tested on Qwen3.6, Gemma 4 and Nemotron composites; image rows on a tiny Mistral 3/4 composite run in CPU tests only | `tests/gpu/parallelism/ep/test_ep_vlm_composites.py` |
| LoRA | Supported (regex targets work); Mistral 4 LoRA has run on tiny models only | `human-docs/supported-matrix.md` → PEFT |
| Full-size EP8 run | "Has not run on the full-size model, and its fit is computed, not measured" | the cookbook |
| RL | No online or async GRPO (neither vLLM 0.32.0 nor SGLang has a Mistral 4 class). Offline GRPO takes image groups on a multimodal checkpoint; Mistral 4 is a row-position family, so both batch sizes must be 1, with gradient accumulation | the cookbook; `agent-docs/training-methods/grpo/offline.md` → Images |
| Serving a trained model | vLLM can't serve a Halo export of Small 4; inference goes through transformers | `agent-docs/models/mistral4.md` → Serving |
| Image size | Halo's `min_pixels`/`max_pixels` only bound smart-resize processors, not Pixtral's; size the crops yourself | `halo/data/vlm_render.py` |
| Modal | Official path: `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, Volume v2, 8 GPUs per node | `human-docs/modal.md` |

So the smoke test below is the go/no-go for image training at all.

## 0. Where this folder lives

This folder is `slavic_ocr/` in a fork of `whitecircle/halo`, on top of the competition branch at Halo 1.3.0
(`base_commit` in `competition/submission.yaml`). The Modal jobs below run from inside it.

## 1. Modal (once)

```bash
pip install -U modal && modal setup
modal secret create huggingface-secret HF_TOKEN=hf_...
```

## 2. Run order, from this folder

| Step | Command | Hardware | Go if |
| --- | --- | --- | --- |
| Weights | `modal run modal_app.py::convert_weights` | CPU | `SOURCE_REVISION` written next to the BF16 copy |
| Template | `modal run modal_app.py::inspect_template` | CPU | both checks print `True`; the image placeholder sits in the user turn |
| Train | `modal run modal_app.py::smoke_train` | 8× H100 | 12 steps, loss logged, an adapter saved, no OOM |
| Eval | `modal run modal_app.py::smoke_eval` | 8× H100 | base and adapter both score; note tokens/s |
| API baselines | `MISTRAL_API_KEY=... python baselines/mistral_api_baseline.py --data data/smoke/eval.jsonl` | local | Small 4 and OCR scores on the same items |

`OCR_GPU=H200:8 modal run ...` moves the GPU jobs to H200s if H100s run out of memory. Each GPU job stops after 2 hours, which caps a hung run at about $63 on 8× H100. Results land on the Volume:
`modal volume get halo-runs /results/smoke-eval.json .` and `modal volume get halo-runs /checkpoints/smoke-lora/log/run.log .`

If a step fails, the error and `run.log` go into an issue on `whitecircle/halo` (tick the Halo Competition box), with
the commit, GPU, command and config.

## 3. Online-RL spike (before asking the organizers)

`modal run modal_spike.py` tests whether vLLM can serve a Halo-format Mistral Small 4 faithfully enough for online
RL. It tries two routes: vLLM's Transformers backend, and a small plugin on vLLM's own DeepSeek-V3 code. For each
route it reports whether the model loads, how far its log-probs are from transformers', whether weight updates land,
and how fast it generates. It needs only the converted weights. Details, costs and how to read the verdict:
[`spike_online_rl/README.md`](spike_online_rl/README.md). `modal run modal_spike.py --compare-only --run <run>`
re-judges a finished run from the Volume on CPU only.

Worth knowing before training: transformers runs Mistral Small 4's attention about 2.2× sharper than Mistral's own
stack does (the HF config's YaRN `mscale_all_dim` against `apply_scale: false` in `params.json`). Training and our eval
both use transformers, so they agree with each other; the spike's `no_mscale` variants measure which temperature reads
our crops better. See the spike README.

Settle it before the first real training run. Halo has no code of its own for this scale, so it trains with whatever
`config.json` says:

```bash
modal run modal_app.py::attention_scale                                       # the factors, measured in this image
modal run modal_app.py::smoke_eval --adapter "" --attn-scale config,native --out-name scale-ab.json
MISTRAL_API_KEY=... python baselines/mistral_api_baseline.py --data data/smoke/eval.jsonl --systems small4
modal volume get halo-runs /results/scale-ab.json results/
python tools/compare_runs.py results/scale-ab.json results/api-baselines.json --anchor small4 --show 3
```

The API serves Mistral's own stack, so the transformers forward whose output sits closest to it computes what Mistral
serves. If that is `base@native` and it reads better, `modal run modal_app.py::attention_scale --action write-native`
rewrites `config.json` (the stock file stays as `config.stock.json`). The edit needs both `mscale_all_dim: 0.0` and
`attention_factor: 1.0`: with `mscale_all_dim: 0` alone, transformers scales cos and sin by 1.485 instead, and the RoPE
half of each logit is still 2.2× larger. `ocr_eval/attention_scale.py` has the arithmetic.

## 4. Overnight Slavic pilot

`modal_pilot.py` takes about 100 proofread Wikisource pages per language code (15 codes from 12 wikis) and reads
each one three ways: Mistral OCR and Small 4 through the API, and the open weights in transformers. Every page is read
under Mistral's attention temperature, and one page in three under the Hub config's as well, so the morning report
has the A/B on real pages.

```bash
modal secret create mistral-api MISTRAL_API_KEY=...
export WIKI_CONTACT="you@example.org"           # Wikimedia wants a contact in every client's User-Agent
modal run modal_pilot.py --smoke                # 2 pages per language through every step, about 40 minutes
modal run --detach modal_pilot.py --run-name pilot
modal volume get halo-runs /pilot/pilot/report.md .
```

Without `--detach`, closing the laptop stops the run. Running the same command again resumes from what is on the
Volume. Each GPU shard stops at `--gpu-hours` (default 6, model load included); two shards on 8× H100 cost at most
about $400 at list price, and `--gpu-shards 1` halves that. The report is rebuilt every 30 minutes during the night:
CER and letter metrics per language and reader, paired comparisons (config vs native, local vs API), the pages every
reader got wrong (likely transcriptions that don't match the scan), and GPU seconds per page. Wikisource
transcriptions follow each wiki's own conventions (hyphenation, running heads, footnotes), so read `examples.md`
before trusting small differences.

## 5. Training set

The pilot's clean pages are the test set: both API readers have read all of them. The training pages come from other
books. `--exclude-run pilot` keeps every series that the pilot took a page from out of the harvest. The API readers
then read the new pages, which is how a page whose reference doesn't match its scan is caught (every reader fails
it). `build_sft` writes Halo SFT rows from the pages that pass the test set's rules (pilot/sft.py lists them) and
holds out whole series for validation.

```bash
export WIKI_CONTACT="you@example.org"
modal run --detach modal_pilot.py --run-name train --exclude-run pilot --pages-per-lang 300 --skip-gpu \
    --api-workers 8 --seed 1 --langs be,cs,hr,mk,pl,ru,ru-old,sk,sl,sr,uk
modal run modal_pilot.py::build_sft --run-name train       # rows under /sft/train/ on the Volume, stats printed
```

The pilot took nearly every proofread book the Serbian, Croatian and Slovene wikis have, so leaving all of the pilot's
books out left those languages with 0–4 training pages. `move_books` gives about half of the pilot's books in those
languages to training: whole books, chosen once by a seeded rule and recorded in `/pilot/pilot/split.json`. It copies
their pages (with images and API reads) into the training harvest. Resuming that harvest for those languages then
adds more pages from the same books. The harvest still skips every book that stays in the test, and `build_test` leaves the
moved books out, so no test book is trained on; the test keeps 36–47 trusted pages in each of the three.

```bash
modal run modal_pilot.py::move_books --test-run pilot --train-run train --langs sr,hr,sl
modal run --detach modal_pilot.py --run-name train --exclude-run pilot --pages-per-lang 300 --skip-gpu \
    --api-workers 8 --seed 1 --langs sr,hr,sl
```

Two of the Slovene books that moved are left out of training by name (`--exclude`), because the page rules can't see
what is wrong with them. Dajnko's *Čelarstvo* (1831) is printed in the Dajnčica alphabet, and Wikisource transcribes
it in modern letters: where its references have č and ž, Mistral OCR reads the printed q and x. Training on it would
teach transliteration. *Vaje* (1854–55), the student journal of Jenko's circle, reads as handwriting: Small 4's
output on it is mostly nonsense. Mistral OCR keeps 58% of č, š and ž on the training harvest's Slovene pages against
98–99% in the other Latin-script languages, which is how these two showed up.

```bash
modal run modal_pilot.py::build_sft --run-name train --exclude "celarstvo dajnko,jenko vaje"
```

The rows use the eval's prompt and inline page images, one file per language under `/sft/train/train/`, so a
config can choose and weight languages. Each row's length is counted with the model's own processor, and rows over
`--max-tokens` (default 4096, the smoke config's `max_length`) are left out and counted in `stats.json`.

## 6. Training and evaluation

The smoke run (Dec 9) passed: 12 LoRA steps on image rows at EP8 with a 35 GB peak per H100, loss 0.47 to 0.14, and
the adapter scored (16 synthetic items, 1.4% to 0.36% CER). The real run keeps its LoRA and parallelism
(`configs/sft_lora.yaml`), trains on the rows from section 5 for 2 epochs, and runs at Mistral's attention
temperature, which `attention_scale --action write-native` set in the BF16 copy's config.

```bash
modal run modal_pilot.py::build_test --run-name pilot       # 30 trusted pilot pages per language (CPU)
modal run --detach modal_app.py::train --data-run train      # log: /checkpoints/sft-lora-1/log/run.log
modal run --detach modal_app.py::eval_adapter                # results: /results/test-seed0.json
```

`train` fills the config's dataset list from `/sft/train/stats.json` (`--languages ru,uk` picks some) and writes
the filled config beside the output directory (`/checkpoints/sft-lora-1.yaml`), because Halo refuses an output
directory that isn't empty; after a successful run it is copied in as `train_config.yaml`. What a failed start left
in the output directory is cleared, and one that holds checkpoints or an adapter is refused. It stops after 5 hours.
`eval_adapter` scores the adapter alone on whole pages by default. The API's Small 4 and Mistral OCR read the same
pages in the pilot (on the 326 test pages, after `move_books`: 5.3% and 2.7% CER), and local Small 4 at native
temperature matched the API there, so the API's Small 4 stands in for the base model. `--compare-base` scores the
base model too and doubles the time.

**First result (Dec 10, sft-lora-1, greedy, no loop guard).** On the 326 test pages the adapter's CER is 3.6%,
against 5.3% for Small 4 and 2.7% for Mistral OCR, and it beats Small 4 on 291 pages and loses on 30. One page
decides much of that: on a Polish page with a row of 18 dashes it kept writing dashes until `max_new_tokens`
(4,630 of its 16,100 edits). On the other 325 pages it scores 2.6% against 5.3% and 2.7%: better than Small 4 by
2.8 points (95% interval over pages 2.1 to 3.4), and level with Mistral OCR (interval −1.3 to +0.6 points).

So the eval now runs with a loop guard (`--loop_guard`, on in `eval_adapter`): once the last 256 tokens of an output
repeat one unit of up to 32 tokens, that unit is banned in that output for the next 64 tokens, and decoding moves
on. The longest legitimate run in the pilot's 1,004 references is 91 spaced dots, well inside the window, so a page
that doesn't loop reads the same. It applies to the base model and the adapter alike. `--no-loop-guard` repeats the
first eval.

## 7. Public benchmarks

Our test set is Wikisource, like the training set, so the adapter is also scored on pages that other people
transcribed under other rules, beside Small 4 and Mistral OCR on the same pages (`modal_bench.py`, `bench/`):

- **CHURRO-DS** (Semnani et al., EMNLP 2025; Hugging Face `stanford-oval/churro-dataset`): the printed test pages in
  Bulgarian, Czech, Polish and Slovenian, the Slavic languages its test split has. Scored with CHURRO's own measure,
  normalized Levenshtein similarity averaged over pages (`bench/churro_metric.py`, adapted from Churro's code,
  Apache-2.0, `bench/CHURRO-LICENSE`), beside its leaderboard's published scores on the same split. Bulgarian has no
  training pages here. The dataset is for research use; its pages stay on the Volume.
- **18th-century Russian** (Levchenko, LM4DH 2025; `github.com/mary-lev/historical-ocr-analysis`): the public sample
  of 98 pages printed 1752–1801 in the Civil font, with diplomatic ground truth (old letters, line breaks and
  line-end hyphens as printed) and twelve models' full-page outputs, which are scored by the same code as ours. The
  books are older than most of our pre-1918 training pages. Fetched at a fixed commit, not redistributed.

```bash
modal run modal_bench.py::fetch       # pages and ground truth onto the Volume, /pilot/bench/ (CPU, minutes)
modal run modal_bench.py::read_api    # Mistral OCR and Small 4 through the API (about 10 minutes)
modal run --detach modal_app.py::eval_adapter --data /mnt/halo/pilot/bench/eval_items.jsonl \
    --compare-base --out-name bench.json --max-new-tokens 4096      # Small 4 and the adapter, 8 GPUs
modal run modal_bench.py::compare     # /pilot/bench/comparison.md, comparison.json, comparison-pages.csv
modal volume get halo-runs /results/bench.json .
python -m bench.letters bench.json    # old letters kept by Small 4 and the adapter; line-end hyphens written
```

Each benchmark's transcription rules differ from Wikisource's and from each other's, so its numbers don't compare
with section 6's. The fair claims are the adapter against Small 4 on the same pages, with paired intervals, and our
scores against the published ones under the benchmark's own measure. CER* joins words hyphenated across a line
break, which the adapter learned from Wikisource and the Russian ground truth keeps. `bench/letters.py` shows the
letters behind the scores: for each language, the old letters the page prints (ѣ, ѫ, ſ, ę, w and others) and how
many each model writes in the same place.

## Files

| Path | What it is |
| --- | --- |
| `modal_app.py` | The Modal jobs: weights, template, attention scale, smoke train and eval, the real train and eval |
| `configs/smoke_sft_lora.yaml` | Halo config: image LoRA SFT at EP8 on attention of both towers |
| `configs/sft_lora.yaml` | The real run: the smoke run's LoRA and parallelism, 2 epochs; `modal_app.py::train` fills the dataset list |
| `ocr_eval/score.py` | The eval command: one model (+ adapter), one seed; transformers inference; `--attn_scale config,native` |
| `ocr_eval/metrics.py` | CER with a bootstrap 95% interval, per language and macro-averaged; kept / swapped / dropped rates for each language's own letters (15 codes: Russian old and new, Ukrainian, Belarusian, Bulgarian old and new, Macedonian, Serbian in both scripts, Croatian, Bosnian, Slovene, Czech, Slovak, Polish); ё kept and ё added; inserted foreign, archaic and hypercorrected letters; letters read in the wrong script |
| `ocr_eval/attention_scale.py` | Mistral 4's attention temperature: what a config gives in transformers, and Mistral's own setting |
| `ocr_eval/prompting.py` | The one prompt used for training rows, the eval and the API baselines |
| `tools/make_smoke_data.py` | Smoke data: sentences written for this project, rendered as page crops (train/eval disjoint) |
| `tools/attention_scale.py` | Show a checkpoint's attention temperature, or rewrite its `config.json` to Mistral's own and back |
| `tools/compare_runs.py` | CER per run on shared items, and how close each run's output is to an anchor run (the API) |
| `data/smoke/` | 32 training rows and 16 eval items it generated, half modern and half pre-1918 Russian |
| `baselines/mistral_api_baseline.py` | Small 4 (`mistral-small-2603`) and Mistral OCR (`mistral-ocr-latest`) through the API |
| `modal_pilot.py`, `pilot/` | The overnight pilot: Wikisource harvester, API and GPU readers that resume, the report |
| `pilot/sft.py` | Halo SFT rows from a harvested and read run: the test set's rules, whole series held out |
| `modal_bench.py`, `bench/` | Public benchmarks (section 7): fetching CHURRO-DS's Slavic print and the 18th-century Russian sample, CHURRO's measure, the comparison tables, the old letters each model keeps (`bench/letters.py`) |
| `modal_spike.py`, `spike_online_rl/` | The online-RL serving spike: probes, transformers reference, vLLM routes, vLLM plugin, report |
| `configs/sft_lora_release.yaml` | The training config with the published rows from the Hub dataset |
| `results/test-seed{0,1,2}.json` | The final eval: Small 4 and the adapter in the same run, eval seeds 0, 1 and 2 |
| `modal_general.py`, `ocr_eval/general.py` | The general-abilities check: MMLU, Belebele and GSM8K samples, Small 4 against the adapter |
| `modal_letters.py` | Mistral OCR's own-letters rate on the test pages, from the pilot's API reads |
| `modal_release.py` | Builds the Hub model and dataset folders from the Volume |
| `hf/` | Eval seeds 1 and 2 on Hugging Face Jobs: staging from the Volume, the job scripts |
