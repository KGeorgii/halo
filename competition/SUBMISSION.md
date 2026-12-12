# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-mistral
- Model: mistralai/Mistral-Small-4-119B-2603
- Best-use tracks: modal
- Team lead: @KGeorgii
- Branch of the public fork that holds the final code: work

## What changed and why

Trained with Halo, a LoRA adapter halves the character error rate of Mistral Small 4 on Slavic print, from 5.29% to 2.67% on 326 held-out pages, level with Mistral OCR at 2.73%.

Lost in transliteration: Fine-tuning Mistral Small 4 for Slavic languages OCR. Mistral Small 4 reads pages in
Slavic languages worse than Mistral OCR, and it drops or swaps letters that are a language's own. We trained a
rank-16 LoRA adapter on the attention layers of both towers, vision and language, with Halo's SFT at EP8 on one
8x H100 node: 2 epochs, 248 steps. The training rows are 1,984 proofread Wikisource pages in 9 language codes,
each a whole page image with the eval's own prompt and the page's transcription. The project lives in
slavic_ocr/: the harvest and filters (pilot/), the training rows (pilot/sft.py), the eval (ocr_eval/score.py),
the Modal jobs (modal_*.py) and the external benchmarks (bench/).

## Result

Character error rate (CER) of whole-page transcriptions on 326 held-out Wikisource pages in 11 language codes,
from books the training set does not contain: 5.29% for Small 4, 2.67% with the adapter. Both models are scored
in the same run on 8x H100, transformers in the Halo 1.3.0 image, BF16 weights, Mistral's native attention
temperature, greedy decoding, at most 2,560 new tokens, loop guard on, batch 8, eval seed 0. Mistral OCR reads
the same pages at 2.73%. The adapter keeps 90.0% of each language's own letters, against 84.4% for Small 4 and
94.2% for Mistral OCR.

| Point | Small 4 | Adapter |
|---|---|---|
| be, Belarusian (30 pages), CER % | 9.83 | 3.38 |
| cs, Czech (30 pages), CER % | 4.46 | 4.01 |
| hr, Croatian (30 pages), CER % | 3.43 | 1.07 |
| mk, Macedonian, no training pages (26 pages), CER % | 3.77 | 3.38 |
| pl, Polish (30 pages), CER % | 2.85 | 2.16 |
| ru, Russian (30 pages), CER % | 3.16 | 1.60 |
| ru-old, pre-1918 Russian (30 pages), CER % | 4.37 | 1.63 |
| sk, Slovak, no training pages (30 pages), CER % | 7.69 | 3.82 |
| sl, Slovene (30 pages), CER % | 3.47 | 2.27 |
| sr, Serbian (30 pages), CER % | 6.72 | 3.91 |
| uk, Ukrainian (30 pages), CER % | 6.27 | 2.78 |
| CHURRO-DS print, bg, no training pages (29 pages), similarity x100 | 88.8 | 91.8 |
| CHURRO-DS print, cs (30 pages), similarity x100 | 90.1 | 92.1 |
| CHURRO-DS print, pl (30 pages), similarity x100 | 68.8 | 68.7 |
| CHURRO-DS print, sl (30 pages), similarity x100 | 94.6 | 95.2 |
| 18th-century Russian sample (98 pages), CER* % (hyphenated words joined) | 5.93 | 5.04 |

## How to reproduce

Training, from the root of this branch (8 GPUs; the BF16 conversion needs about 240 GB of disk):

```bash
hf download kgeorgii/wikisource-slavic-ocr --repo-type dataset --include 'sft/*' --local-dir data/wikisource-slavic-ocr && \
  PYTHONPATH=. python scripts/before_training/convert_mistral4_bf16.py --model_id mistralai/Mistral-Small-4-119B-2603 --output_dir models/Mistral-Small-4-119B-BF16 && \
  python slavic_ocr/tools/attention_scale.py write-native models/Mistral-Small-4-119B-BF16 && \
  PYTHONPATH=. HALO_EP_SHARED_OVERLAP=1 torchrun --nproc_per_node=8 scripts/training/sft.py slavic_ocr/configs/sft_lora_release.yaml --report_to=none
```

Evaluation of the released adapter and of Small 4 in the same run:

```bash
hf download kgeorgii/wikisource-slavic-ocr --repo-type dataset --include 'test/*' --local-dir data && python slavic_ocr/ocr_eval/score.py --model mistralai/Mistral-Small-4-119B-2603 --adapter kgeorgii/Mistral-Small-4-Slavic-OCR-LoRA --compare_base --data data/test/items.jsonl --attn_scale native --loop_guard --max_new_tokens 2560 --batch_size 8 --seed 0
```

8 GPUs, measured on H100: about 105 minutes of generation, 64 for Small 4 and 41 for the adapter, plus model
loading. Without --compare_base it scores the adapter alone.

## What it builds on

- Wikisource proofread pages (ProofreadPage) in be, cs, hr, mk, pl, ru, sk, sl, sr, uk: the page scans and their
  transcriptions (CC BY-SA), for the training and test sets.
- CHURRO-DS (stanford-oval/churro-dataset), its scoring code (https://github.com/stanford-oval/Churro,
  Apache-2.0, adapted in slavic_ocr/bench/churro_metric.py) and its leaderboard scores; Semnani et al., EMNLP
  2025. For the external benchmark only.
- Levchenko, Evaluating LLMs for Historical Document OCR (LM4DH 2025,
  https://aclanthology.org/2025.lm4dh-1.7/): the public sample of 18th-century Russian pages and the 12 models'
  outputs on them (https://github.com/mary-lev/historical-ocr-analysis). For the external benchmark only.

## Agents

We worked with Claude in the Claude Duet app. Its sessions are kept in the app, not saved as local session files, so we have no trajectories to attach and `trajectories` in submission.yaml is empty.

## Limits

The test pages come from Wikisource, like the training pages, though from other books. Slovak and Macedonian have
no training pages, and five languages have 1 to 3 test books each. The adapter writes Wikisource's page text: it
joins words hyphenated across a line break and leaves out page numbers and catchwords. Whole newspaper pages stay
hard for both models, and Polish is where both score lowest. Mistral OCR still keeps more of each language's own
letters than the adapter. Inference runs through transformers, which is slow for a 119B model, because vLLM can't
serve a Halo export of Small 4. General abilities hold on small samples: MMLU, Belebele and GSM8K show no
difference whose 95% interval excludes zero.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @kgeorgii, 2026-12-11<!-- @github-handle, YYYY-MM-DD -->
