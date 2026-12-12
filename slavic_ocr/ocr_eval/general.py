#!/usr/bin/env python
"""General-ability check: does the OCR adapter leave Mistral Small 4's other skills where they were?

Scores the base model and the adapter in one process, on the same items, under Mistral's attention temperature,
text only (no images):

  mmlu      knowledge and reasoning, 4-way multiple choice (cais/mmlu, "all", test), a seeded sample
  belebele  reading comprehension in English and nine Slavic languages, 4-way multiple choice
            (facebook/belebele, test), a seeded sample per language; Slovak and Macedonian have no OCR training pages
  gsm8k     grade-school math with written reasoning, greedy generation (openai/gsm8k, "main", test)

Multiple choice is scored from the next-token logits right after the chat template's assistant turn starts, over
the letters A to D, so it needs no generation. `letter_rate` says how often the model's own top token was one of
those letters, which shows whether a model still answers a question instead of starting a transcription.
GSM8K reads the number after "Answer:" in the model's reply, or else its last number.

Each task reports both accuracies, the paired difference (adapter minus base) with a 95% bootstrap interval over
items, and how many items only one model got right. Output: one JSON file with per-item answers, and one
`RESULT <task> {...}` line per task on stdout.

    python ocr_eval/general.py --model /mnt/halo/models/Mistral-Small-4-119B-BF16 \\
        --adapter /mnt/halo/checkpoints/sft-lora-1 --out results/general.json
    python ocr_eval/general.py --model ... --dry_run      # CPU only: loads the data, prints one prompt per task
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ocr_eval import attention_scale  # noqa: E402
from ocr_eval.prompting import REASONING_EFFORT  # noqa: E402
from ocr_eval.score import DEFAULT_CACHE, ensure_bf16, resolve_adapter  # noqa: E402

LETTERS = "ABCD"
BELEBELE_LANGS = ["eng_Latn", "rus_Cyrl", "ukr_Cyrl", "pol_Latn", "ces_Latn", "slk_Latn", "slv_Latn", "hrv_Latn",
                  "srp_Cyrl", "mkd_Cyrl"]
MC_INSTRUCTION = "Answer with the letter of the correct option only."
GSM8K_INSTRUCTION = "Solve the problem step by step. End with a last line of the form \"Answer: <number>\"."


# --- data -------------------------------------------------------------------------------------------------------

def sample(rows: list, n: int, seed: int) -> list:
    if n <= 0 or n >= len(rows):
        return list(rows)
    return random.Random(seed).sample(rows, n)


def options_block(options: list[str]) -> str:
    return "\n".join(f"{letter}. {option}" for letter, option in zip(LETTERS, options))


def mmlu_items(n: int, seed: int) -> list[dict]:
    from datasets import load_dataset

    rows = list(load_dataset("cais/mmlu", "all", split="test"))
    items = []
    for index, row in enumerate(rows):
        subject = row["subject"].replace("_", " ")
        text = (f"The following is a multiple choice question about {subject}.\n\n{row['question']}\n\n"
                f"{options_block(row['choices'])}\n\n{MC_INSTRUCTION}")
        items.append({"id": f"mmlu-{index}", "group": row["subject"], "prompt": text, "gold": LETTERS[row["answer"]]})
    return sample(items, n, seed)


def belebele_items(langs: list[str], per_lang: int, seed: int) -> list[dict]:
    from datasets import load_dataset

    items = []
    for lang in langs:
        rows = list(load_dataset("facebook/belebele", lang, split="test"))
        lang_items = []
        for index, row in enumerate(rows):
            options = [row[f"mc_answer{k}"] for k in range(1, 5)]
            text = (f"Passage:\n{row['flores_passage']}\n\nQuestion: {row['question']}\n\n{options_block(options)}"
                    f"\n\n{MC_INSTRUCTION}")
            lang_items.append({"id": f"belebele-{lang}-{index}", "group": lang, "prompt": text,
                               "gold": LETTERS[int(row["correct_answer_num"]) - 1]})
        items += sample(lang_items, per_lang, seed)
    return items


def gsm8k_items(n: int, seed: int) -> list[dict]:
    from datasets import load_dataset

    rows = list(load_dataset("openai/gsm8k", "main", split="test"))
    items = [{"id": f"gsm8k-{index}", "group": "gsm8k", "prompt": f"{row['question']}\n\n{GSM8K_INSTRUCTION}",
              "gold": normalize_number(row["answer"].split("####")[-1])} for index, row in enumerate(rows)]
    return sample(items, n, seed)


# --- scoring ----------------------------------------------------------------------------------------------------

NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def normalize_number(text: str | None) -> str | None:
    if text is None:
        return None
    match = NUMBER.search(text.replace("$", ""))
    if not match:
        return None
    value = match.group(0).replace(",", "")
    if "." in value:
        value = value.rstrip("0").rstrip(".")
    return value


def gsm8k_answer(reply: str) -> str | None:
    """The number after the last "Answer:", or else the reply's last number."""
    tagged = re.findall(r"answer\s*[:：]\s*\**\s*\$?\s*(-?\d[\d,]*(?:\.\d+)?)", reply, flags=re.IGNORECASE)
    if tagged:
        return normalize_number(tagged[-1])
    numbers = NUMBER.findall(reply.replace("$", ""))
    return normalize_number(numbers[-1]) if numbers else None


def paired_summary(gold: list, base: list, adapter: list, seed: int, resamples: int = 2000) -> dict:
    """Accuracies, the paired difference with a bootstrap 95% interval, and the items only one model got right."""
    b = [int(p == g) for p, g in zip(base, gold)]
    a = [int(p == g) for p, g in zip(adapter, gold)]
    n = len(gold)
    diffs = [y - x for x, y in zip(b, a)]
    rng = random.Random(seed)
    boots = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples)) if n else [0.0]
    low, high = boots[int(0.025 * (len(boots) - 1))], boots[int(0.975 * (len(boots) - 1))]
    return {"items": n, "base_acc": round(sum(b) / n, 4) if n else None,
            "adapter_acc": round(sum(a) / n, 4) if n else None,
            "diff": round(sum(diffs) / n, 4) if n else None, "diff_ci95": [round(low, 4), round(high, 4)],
            "only_base_right": sum(x and not y for x, y in zip(b, a)),
            "only_adapter_right": sum(y and not x for x, y in zip(b, a))}


# --- model ------------------------------------------------------------------------------------------------------

def render(processor, text: str) -> str:
    messages = [{"role": "user", "content": [{"type": "text", "text": text}]}]
    return processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False,
                                         reasoning_effort=REASONING_EFFORT)


def letter_ids(tokenizer) -> dict[str, list[int]]:
    """Every single-token spelling of each letter ("A" and " A"), so a reply that starts with a space still counts."""
    ids = {}
    for letter in LETTERS:
        found = set()
        for spelling in (letter, " " + letter):
            encoded = tokenizer.encode(spelling, add_special_tokens=False)
            if len(encoded) == 1:
                found.add(encoded[0])
        if not found:
            raise SystemExit(f"[general] no single token spells {letter!r}; the letter scoring can't work")
        ids[letter] = sorted(found)
    return ids


def encode(tokenizer, prompts: list[str], device):
    encoded = tokenizer(prompts, add_special_tokens=False, padding=True, return_tensors="pt")
    return {key: value.to(device) for key, value in encoded.items()}


def answer_mc(model, processor, items: list[dict], batch_size: int) -> tuple[list[str], list[bool]]:
    import torch

    tokenizer = processor.tokenizer
    ids = letter_ids(tokenizer)
    flat = {token: letter for letter, tokens in ids.items() for token in tokens}
    device = model.get_input_embeddings().weight.device
    picks, letter_top = [], []
    started = time.time()
    for start in range(0, len(items), batch_size):
        batch = items[start : start + batch_size]
        encoded = encode(tokenizer, [render(processor, item["prompt"]) for item in batch], device)
        with torch.inference_mode():
            try:
                logits = model(**encoded, logits_to_keep=1).logits[:, -1, :]
            except TypeError:  # an older forward without logits_to_keep
                logits = model(**encoded).logits[:, -1, :]
        logits = logits.float()
        for row in logits:
            scores = {letter: max(float(row[token]) for token in tokens) for letter, tokens in ids.items()}
            picks.append(max(scores, key=scores.get))
            letter_top.append(int(row.argmax()) in flat)
        print(f"[general] {len(picks)}/{len(items)} multiple-choice items, {time.time() - started:.0f}s", flush=True)
    return picks, letter_top


def answer_gsm8k(model, processor, items: list[dict], batch_size: int, max_new_tokens: int) -> tuple[list, list]:
    import torch

    tokenizer = processor.tokenizer
    device = model.get_input_embeddings().weight.device
    replies = []
    started = time.time()
    for start in range(0, len(items), batch_size):
        batch = items[start : start + batch_size]
        encoded = encode(tokenizer, [render(processor, item["prompt"]) for item in batch], device)
        with torch.inference_mode():
            tokens = model.generate(**encoded, max_new_tokens=max_new_tokens, do_sample=False,
                                    pad_token_id=tokenizer.pad_token_id)
        new_tokens = tokens[:, encoded["input_ids"].shape[1] :]
        replies += [text.strip() for text in tokenizer.batch_decode(new_tokens, skip_special_tokens=True)]
        print(f"[general] {len(replies)}/{len(items)} gsm8k items, {time.time() - started:.0f}s", flush=True)
    return [gsm8k_answer(reply) for reply in replies], replies


def run_model(stage: str, model, processor, tasks: dict, args) -> dict:
    print(f"[general] attention scale for {stage}: {attention_scale.apply(model, 'native')}", flush=True)
    model.eval()
    out = {}
    for task, items in tasks.items():
        started = time.time()
        if task == "gsm8k":
            answers, replies = answer_gsm8k(model, processor, items, args.gen_batch_size, args.max_new_tokens)
            out[task] = {"answers": answers, "replies": replies}
        else:
            answers, letter_top = answer_mc(model, processor, items, args.batch_size)
            out[task] = {"answers": answers, "letter_top": letter_top}
        out[task]["seconds"] = round(time.time() - started, 1)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="Hub id or local directory of the base model")
    parser.add_argument("--adapter", required=True, help="LoRA adapter: a directory, a run's output_dir, or a Hub id")
    parser.add_argument("--tasks", default="mmlu,belebele,gsm8k")
    parser.add_argument("--mmlu", type=int, default=500, help="MMLU questions (0 = all 14,042)")
    parser.add_argument("--belebele_per_lang", type=int, default=60, help="questions per language (0 = all 900)")
    parser.add_argument("--belebele_langs", default=",".join(BELEBELE_LANGS))
    parser.add_argument("--gsm8k", type=int, default=160, help="GSM8K problems (0 = all 1,319)")
    parser.add_argument("--max_new_tokens", type=int, default=512, help="GSM8K reply length")
    parser.add_argument("--batch_size", type=int, default=8, help="multiple-choice batch")
    parser.add_argument("--gen_batch_size", type=int, default=16, help="GSM8K generation batch")
    parser.add_argument("--seed", type=int, default=0, help="which items are sampled; decoding is greedy")
    parser.add_argument("--cache_dir", default=DEFAULT_CACHE, help="Where a converted BF16 base is kept")
    parser.add_argument("--out", default="results/general.json")
    parser.add_argument("--dry_run", action="store_true", help="Load the data, print one prompt per task, exit")
    args = parser.parse_args()

    wanted = [task.strip() for task in args.tasks.split(",") if task.strip()]
    unknown = sorted(set(wanted) - {"mmlu", "belebele", "gsm8k"})
    if unknown:
        parser.error(f"--tasks: unknown {unknown}")
    tasks = {}
    if "mmlu" in wanted:
        tasks["mmlu"] = mmlu_items(args.mmlu, args.seed)
    if "belebele" in wanted:
        langs = [lang.strip() for lang in args.belebele_langs.split(",") if lang.strip()]
        tasks["belebele"] = belebele_items(langs, args.belebele_per_lang, args.seed)
    if "gsm8k" in wanted:
        tasks["gsm8k"] = gsm8k_items(args.gsm8k, args.seed)
    print("[general] items: " + ", ".join(f"{task} {len(items)}" for task, items in tasks.items()), flush=True)

    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor, set_seed

    set_seed(args.seed)
    model_path = ensure_bf16(args.model, args.cache_dir)
    processor = AutoProcessor.from_pretrained(model_path)
    tokenizer = processor.tokenizer
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = "<pad>" if "<pad>" in tokenizer.get_vocab() else tokenizer.eos_token
    if args.dry_run:
        print("[general] letter tokens:", letter_ids(tokenizer), flush=True)
        for task, items in tasks.items():
            print(f"--- {task}, gold {items[0]['gold']!r}:\n{render(processor, items[0]['prompt'])}", flush=True)
        return

    started = time.time()
    model = AutoModelForImageTextToText.from_pretrained(model_path, dtype=torch.bfloat16, device_map="auto")
    print(f"[general] loaded {model_path} in {time.time() - started:.0f}s", flush=True)
    devices = sorted({str(device) for device in (getattr(model, "hf_device_map", None) or {}).values()})
    if any(device in ("cpu", "disk") for device in devices):
        raise SystemExit("[general] part of the model did not fit on the GPUs; use more GPUs or larger ones")

    results = {"base": run_model("base", model, processor, tasks, args)}
    from peft import PeftModel

    adapter = resolve_adapter(args.adapter)
    model = PeftModel.from_pretrained(model, adapter)
    try:
        model = model.merge_and_unload()
    except Exception as error:  # noqa: BLE001 - an unmerged adapter answers the same, only slower
        print(f"[general] could not merge the adapter ({error}); running it unmerged", flush=True)
    results["adapter"] = run_model("adapter", model, processor, tasks, args)

    report = {"config": vars(args) | {"resolved_model": model_path, "resolved_adapter": adapter}, "tasks": {}}
    for task, items in tasks.items():
        gold = [item["gold"] for item in items]
        base, tuned = results["base"][task], results["adapter"][task]
        summary = paired_summary(gold, base["answers"], tuned["answers"], args.seed)
        summary["seconds"] = {"base": base["seconds"], "adapter": tuned["seconds"]}
        if "letter_top" in base:
            summary["letter_rate"] = {"base": round(sum(base["letter_top"]) / len(items), 4),
                                      "adapter": round(sum(tuned["letter_top"]) / len(items), 4)}
        if task == "gsm8k":
            summary["no_number"] = {"base": sum(a is None for a in base["answers"]),
                                    "adapter": sum(a is None for a in tuned["answers"])}
        groups = sorted({item["group"] for item in items}) if task == "belebele" else []
        summary["by_group"] = {
            group: paired_summary([g for g, item in zip(gold, items) if item["group"] == group],
                                  [p for p, item in zip(base["answers"], items) if item["group"] == group],
                                  [p for p, item in zip(tuned["answers"], items) if item["group"] == group],
                                  args.seed)
            for group in groups}
        print(f"RESULT {task} " + json.dumps({k: v for k, v in summary.items() if k != "by_group"}), flush=True)
        per_item = []
        for index, item in enumerate(items):
            row = {"id": item["id"], "group": item["group"], "gold": item["gold"],
                   "base": base["answers"][index], "adapter": tuned["answers"][index]}
            if task == "gsm8k":
                row |= {"base_reply": base["replies"][index], "adapter_reply": tuned["replies"][index]}
            per_item.append(row)
        report["tasks"][task] = {"summary": summary, "items": per_item}

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[general] wrote {out}", flush=True)


if __name__ == "__main__":
    main()
