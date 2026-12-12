#!/usr/bin/env python
"""Score a vision-language model on Cyrillic OCR items: one model (plus an optional LoRA adapter), one seed.

Runs on the public Halo image with what it already holds (transformers, peft, torch, datasets); installs nothing and
needs no tokens. Inference goes through transformers, because neither rollout engine pinned by Halo 1.3.0 serves a
Halo export of Mistral Small 4.

    # base model, straight from the Hub (an FP8 release is converted to BF16 once, with Halo's own converter)
    python ocr_eval/score.py --model mistralai/Mistral-Small-4-119B-2603 --data data/smoke/eval.jsonl --seed 0
    # base and adapter in one process, loading the 119B weights once
    python ocr_eval/score.py --model /mnt/halo/models/Mistral-Small-4-119B-BF16 --adapter <dir or Hub id> \\
        --compare_base --data data/smoke/eval.jsonl --out results/smoke.json
    # the base under the config's attention temperature and under Mistral's own, in one process
    python ocr_eval/score.py --model /mnt/halo/models/Mistral-Small-4-119B-BF16 --attn_scale config,native ...

Data: a JSONL file or a Hub dataset whose items carry `text` (ground truth), `image` (data URI, base64, path or
image) and optionally `id` and `lang` (ru, ru-old, uk, be, bg, bg-old, mk, sr, sr-Latn, hr, bs, sl, cs, sk, pl; the
letters each tracks are in ocr_eval/metrics.py). Output: one JSON file with per-item predictions and
summaries, and one `RESULT <run> {...}` line per run on stdout. A run scored with --attn_scale native is named
`<run>@native` (ocr_eval/attention_scale.py says what it changes).
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ocr_eval import attention_scale, metrics  # noqa: E402
from ocr_eval.prompting import REASONING_EFFORT, chat_messages  # noqa: E402

DEFAULT_CACHE = os.path.join(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "ocr-bf16")

# Greedy decoding can fall into a loop: on one Polish test page (Dec 10) the adapter kept writing the page's row of
# dashes until max_new_tokens, and lost the rest of the page. With --loop_guard, once the last LOOP_WINDOW tokens of
# an output are one unit of at most LOOP_MAX_PERIOD tokens repeated, that unit's tokens are banned in that output for
# the next LOOP_BAN tokens, so decoding has to move on. The longest legitimate run in the pilot's 1,004 references is 91
# spaced dots, well inside the window; an output that loops keeps the LOOP_WINDOW tokens written before the guard.
LOOP_WINDOW = 256
LOOP_MAX_PERIOD = 32
LOOP_BAN = 64


def loop_unit(tokens: list[int], window: int = LOOP_WINDOW, max_period: int = LOOP_MAX_PERIOD) -> list[int] | None:
    """The unit (at most `max_period` tokens, shortest first) that the last `window` tokens repeat, or None."""
    if len(tokens) < window:
        return None
    tail = tokens[-window:]
    for period in range(1, max_period + 1):
        if all(tail[k] == tail[k - period] for k in range(window - 1, period - 1, -1)):
            return tail[-period:]
    return None


class LoopGuard:
    """Logits processor for one generate() call (see LOOP_WINDOW); `fired` holds the rows it stepped in on. A row
    that already stopped is padded, and a loop of pad or EOS tokens is left alone."""

    def __init__(self, prompt_length: int, stops: set):
        self.prompt_length = prompt_length
        self.stops = stops
        self.bans: dict[int, tuple[list[int], int]] = {}
        self.fired: set[int] = set()

    def bans_at(self, rows: list[list[int]], step: int) -> dict[int, list[int]]:
        """Tokens to ban per row before generating token `step` (0-based), from each row's generated tokens."""
        result = {}
        for row, tokens in enumerate(rows):
            unit = loop_unit(tokens)
            if unit is not None and not self.stops & set(unit):
                self.bans[row] = (sorted(set(unit)), step + LOOP_BAN)
                self.fired.add(row)
            ban = self.bans.get(row)
            if ban is not None and step < ban[1]:
                result[row] = ban[0]
        return result

    def __call__(self, input_ids, scores):
        generated = input_ids[:, self.prompt_length :]
        for row, tokens in self.bans_at(generated[:, -LOOP_WINDOW:].tolist(), generated.shape[1]).items():
            scores[row, tokens] = float("-inf")
        return scores


def load_items(spec: str, split: str, limit: int) -> list[dict]:
    if spec.endswith(".jsonl") or os.path.isfile(spec):
        with open(spec, encoding="utf-8") as handle:
            items = [json.loads(line) for line in handle if line.strip()]
    else:
        from datasets import load_dataset

        items = [dict(row) for row in load_dataset(spec, split=split)]
    for index, item in enumerate(items):
        item.setdefault("id", f"item-{index:05d}")
        if "text" not in item or "image" not in item:
            raise ValueError(f"Item {item['id']} needs `text` and `image` fields")
    return items[:limit] if limit else items


def to_pil(value, base_dir: Path):
    from PIL import Image

    if isinstance(value, Image.Image):
        return value.convert("RGB")
    if isinstance(value, dict):  # a datasets Image feature that was not decoded
        value = value.get("bytes") or value.get("path")
    if isinstance(value, (bytes, bytearray)):
        return Image.open(io.BytesIO(value)).convert("RGB")
    if isinstance(value, str) and value.startswith("data:"):
        return Image.open(io.BytesIO(base64.b64decode(value.split(",", 1)[1]))).convert("RGB")
    path = Path(value)
    if not path.is_absolute():
        path = base_dir / path
    if path.is_file():
        return Image.open(path).convert("RGB")
    return Image.open(io.BytesIO(base64.b64decode(value))).convert("RGB")


def read_config(model: str) -> dict:
    if os.path.isdir(model):
        return json.loads(Path(model, "config.json").read_text())
    from huggingface_hub import hf_hub_download

    return json.loads(Path(hf_hub_download(model, "config.json")).read_text())


def ensure_bf16(model: str, cache_dir: str) -> str:
    """The FP8 Mistral Small 4 release, converted once with the converter Halo trains from; anything else as given."""
    if "quantization_config" not in read_config(model):
        return model
    target = Path(cache_dir) / (model.strip("/").replace("/", "--") + "-bf16")
    if (target / "config.json").exists():
        return str(target)
    halo_root = Path(os.environ.get("HALO_ROOT", "/workspace"))
    converter = halo_root / "scripts/before_training/convert_mistral4_bf16.py"
    if not converter.is_file():
        raise SystemExit(f"{model} is an FP8 checkpoint and Halo's converter is not at {converter}: set HALO_ROOT.")
    print(f"[score] converting {model} to BF16 under {target} (one time, CPU-bound)", flush=True)
    env = {**os.environ, "PYTHONPATH": str(halo_root) + os.pathsep + os.environ.get("PYTHONPATH", "")}
    subprocess.run([sys.executable, str(converter), "--model_id", model, "--output_dir", str(target)],
                   cwd=halo_root, env=env, check=True)
    return str(target)


def resolve_adapter(path: str) -> str:
    """A directory holding adapter_config.json, or its newest checkpoint-* that does; a Hub id is returned as is."""
    root = Path(path)
    if not root.is_dir():
        return path
    if (root / "adapter_config.json").is_file():
        return str(root)
    checkpoints = sorted(
        (c for c in root.glob("checkpoint-*") if (c / "adapter_config.json").is_file()),
        key=lambda c: int(c.name.split("-")[-1]),
    )
    if not checkpoints:
        raise SystemExit(f"No adapter_config.json in {root} or its checkpoint-* folders")
    return str(checkpoints[-1])


def render_prompt(processor) -> str:
    return processor.apply_chat_template(
        chat_messages({"type": "image"}), add_generation_prompt=True, tokenize=False, reasoning_effort=REASONING_EFFORT
    )


def transcribe(model, processor, images, args) -> tuple[list[str], list[bool], list[bool], dict]:
    """Greedy (or sampled) transcriptions, per item whether it stopped at max_new_tokens without an EOS, and whether
    the loop guard stepped in (--loop_guard)."""
    import torch

    tokenizer = processor.tokenizer
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:  # the training config pads with <pad>; fall back to EOS if it is missing
        tokenizer.pad_token = "<pad>" if "<pad>" in tokenizer.get_vocab() else tokenizer.eos_token
    prompt = render_prompt(processor)
    device = model.get_input_embeddings().weight.device
    eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    stops = {tokenizer.pad_token_id, tokenizer.eos_token_id} | set(eos if isinstance(eos, (list, tuple)) else [eos])
    outputs, truncated, guarded, generated, started = [], [], [], 0, time.time()
    for start in range(0, len(images), args.batch_size):
        batch = images[start : start + args.batch_size]
        encoded = processor(text=[prompt] * len(batch), images=[[image] for image in batch], padding=True,
                            add_special_tokens=False, return_tensors="pt")
        encoded = {key: value.to(device) for key, value in encoded.items()}
        if "pixel_values" in encoded:
            encoded["pixel_values"] = encoded["pixel_values"].to(torch.bfloat16)
        sampling = {"do_sample": False}
        if args.temperature > 0:
            sampling = {"do_sample": True, "temperature": args.temperature}
        guard = LoopGuard(encoded["input_ids"].shape[1], stops) if args.loop_guard else None
        if guard is not None:
            from transformers import LogitsProcessorList

            sampling["logits_processor"] = LogitsProcessorList([guard])
        with torch.inference_mode():
            tokens = model.generate(**encoded, max_new_tokens=args.max_new_tokens,
                                    pad_token_id=tokenizer.pad_token_id, **sampling)
        new_tokens = tokens[:, encoded["input_ids"].shape[1] :]
        generated += int((new_tokens != tokenizer.pad_token_id).sum())
        outputs += [text.strip() for text in processor.batch_decode(new_tokens, skip_special_tokens=True)]
        # A row that still had no EOS when the batch reached max_new_tokens was cut, and its CER counts the cut.
        full = new_tokens.shape[1] >= args.max_new_tokens
        truncated += [bool(full and int(row[-1]) not in stops) for row in new_tokens]
        guarded += [guard is not None and row in guard.fired for row in range(len(batch))]
        print(f"[score] {len(outputs)}/{len(images)} items, {time.time() - started:.0f}s", flush=True)
    seconds = time.time() - started
    return outputs, truncated, guarded, {"seconds": round(seconds, 1), "generated_tokens": generated,
                                         "tokens_per_second": round(generated / seconds, 2) if seconds else None}


def score_run(name, model, processor, items, images, args) -> dict:
    predictions, truncated, guarded, timing = transcribe(model, processor, images, args)
    scored = [(item.get("lang"), metrics.score_item(item["text"], prediction, item.get("lang")))
              for item, prediction in zip(items, predictions)]
    summary = metrics.aggregate(scored) | {"cer_ci95": metrics.bootstrap_cer([counts for _, counts in scored]),
                                           "truncated_items": sum(truncated), "loop_guarded_items": sum(guarded),
                                           "timing": timing}
    print(f"RESULT {name} " + json.dumps({k: v for k, v in summary.items() if k != "by_lang"}), flush=True)
    per_item = [{"id": item["id"], "lang": item.get("lang"), "reference": item["text"], "prediction": prediction,
                 "cer": round(counts["edits"] / counts["ref_chars"], 4) if counts.get("ref_chars") else None,
                 "truncated": cut, "loop_guarded": loop}
                for item, prediction, cut, loop, (_, counts) in zip(items, predictions, truncated, guarded, scored)]
    return {"summary": summary, "items": per_item}


def score_scales(stage, model, processor, items, images, args, runs: dict) -> None:
    """Score one model under each requested attention scale; "config" alone leaves the model untouched, so any
    vision-language model still scores."""
    for scale in args.attn_scale:
        if args.attn_scale != ["config"]:
            print(f"[score] attention scale for {stage}: {attention_scale.apply(model, scale)}", flush=True)
        name = stage if scale == "config" else f"{stage}@{scale}"
        runs[name] = score_run(name, model, processor, items, images, args)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="Hub id or local directory of the base model")
    parser.add_argument("--adapter", default=None, help="LoRA adapter: a directory, a run's output_dir, or a Hub id")
    parser.add_argument("--compare_base", action="store_true",
                        help="With --adapter: score the base model first, in the same process")
    parser.add_argument("--data", required=True, help="JSONL file or Hub dataset id")
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.0, help="0 = greedy, the default")
    parser.add_argument("--max_new_tokens", type=int, default=1024)
    parser.add_argument("--loop_guard", action="store_true",
                        help=f"Once an output's last {LOOP_WINDOW} tokens repeat one unit of up to {LOOP_MAX_PERIOD} "
                             f"tokens, ban that unit there for {LOOP_BAN} tokens (off by default; the project's eval "
                             "uses it, see LOOP_WINDOW)")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--cache_dir", default=DEFAULT_CACHE, help="Where a converted BF16 base is kept")
    parser.add_argument("--out", default=None, help="Output JSON (default: results/<model>-seed<seed>.json)")
    parser.add_argument("--attn_scale", default="config",
                        help="Mistral 4 attention temperature, comma-separated: config (what the checkpoint's config "
                             "gives), native (Mistral's own setting); each model is scored once per value")
    parser.add_argument("--show_prompt", action="store_true", help="Print the rendered prompt and exit")
    args = parser.parse_args()
    args.attn_scale = [name.strip() for name in args.attn_scale.split(",") if name.strip()]
    unknown = sorted(set(args.attn_scale) - set(attention_scale.SCALES))
    if unknown or not args.attn_scale or len(set(args.attn_scale)) != len(args.attn_scale):
        parser.error(f"--attn_scale: give distinct values from {attention_scale.SCALES}, got {args.attn_scale}")

    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor, set_seed

    set_seed(args.seed)
    model_path = ensure_bf16(args.model, args.cache_dir)
    processor = AutoProcessor.from_pretrained(model_path)
    if args.show_prompt:
        print(render_prompt(processor))
        return

    items = load_items(args.data, args.split, args.limit)
    base_dir = Path(args.data).parent if os.path.isfile(args.data) else Path.cwd()
    images = [to_pil(item["image"], base_dir) for item in items]

    started = time.time()
    model = AutoModelForImageTextToText.from_pretrained(model_path, dtype=torch.bfloat16, device_map="auto")
    model.eval()
    print(f"[score] loaded {model_path} in {time.time() - started:.0f}s", flush=True)
    placement = getattr(model, "hf_device_map", None) or {}
    devices = sorted({str(device) for device in placement.values()})
    print(f"[score] model placed on: {', '.join(devices) or 'one device'}", flush=True)
    if any(device in ("cpu", "disk") for device in devices):  # offloaded weights would make generation crawl
        raise SystemExit("[score] part of the model did not fit on the GPUs; use more GPUs or larger ones")
    print("[score] prompt:\n" + render_prompt(processor), flush=True)

    runs = {}
    if args.adapter is None or args.compare_base:
        score_scales("base", model, processor, items, images, args, runs)
    if args.adapter:
        from peft import PeftModel

        adapter = resolve_adapter(args.adapter)
        model = PeftModel.from_pretrained(model, adapter)
        try:
            model = model.merge_and_unload()  # attention-only LoRA: merging keeps base-model generation speed
        except Exception as error:  # noqa: BLE001 - an unmerged adapter still scores correctly, only slower
            print(f"[score] could not merge the adapter ({error}); generating with it unmerged", flush=True)
        score_scales("adapter", model, processor, items, images, args, runs)

    out = Path(args.out or f"results/{Path(args.model).name}-seed{args.seed}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    config = {key: value for key, value in vars(args).items() if key != "show_prompt"} | {"resolved_model": model_path}
    out.write_text(json.dumps({"config": config, "runs": runs}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[score] wrote {out}", flush=True)


if __name__ == "__main__":
    main()
