"""Trainer-side reference: per-token log-probabilities of every probe under transformers, the code Halo trains.

Halo's trainer swaps in its own expert-parallel layers and kernels, so this is the closest fixed reference that runs
without a training job. Same position convention as vLLM's prompt_logprobs: entry t is log p(token t | tokens < t),
with None at t = 0, and top1[t] is the model's own most likely token at position t.

Variants re-score the probes with one change each on the same loaded model, so the report can tell an implementation
difference from a config one:
- eager: transformers' eager attention instead of SDPA (whichever SDPA kernel torch picked);
- no_mscale: the softmax scale without YaRN's mscale², which transformers' Mistral 4 attention multiplies in whenever
  the config sets mscale_all_dim; Mistral's own params.json for Small 4 says `apply_scale: false`.
"""

from __future__ import annotations

import time
import traceback
from collections.abc import Callable

VARIANTS = ("eager", "no_mscale")


def token_logprobs(logits, ids: list[int], chunk: int = 1024) -> dict:
    """logits [T, V] from one forward pass over ids (length T)."""
    import torch

    target = torch.tensor(ids[1:], device=logits.device)
    logprobs: list[float | None] = [None]
    top1: list[int | None] = [None]
    for start in range(0, len(ids) - 1, chunk):
        stop = min(start + chunk, len(ids) - 1)  # the last position predicts nothing in the sequence
        part = logits[start:stop].float()
        scores = part.log_softmax(-1).gather(1, target[start:stop, None])[:, 0]
        logprobs += [round(value, 6) for value in scores.tolist()]
        top1 += part.argmax(-1).tolist()
    return {"ids": list(ids), "logprobs": logprobs, "top1": top1}


def attention_modules(model) -> list:
    return [module for module in model.modules()
            if type(module).__name__ == "Mistral4Attention" and hasattr(module, "qk_head_dim")]


def attn_implementation(model) -> str | None:
    config = getattr(model, "config", None)
    text = getattr(config, "text_config", None)
    return getattr(text, "_attn_implementation", None) or getattr(config, "_attn_implementation", None)


def apply_variant(model, name: str) -> tuple[Callable[[], None], dict]:
    """Change one thing on the loaded model; returns the function that undoes it, and what changed."""
    if name == "no_mscale":
        modules = attention_modules(model)
        if not modules:
            raise RuntimeError("no Mistral4Attention module found to change")
        before = [module.scaling for module in modules]
        for module in modules:
            module.scaling = module.qk_head_dim ** -0.5

        def revert() -> None:
            for module, value in zip(modules, before):
                module.scaling = value

        return revert, {"modules": len(modules), "scaling_was": before[0], "scaling_now": modules[0].scaling}
    if name == "eager":
        previous = attn_implementation(model) or "sdpa"
        model.set_attn_implementation("eager")
        now = attn_implementation(model)
        if now != "eager":
            model.set_attn_implementation(previous)
            raise RuntimeError(f"the model kept attention implementation {now!r}")
        return (lambda: model.set_attn_implementation(previous)), {"was": previous, "now": now}
    raise ValueError(f"unknown variant {name!r}; choose from {VARIANTS}")


def score_all(model, processor, probes_doc: dict, images: dict, device, label: str,
              *, tolerate: bool = False) -> tuple[dict, dict, dict]:
    """Score every probe. With tolerate, a probe that fails (an eager pass out of memory on the long probe) is left
    out and its error kept, so the other probes still count."""
    import torch

    results, timings, errors = {}, {}, {}
    for probe in probes_doc["probes"]:
        began = time.time()
        try:
            if probe["kind"] == "image":
                image = images[probe["image_id"]]
                encoded = processor(text=[probe["text"]], images=[[image]], add_special_tokens=False,
                                    return_tensors="pt")
                if encoded["input_ids"][0].tolist() != probe["ids"]:
                    raise RuntimeError(f"{probe['id']}: the processor tokenizes differently than when the probes "
                                       f"were built")
                inputs = {key: value.to(device) for key, value in encoded.items()}
                inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)
            else:
                inputs = {"input_ids": torch.tensor([probe["ids"]], device=device)}
            with torch.inference_mode():
                logits = model(**inputs, use_cache=False).logits[0]
            results[probe["id"]] = token_logprobs(logits, probe["ids"])
            del logits
        except Exception as error:  # noqa: BLE001
            if not tolerate:
                raise
            errors[probe["id"]] = f"{type(error).__name__}: {str(error)[:300]}"
        finally:
            torch.cuda.empty_cache()
        timings[probe["id"]] = round(time.time() - began, 2)
        print(f"[reference:{label}] {probe['id']}: {len(probe['ids'])} tokens in {timings[probe['id']]}s"
              + (f" FAILED {errors[probe['id']]}" if probe["id"] in errors else ""), flush=True)
    return results, timings, errors


def score(model_dir: str, probes_doc: dict, images: dict, variants: tuple[str, ...] = ()) -> dict:
    import torch
    import transformers
    from transformers import AutoModelForImageTextToText, AutoProcessor

    unknown = [name for name in variants if name not in VARIANTS]
    if unknown:
        raise ValueError(f"unknown variants {unknown}; choose from {VARIANTS}")
    processor = AutoProcessor.from_pretrained(model_dir)
    started = time.time()
    model = AutoModelForImageTextToText.from_pretrained(
        model_dir, dtype=torch.bfloat16, device_map="auto", attn_implementation="sdpa"
    )
    model.eval()
    load_seconds = time.time() - started
    print(f"[reference] loaded {model_dir} in {load_seconds:.0f}s", flush=True)
    device = model.get_input_embeddings().weight.device
    modules = attention_modules(model)

    results, timings, _ = score_all(model, processor, probes_doc, images, device, "base")
    doc = {
        "probes": results,
        "env": {"torch": torch.__version__, "transformers": transformers.__version__,
                "model_class": type(model).__name__, "probes_hash": probes_doc["meta"]["hash"],
                "attn_implementation": attn_implementation(model),
                "softmax_scale": modules[0].scaling if modules else None},
        "timing": {"load_seconds": round(load_seconds, 1), "per_probe": timings},
        "variants": {},
    }
    for name in variants:
        entry = doc["variants"][name] = {}
        began = time.time()
        revert = None
        try:
            revert, entry["applied"] = apply_variant(model, name)
            entry["probes"], _, errors = score_all(model, processor, probes_doc, images, device, name, tolerate=True)
            if errors:
                entry["probe_errors"] = errors
        except Exception:  # noqa: BLE001 - an eager pass can run out of memory on the long probe; keep the rest
            entry["error"] = traceback.format_exc()[-4000:]
            print(f"[reference:{name}] failed:\n{entry['error']}", flush=True)
        finally:
            if revert is not None:
                revert()
            torch.cuda.empty_cache()
            entry["seconds"] = round(time.time() - began, 1)
    return doc
