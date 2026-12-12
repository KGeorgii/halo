"""One serving route of the spike, run inside a vLLM container: load, parity probes, variants, weight sync,
throughput.

Every stage saves its result before the next one starts, so a crash still leaves what was measured. vLLM is only
imported inside functions, so the planning helpers here import and test anywhere.
"""

from __future__ import annotations

import json
import math
import os
import re
import time
import traceback
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

from spike_online_rl.routes import ROUTES

PLUGIN_ENTRY_POINT = "mistral4_spike"
MLA_ENV = "SPIKE_MISTRAL4_MLA"
SYNC_SCOPES = ("none", "quick", "standard", "full")
NAMES_PER_UPDATE = 32  # names per update_weights call; a Halo sync chunks by bytes, which only changes the RPC count
# One change at a time, applied in place in every worker after the parity stage and undone before the next one:
# - no_mscale: attention logits without YaRN's mscale² (2.21 for Mistral Small 4), which transformers applies from the
#   config's mscale_all_dim while Mistral's own params.json says `apply_scale: false` and vLLM's Mistral path skips it;
# - torch_rope: vLLM's PyTorch rotary embedding instead of the FlashInfer kernel.
VARIANTS = ("no_mscale", "torch_rope")

_LAYER = re.compile(r"(?:^|\.)layers\.(?P<index>\d+)\.(?P<rest>.+)$")
_ANY_LAYER = re.compile(r"\.layers\.(\d+)\.")
_PER_EXPERT = re.compile(r"^(?P<head>.*experts)\.(?P<expert>\d+)\.(?P<tail>.+)$")
# A decoder layer splits into an attention half and an MLP half. No route fuses a module across the two, so sending
# a whole half always completes every module it touches: vLLM's layerwise reload processes a module once all of its
# tensors have arrived, and materializes a partly sent one from uninitialized memory.
ATTENTION_HALF = ("self_attn.", "input_layernorm.")
# Case labels: a tensor's name within its layer, or `experts.*.<tail>` for per-expert tensors, zeroed together.
QUICK_LAYER_TARGETS = (
    "self_attn.q_b_proj.weight",
    "self_attn.kv_b_proj.weight",
    "mlp.gate.weight",
    "mlp.experts.gate_up_proj",
    "mlp.experts.*.gate_proj.weight",
    "mlp.shared_experts.down_proj.weight",
)
LAST_LAYER_TARGETS = (
    "self_attn.kv_b_proj.weight",
    "mlp.gate.weight",
    "mlp.experts.down_proj",
    "mlp.experts.*.down_proj.weight",
)


# ---------------------------------------------------------------- planning (no vLLM needed)


def language_layer(name: str) -> tuple[int, str] | None:
    """(layer index, name within the layer) for a language-model decoder tensor, whatever the checkpoint's prefix:
    transformers 5 writes model.language_model.layers.N..., the Mistral 3 releases language_model.model.layers.N...,
    and a text-only model model.layers.N...; vLLM's loaders map all of them."""
    if "vision_tower" in name or "multi_modal_projector" in name:
        return None
    match = _LAYER.search(name)
    return (int(match["index"]), match["rest"]) if match else None


def model_order(name: str) -> tuple:
    """Sort key putting hub names in the order a trainer walks the model."""
    if "vision_tower" in name:
        group = 0
    elif "multi_modal_projector" in name:
        group = 1
    elif "embed_tokens" in name:
        group = 2
    elif "lm_head" in name:
        group = 5
    elif language_layer(name) is not None:
        group = 3
    else:
        group = 4
    match = _ANY_LAYER.search(name)
    return group, int(match.group(1)) if match else -1, name


def other_group(name: str) -> str:
    if "vision_tower" in name:
        return "vision_tower"
    if "multi_modal_projector" in name:
        return "projector"
    if "embed_tokens" in name:
        return "embed_tokens"
    if name.startswith("lm_head") or ".lm_head." in name:
        return "lm_head"
    if re.search(r"(^|\.)norm\.weight$", name):
        return "final_norm"
    return name


def pick_target(group: str, members: list[str]) -> str:
    if group == "vision_tower":
        return next((name for name in members if "patch_conv" in name), members[0])
    if group == "projector":
        return next((name for name in members if name.endswith(".weight")), members[0])
    return members[0]


def sync_plan(names: list[str], scope: str = "standard") -> dict:
    """What to send for the weight-sync checks.

    `pattern`: the first and last decoder layers plus every tensor outside the layers, which covers every distinct
    name a full sync sends. `cases`: what to zero per case (one tensor, or one kind across all experts when the
    checkpoint stores experts one by one), with the complete set to send alongside it.
    """
    if scope not in SYNC_SCOPES or scope == "none":
        raise ValueError(f"sync scope {scope!r} has no plan")
    layers: dict[int, list[str]] = defaultdict(list)
    rests: dict[str, str] = {}
    others: dict[str, list[str]] = defaultdict(list)
    for name in sorted(names, key=model_order):
        found = language_layer(name)
        if found:
            layers[found[0]].append(name)
            rests[name] = found[1]
        else:
            others[other_group(name)].append(name)
    if not layers:
        raise ValueError(f"no decoder-layer tensors among the checkpoint's names, e.g. {sorted(names)[:4]}")
    first, last = min(layers), max(layers)

    def half(index: int, name: str) -> list[str]:
        attention = rests[name].startswith(ATTENTION_HALF)
        return [other for other in layers[index] if rests[other].startswith(ATTENTION_HALF) == attention]

    def layer_cases(index: int, wanted: tuple[str, ...] | None = None) -> list[dict]:
        cases: list[dict] = []
        per_expert: dict[str, dict] = {}
        for name in layers[index]:
            expert = _PER_EXPERT.match(rests[name])
            label = f"{expert['head']}.*.{expert['tail']}" if expert else rests[name]
            if wanted is not None and label not in wanted:
                continue
            if expert and label in per_expert:
                per_expert[label]["targets"].append(name)
                continue
            kind = "attention" if rests[name].startswith(ATTENTION_HALF) else "mlp"
            case = {"label": label, "targets": [name], "group": f"layer {index} {kind}", "send": half(index, name)}
            if expert:
                per_expert[label] = case
            cases.append(case)
        return cases

    if scope == "quick":
        cases = layer_cases(first, QUICK_LAYER_TARGETS)
        groups = [group for group in ("embed_tokens", "lm_head", "vision_tower") if group in others]
    else:
        cases = layer_cases(first)
        if last != first:
            cases += layer_cases(last, LAST_LAYER_TARGETS)
        groups = list(others)
    for group in groups:
        members = others[group]
        target = pick_target(group, members)
        cases.append({"label": target, "targets": [target], "group": group, "send": members})

    pattern = layers[first] + (layers[last] if last != first else []) + [n for group in others for n in others[group]]
    return {
        "pattern": sorted(pattern, key=model_order),
        "cases": cases,
        "first_layer": first,
        "last_layer": last,
        "layers": len(layers),
    }


def delta(reference: dict, other: dict) -> dict:
    """Largest and mean |log-prob difference| over the probes both runs scored on identical tokens."""
    diffs: list[float] = []
    for probe_id, ref in reference.items():
        got = other.get(probe_id)
        if got is None or got["ids"] != ref["ids"]:
            return {"max_abs": None, "mean_abs": None, "note": f"{probe_id}: tokens differ between runs"}
        diffs += [abs(a - b) for a, b in zip(ref["logprobs"], got["logprobs"]) if a is not None and b is not None]
    if not diffs:
        return {"max_abs": None, "mean_abs": None, "note": "no scored tokens"}
    return {"max_abs": round(max(diffs), 6), "mean_abs": round(sum(diffs) / len(diffs), 6), "n": len(diffs)}


def sync_probes(probes: list[dict]) -> list[dict]:
    """One image probe (it exercises the vision tower) and one short text probe."""
    image = next((probe for probe in probes if probe["kind"] == "image"), None)
    text = next((probe for probe in probes if probe["kind"] == "text" and probe["id"] != "text-long"), None)
    return [probe for probe in (image, text) if probe is not None]


def strip_bos(text: str, bos: str | None) -> str:
    """vLLM tokenizes a text prompt with special tokens; the rendered template already starts with BOS."""
    return text[len(bos) :] if bos and text.startswith(bos) else text


def yarn_mscale(scale: float, mscale: float) -> float:
    return 1.0 if scale <= 1 else 0.1 * mscale * math.log(scale) + 1.0


def logit_factor(rope_parameters: dict | None) -> float:
    """What no_mscale multiplies the attention logits by: 1 / mscale(factor, mscale_all_dim)², the factor transformers'
    Mistral 4 attention folds into its softmax scale whenever mscale_all_dim is set."""
    rope = rope_parameters or {}
    if (rope.get("rope_type") or rope.get("type") or "default") == "default" or not rope.get("mscale_all_dim"):
        return 1.0
    return 1.0 / yarn_mscale(float(rope.get("factor") or 1.0), float(rope["mscale_all_dim"])) ** 2


# ---------------------------------------------------------------- vLLM side


def build_llm(spec: dict, model_dir: str, *, gpus: int, max_model_len: int, eager: bool):
    os.environ.setdefault("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")  # collective_rpc with our own functions
    if spec["mla"]:
        os.environ[MLA_ENV] = "1"
    else:
        os.environ.pop(MLA_ENV, None)
    plugins = os.environ.get("VLLM_PLUGINS")  # an allowlist, when the image sets one
    if plugins is not None and PLUGIN_ENTRY_POINT not in plugins.split(","):
        os.environ["VLLM_PLUGINS"] = ",".join(part for part in (plugins, PLUGIN_ENTRY_POINT) if part)

    import vllm_mistral4_spike

    vllm_mistral4_spike.register()  # in this process too, before vLLM reads the config

    from vllm import LLM
    from vllm.config import WeightTransferConfig

    kwargs: dict = {
        "model": model_dir,
        "tokenizer": model_dir,
        "tokenizer_mode": "hf",  # never the mistral_common path: the trainer tokenizes with transformers
        "config_format": "hf",
        "load_format": "safetensors",
        "model_impl": spec["model_impl"],
        "dtype": "bfloat16",
        "max_model_len": max_model_len,
        "enforce_eager": eager,
        "enable_prefix_caching": False,  # prompt log-probs of every position, recomputed on every call
        "gpu_memory_utilization": 0.85,
        "max_num_seqs": 64,
        "limit_mm_per_prompt": {"image": 1},
        "moe_backend": "triton",  # as Halo's rollout server runs: other MoE backends repack expert weights on load
        "seed": 0,
        "weight_transfer_config": WeightTransferConfig(backend=vllm_mistral4_spike.ENGINE),
    }
    if spec["parallel"] == "pp":
        kwargs.update(pipeline_parallel_size=gpus, tensor_parallel_size=1)
    else:
        kwargs["tensor_parallel_size"] = gpus
    if spec.get("text_architecture"):
        kwargs["hf_overrides"] = {"text_config": {"architectures": [spec["text_architecture"]]}}
    print("[spike] LLM(" + ", ".join(f"{key}={value!r}" for key, value in kwargs.items()) + ")", flush=True)
    return LLM(**kwargs)


def _describe_worker(worker) -> dict:
    runner = getattr(worker, "model_runner", None)
    model = runner.get_model() if hasattr(runner, "get_model") else getattr(runner, "model", None)
    text = getattr(model, "language_model", None)
    config = getattr(worker, "vllm_config", None) or getattr(runner, "vllm_config", None)
    return {
        "model_class": type(model).__name__,
        "text_class": type(text).__name__ if text is not None else None,
        "use_mla": bool(config.model_config.use_mla) if config is not None else None,
        "parameters": int(sum(p.numel() for p in model.parameters())) if model is not None else None,
    }


def describe(llm) -> list[dict]:
    try:
        return llm.collective_rpc(_describe_worker)
    except Exception as error:  # noqa: BLE001 - only a description
        return [{"error": repr(error)}]


_SAVED: dict[tuple[int, str], list] = {}  # per worker process, by (model, variant): what an applied variant replaced


def _worker_model(worker):
    runner = getattr(worker, "model_runner", None)
    return runner.get_model() if hasattr(runner, "get_model") else getattr(runner, "model", None)


def _apply_variant(worker, name: str, factor: float) -> dict:
    """Runs in every vLLM worker: change one thing in place and keep what it replaced, for _revert_variant."""
    import torch

    model = _worker_model(worker)
    if _SAVED.get((id(model), name)):
        raise RuntimeError(f"variant {name} is already applied in this worker")
    saved = _SAVED[(id(model), name)] = []
    if name == "no_mscale":
        # Scaling the query scales every attention logit, in prefill and in decode alike. vLLM keeps the softmax scale
        # in several places (the layer, its decode impl, a prefill backend cloned into the metadata builder); the
        # query projection is one tensor per layer.
        seen: set[int] = set()
        with torch.no_grad():
            for param_name, param in model.named_parameters():
                # the MLA wrapper holds the same module as the attention layer: scale each tensor once
                if param_name.endswith("q_b_proj.weight") and "vision" not in param_name and id(param) not in seen:
                    seen.add(id(param))
                    saved.append((param, param.detach().clone()))
                    param.mul_(factor)
        return {"tensors": len(saved)}
    if name == "torch_rope":
        for module in model.modules():
            if getattr(module, "use_flashinfer", None) is True:
                saved.append((module, True))
                module.use_flashinfer = False
        return {"modules": len(saved)}
    raise ValueError(f"unknown variant {name!r}")


def _revert_variant(worker, name: str) -> dict:
    import torch

    saved = _SAVED.pop((id(_worker_model(worker)), name), [])
    with torch.no_grad():
        for target, original in saved:
            if name == "no_mscale":
                target.copy_(original)
            else:
                target.use_flashinfer = original
    return {"restored": len(saved)}


def run_variants(llm, probes_doc: dict, images: dict, names: list[str], record: dict) -> None:
    """Score the probes again with one change at a time, and undo it; the report pairs these with the reference's."""
    meta = probes_doc["meta"]
    factor = logit_factor(meta.get("rope_parameters"))
    record.update(factor=factor, names=list(names))
    baseline = score_probes(llm, probes_doc["probes"], meta, images)
    results = record["variants"] = {}
    for name in names:
        entry = results[name] = {}
        began = time.time()
        try:
            if name == "no_mscale" and factor == 1.0:
                entry["skipped"] = "the config sets no mscale, so there is nothing to remove"
                continue
            applied = llm.collective_rpc(_apply_variant, args=(name, factor))
            entry["applied"] = applied[0] if applied else None
            if not any(value for item in applied for value in (item or {}).values()):
                entry["skipped"] = "nothing to change on this route"
            else:
                entry["probes"] = score_probes(llm, probes_doc["probes"], meta, images)
                entry["greedy"] = greedy_ocr(llm, probes_doc, images)
        except Exception:  # noqa: BLE001 - record it and go on to the next variant
            entry["error"] = traceback.format_exc()[-4000:]
        finally:
            if "skipped" not in entry or "applied" in entry:
                try:
                    entry["reverted"] = llm.collective_rpc(_revert_variant, args=(name,))[0]
                except Exception:  # noqa: BLE001
                    entry["revert_error"] = traceback.format_exc()[-2000:]
            entry["seconds"] = round(time.time() - began, 1)
        if "probes" in entry:  # undone means the base scores come back bit for bit, or near it
            entry["restored_max_gap"] = delta(baseline, score_probes(llm, probes_doc["probes"], meta, images)).get(
                "max_abs")
        print(f"[spike] variant {name}: " + json.dumps({key: entry.get(key) for key in (
            "applied", "skipped", "restored_max_gap", "seconds")} | {
            "cer": (entry.get("greedy") or {}).get("cer"), "error": _tail(entry.get("error"))}), flush=True)


def _tail(text: str | None) -> str | None:
    lines = [line for line in (text or "").strip().splitlines() if line.strip()]
    return lines[-1][:200] if lines else None


def prompt_text(text: str, meta: dict) -> str:
    """A rendered turn as vLLM gets it with an image. The template's text starts with BOS; it stays only where vLLM
    adds none itself (bos_check sets keep_bos), so the prompt carries exactly one either way."""
    return text if meta.get("keep_bos") else strip_bos(text, meta.get("bos_token"))


def probe_prompt(probe: dict, meta: dict, images: dict) -> dict:
    if probe["kind"] == "image":  # as text plus image: vLLM expands the image placeholder itself
        return {"prompt": prompt_text(probe["text"], meta), "multi_modal_data": {"image": images[probe["image_id"]]}}
    return {"prompt_token_ids": list(probe["ids"])}


def bos_check(llm, probes_doc: dict, images: dict) -> dict:
    """Does vLLM add BOS to a text-and-image prompt by itself? Run 20261202-165257 had every image probe one token
    short of transformers'. Asks vLLM directly: one OCR prompt without the template's BOS, then, if that came back
    without one, with it, keeping the template's BOS only if vLLM then holds exactly one."""
    from vllm import SamplingParams

    meta = probes_doc["meta"]
    bos = meta.get("bos_token")
    items = probes_doc.get("ocr") or []
    text_probe = next((probe for probe in probes_doc["probes"] if probe["kind"] == "text"), None)
    if not bos or not items or text_probe is None or not text_probe["text"].startswith(bos):
        return {"keep_bos": False, "note": "no BOS in the template, nothing to check"}
    bos_id = text_probe["ids"][0]  # a text probe's ids come from the template's own text, BOS first
    item = items[0]

    def head(text: str) -> list[int]:
        output = llm.generate([{"prompt": text, "multi_modal_data": {"image": images[item["id"]]}}],
                              SamplingParams(max_tokens=1, temperature=0.0), use_tqdm=False)[0]
        return [int(token) for token in output.prompt_token_ids[:3]]

    result: dict = {"bos_id": bos_id, "stripped_head": head(strip_bos(item["prompt"], bos))}
    if result["stripped_head"][:1] == [bos_id]:
        return result | {"keep_bos": False}
    result["kept_head"] = head(item["prompt"])
    exactly_one = result["kept_head"][:1] == [bos_id] and result["kept_head"][1:2] != [bos_id]
    return result | {"keep_bos": exactly_one}


def extract(output) -> dict:
    ids = list(output.prompt_token_ids)
    logprobs: list[float | None] = [None]
    top1: list[int | None] = [None]
    for position, entry in enumerate(output.prompt_logprobs[1:], start=1):
        if not entry:
            logprobs.append(None)
            top1.append(None)
            continue
        chosen = entry.get(ids[position])
        logprobs.append(round(float(chosen.logprob), 6) if chosen is not None else None)
        best = min(entry.items(), key=lambda item: item[1].rank if item[1].rank is not None else 1 << 30)
        top1.append(int(best[0]))
    return {"ids": ids, "logprobs": logprobs, "top1": top1}


def score_probes(llm, probes: list[dict], meta: dict, images: dict) -> dict:
    from vllm import SamplingParams

    params = SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=1)
    outputs = llm.generate([probe_prompt(probe, meta, images) for probe in probes], params, use_tqdm=False)
    return {probe["id"]: extract(output) for probe, output in zip(probes, outputs)}


def run_sync(llm, model_dir: str, probes_doc: dict, images: dict, scope: str, record: dict) -> None:
    """Push checkpoint tensors through vLLM's weight-transfer protocol (start, update..., finish), as Halo does."""
    from vllm.distributed.weight_transfer.base import WeightTransferInitRequest, WeightTransferUpdateRequest

    meta = probes_doc["meta"]
    index = json.loads((Path(model_dir) / "model.safetensors.index.json").read_text())["weight_map"]
    names = sorted(index, key=model_order)
    plan = sync_plan(names, scope)
    probes = sync_probes(probes_doc["probes"])
    record.update(scope=scope, probes=[probe["id"] for probe in probes], checkpoint_tensors=len(names),
                  plan={key: plan[key] for key in ("first_layer", "last_layer", "layers")}
                  | {"pattern": len(plan["pattern"]), "cases": len(plan["cases"])},
                  name_examples=[names[0], next(name for name in names if language_layer(name)), names[-1]])

    llm.init_weight_transfer_engine(WeightTransferInitRequest(init_info={"checkpoint_dir": str(model_dir)}))

    def measure() -> dict:
        return score_probes(llm, probes, meta, images)

    def push(send: list[str], scales: dict[str, float] | None = None) -> None:
        llm.start_weight_update()
        try:
            for start in range(0, len(send), NAMES_PER_UPDATE):
                chunk = send[start : start + NAMES_PER_UPDATE]
                info: dict = {"names": chunk}
                if scales:
                    info["scales"] = {name: value for name, value in scales.items() if name in chunk}
                llm.update_weights(WeightTransferUpdateRequest(update_info=info))
        finally:
            llm.finish_weight_update()

    base = measure()
    record["noise"] = delta(base, measure())  # the same probes twice, no update: the run-to-run floor

    began = time.time()
    push(plan["pattern"])
    record["pattern_reload"] = {"tensors": len(plan["pattern"]), "seconds": round(time.time() - began, 1)} | delta(
        base, measure()
    )
    print(f"[spike] pattern reload: {record['pattern_reload']}", flush=True)

    rounds: list[dict] = []
    record["rounds"] = rounds
    for case in plan["cases"]:
        began = time.time()
        push(case["send"], dict.fromkeys(case["targets"], 0.0))
        landed = delta(base, measure())
        push(case["send"])
        restored = delta(base, measure())
        rounds.append({"target": case["label"], "zeroed": len(case["targets"]), "group": case["group"],
                       "sent": len(case["send"]), "landed": landed, "restored": restored,
                       "seconds": round(time.time() - began, 1)})
        print(f"[spike] zeroed {case['label']} ({case['group']}): moved {landed['max_abs']}, "
              f"restored to {restored['max_abs']}", flush=True)

    if scope == "full":
        began = time.time()
        push(names)
        record["full_reload"] = {"tensors": len(names), "seconds": round(time.time() - began, 1)} | delta(
            base, measure()
        )


def ocr_prompts(probes_doc: dict, images: dict) -> list[dict]:
    meta = probes_doc["meta"]
    return [{"prompt": prompt_text(item["prompt"], meta), "multi_modal_data": {"image": images[item["id"]]}}
            for item in probes_doc["ocr"]]


def greedy_ocr(llm, probes_doc: dict, images: dict, *, max_tokens: int = 512) -> dict:
    """Greedy transcription of every eval crop, scored with the project's own metrics."""
    from vllm import SamplingParams

    from ocr_eval import metrics

    items = probes_doc["ocr"]
    began = time.time()
    outputs = llm.generate(ocr_prompts(probes_doc, images), SamplingParams(temperature=0.0, max_tokens=max_tokens),
                           use_tqdm=False)
    seconds = time.time() - began
    texts = [output.outputs[0].text.strip() for output in outputs]
    summary = metrics.aggregate([(item["lang"], metrics.score_item(item["truth"], text, item["lang"]))
                                 for item, text in zip(items, texts)])
    return {
        "items": len(items),
        "seconds": round(seconds, 1),
        "cer": summary["cer"],
        "mean_item_cer": summary["mean_item_cer"],
        "cer_by_lang": {lang: stats["cer"] for lang, stats in summary["by_lang"].items()},
        "pre1918_letters_kept": summary["by_lang"].get("ru-old", {}).get("kept_rate"),
        "examples": [{"id": item["id"], "truth": item["truth"], "prediction": text}
                     for item, text in list(zip(items, texts))[:4]],
    }


def run_throughput(llm, probes_doc: dict, images: dict, record: dict, *, samples: int = 4,
                   max_tokens: int = 512) -> None:
    """Greedy OCR on every eval crop (a correctness check end to end), then a rollout-shaped sampled batch."""
    from vllm import SamplingParams

    from ocr_eval import metrics

    items = probes_doc["ocr"]
    prompts = ocr_prompts(probes_doc, images)
    record["greedy"] = greedy_ocr(llm, probes_doc, images, max_tokens=max_tokens)

    params = SamplingParams(n=samples, temperature=1.0, top_p=1.0, max_tokens=max_tokens)  # no seed: n distinct draws
    began = time.time()
    sampled = llm.generate(prompts, params, use_tqdm=False)
    seconds = time.time() - began
    completions = [(item, completion) for item, output in zip(items, sampled) for completion in output.outputs]
    tokens = sum(len(completion.token_ids) for _, completion in completions)
    summary = metrics.aggregate([(item["lang"], metrics.score_item(item["truth"], completion.text.strip(),
                                                                   item["lang"])) for item, completion in completions])
    record["sampled"] = {
        "prompts": len(prompts),
        "samples_per_prompt": samples,
        "seconds": round(seconds, 1),
        "generated_tokens": tokens,
        "tokens_per_second": round(tokens / seconds, 1) if seconds else None,
        "cer": summary["cer"],
        "mean_item_cer": summary["mean_item_cer"],
    }


def load_images(eval_path: str) -> dict:
    from ocr_eval.score import load_items, to_pil

    items = load_items(str(eval_path), "test", 0)
    base = Path(eval_path).parent
    return {item["id"]: to_pil(item["image"], base) for item in items}


def versions() -> dict:
    found: dict = {}
    for module in ("vllm", "torch", "transformers"):
        try:
            found[module] = __import__(module).__version__
        except Exception as error:  # noqa: BLE001
            found[module] = f"unavailable: {error!r}"
    found |= {key: os.environ.get(key) for key in ("VLLM_PLUGINS", "PYTHONPATH")}
    return found


def run(route: str, model_dir: str, probes_path, eval_path, out_path, *, gpus: int, sync_scope: str = "standard",
        eager: bool = True, max_model_len: int = 16384, variants: tuple[str, ...] = VARIANTS,
        on_save: Callable[[], None] | None = None) -> dict:
    if route not in ROUTES:
        raise ValueError(f"unknown route {route!r}; choose from {sorted(ROUTES)}")
    if sync_scope not in SYNC_SCOPES:
        raise ValueError(f"unknown sync scope {sync_scope!r}; choose from {SYNC_SCOPES}")
    unknown = [name for name in variants if name not in VARIANTS]
    if unknown:
        raise ValueError(f"unknown variants {unknown}; choose from {VARIANTS}")
    spec = ROUTES[route]
    out = Path(out_path)
    doc: dict = {"route": route, "spec": spec, "stages": {},
                 "settings": {"gpus": gpus, "sync": sync_scope, "eager": eager, "max_model_len": max_model_len,
                              "variants": list(variants)}}

    def save() -> None:
        scratch = out.with_suffix(".partial")
        scratch.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
        scratch.replace(out)
        if on_save is not None:
            try:
                on_save()
            except Exception as error:  # noqa: BLE001 - the file is written; the commit retries at the next stage
                print(f"[spike] could not commit the Volume: {error!r}", flush=True)

    def stage(name: str, body: Callable[[dict], None]) -> bool:
        began, record = time.time(), {}
        print(f"[spike] {route}: {name}", flush=True)
        try:
            body(record)
            record["ok"] = True
        except Exception:  # noqa: BLE001 - keep going: the next stages may still say something
            record["ok"] = False
            record["error"] = traceback.format_exc()[-6000:]
            print(f"[spike] {route}: {name} failed\n{record['error']}", flush=True)
        record["seconds"] = round(time.time() - began, 1)
        doc["stages"][name] = record
        save()
        return record["ok"]

    probes_doc = json.loads(Path(probes_path).read_text(encoding="utf-8"))
    images = load_images(eval_path)
    doc["env"] = versions()
    save()

    held: dict = {}

    def load(record: dict) -> None:
        held["llm"] = build_llm(spec, model_dir, gpus=gpus, max_model_len=max_model_len, eager=eager)
        record["workers"] = describe(held["llm"])

    if not stage("load", load):
        return doc
    llm = held["llm"]
    def parity(record: dict) -> None:
        try:
            record["bos"] = bos_check(llm, probes_doc, images)
        except Exception:  # noqa: BLE001 - fall back to the old prompts, and say so in the report
            record["bos"] = {"keep_bos": False, "error": traceback.format_exc()[-2000:]}
        probes_doc["meta"]["keep_bos"] = record["bos"]["keep_bos"]  # every later stage builds prompts from this
        record["probes"] = score_probes(llm, probes_doc["probes"], probes_doc["meta"], images)

    stage("parity", parity)
    if variants:  # before the sync stage, which rewrites weights: each variant is undone exactly, and checked
        stage("variants", lambda record: run_variants(llm, probes_doc, images, list(variants), record))
    if sync_scope != "none":
        stage("sync", lambda record: run_sync(llm, model_dir, probes_doc, images, sync_scope, record))
    stage("throughput", lambda record: run_throughput(llm, probes_doc, images, record))
    return doc


def main(argv: list[str] | None = None) -> int:
    """python -m spike_online_rl.vllm_runner <route> <model_dir> <probes.json> <eval.jsonl> <out.json> --gpus N"""
    import argparse

    parser = argparse.ArgumentParser(description="Run one serving route of the online-RL spike inside vLLM.")
    parser.add_argument("route", choices=sorted(ROUTES))
    parser.add_argument("model_dir")
    parser.add_argument("probes")
    parser.add_argument("eval_data")
    parser.add_argument("out")
    parser.add_argument("--gpus", type=int, required=True)
    parser.add_argument("--sync", choices=SYNC_SCOPES, default="standard")
    parser.add_argument("--eager", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max-model-len", type=int, default=16384)
    parser.add_argument("--variants", default=",".join(VARIANTS),
                        help=f"comma-separated, from {', '.join(VARIANTS)}; empty for none")
    args = parser.parse_args(argv)
    variants = tuple(name.strip() for name in args.variants.split(",") if name.strip())
    run(args.route, args.model_dir, args.probes, args.eval_data, args.out, gpus=args.gpus, sync_scope=args.sync,
        eager=args.eager, max_model_len=args.max_model_len, variants=variants)
    return 0


if __name__ == "__main__":  # vLLM's spawned workers import this module as __mp_main__ and skip this
    raise SystemExit(main())
