"""Compare each vLLM route's per-token log-probabilities with the transformers reference, and judge the route.

Pure Python and numpy, so it runs in the small compare job or locally on files pulled from the Volume:
    modal volume get halo-runs spike/runs/<run> ./spike-run
    python -m spike_online_rl.parity ./spike-run transformers,adapter
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

# Bars. Answer tokens are what RL scores. Halo measured vLLM against its trainer at 0.028-0.038 nats mean |log-ratio|
# on the sampled tokens of MoE models (gpt-oss-20b, Qwen3.6-35B-A3B, GLM-4.7-Flash; its async-GRPO objective docs).
MEAN_PASS, MEAN_WARN = 0.04, 0.08
# Where transformers gives the true token p >= 0.9, bf16 noise cannot move a correct second stack to another token.
# Judged there, the comparison does not depend on whether the model itself is right, which it often is not: on the
# long probe both stacks copy its repeated text only about half the time (run 20261202-165257).
SURE = math.log(0.9)
SURE_PASS, SURE_WARN = 0.97, 0.90
# Where a probe repeats itself, a working model copies with near certainty. Below this own accuracy, a side "does not
# copy"; if only vLLM falls below, that is a vLLM problem.
COPY_OK = 0.90
LONG_PROBE = "text-long"
PROFILE_BIN = 1024  # copy accuracy along the long probe, per 1024 positions
# Where nothing can be copied, MoE stacks in bf16 differ a lot without any bug: bf16 round-off flips near-tie expert
# choices and the flips compound through the layers. Halo measured 0.3-0.7 nats mean |gap| between the bf16 and fp32
# forwards of the same transformers code on low-probability text. Those gaps are reported, not judged.
HALO_MOE_NOISE = "Halo measured 0.3-0.7 nats between bf16 and fp32 runs of the same MoE code on such text"
COPY_CONTEXT = 8  # a position is a repeat when its 8 preceding tokens and the token itself appeared earlier
STEP_RATIO, STEP_SLACK = 1.5, 0.01  # past the step, the mean gap may grow by 1.5x or 0.01 nats, whichever is larger
LANDED_MIN = 0.05  # zeroing a weight has to move some probe log-prob by at least this much
RESTORED_MAX = 0.02  # resending the original has to bring every log-prob back within this, or 3x the run's noise
BASE = "base"


def common_tail(a: list[int], b: list[int]) -> int:
    count = 0
    while count < min(len(a), len(b)) and a[-1 - count] == b[-1 - count]:
        count += 1
    return count


def align(ref: dict, got: dict, score_start: int) -> tuple[list[tuple[int, int]], bool]:
    """(reference position, route position) pairs to compare, and whether the token ids matched exactly.

    Image probes reach vLLM as text plus image and vLLM expands the image itself, so their ids can differ around the
    image; then only the common tail (the text after the image) is compared.
    """
    ref_ids, got_ids = ref["ids"], got["ids"]
    first = max(1, score_start)
    if ref_ids == got_ids:
        return [(t, t) for t in range(first, len(ref_ids))], True
    tail = common_tail(ref_ids, got_ids)
    ref_start, got_start = len(ref_ids) - tail, len(got_ids) - tail
    return [(ref_start + i, got_start + i) for i in range(tail) if ref_start + i >= first], False


def repeat_positions(ids: list[int], n: int = COPY_CONTEXT) -> tuple[set[int], set[int]]:
    """(repeats, novel): positions any working model copies, and positions nothing earlier gives away.

    A repeat: the n tokens before t and the token at t appeared together earlier in the same sequence. Novel: the n
    tokens before t never appeared earlier. The long probe cycles through the eval transcriptions about fifteen times,
    so most of it is repeats.
    """
    contexts: set[tuple[int, ...]] = set()
    grams: set[tuple[int, ...]] = set()
    repeats, novel = set(), set()
    for t in range(n, len(ids)):
        context = tuple(ids[t - n:t])
        gram = (*context, ids[t])
        if gram in grams:
            repeats.add(t)
        if context not in contexts:
            novel.add(t)
        contexts.add(context)
        grams.add(gram)
    return repeats, novel


def scored_from(doc_ids: list[int], probe: dict, special: set[int]) -> int:
    """First scored position of one side's own ids: after its image block on an image probe (vLLM may expand the
    image to a different number of tokens than transformers did), else the probe's score_start."""
    if probe["kind"] == "image" and special:
        marks = [index for index, token in enumerate(doc_ids) if token in special]
        if marks:
            return marks[-1] + 1
    return max(1, probe["score_start"])


def own_classes(doc: dict, probe: dict, special: set[int]) -> tuple[set[int], set[int]]:
    """Repeat and novel positions of one side's own ids, scored part only."""
    first = scored_from(doc["ids"], probe, special)
    repeats, novel = repeat_positions(doc["ids"])
    return {t for t in repeats if t >= first}, {t for t in novel if t >= first}


def answer_positions(doc_ids: list[int], probe: dict) -> range:
    """The answer is a suffix of the turn, so on ids that differ before it (an expanded image) it is the same tail."""
    length = len(probe["ids"]) - probe["answer_start"]
    return range(max(1, len(doc_ids) - length), len(doc_ids))


def stats(delta: np.ndarray, agree: np.ndarray) -> dict:
    if delta.size == 0:
        return {"n": 0}
    gap = np.abs(delta)
    return {
        "n": int(gap.size),
        "mean_abs": float(gap.mean()),
        "mean_signed": float(delta.mean()),
        "p50": float(np.percentile(gap, 50)),
        "p99": float(np.percentile(gap, 99)),
        "max": float(gap.max()),
        "frac_gt_0.1": float((gap > 0.1).mean()),
        "frac_gt_0.5": float((gap > 0.5).mean()),
        "top1_agree": float(agree.mean()) if agree.size else None,
    }


def side_arrays(doc: dict, positions) -> tuple[np.ndarray, np.ndarray]:
    """(top-1 right, log-prob of the true token) over the given positions of one side's own scoring."""
    ids, logprobs, top1 = doc["ids"], doc["logprobs"], doc["top1"]
    keep = [t for t in sorted(positions) if 0 < t < len(ids) and logprobs[t] is not None and top1[t] is not None]
    return (np.asarray([top1[t] == ids[t] for t in keep], bool), np.asarray([logprobs[t] for t in keep], float))


def self_stats(right: np.ndarray, logprob: np.ndarray) -> dict:
    if logprob.size == 0:
        return {"n": 0}
    return {"n": int(logprob.size), "top1_right": float(right.mean()), "mean_logprob": float(logprob.mean()),
            "confident": float((logprob > -0.1).mean())}


def compare_probe(ref: dict, got: dict, probe: dict, special: set[int] = frozenset()) -> tuple[dict, dict]:
    """Per-probe summary, and the per-position arrays the pooled numbers are built from."""
    pairs, exact = align(ref, got, probe["score_start"])
    repeats, novel = repeat_positions(ref["ids"])
    deltas, agree, positions, ref_values, got_values = [], [], [], [], []
    for ref_index, got_index in pairs:
        a, b = ref["logprobs"][ref_index], got["logprobs"][got_index]
        if a is None or b is None:
            continue
        deltas.append(b - a)
        agree.append(ref["top1"][ref_index] is not None and ref["top1"][ref_index] == got["top1"][got_index])
        positions.append(ref_index)
        ref_values.append(a)
        got_values.append(b)
    delta, matches, where = np.asarray(deltas, float), np.asarray(agree, bool), np.asarray(positions, int)
    masks = {
        "answer": where >= probe["answer_start"],
        "repeat": np.isin(where, sorted(repeats)) if where.size else np.zeros(0, bool),
        "novel": np.isin(where, sorted(novel)) if where.size else np.zeros(0, bool),
        "sure": np.asarray(ref_values, float) >= SURE,
        "got_sure": np.asarray(got_values, float) >= SURE,
    }
    sides = {}
    for side, doc in (("transformers", ref), ("vllm", got)):
        own_repeats, own_novel = own_classes(doc, probe, special)
        sides[side] = {"repeat": side_arrays(doc, own_repeats), "novel": side_arrays(doc, own_novel),
                       "answer": side_arrays(doc, answer_positions(doc["ids"], probe))}
    result = {
        "ids_match": exact,
        "first_difference": None if exact else first_difference(ref["ids"], got["ids"]),
        "tokens": len(ref["ids"]),
        "route_tokens": len(got["ids"]),
        "compared": int(where.size),
        "all": stats(delta, matches),
        **{name: stats(delta[mask], matches[mask]) for name, mask in masks.items()},
        "self": {side: {name: self_stats(*arrays) for name, arrays in parts.items()} for side, parts in sides.items()},
    }
    return result, {"delta": delta, "agree": matches, "where": where, "masks": masks, "sides": sides}


def first_difference(a: list[int], b: list[int]) -> dict:
    """Where two token sequences part, and the tokens there: a missing BOS shows as a difference at 0."""
    for index, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return {"index": index, "transformers": x, "vllm": y}
    index = min(len(a), len(b))
    return {"index": index, "transformers": a[index] if len(a) > index else None,
            "vllm": b[index] if len(b) > index else None}


def copy_profile(doc: dict, probe: dict, special: set[int], width: int = PROFILE_BIN) -> list[dict]:
    """One side's own top-1 accuracy on repeats, per position bin: where along the probe copying holds or breaks."""
    repeats, _ = own_classes(doc, probe, special)
    bins: dict[int, list[bool]] = {}
    for t in sorted(repeats):
        if doc["logprobs"][t] is None or doc["top1"][t] is None:
            continue
        bins.setdefault(t // width, []).append(doc["top1"][t] == doc["ids"][t])
    return [{"start": index * width, "n": len(rights), "right": sum(rights) / len(rights)}
            for index, rights in sorted(bins.items())]


def pool(per_probe_arrays: list[dict]) -> dict:
    """Pooled stats over every probe: the gaps by position class, and each side's own accuracy."""
    def cat(parts):
        return np.concatenate(parts) if parts else np.array([])

    pooled = {"all": stats(cat([a["delta"] for a in per_probe_arrays]), cat([a["agree"] for a in per_probe_arrays]))}
    for name in ("answer", "repeat", "novel", "sure", "got_sure"):
        pooled[name] = stats(cat([a["delta"][a["masks"][name]] for a in per_probe_arrays]),
                             cat([a["agree"][a["masks"][name]] for a in per_probe_arrays]))
    turns = [a for a in per_probe_arrays if a.get("probe", {}).get("id") != LONG_PROBE]
    pooled["answer_turns"] = stats(cat([a["delta"][a["masks"]["answer"]] for a in turns]),
                                   cat([a["agree"][a["masks"]["answer"]] for a in turns]))
    pooled["self"] = {
        side: {name: self_stats(cat([a["sides"][side][name][0] for a in per_probe_arrays]).astype(bool),
                                cat([a["sides"][side][name][1] for a in per_probe_arrays]))
               for name in ("repeat", "novel", "answer")}
        for side in ("transformers", "vllm")
    }
    return pooled


def score_set(reference_probes: dict, route_probes: dict, probes_doc: dict) -> tuple[dict, dict]:
    """Compare one set of route log-probs with one set of reference log-probs, probe by probe and pooled."""
    per_probe, arrays = {}, []
    special = set(probes_doc["meta"].get("image_token_ids") or [])
    for probe in probes_doc["probes"]:
        ref, got = reference_probes.get(probe["id"]), route_probes.get(probe["id"])
        if ref is None or got is None:
            per_probe[probe["id"]] = {"missing": True}
            continue
        summary, probe_arrays = compare_probe(ref, got, probe, special)
        per_probe[probe["id"]] = summary
        arrays.append(probe_arrays | {"probe": probe})
    return per_probe, {"pooled": pool(arrays), "arrays": arrays}


def ocr_answer_stats(probes: dict, probes_doc: dict) -> dict:
    """Mean log-prob each side gives the true transcription, split by probe kind: how well that forward reads."""
    out = {}
    for kind in ("image", "text"):
        values = []
        for probe in probes_doc["probes"]:
            doc = probes.get(probe["id"])
            if doc is None or probe["kind"] != kind or probe["id"] == LONG_PROBE:
                continue
            values += [doc["logprobs"][t] for t in answer_positions(doc["ids"], probe)
                       if doc["logprobs"][t] is not None]
        out[kind] = {"n": len(values), "mean_logprob": float(np.mean(values)) if values else None}
    return out


def _status(value: float | None, good: float, bad: float, higher_is_better: bool = False) -> str:
    if value is None:
        return "FAIL"
    if higher_is_better:
        return "PASS" if value >= good else "WARN" if value >= bad else "FAIL"
    return "PASS" if value <= good else "WARN" if value <= bad else "FAIL"


def compare_route(reference: dict, route_doc: dict, probes_doc: dict) -> dict:
    stages = route_doc.get("stages", {})
    result: dict = {"route": route_doc.get("route"), "about": route_doc.get("spec", {}).get("about"),
                    "settings": route_doc.get("settings"), "env": route_doc.get("env"), "checks": []}
    checks = result["checks"]
    load = stages.get("load", {})
    workers = load.get("workers") or [{}]
    detail = ", ".join(f"{key}={workers[0].get(key)}" for key in ("model_class", "text_class", "use_mla")
                       if key in workers[0])
    checks.append({"check": "loads the Halo-format checkpoint", "status": "PASS" if load.get("ok") else "FAIL",
                   "detail": (detail + f", {load.get('seconds')}s") if load.get("ok") else _last_line(load)})
    if not load.get("ok"):
        result["errors"] = {"load": load.get("error")}
        return _verdict(result)

    parity = stages.get("parity", {})
    if parity.get("ok"):
        per_probe, scored = score_set(reference["probes"], parity["probes"], probes_doc)
        pooled = scored["pooled"]
        _step_split(per_probe, scored["arrays"], probes_doc)
        result["probes"], result["pooled"] = per_probe, pooled
        result["overall"], result["answers"] = pooled["all"], pooled["answer_turns"]
        result["profile"] = _long_profiles({"transformers": reference["probes"], "vLLM": parity["probes"]},
                                           probes_doc)
        if parity.get("bos"):
            result["bos"] = parity["bos"]
        _parity_checks(checks, pooled, per_probe, probes_doc, parity.get("bos"))
    else:
        checks.append({"check": "parity probes", "status": "FAIL", "detail": _last_line(parity)})

    variants = _variant_tables(reference, route_doc, probes_doc)
    if variants:
        result["variants"] = variants

    sync = stages.get("sync")
    if sync is not None:
        result["sync"] = _judge_sync(sync, checks)
    throughput = stages.get("throughput", {})
    if throughput.get("ok"):
        greedy, sampled = throughput.get("greedy", {}), throughput.get("sampled", {})
        result["throughput"] = throughput
        checks.append({"check": "rollout speed and OCR sanity (eager mode is a lower bound)", "status": "INFO",
                       "detail": f"{sampled.get('tokens_per_second')} tok/s sampling {sampled.get('prompts')}x"
                                 f"{sampled.get('samples_per_prompt')}; greedy CER {_pct(greedy.get('cer'))}"
                                 f" (ru-old letters kept {_pct(greedy.get('pre1918_letters_kept'))})"})
    else:
        checks.append({"check": "rollout speed and OCR sanity", "status": "WARN", "detail": _last_line(throughput)})
    result["errors"] = {name: stage.get("error") for name, stage in stages.items() if stage.get("error")}
    return _verdict(result)


def _long_profiles(sets: dict[str, dict], probes_doc: dict) -> dict[str, list[dict]]:
    probe = next((p for p in probes_doc["probes"] if p["id"] == LONG_PROBE), None)
    special = set(probes_doc["meta"].get("image_token_ids") or [])
    if probe is None:
        return {}
    return {label: copy_profile(probes[LONG_PROBE], probe, special) for label, probes in sets.items()
            if probes and probes.get(LONG_PROBE)}


def _step_split(per_probe: dict, arrays: list[dict], probes_doc: dict) -> None:
    step = int(probes_doc["meta"].get("scale_step") or 8192)
    for probe_arrays in arrays:
        if probe_arrays["probe"]["id"] != LONG_PROBE:
            continue
        before = probe_arrays["where"] < step
        delta, agree = probe_arrays["delta"], probe_arrays["agree"]
        summary = per_probe[LONG_PROBE]
        summary["before_step"] = stats(delta[before], agree[before])
        summary["after_step"] = stats(delta[~before], agree[~before])


def _parity_checks(checks: list[dict], pooled: dict, per_probe: dict, probes_doc: dict,
                   bos: dict | None = None) -> None:
    sure, got_sure, turns = pooled["sure"], pooled["got_sure"], pooled["answer_turns"]
    checks.append({
        "check": "same top-1 token as transformers where transformers is sure (p >= 0.9 on the true token)",
        "status": _status(sure.get("top1_agree"), SURE_PASS, SURE_WARN, higher_is_better=True),
        "detail": (f"{_pct(sure.get('top1_agree'))} of {sure.get('n', 0)} positions, mean |gap| "
                   f"{_num(sure.get('mean_abs'))}; where vLLM is sure: {_pct(got_sure.get('top1_agree'))} of "
                   f"{got_sure.get('n', 0)}"),
    })
    checks.append({"check": "mean |log-prob gap| on the answers of the OCR and text turns (what RL scores)",
                   "status": _status(turns.get("mean_abs"), MEAN_PASS, MEAN_WARN), "detail": _gap_detail(turns)})
    long_answer = per_probe.get(LONG_PROBE, {}).get("answer", {})
    if long_answer.get("n"):
        checks.append({"check": "the long probe's answer (a fixed word after a 10k-token copy request; not judged)",
                       "status": "INFO", "detail": _gap_detail(long_answer)})

    theirs, mine = pooled["self"]["transformers"]["repeat"], pooled["self"]["vllm"]["repeat"]
    tf_right, vllm_right = theirs.get("top1_right"), mine.get("top1_right")
    if tf_right is None or vllm_right is None:
        status, note = "INFO", " No repeats to judge."
    elif tf_right >= COPY_OK and vllm_right >= COPY_OK:
        status, note = "PASS", ""
    elif tf_right >= COPY_OK:
        status, note = "FAIL", " vLLM fails to copy where transformers copies: a vLLM problem."
    elif vllm_right >= COPY_OK:
        status, note = "WARN", " transformers fails to copy where vLLM copies: a problem on the trainer side."
    else:
        status, note = "WARN", (" Neither stack copies, so it is the model as both run it, not a vLLM difference; "
                                "the copy profile below shows where it breaks, the variants what changes it.")
    checks.append({
        "check": "the model copies where a probe repeats itself (a working model does, near 100%)",
        "status": status,
        "detail": (f"own top-1 is the true token on {theirs.get('n', 0)} repeat positions: transformers "
                   f"{_pct(tf_right)}, vLLM {_pct(vllm_right)} (mean log-prob {_num(theirs.get('mean_logprob'))} vs "
                   f"{_num(mine.get('mean_logprob'))}); same top-1 on {_pct(pooled['repeat'].get('top1_agree'))}."
                   + note),
    })
    novel, overall = pooled["novel"], pooled["all"]
    checks.append({"check": "mean |log-prob gap| where nothing can be copied", "status": "INFO",
                   "detail": f"{_gap_detail(novel)}; top-1 agree {_pct(novel.get('top1_agree'))}. {HALO_MOE_NOISE}"})
    checks.append({"check": "mean |log-prob gap|, all scored tokens", "status": "INFO",
                   "detail": f"{_gap_detail(overall)}; top-1 agree {_pct(overall.get('top1_agree'))}"})
    step = int(probes_doc["meta"].get("scale_step") or 8192)
    long = per_probe.get(LONG_PROBE, {})
    before, after = long.get("before_step", {}), long.get("after_step", {})
    if before.get("n") and after.get("n"):
        bar = max(STEP_RATIO * before["mean_abs"], before["mean_abs"] + STEP_SLACK)
        status = "PASS" if after["mean_abs"] <= bar else "FAIL" if after["mean_abs"] > MEAN_WARN else "WARN"
        checks.append({"check": f"no extra gap past the llama-4 scale step (position {step})", "status": status,
                       "detail": f"mean {before['mean_abs']:.4f} before, {after['mean_abs']:.4f} after "
                                 f"({after['n']} tokens after)"})
    else:
        checks.append({"check": f"no extra gap past the llama-4 scale step (position {step})", "status": "WARN",
                       "detail": "the long probe did not reach past the step"})
    if bos:
        checks.append({"check": "BOS on text-and-image prompts", "status": "INFO" if bos.get("keep_bos") or
                       (bos.get("stripped_head") or [None])[0] == bos.get("bos_id") or bos.get("note") else "WARN",
                       "detail": _bos_detail(bos)})
    special = set(probes_doc["meta"].get("image_token_ids") or [])
    mismatched = {pid: summary for pid, summary in per_probe.items() if summary.get("ids_match") is False}
    if mismatched:
        parts = []
        for pid, summary in mismatched.items():
            diff = summary.get("first_difference") or {}
            parts.append(f"{pid}: {summary['tokens']} vs {summary['route_tokens']} tokens, first difference at "
                         f"{diff.get('index')} (transformers {diff.get('transformers')}, vLLM {diff.get('vllm')})")
        checks.append({"check": "vLLM tokenized the image probes like transformers", "status": "WARN",
                       "detail": f"ids differ: {'; '.join(parts)}; image tokens {sorted(special)}. Compared on the "
                                 f"common tail only"})


def _bos_detail(bos: dict) -> str:
    if bos.get("error"):
        return f"the check failed, so prompts went in as before: {_first_line(bos['error'])}"
    if bos.get("note"):
        return bos["note"]
    if bos.get("keep_bos"):
        return (f"vLLM adds no BOS to a text-and-image prompt, so the template's stays (prompt starts "
                f"{bos.get('kept_head')})")
    if (bos.get("stripped_head") or [None])[0] == bos.get("bos_id"):
        return "vLLM adds BOS itself, so the template's is stripped"
    return (f"no way to get exactly one BOS (without the template's: {bos.get('stripped_head')}, with it: "
            f"{bos.get('kept_head')}); prompts went in as before")


def _variant_tables(reference: dict, route_doc: dict, probes_doc: dict) -> dict | None:
    """Both sides re-scored with one change each: which pairing agrees, and which forward reads best."""
    route_sets = {BASE: (route_doc.get("stages", {}).get("parity") or {}).get("probes")}
    stage = route_doc.get("stages", {}).get("variants") or {}
    for name, entry in (stage.get("variants") or {}).items():
        if entry.get("probes"):
            route_sets[name] = entry["probes"]
    ref_sets = {BASE: reference.get("probes")}
    for name, entry in (reference.get("variants") or {}).items():
        if entry.get("probes"):
            ref_sets[name] = entry["probes"]
    route_sets = {k: v for k, v in route_sets.items() if v}
    ref_sets = {k: v for k, v in ref_sets.items() if v}
    if len(route_sets) < 2 and len(ref_sets) < 2:
        return None
    pairs = {}
    for route_name, route_probes in route_sets.items():
        for ref_name, ref_probes in ref_sets.items():
            pooled = score_set(ref_probes, route_probes, probes_doc)[1]["pooled"]
            pairs[f"{route_name}|{ref_name}"] = {
                name: _brief(pooled[name]) for name in ("all", "sure", "repeat", "answer_turns", "novel")
            }
    forwards = {}
    special = set(probes_doc["meta"].get("image_token_ids") or [])
    for side, sets in (("vllm", route_sets), ("transformers", ref_sets)):
        for name, probes in sets.items():
            row = {"answers": ocr_answer_stats(probes, probes_doc),
                   "profile": _long_profiles({"x": probes}, probes_doc).get("x", [])}
            arrays = {"repeat": ([], []), "novel": ([], [])}
            for probe in probes_doc["probes"]:
                doc = probes.get(probe["id"])
                if doc is None:
                    continue
                repeats, novel = own_classes(doc, probe, special)
                for label, positions in (("repeat", repeats), ("novel", novel)):
                    right, logprob = side_arrays(doc, positions)
                    arrays[label][0].append(right)
                    arrays[label][1].append(logprob)
            for label, (rights, logprobs) in arrays.items():
                row[label] = self_stats(np.concatenate(rights) if rights else np.array([], bool),
                                        np.concatenate(logprobs) if logprobs else np.array([]))
            forwards[f"{side}|{name}"] = row
    for name, entry in (stage.get("variants") or {}).items():
        key = f"vllm|{name}"
        info = {k: entry[k] for k in ("applied", "greedy", "restored_max_gap", "skipped", "error")
                if entry.get(k) is not None}
        forwards.setdefault(key, {}).update(info)
    for name, entry in (reference.get("variants") or {}).items():
        key = f"transformers|{name}"
        info = {k: entry[k] for k in ("applied", "skipped", "error", "probe_errors") if entry.get(k) is not None}
        forwards.setdefault(key, {}).update(info)
    base_greedy = ((route_doc.get("stages", {}).get("throughput") or {}).get("greedy") or {})
    if base_greedy and "vllm|base" in forwards:
        forwards["vllm|base"]["greedy"] = {"cer": base_greedy.get("cer"),
                                           "pre1918_letters_kept": base_greedy.get("pre1918_letters_kept")}
    def order(key: str) -> tuple:
        side, name = key.split("|", 1)
        return (side != "vllm", name != BASE, name)

    return {"route": sorted(route_sets, key=lambda n: (n != BASE, n)),
            "reference": sorted(ref_sets, key=lambda n: (n != BASE, n)), "pairs": pairs,
            "forwards": {key: forwards[key] for key in sorted(forwards, key=order)}, "factor": stage.get("factor")}


def _brief(summary: dict) -> dict:
    return {key: summary.get(key) for key in ("n", "mean_abs", "top1_agree")}


def _judge_sync(sync: dict, checks: list[dict]) -> dict:
    noise = (sync.get("noise") or {}).get("max_abs") or 0.0
    bar = max(RESTORED_MAX, 3 * noise)
    pattern = sync.get("pattern_reload") or {}
    gap = pattern.get("max_abs")
    checks.append({
        "check": "weight sync: one of every tensor name loads and changes nothing",
        "status": "PASS" if gap is not None and gap <= bar else "FAIL",
        "detail": (f"{pattern.get('tensors')} tensors, max gap {gap} (bar {bar:.3f}), {pattern.get('seconds')}s"
                   if pattern else _last_line(sync)),
    })
    rounds = sync.get("rounds") or []
    silent = [r["target"] for r in rounds if (r["landed"].get("max_abs") or 0.0) < LANDED_MIN]
    sticky = [r["target"] for r in rounds if r["restored"].get("max_abs") is None or r["restored"]["max_abs"] > bar]
    planned = (sync.get("plan") or {}).get("cases")
    complete = planned is None or len(rounds) == planned
    checks.append({
        "check": "weight sync: zeroing each tensor kind changes the output (no silent drops)",
        "status": "PASS" if rounds and not silent and complete else "FAIL",
        "detail": (f"{len(rounds)}/{planned} cases" + (f"; ignored: {silent}" if silent else "")
                   + ("" if complete else f"; stopped early: {_last_line(sync)}")),
    })
    restored = f"{len(rounds) - len(sticky)}/{len(rounds)} restored"
    checks.append({
        "check": "weight sync: resending the original restores the output",
        "status": "PASS" if rounds and not sticky and complete else "FAIL",
        "detail": restored + (f"; not restored: {sticky}" if sticky else ""),
    })
    if sync.get("full_reload"):
        full = sync["full_reload"]
        gap = full.get("max_abs")
        checks.append({"check": "weight sync: full checkpoint reload",
                       "status": "PASS" if gap is not None and gap <= bar else "FAIL",
                       "detail": f"{full.get('tensors')} tensors in {full.get('seconds')}s, max gap {gap}"})
    return {"noise": noise, "bar": bar, "silent": silent, "sticky": sticky, "rounds": len(rounds)}


def _verdict(result: dict) -> dict:
    statuses = {check["status"] for check in result["checks"]}
    result["verdict"] = "NO-GO" if "FAIL" in statuses else "GO, with warnings" if "WARN" in statuses else "GO"
    return result


def _gap_detail(summary: dict) -> str:
    if not summary.get("n"):
        return "no tokens compared"
    return (f"{summary['mean_abs']:.4f} nats (p99 {summary['p99']:.3f}, max {summary['max']:.2f}, "
            f">0.1: {_pct(summary['frac_gt_0.1'])}) over {summary['n']} tokens")


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{100 * value:.1f}%"


def _num(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def _last_line(stage: dict) -> str:
    error = (stage or {}).get("error")
    if not error:
        return "did not run" if not stage else "no result"
    lines = [line for line in error.strip().splitlines() if line.strip()]
    return lines[-1][:300] if lines else "error"


def render_report(run: str, results: dict[str, dict], probes_doc: dict, reference: dict) -> str:
    meta = probes_doc["meta"]
    lines = [
        f"# Online-RL serving spike: run {run}",
        "",
        f"Reference: transformers {reference.get('env', {}).get('transformers')} "
        f"({reference.get('env', {}).get('model_class')}). Probes: {len(probes_doc['probes'])} "
        f"(hash {meta.get('hash')}); llama-4 scale step at position {meta.get('scale_step')}.",
        "",
        "| route | verdict | loads | same top-1 where tf is sure | answer gap | copies repeats (tf / vLLM) | sync "
        "| tok/s | greedy CER |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for route, result in results.items():
        if "checks" not in result:
            lines.append(f"| {route} | {result.get('verdict', 'NO RESULT')} | | | | | | | |")
            continue
        pooled = result.get("pooled", {})
        sync = result.get("sync")
        sync_cell = "not run" if sync is None else ("ok" if not (sync["silent"] or sync["sticky"]) else
                                                    f"{len(sync['silent'])} ignored, {len(sync['sticky'])} stuck")
        throughput = result.get("throughput", {})
        loads = result["checks"][0]["status"]
        own = pooled.get("self", {})
        lines.append(
            f"| {route} | **{result['verdict']}** | {loads} | {_pct(pooled.get('sure', {}).get('top1_agree'))} | "
            f"{_num(pooled.get('answer_turns', {}).get('mean_abs'))} | "
            f"{_pct(own.get('transformers', {}).get('repeat', {}).get('top1_right'))} / "
            f"{_pct(own.get('vllm', {}).get('repeat', {}).get('top1_right'))} | "
            f"{sync_cell} | {throughput.get('sampled', {}).get('tokens_per_second', 'n/a')} | "
            f"{_pct(throughput.get('greedy', {}).get('cer'))} |"
        )
    for route, result in results.items():
        lines += ["", f"## {route}: {result.get('verdict', 'NO RESULT')}", ""]
        if result.get("about"):
            lines += [result["about"], ""]
        for check in result.get("checks", []):
            lines.append(f"- **{check['status']}** {check['check']}: {check['detail']}")
        if result.get("probes"):
            lines += _probe_table(result["probes"])
        if result.get("profile"):
            lines += ["", f"Copying along the long probe: each side's own top-1 is the true token, on repeat "
                          f"positions, per {PROFILE_BIN} positions.", ""] + _profile_table(result["profile"])
        if result.get("variants"):
            lines += _variant_lines(result["variants"])
        for name, error in (result.get("errors") or {}).items():
            tail = "\n".join(error.strip().splitlines()[-12:])
            lines += ["", f"<details><summary>{name} error</summary>", "", "```", tail, "```", "</details>"]
    lines += ["", f"Bars: same top-1 where transformers is sure (p >= 0.9) pass >= {SURE_PASS:.0%}, warn >= "
              f"{SURE_WARN:.0%}; answer gap of the OCR and text turns pass <= {MEAN_PASS} nats, warn <= {MEAN_WARN}; "
              f"a side copies when its own top-1 is right on >= {COPY_OK:.0%} of repeats; gaps elsewhere are reported "
              f"only ({HALO_MOE_NOISE}). A zeroed tensor must move a log-prob by >= {LANDED_MIN}; a restore must come "
              f"back within {RESTORED_MAX} or 3x the run's noise. A repeat is a position whose {COPY_CONTEXT} "
              f"preceding tokens and the token itself appeared earlier in the same probe."]
    return "\n".join(lines) + "\n"


def _probe_table(per_probe: dict) -> list[str]:
    lines = ["", "| probe | tokens (tf / vLLM) | compared | gap: all / answer | top-1 agree: all / where tf is sure "
             "| copies repeats: tf / vLLM (n) |", "|---|---|---|---|---|---|"]
    for probe_id, summary in per_probe.items():
        if summary.get("missing"):
            lines.append(f"| {probe_id} | missing | | | | |")
            continue
        full, sure, answer = summary["all"], summary.get("sure", {}), summary["answer"]
        own = summary.get("self", {})
        tf_repeat = own.get("transformers", {}).get("repeat", {})
        vllm_repeat = own.get("vllm", {}).get("repeat", {})
        lines.append(
            f"| {probe_id} | {summary['tokens']} / {summary.get('route_tokens', summary['tokens'])} | "
            f"{summary['compared']} | {_num(full.get('mean_abs'))} / {_num(answer.get('mean_abs'))} | "
            f"{_pct(full.get('top1_agree'))} / {_pct(sure.get('top1_agree'))} ({sure.get('n', 0)}) | "
            f"{_pct(tf_repeat.get('top1_right'))} / {_pct(vllm_repeat.get('top1_right'))} ({tf_repeat.get('n', 0)}) |"
        )
    return lines


def _profile_table(profiles: dict[str, list[dict]]) -> list[str]:
    starts = sorted({entry["start"] for rows in profiles.values() for entry in rows})
    if not starts:
        return []
    lines = ["| forward | " + " | ".join(f"{start // 1024}k" for start in starts) + " |",
             "|---|" + "---|" * len(starts)]
    for label, rows in profiles.items():
        by_start = {entry["start"]: entry for entry in rows}
        lines.append(f"| {label} | " + " | ".join(_pct(by_start[start]["right"]) if start in by_start else ""
                                                  for start in starts) + " |")
    return lines


def _variant_lines(variants: dict) -> list[str]:
    lines = ["", "### Variants: one change at a time on each side", ""]
    if variants.get("factor"):
        lines.append(f"`no_mscale` divides the attention logits by mscale² = {1 / variants['factor']:.4f}, as "
                     f"Mistral's own params.json (`apply_scale: false`) asks; `base` keeps the transformers config's "
                     f"factor. `torch_rope` swaps vLLM's FlashInfer rotary kernel for vLLM's PyTorch one; `eager` "
                     f"swaps transformers' SDPA attention for its eager one.")
        lines.append("")
    lines += ["| forward | own top-1 right on repeats | mean log-prob on repeats | mean log-prob, novel text | "
              "OCR answer log-prob (image / text) | greedy CER | note |", "|---|---|---|---|---|---|---|"]
    for key, row in variants["forwards"].items():
        side, name = key.split("|", 1)
        answers = row.get("answers", {})
        greedy = row.get("greedy") or {}
        note = row.get("error") and _first_line(row["error"]) or row.get("skipped") or ""
        if row.get("probe_errors"):
            note = (note + "; " if note else "") + "not scored: " + ", ".join(
                f"{pid} ({_first_line(error)[:60]})" for pid, error in row["probe_errors"].items())
        if row.get("restored_max_gap") is not None:
            note = (note + "; " if note else "") + f"restored within {row['restored_max_gap']:.4f}"
        lines.append(
            f"| {'vLLM' if side == 'vllm' else 'transformers'} `{name}` | "
            f"{_pct(row.get('repeat', {}).get('top1_right'))} | {_num(row.get('repeat', {}).get('mean_logprob'))} | "
            f"{_num(row.get('novel', {}).get('mean_logprob'))} | "
            f"{_num(answers.get('image', {}).get('mean_logprob'))} / "
            f"{_num(answers.get('text', {}).get('mean_logprob'))}"
            f" | {_pct(greedy.get('cer')) if greedy else ''} | {note} |"
        )
    profiles = {f"{'vLLM' if key.startswith('vllm|') else 'transformers'} `{key.split('|', 1)[1]}`": row["profile"]
                for key, row in variants["forwards"].items() if row.get("profile")}
    if profiles:
        lines += ["", f"Copying along the long probe, per forward (own top-1 right on repeats, per {PROFILE_BIN} "
                      f"positions):", ""] + _profile_table(profiles)
    references = variants["reference"]
    lines += ["", "vLLM forward (rows) against transformers forward (columns): mean |gap| over all tokens, and top-1 "
              "agreement where that transformers forward is sure.", "",
              "| vLLM \\ transformers | " + " | ".join(f"`{name}`" for name in references) + " |",
              "|---|" + "---|" * len(references)]
    for route_name in variants["route"]:
        cells = []
        for ref_name in references:
            pair = variants["pairs"].get(f"{route_name}|{ref_name}", {})
            cells.append(f"{_num(pair.get('all', {}).get('mean_abs'))} / "
                         f"{_pct(pair.get('sure', {}).get('top1_agree'))}")
        lines.append(f"| `{route_name}` | " + " | ".join(cells) + " |")
    return lines


def _first_line(text: str) -> str:
    lines = [line for line in str(text).strip().splitlines() if line.strip()]
    return lines[-1][:160] if lines else ""


def main(argv: list[str]) -> None:
    folder, routes = Path(argv[0]), argv[1].split(",")
    probes_doc = json.loads((folder / "probes.json").read_text(encoding="utf-8"))
    reference = json.loads((folder / "reference.json").read_text(encoding="utf-8"))
    results = {}
    for route in routes:
        path = folder / f"route-{route}.json"
        results[route] = (compare_route(reference, json.loads(path.read_text(encoding="utf-8")), probes_doc)
                          if path.is_file() else {"route": route, "verdict": "NO RESULT"})
    print(render_report(folder.name, results, probes_doc, reference))


if __name__ == "__main__":
    main(sys.argv[1:])
