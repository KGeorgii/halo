"""Probe sequences for the serving parity test, built once with the model's own processor.

Each probe is a full chat turn with a known answer (teacher forcing). The trainer-side reference (transformers) and
every vLLM route score the same tokens, so their per-token log-probabilities can be compared position by position:
- image probes: the project's OCR prompt on an eval crop, answered with the true transcription (2 per language);
- text probes: the same kind of transcription as a text-only turn (1 per language);
- one long text probe that runs past the llama-4 query-scale step (position 8192 for Mistral Small 4), where
  Halo's own vLLM check found a route's error doubling on Ministral 3.
"""

from __future__ import annotations

import hashlib
import itertools
import json

from ocr_eval.prompting import REASONING_EFFORT, SYSTEM_PROMPT, chat_messages

LONG_TARGET_TOKENS = 10_240
COPY_INSTRUCTION = "Перепиши этот текст без изменений, сохраняя орфографию."
LONG_ANSWER = "Готово."


def render(processor, messages: list[dict], *, generation_prompt: bool) -> str:
    return processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=generation_prompt, reasoning_effort=REASONING_EFFORT
    )


def image_ids(processor, text: str, image) -> list[int]:
    encoded = processor(text=[text], images=[[image]], add_special_tokens=False, return_tensors="pt")
    return encoded["input_ids"][0].tolist()


def text_ids(processor, text: str) -> list[int]:
    return list(processor.tokenizer(text, add_special_tokens=False)["input_ids"])


def image_token_ids(processor) -> set[int]:
    tokenizer = processor.tokenizer
    names = [getattr(processor, attr, None) for attr in ("image_token", "image_break_token", "image_end_token")]
    ids = {tokenizer.convert_tokens_to_ids(name) for name in names if name}
    return {token for token in ids if isinstance(token, int) and token >= 0 and token != tokenizer.unk_token_id}


def answer_start(full: list[int], prompt: list[int]) -> int:
    """Where the assistant's answer begins: the length of the prompt rendering, when it is a prefix of the turn."""
    common = 0
    for a, b in zip(full, prompt):
        if a != b:
            break
        common += 1
    return common


def image_probe(processor, item: dict, image, special: set[int]) -> dict:
    messages = chat_messages({"type": "image"}, answer=item["text"])
    full = render(processor, messages, generation_prompt=False)
    prompt = render(processor, messages[:-1], generation_prompt=True)
    ids = image_ids(processor, full, image)
    positions = [index for index, token in enumerate(ids) if token in special]
    return {
        "id": f"image-{item['id']}",
        "kind": "image",
        "lang": item.get("lang"),
        "image_id": item["id"],
        "text": full,
        "ids": ids,
        "answer_start": answer_start(ids, image_ids(processor, prompt, image)),
        "score_start": max(positions) + 1 if positions else 1,  # the text after the image block
        "image_tokens": len(positions),
    }


def text_probe(processor, probe_id: str, lang: str | None, user_text: str, answer: str) -> dict:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_text},
        {"role": "assistant", "content": answer},
    ]
    full = render(processor, messages, generation_prompt=False)
    prompt = render(processor, messages[:-1], generation_prompt=True)
    ids = text_ids(processor, full)
    return {
        "id": probe_id,
        "kind": "text",
        "lang": lang,
        "text": full,
        "ids": ids,
        "answer_start": answer_start(ids, text_ids(processor, prompt)),
        "score_start": 1,
    }


def long_text(processor, texts: list[str], target_tokens: int) -> str:
    """Numbered paragraphs cycling through the eval transcriptions until the text alone reaches target_tokens."""
    if not texts:
        raise ValueError("no texts to build the long probe from")
    paragraphs: list[str] = []
    for number, text in enumerate(itertools.cycle(texts), start=1):
        paragraphs.append(f"{number}. {text}")
        if number % 16 == 0 and len(text_ids(processor, "\n\n".join(paragraphs))) >= target_tokens:
            return "\n\n".join(paragraphs)
    raise AssertionError("unreachable")


def rope_facts(config: dict) -> dict:
    text = config.get("text_config", config)
    rope = text.get("rope_parameters") or text.get("rope_scaling") or {}
    return {
        "scale_step": int(rope.get("original_max_position_embeddings") or 8192),
        "llama_4_scaling_beta": rope.get("llama_4_scaling_beta"),
        "rope_parameters": rope,
    }


def build(processor, items: list[dict], images: dict, config: dict, *, per_lang: int = 2,
          long_target: int = LONG_TARGET_TOKENS) -> dict:
    special = image_token_ids(processor)
    by_lang: dict[str, list[dict]] = {}
    for item in items:
        by_lang.setdefault(item.get("lang") or "unknown", []).append(item)

    probes = []
    for lang in sorted(by_lang):
        for item in by_lang[lang][:per_lang]:
            probes.append(image_probe(processor, item, images[item["id"]], special))
    for lang in sorted(by_lang):
        pool = by_lang[lang]
        item = pool[per_lang] if len(pool) > per_lang else pool[0]  # not one of this language's image probes
        probes.append(text_probe(processor, f"text-{item['id']}", lang, f"{COPY_INSTRUCTION}\n\n{item['text']}",
                                 item["text"]))
    document = long_text(processor, [item["text"] for item in items], long_target)
    probes.append(text_probe(processor, "text-long", "mixed", f"{COPY_INSTRUCTION}\n\n{document}", LONG_ANSWER))

    ocr_prompt = render(processor, chat_messages({"type": "image"}), generation_prompt=True)
    ocr = [{"id": item["id"], "lang": item.get("lang"), "truth": item["text"], "prompt": ocr_prompt} for item in items]
    meta = {
        "bos_token": processor.tokenizer.bos_token,
        "image_token_ids": sorted(special),
        "tokenizer": type(processor.tokenizer).__name__,
        **rope_facts(config),
    }
    digest = hashlib.sha256(json.dumps({"probes": probes, "meta": meta}, sort_keys=True,
                                       ensure_ascii=False).encode()).hexdigest()[:16]
    meta["hash"] = digest
    return {"meta": meta, "probes": probes, "ocr": ocr}


def summary(doc: dict) -> list[dict]:
    return [
        {key: probe[key] for key in ("id", "kind", "answer_start", "score_start")} | {"tokens": len(probe["ids"])}
        for probe in doc["probes"]
    ]
