#!/usr/bin/env python
"""Check or change the attention temperature a Mistral Small 4 checkpoint gets in transformers (and so in Halo).

    python tools/attention_scale.py show <model_dir>            # what the config gives, predicted and measured
    python tools/attention_scale.py write-native <model_dir>    # config.json -> Mistral's own setting
    python tools/attention_scale.py restore <model_dir>         # put the stock config.json back

`show` measures on transformers' own Mistral4Attention and Mistral4RotaryEmbedding, built from the config with no
weights, when torch and transformers are installed. A measured value that differs from the predicted one means
this transformers computes the scale differently than ocr_eval/attention_scale.py assumes: stop and read its code.
With --halo_root it also lists Halo files that mention the YaRN scale, so a trainer-side override shows up.

`write-native` keeps the original as config.stock.json (once) and changes only the text tower's rope_parameters:
mscale_all_dim 0.0 and attention_factor 1.0. Only config.json changes, so it takes a second on a 240 GB checkpoint.
Training, the eval and the spike all read the edited file from then on. See ocr_eval/attention_scale.py for why
both keys have to change.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ocr_eval.attention_scale import is_native, native_rope_parameters, predicted, text_rope_parameters  # noqa: E402

STOCK_COPY = "config.stock.json"
HALO_PATTERN = re.compile(r"mscale|yarn_apply_mscale|attention_factor|attention_scaling")


def _load(model_dir: Path) -> dict:
    return json.loads((model_dir / "config.json").read_text(encoding="utf-8"))


def _factors_line(label: str, factors: dict) -> str:
    return (f"{label}: softmax x{factors['softmax']:.4f}, cos/sin x{factors['cos_sin']:.4f} -> attention logits "
            f"x{factors['nope']:.4f} (no-RoPE part), x{factors['rope']:.4f} (RoPE part)")


def measured(model_dir: Path) -> dict:
    """Build one attention layer and the rotary embedding from the config, weights left out, and read their scales."""
    import torch
    import transformers
    from transformers import AutoConfig
    from transformers.models.mistral4 import modeling_mistral4 as mistral4

    text = AutoConfig.from_pretrained(str(model_dir)).get_text_config()
    try:
        with torch.device("meta"):
            attention = mistral4.Mistral4Attention(text, layer_idx=0)
            rotary = mistral4.Mistral4RotaryEmbedding(text)
    except Exception:  # noqa: BLE001 - some builds refuse meta tensors here; one CPU layer is ~30M parameters
        attention = mistral4.Mistral4Attention(text, layer_idx=0)
        rotary = mistral4.Mistral4RotaryEmbedding(text)
    softmax = attention.scaling * attention.qk_head_dim**0.5
    cos_sin = float(rotary.attention_scaling)
    return {"transformers": transformers.__version__, "softmax": softmax, "cos_sin": cos_sin, "nope": softmax,
            "rope": softmax * cos_sin**2}


def halo_mentions(halo_root: Path) -> list[str]:
    hits = []
    for folder in ("halo", "scripts"):
        for path in sorted((halo_root / folder).rglob("*.py")):
            for number, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                if HALO_PATTERN.search(line):
                    hits.append(f"{path.relative_to(halo_root)}:{number}: {line.strip()[:120]}")
    return hits


def show(model_dir: Path, halo_root: str | None) -> int:
    rope = text_rope_parameters(_load(model_dir))
    print(f"{model_dir}/config.json rope_parameters: {json.dumps(rope, sort_keys=True)}")
    expected = predicted(rope)
    print(_factors_line("predicted", expected))
    print("native (Mistral's own setting)" if is_native(rope)
          else "NOT native: Mistral's params.json applies no factor")
    stock = model_dir / STOCK_COPY
    if stock.is_file():
        print(_factors_line(f"{STOCK_COPY} (kept by write-native)", predicted(text_rope_parameters(
            json.loads(stock.read_text(encoding="utf-8"))))))
    code = 0
    try:
        found = measured(model_dir)
    except ImportError as error:
        print(f"measured: skipped ({error}); run this in the Halo image to measure")
    else:
        print(_factors_line(f"measured on transformers {found['transformers']}", found))
        if abs(found["nope"] - expected["nope"]) > 1e-6 or abs(found["rope"] - expected["rope"]) > 1e-6:
            print("MISMATCH: this transformers does not compute the scale as predicted")
            code = 1
    if halo_root:
        hits = halo_mentions(Path(halo_root))
        print(f"Halo files mentioning the YaRN scale under {halo_root}: {len(hits)}")
        for hit in hits:
            print("  " + hit)
    return code


def write_native(model_dir: Path) -> int:
    config_path, stock = model_dir / "config.json", model_dir / STOCK_COPY
    config = _load(model_dir)
    text = config.get("text_config", config)
    key = "rope_parameters" if "rope_parameters" in text else "rope_scaling"
    rope = dict(text.get(key) or {})
    if not rope:
        raise SystemExit(f"{config_path} has no rope_parameters on its text tower")
    if is_native(rope):
        print(f"already native: {json.dumps(rope, sort_keys=True)}")
        return 0
    if not stock.exists():
        stock.write_text(config_path.read_text(encoding="utf-8"), encoding="utf-8")
    text[key] = native_rope_parameters(rope)
    scratch = config_path.with_suffix(".json.partial")
    scratch.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(scratch, config_path)
    print(_factors_line("before", predicted(rope)))
    print(_factors_line("after", predicted(text[key])))
    print(f"wrote {config_path}; the original is {stock}")
    return 0


def restore(model_dir: Path) -> int:
    stock = model_dir / STOCK_COPY
    if not stock.is_file():
        raise SystemExit(f"no {stock}: nothing to restore")
    os.replace(stock, model_dir / "config.json")
    print(f"restored {model_dir}/config.json from {STOCK_COPY}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("show", "write-native", "restore"))
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--halo_root", default=None, help="with show: list Halo files that mention the YaRN scale")
    args = parser.parse_args(argv)
    if not (args.model_dir / "config.json").is_file():
        raise SystemExit(f"no config.json in {args.model_dir}")
    if args.action == "show":
        return show(args.model_dir, args.halo_root)
    if args.action == "write-native":
        return write_native(args.model_dir)
    return restore(args.model_dir)


if __name__ == "__main__":
    raise SystemExit(main())
