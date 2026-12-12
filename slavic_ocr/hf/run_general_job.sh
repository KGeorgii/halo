#!/usr/bin/env bash
# Runs inside the Hugging Face job (Halo's hopper-1.3.0 image, 4x H200): the general-abilities check
# (ocr_eval/general.py) for the base model and the OCR adapter. The private bucket is mounted at /outputs, and
# hf/submit_hf_general.sh synced hf_eval/ to /outputs/eval-input. Converts the same Hub commit to BF16 as the seed runs.
set -euo pipefail
IN=/outputs/eval-input
SOURCE="$(tr -d '[:space:]' < "$IN/SOURCE_REVISION")"     # mistralai/Mistral-Small-4-119B-2603@<commit>
MODEL_ID="${SOURCE%@*}"
REVISION="${SOURCE#*@}"
BF16=/tmp/Mistral-Small-4-119B-BF16
nvidia-smi --query-gpu=name,memory.total --format=csv
df -h /tmp

# The three datasets load first, so a data problem stops the job before the conversion is paid for.
echo "[job] loading MMLU, Belebele and GSM8K"
(cd "$IN/ocr" && python -c "
from ocr_eval import general as g
print('[job] items:', len(g.mmlu_items(500, 0)), len(g.belebele_items(g.BELEBELE_LANGS, 60, 0)), len(g.gsm8k_items(160, 0)))
")

echo "[job] converting $MODEL_ID@$REVISION to BF16 under $BF16"
started=$(date +%s)
(cd /workspace && python scripts/before_training/convert_mistral4_bf16.py \
    --model_id "$MODEL_ID" --revision "$REVISION" --output_dir "$BF16")
echo "[job] converted in $(( ($(date +%s) - started) / 60 )) min"
rm -rf "$HF_HOME/hub"   # the FP8 download is no longer needed; the datasets stay in $HF_HOME/datasets

mkdir -p /outputs/results
started=$(date +%s)
(cd "$IN/ocr" && python ocr_eval/general.py --model "$BF16" --adapter "$IN/adapter" \
    --out /outputs/results/general-check.json)
echo "[job] general check took $(( ($(date +%s) - started) / 60 )) min; result: /outputs/results/general-check.json"
