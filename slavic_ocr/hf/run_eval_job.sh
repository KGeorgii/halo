#!/usr/bin/env bash
# Runs inside the Hugging Face job (Halo's hopper-1.3.0 image, 4x H200). The private bucket is mounted at /outputs,
# and hf/submit_hf_eval.sh synced hf_eval/ to /outputs/eval-input. Converts the FP8 release to BF16 once, at the
# same Hub commit as the Modal copy, then scores base and adapter for each seed exactly as eval_adapter does.
set -euo pipefail
IN=/outputs/eval-input
SEEDS="${SEEDS:-1 2}"
SOURCE="$(tr -d '[:space:]' < "$IN/SOURCE_REVISION")"     # mistralai/Mistral-Small-4-119B-2603@<commit>
MODEL_ID="${SOURCE%@*}"
REVISION="${SOURCE#*@}"
BF16=/tmp/Mistral-Small-4-119B-BF16
nvidia-smi --query-gpu=name,memory.total --format=csv
df -h /tmp

echo "[job] converting $MODEL_ID@$REVISION to BF16 under $BF16"
started=$(date +%s)
(cd /workspace && python scripts/before_training/convert_mistral4_bf16.py \
    --model_id "$MODEL_ID" --revision "$REVISION" --output_dir "$BF16")
echo "[job] converted in $(( ($(date +%s) - started) / 60 )) min"
rm -rf "$HF_HOME/hub"   # the FP8 download is no longer needed

mkdir -p /outputs/results
for SEED in $SEEDS; do
  echo "[job] seed $SEED"
  (cd "$IN/ocr" && python ocr_eval/score.py --model "$BF16" --adapter "$IN/adapter" --compare_base \
      --data "$IN/data/items.jsonl" --out "/outputs/results/sft-lora-1-night1-seed$SEED.json" \
      --batch_size 8 --max_new_tokens 2560 --attn_scale native --loop_guard --seed "$SEED")
done
echo "[job] done: /outputs/results/ in the bucket"
