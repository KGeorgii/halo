#!/usr/bin/env bash
# Seeds of the night1 eval on Hugging Face Jobs, 4x H200 ($20 an hour). The 16-page check on Modal's 4x H200 ran at
# about 0.7x seed 0's speed, so one seed takes about 2.5 hours, plus about 40 minutes to convert the model once.
#   SEEDS="1"   -> timeout 4h  ($80 at most)
#   SEEDS="1 2" -> timeout 7h  ($140 at most)
# Run from the project folder after `python hf/stage_from_modal.py`.
#   HF_USER=<your HF username> bash hf/submit_hf_eval.sh            # shows the job, submits nothing
#   HF_USER=<your HF username> SUBMIT=1 bash hf/submit_hf_eval.sh   # uploads hf_eval/ privately and starts the job
set -euo pipefail
: "${HF_USER:?set HF_USER to your Hugging Face username}"
BUCKET="$HF_USER/halo-runs"
SEEDS="${SEEDS:-1}"
set -- $SEEDS
TIMEOUT="${TIMEOUT:-$(( 1 + 3 * $# ))h}"
test -f hf_eval/adapter/adapter_model.safetensors || { echo "Run python hf/stage_from_modal.py first (it didn't finish)"; exit 1; }
# H200 flavors and buckets need a recent huggingface_hub (2.x); both `hf` and `python` must see it.
UPGRADE="python -m pip install -U huggingface_hub, then hash -r"
python -c "import huggingface_hub" 2>/dev/null || { echo "python can't import huggingface_hub. Run: $UPGRADE"; exit 1; }
hardware=$(hf jobs hardware 2>&1) || { echo "This hf CLI is too old (no 'hf jobs hardware'). Run: $UPGRADE"; exit 1; }
echo "$hardware" | grep -w h200x4 >/dev/null || { echo "This hf CLI doesn't offer h200x4. Run: $UPGRADE"; echo "$hardware"; exit 1; }
echo "$hardware" | grep -w h200x4

job=(hf jobs run --detach --name "halo-ocr-seeds-${SEEDS// /-}" --flavor h200x4 --timeout "$TIMEOUT" --secrets HF_TOKEN
     -e "SEEDS=$SEEDS"
     -e HF_HOME=/tmp/hf -e TMPDIR=/tmp -e PYTHONPATH=/workspace -e HALO_ROOT=/workspace
     -e CUDA_DEVICE_MAX_CONNECTIONS=1 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
     -v "hf://buckets/$BUCKET:/outputs"
     public.ecr.aws/whitecircle/halo:hopper-1.3.0 -- bash /outputs/eval-input/run_eval_job.sh)

if [ "${SUBMIT:-0}" != 1 ]; then
  echo "Seeds: $SEEDS; timeout $TIMEOUT"
  echo "Would upload hf_eval/ to hf://buckets/$BUCKET/eval-input (private) and run:"
  printf '%q ' "${job[@]}"; echo
  "${job[@]/--detach/--dry-run}"
  exit 0
fi

hf auth whoami
hf buckets create "$BUCKET" --private --exist-ok
private=$(python -c "from huggingface_hub import HfApi; print(HfApi().bucket_info('$BUCKET').private)")
if [ "$private" != True ]; then
  echo "hf://buckets/$BUCKET is not private. Make it private first: hf buckets settings $BUCKET --private"; exit 1
fi
hf buckets sync hf_eval "hf://buckets/$BUCKET/eval-input" --delete
"${job[@]}"
echo "Follow it with: hf jobs ls, then hf jobs logs <job_id>. Results: hf buckets sync hf://buckets/$BUCKET/results results/"
