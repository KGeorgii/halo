#!/usr/bin/env bash
# The general-abilities check on Hugging Face Jobs, 4x H200 ($20 an hour). About 25 to 40 minutes to convert the
# model, then the check itself; the 2-hour timeout caps the cost at $40.
# Run from the project folder. It reuses hf_eval/ from the seed runs (adapter, SOURCE_REVISION, eval code).
#   HF_USER=<your HF username> bash hf/submit_hf_general.sh            # shows the job, submits nothing
#   HF_USER=<your HF username> SUBMIT=1 bash hf/submit_hf_general.sh   # uploads to the private bucket and starts it
set -euo pipefail
: "${HF_USER:?set HF_USER to your Hugging Face username}"
BUCKET="$HF_USER/halo-runs"
TIMEOUT="${TIMEOUT:-2h}"
test -f hf_eval/adapter/adapter_model.safetensors || { echo "hf_eval/ is missing; run python hf/stage_from_modal.py"; exit 1; }
test -f hf_eval/SOURCE_REVISION || { echo "hf_eval/SOURCE_REVISION is missing; run python hf/stage_from_modal.py"; exit 1; }
test -f ocr_eval/general.py || { echo "ocr_eval/general.py is missing"; exit 1; }
cp ocr_eval/general.py hf_eval/ocr/ocr_eval/general.py
cp hf/run_general_job.sh hf_eval/run_general_job.sh

job=(hf jobs run --detach --name halo-ocr-general --flavor h200x4 --timeout "$TIMEOUT" --secrets HF_TOKEN
     -e HF_HOME=/tmp/hf -e TMPDIR=/tmp -e PYTHONPATH=/workspace -e HALO_ROOT=/workspace
     -e CUDA_DEVICE_MAX_CONNECTIONS=1 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
     -v "hf://buckets/$BUCKET:/outputs"
     public.ecr.aws/whitecircle/halo:hopper-1.3.0 -- bash /outputs/eval-input/run_general_job.sh)

if [ "${SUBMIT:-0}" != 1 ]; then
  echo "Timeout $TIMEOUT. Would sync hf_eval/ to hf://buckets/$BUCKET/eval-input (private) and run:"
  printf '%q ' "${job[@]}"; echo
  "${job[@]/--detach/--dry-run}"
  exit 0
fi

hf auth whoami
private=$(python -c "from huggingface_hub import HfApi; print(HfApi().bucket_info('$BUCKET').private)")
if [ "$private" != True ]; then
  echo "hf://buckets/$BUCKET is not private. Make it private first: hf buckets settings $BUCKET --private"; exit 1
fi
hf buckets sync hf_eval "hf://buckets/$BUCKET/eval-input"
"${job[@]}"
echo "Follow it with: hf jobs ls, then hf jobs logs <job_id>."
echo "Result: hf buckets sync hf://buckets/$BUCKET/results results/   (results/general-check.json)"
