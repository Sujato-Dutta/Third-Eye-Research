#!/bin/bash
set -euo pipefail
[[ -n ${SLURM_JOB_ID:-} && $(hostname -s) != *login* ]]
mode=$1
base=$2
work="$base/revision_20261122"
release="$base/enhancements/${THIRD_EYE_PILOT_RELEASE:-20261226}"
python="$base/.venv/bin/python"
source_dir=$("$python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["source"])' "$base/control/bound_horizon.json")
export PYTHONPATH="$release:$work:$work/replay_sources_20261123:$base/control:$source_dir/src:$source_dir/experiments"
export HF_HOME="$base/hf_cache" HF_HUB_CACHE="$base/hf_cache/hub" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$release"
sha256sum -c sources.sha256
case "$mode" in
  validate|t|f) ;;
  *) exit 2 ;;
esac
seed=$((2026110913 + SLURM_ARRAY_TASK_ID))
[[ $seed -ge 2026110913 && $seed -le 2026110916 ]]
if [[ $mode == validate ]]; then
  output="$release/validation/$seed.json"
  extra=()
else
  output="$release/results/$mode/$seed"
  extra=(--validated "$release/validation/$seed.json")
fi
exec "$python" "$release/pilot.py" "$mode" --seed "$seed" \
  --request "$base/control/bound_positive.json" --confirmation "$base/positive/confirmation_review.json" \
  --parents "$base/positive/parents" --registry "$work/qwen4_registry.json" \
  --audit-receipt "$work/saved_audit_review.json" \
  --archives "$work/dgx_saved_outcomes.npz" "$work/lonestar_saved_outcomes.npz" \
  --output "$output" "${extra[@]}"

