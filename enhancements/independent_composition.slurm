#!/bin/bash
set -euo pipefail
[[ -n ${SLURM_JOB_ID:-} && $(hostname -s) != *login* ]]
mode=$1
base=$2
work="$base/revision_20261122"
e1="$base/enhancements/20261226-e1"
e3="$base/enhancements/20261228-e3"
release="$e3/composition"
python="$base/.venv/bin/python"
cd "$release"
sha256sum -c sources.sha256
source_dir=$("$python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["source"])' "$base/control/bound_horizon.json")
export PYTHONPATH="$release:$e3:$e1:$work:$work/replay_sources_20261123:$base/control:$source_dir/src:$source_dir/experiments"
export HF_HOME="$base/hf_cache" HF_HUB_CACHE="$base/hf_cache/hub" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export THIRD_EYE_VERIFIER_WORKERS=8 THIRD_EYE_SYMBOLIC_WORKERS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

if [[ $mode == gate ]]; then
    exec "$python" -c 'import json, sys; from fixed_update import COHORT; review=json.load(open(sys.argv[1])); sys.exit(0 if review["passed"] is True and review["seeds"] == list(COHORT) else 3)' "$e3/full-review.json"
fi
if [[ $mode == review ]]; then
    exec "$python" independent_composition.py review --fixed-review "$e3/full-review.json" \
        --results results --output composition-review.json
fi
[[ $mode == run && ${SLURM_JOB_NUM_NODES:-} == 1 ]]
case "${SLURM_JOB_PARTITION:-}" in
    gpu-a100-dev|gpu-a100) ;;
    *) exit 2 ;;
esac
group=${3:-${SLURM_ARRAY_TASK_ID:-}}
[[ $group == 0 || $group == 1 ]]
lanes_text=$("$python" - <<'PY'
import torch
from ls6_runtime import gpu_lanes, require_compute

require_compute()
lanes = gpu_lanes()
for index in range(len(lanes)):
    if "A100" not in torch.cuda.get_device_properties(index).name:
        raise RuntimeError(f"Expected an A100 on logical device {index}")
    torch.empty(1, device=f"cuda:{index}").add_(1)
    torch.cuda.synchronize(index)
print(*lanes, sep="\n")
PY
)
mapfile -t lanes <<< "$lanes_text"
[[ ${#lanes[@]} -eq 3 ]]
pids=()
for index in 0 1; do
    (
        export CUDA_VISIBLE_DEVICES="${lanes[index]}"
        pair=$((group * 2 + index))
        exec "$python" independent_composition.py run --pair "$pair" --base "$base" \
            --request "$base/control/bound_positive.json" --confirmation "$base/positive/confirmation_review.json" \
            --registry "$work/qwen4_registry.json" --audit-receipt "$work/saved_audit_review.json" \
            --archives "$work/dgx_saved_outcomes.npz" "$work/lonestar_saved_outcomes.npz" \
            --output "results/$pair" --fixed-review "$e3/full-review.json"
    ) > "logs/run-$SLURM_JOB_ID-pair$((group * 2 + index)).out" 2>&1 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do
    wait "$pid" || status=1
done
exit "$status"
