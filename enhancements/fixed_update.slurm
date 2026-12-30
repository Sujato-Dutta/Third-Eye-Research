#!/bin/bash
set -euo pipefail
[[ -n ${SLURM_JOB_ID:-} && $(hostname -s) != *login* ]]
mode=$1
base=$2
work="$base/revision_20261122"
e1="$base/enhancements/20261226-e1"
release="$base/enhancements/20261228-e3"
python="$base/.venv/bin/python"
cd "$release"
sha256sum -c sources.sha256
source_dir=$("$python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["source"])' "$base/control/bound_horizon.json")
export PYTHONPATH="$release:$e1:$work:$work/replay_sources_20261123:$base/control:$source_dir/src:$source_dir/experiments"
export HF_HOME="$base/hf_cache" HF_HUB_CACHE="$base/hf_cache/hub" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export THIRD_EYE_VERIFIER_WORKERS=8 THIRD_EYE_SYMBOLIC_WORKERS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

case "$mode" in
    pilot-review)
        exec "$python" fixed_update.py pilot --inputs pilot --output pilot-review.json ;;
    full-review)
        exec "$python" fixed_update.py full --inputs pilot extension --output full-review.json ;;
    pilot) seeds=(2026110913 2026110914 2026110915 2026110916) ;;
    extension) seeds=(2026110917 2026110918 2026110919 2026110900) ;;
    *) exit 2 ;;
esac
[[ ${SLURM_JOB_PARTITION:-} == gpu-a100-dev && ${SLURM_JOB_NUM_NODES:-} == 1 ]]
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
for index in 0 1 2; do
    (
        export CUDA_VISIBLE_DEVICES="${lanes[index]}"
        status=0
        for (( task=index; task<4; task+=3 )); do
            seed=${seeds[task]}
            "$python" fixed_update_score.py "$mode" --seed "$seed" --base "$base" \
                --request "$base/control/bound_positive.json" --confirmation "$base/positive/confirmation_review.json" \
                --registry "$work/qwen4_registry.json" --audit-receipt "$work/saved_audit_review.json" \
                --archives "$work/dgx_saved_outcomes.npz" "$work/lonestar_saved_outcomes.npz" \
                --output "$mode/$seed" --pilot-review pilot-review.json \
                > "logs/$mode-$SLURM_JOB_ID-$seed.out" 2>&1 || status=1
        done
        exit "$status"
    ) &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do
    wait "$pid" || status=1
done
exit "$status"
