#!/bin/bash
set -euo pipefail
[[ -n ${SLURM_JOB_ID:-} && $(hostname -s) != *login* ]]
mode=$1
base=$2
work="$base/revision_20261122"
e1="$base/enhancements/20261226-e1"
e3="$base/enhancements/20261228-e3"
release="$e3/recovery"
python="$base/.venv/bin/python"
cd "$release"
sha256sum -c sources.sha256
source_dir=$("$python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["source"])' "$base/control/bound_horizon.json")
export PYTHONPATH="$release:$e1:$work:$work/replay_sources_20261123:$base/control:$source_dir/src:$source_dir/experiments"
export HF_HOME="$base/hf_cache" HF_HUB_CACHE="$base/hf_cache/hub" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export THIRD_EYE_VERIFIER_WORKERS=8 THIRD_EYE_SYMBOLIC_WORKERS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

request="$base/control/bound_positive.json"
if [[ $mode == review ]]; then
    final=$("$python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["final_manifest"])' "$request")
    reconcile_args=(
        --roots "$e3/pilot" pilot
        --final "$final"
        --shared archived_t --references archived_f
        --output pilot-reconciliation.json
    )
    "$python" reconcile_fixed_update.py "${reconcile_args[@]}"
    exec "$python" fixed_update.py pilot --inputs "$e3/pilot" pilot --output pilot-review.json
fi

[[ $mode == run && ${SLURM_JOB_PARTITION:-} == gpu-a100-dev && ${SLURM_JOB_NUM_NODES:-} == 1 ]]
exec 9>seed-2026110916.lock
flock -n 9
lanes=$("$python" - <<'PY'
import torch
from ls6_runtime import gpu_lanes, require_compute

require_compute()
lanes = gpu_lanes()
if len(lanes) != 3 or "A100" not in torch.cuda.get_device_properties(0).name:
    raise RuntimeError("Expected three allocated A100 lanes")
torch.empty(1, device="cuda:0").add_(1)
torch.cuda.synchronize(0)
print(lanes[0])
PY
)
export CUDA_VISIBLE_DEVICES="$lanes"
score_args=(
    pilot --resume --seed 2026110916 --base "$base"
    --request "$request" --confirmation "$base/positive/confirmation_review.json"
    --registry "$work/qwen4_registry.json" --audit-receipt "$work/saved_audit_review.json"
    --archives "$work/dgx_saved_outcomes.npz" "$work/lonestar_saved_outcomes.npz"
    --output pilot/2026110916 --pilot-review pilot-review.json
)
exec "$python" fixed_update_score.py "${score_args[@]}"
