#!/bin/bash
set -euo pipefail
[[ -n ${SLURM_JOB_ID:-} && $(hostname -s) != *login* ]]
mode=$1
base=$2
launcher_sha=$3
[[ $mode == t || $mode == f ]]
case ${SLURM_JOB_PARTITION:-} in
    gpu-a100|gpu-a100-dev) ;;
    *) exit 2 ;;
esac
[[ ${SLURM_JOB_NUM_NODES:-} == 1 ]]
export THIRD_EYE_PILOT_RELEASE=${THIRD_EYE_PILOT_RELEASE:-20261226}
release="$base/enhancements/$THIRD_EYE_PILOT_RELEASE"
python="$base/.venv/bin/python"
cd "$release"
launcher_name=${4:-pilot_gpu.slurm}
[[ $launcher_name == pilot_gpu.slurm || $launcher_name == pilot_gpu_dev.slurm ]]
printf '%s  %s\n' "$launcher_sha" "$launcher_name" | sha256sum -c -
sha256sum -c sources.sha256

export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
lanes_text=$(PYTHONPATH="$base/control" "$python" - <<'PY'
import torch
from ls6_runtime import gpu_lanes, require_compute

require_compute()
lanes = gpu_lanes()
for index in range(len(lanes)):
    props = torch.cuda.get_device_properties(index)
    if "A100" not in props.name:
        raise RuntimeError(f"Expected A100 on logical device {index}: {props.name}")
    torch.empty(1, device=f"cuda:{index}").add_(1)
    torch.cuda.synchronize(index)
print(*lanes, sep="\n")
PY
)
mapfile -t lanes <<< "$lanes_text"
[[ ${#lanes[@]} -eq 3 ]]
printf 'Validated %s A100 lanes in Slurm job %s\n' "${#lanes[@]}" "$SLURM_JOB_ID"

pids=()
for index in 0 1 2; do
    (
        export CUDA_VISIBLE_DEVICES="${lanes[index]}"
        for (( task=index; task<4; task+=3 )); do
            seed=$((2026110913+task))
            if [[ -s "$release/results/$mode/$seed/result.json" ]]; then
                printf 'Preserved completed %s/%s\n' "$mode" "$seed"
                continue
            fi
            export SLURM_ARRAY_TASK_ID=$task
            bash "$release/pilot.slurm" "$mode" "$base" \
                > "$release/logs/$mode-$SLURM_JOB_ID-$seed.out" 2>&1
        done
    ) &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do
    wait "$pid" || status=1
done
exit "$status"

