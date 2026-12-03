#!/bin/bash
set -euo pipefail
[[ -n ${SLURM_JOB_ID:-} && $(hostname -s) != *login* ]]
base=/scratch/11617/sujato_ts/third_eye_ls6_20261116
campaign="$base/revision_20261122/rank_trajectories_20261129"
ops="$campaign/relaunch_20261202_v2"
launcher="$ops/rank_relaunch.slurm"
python="$base/.venv/bin/python"
mode=$1
shift
export HF_HOME="$base/hf_cache" HF_HUB_CACHE="$base/hf_cache/hub" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 THIRD_EYE_VERIFIER_WORKERS=6 THIRD_EYE_SYMBOLIC_WORKERS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
(cd "$ops"; sha256sum -c source.sha256)
if [[ "$mode" == launch || "$mode" == check ]]; then
    nodes=${SLURM_JOB_NUM_NODES:-1}
    if [[ "$mode" == launch ]]; then
        [[ "$nodes" -eq $(( ($# + 2) / 3 )) ]]
    fi
    srun --kill-on-bad-exit=1 -N "$nodes" -n "$nodes" --ntasks-per-node=1 -c24 bash "$launcher" probe
    [[ "$mode" != check ]] || exit 0
    exec srun --kill-on-bad-exit=0 -N "$nodes" -n "$nodes" --ntasks-per-node=1 -c24 bash "$launcher" worker "$@"
fi

run_one() {
    local kind cell name index release worker request
    local -a options
    IFS=, read -r kind cell name index <<< "$1"
    release="$campaign/short_release"
    if [[ "$kind" == S ]]; then
        worker="$release/source/experiments/rank_sensitivity.py"
        request="$release/short_r$cell/request.json"
        options=(--request "$request" --stream "$name")
    else
        if [[ "$kind" == R ]]; then
            release="$campaign/runtime_pass"
            request="$release/$cell/request.json"
        else
            [[ "$kind" == L ]]
            request="$release/long_llama3b/$cell/request.json"
        fi
        worker="$release/source/experiments/long_horizon_trajectories.py"
        options=(--request "$request" --model "$name")
    fi
    if [[ "$mode" == compatibility || "$mode" == review ]]; then
        PYTHONPATH="$release/source/src:$release/source/experiments" "$python" "$worker" "$mode" "${options[@]}"
        return
    fi
    "$python" "$ops/run_frozen.py" "$ops/retention_scale.py" "$worker" run "${options[@]}" --index "$index"
    if [[ "$kind" != S ]]; then
        "$python" "$ops/run_frozen.py" "$ops/retention_scale.py" "$worker" archive "${options[@]}" --index "$index"
    fi
}

if [[ "$mode" == review ]]; then
    for descriptor in "$@"; do run_one "$descriptor"; done
    exit
fi
lanes_text=$(PYTHONPATH="$base/control" "$python" -c 'from ls6_runtime import require_compute,gpu_lanes; require_compute(); print(*gpu_lanes(),sep=chr(10))')
mapfile -t lanes <<< "$lanes_text"
[[ "${#lanes[@]}" == 3 ]]
if [[ "$mode" == probe ]]; then
    printf 'Shared launcher reached %s with 3 A100 lanes\n' "$(hostname -s)"
    exit
fi
[[ "$mode" == worker || "$mode" == compatibility ]]
pids=()
descriptors=("$@")
offset=$((3 * ${SLURM_PROCID:-0}))
for lane in 0 1 2; do
    index=$((offset + lane))
    (( index < ${#descriptors[@]} )) || break
    descriptor=${descriptors[index]}
    (
        export CUDA_VISIBLE_DEVICES="${lanes[lane]}"
        run_one "$descriptor"
    ) > "$ops/logs/${descriptor//\//_}-$mode-$SLURM_JOB_ID.out" 2>&1 &
    pids+=("$!")
done
[[ "${#pids[@]}" -gt 0 ]]
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
