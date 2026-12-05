#!/bin/bash
set -euo pipefail
[[ -n ${SLURM_JOB_ID:-} && $(hostname -s) != *login* ]]
base=/scratch/11617/sujato_ts/third_eye_ls6_20261116
work="$base/revision_20261122"
audit="$work/trajectory_audit_20261204"
rank="$work/rank_trajectories_20261129"
python="$base/.venv/bin/python"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
cd "$audit"
sha256sum -c source.sha256
if [[ "$1" == legacy ]]; then
    source=$("$python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["source"])' "$base/control/bound_horizon.json")
    export PYTHONPATH="$audit:$work:$base/control:$source/src:$source/experiments"
    exec "$python" revision_trajectory_transitions.py --output "$audit/r16-math-qwen3-8b-archived.json"
fi
task=$1
shift
[[ "$task" == math || "$task" == code ]]
for r in "$@"; do
    [[ "$r" == 16 || "$r" == 32 ]]
    cell="${task}_r$r"
    for model in llama-3.2-3b-instruct llama3.1-8b qwen3-4b qwen3-8b; do
        release="$rank/runtime_pass"
        request="$release/$cell/request.json"
        if [[ "$model" == llama-3.2-3b-instruct ]]; then
            release="$rank/short_release"
            request="$release/long_llama3b/$cell/request.json"
        fi
        PYTHONPATH="$audit:$work:$base/control:$release/source/src:$release/source/experiments" \
            "$python" revision_trajectory_transitions.py --request "$request" \
            --model "$model" --output "$audit/r$r-$task-$model.json"
    done
done
