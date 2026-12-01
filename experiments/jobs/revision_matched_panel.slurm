#!/bin/bash
set -euo pipefail
[[ -n ${SLURM_JOB_ID:-} && $(hostname -s) != *login* ]] || exit 1
base=$1
mode=$2
shift 2
work="$base/revision_20261122"
dest="$work/matched_replication_20261130"
release="$work/rank_trajectories_20261129/short_release"
python="$base/.venv/bin/python"
export PYTHONPATH="$work:$base/control:$release/source/src:$release/source/experiments"
export HF_HOME="$base/hf_cache" HF_HUB_CACHE="$base/hf_cache/hub" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export THIRD_EYE_VERIFIER_WORKERS=4 THIRD_EYE_SYMBOLIC_WORKERS=1
cd "$work"
sha256sum -c "$dest/source.sha256"

run() {
    "$python" revision_matched_panel.py "$1" --request "$dest/$2/request.json" "${@:3}"
}

if [[ "$mode" == validate ]]; then
    "$python" - "$base" "$work" "$dest" "$release" <<'PY'
from pathlib import Path
import sys
from revision_saved_audit import read
from third_eye.io import file_digest, write_json

base, work, dest, release = map(Path, sys.argv[1:])
math = read(base / "control/bound_positive.json")
for task, model in (("math", "llama-3.2-3b-instruct"), ("code", "qwen3-4b")):
    inputs = release / "short_inputs" / task
    paths = {
        "config": release / "short_inputs" / "configs" / model / f"{task}.json",
        "model_sources": release / "model_sources.json",
        "manifest": Path(math["manifest"]) if task == "math" else inputs / "selection/selection.json",
        "final": Path(math["final_manifest"]) if task == "math" else inputs / "final/final.json",
    }
    if task == "code":
        paths["sandbox"] = work / "rank_trajectories_20261129/runtime_pass/sandbox_lonestar6.json"
    hashes = {key: file_digest(path) for key, path in paths.items()}
    if task == "math" and any(
        hashes[key] != math[f"{original}_sha256"]
        for key, original in (("manifest", "manifest"), ("final", "final_manifest"))
    ):
        raise ValueError("Math split differs from frozen source")
    output = dest / task
    screen = (work / "llama_screen_20261130/review.json" if task == "math"
              else output / "development_review.json")
    write_json(output / "request.json", {
        "task": task, "output": str(output), "screen_review": str(screen),
        **{key: str(path) for key, path in paths.items()},
        **{f"{key}_sha256": value for key, value in hashes.items()},
    })
PY
    run validate math
    run validate code
    exit
fi
if [[ "$mode" == screen-review ]]; then
    run screen-review code
    exit
fi
if [[ "$mode" == qualify ]]; then
    if run qualify math; then
        selected=math
    elif [[ -s "$dest/math/qualification.json" ]] && run qualify code; then
        selected=code
    else
        exit 1
    fi
    printf '%s\n' "$selected" > "$dest/selected_task.txt"
    exit
fi
if [[ "$mode" == review ]]; then
    read -r task < "$dest/selected_task.txt"
    run review "$task"
    exit
fi

lanes_text=$("$python" -c 'from ls6_runtime import require_compute, gpu_lanes; require_compute(); print(*gpu_lanes(), sep=chr(10))')
mapfile -t lanes <<< "$lanes_text"
[[ "${#lanes[@]}" -ge 3 ]]
pids=()
if [[ "$mode" == screen ]]; then
    task=code
    offset=2026120312
    count=4
else
    [[ "$mode" == run ]]
    read -r task < "$dest/selected_task.txt"
    [[ "$task" == math || "$task" == code ]]
    offset=2026120200
    [[ "$task" != code ]] || offset=2026120300
    offset=$((offset + 3 * $1))
    count=3
fi
for lane in 0 1 2; do
    (
        export CUDA_VISIBLE_DEVICES="${lanes[lane]}"
        for ((i=lane; i<count; i+=3)); do
            seed=$((offset + i))
            run "$mode" "$task" --seed "$seed" > "$dest/logs/$mode-$task-$seed-$SLURM_JOB_ID.out" 2>&1
        done
    ) &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do
    wait "$pid" || status=1
done
exit "$status"
