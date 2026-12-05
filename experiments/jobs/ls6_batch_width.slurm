#!/bin/bash
set -euo pipefail
[[ -n ${SLURM_JOB_ID:-} && $(hostname -s) != *login* ]]
base=/scratch/11617/sujato_ts/third_eye_ls6_20261116
work="$base/revision_20261122"
study="$work/batch_width_20261204"
rank="$work/rank_trajectories_20261129"
ops="$rank/relaunch_20261202_v2"
release="$rank/short_release"
python="$base/.venv/bin/python"
mode=$1
shift
export PYTHONPATH="$study:$work:$base/control:$release/source/src:$release/source/experiments"
export HF_HOME="$base/hf_cache" HF_HUB_CACHE="$base/hf_cache/hub" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 THIRD_EYE_VERIFIER_WORKERS=4 THIRD_EYE_SYMBOLIC_WORKERS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$study"
sha256sum -c source.sha256
if [[ "$mode" == validate ]]; then
    "$python" - "$work" "$study" <<'PY'
from pathlib import Path
import sys
from third_eye.io import file_digest, write_json
work, study = map(Path, sys.argv[1:])
old = work / "llama_screen_20261130/request.json"
write_json(study / "request.json", {"output": str(study), "screen_request": str(old),
    "screen_request_sha256": file_digest(old)})
PY
    exec "$python" revision_batch_width.py validate --request "$study/request.json"
fi
if [[ "$mode" == screen-review ]]; then
    exec "$python" revision_batch_width.py review --request "$study/request.json"
fi
if [[ "$mode" == qualify ]]; then
    "$python" - "$work" "$study" <<'PY'
from pathlib import Path
import sys
from revision_matched_panel import read
from third_eye.io import file_digest, write_json
work, study = map(Path, sys.argv[1:])
review = study / "review.json"
report = read(review)
if not report["passed"] or report["final_items_scored"]:
    raise ValueError("Passed development-only screen required")
selected = report["eligible_regime"]
if selected is None:
    raise SystemExit("The 32-example arm did not qualify for fresh confirmation")
if selected["batch"] != 32 or selected["mean_gain"] < .01 or selected["mean_retention"] < -.005:
    raise ValueError("The selected recipe differs from the frozen eligibility rule")
source = work / "matched_replication_20261130/math/request.json"
request = read(source)
request.update({"output": str(study / "confirmation"), "screen_review": str(review)})
write_json(study / "confirmation/request.json", request)
write_json(study / "confirmation/source_requests.json", {
    "template_request_sha256": file_digest(source), "development_review_sha256": file_digest(review)})
PY
    "$python" "$work/revision_matched_panel.py" validate --request "$study/confirmation/request.json"
    exec "$python" "$work/revision_matched_panel.py" qualify --request "$study/confirmation/request.json"
fi
if [[ "$mode" == confirm-review ]]; then
    exec "$python" "$work/revision_matched_panel.py" review --request "$study/confirmation/request.json"
fi

lanes_text=$("$python" -c 'from ls6_runtime import require_compute,gpu_lanes; require_compute(); print(*gpu_lanes(),sep=chr(10))')
mapfile -t lanes <<< "$lanes_text"
[[ ${#lanes[@]} -ge 3 ]]
pids=()
if [[ "$mode" == screen ]]; then
    offset=2026120100
    count=4
else
    [[ "$mode" == confirm && "$1" =~ ^[0-3]$ ]]
    (cd "$ops"; sha256sum -c source.sha256)
    offset=$((2026120200 + 3 * $1))
    count=3
fi
for lane in 0 1 2; do
    (
        export CUDA_VISIBLE_DEVICES="${lanes[lane]}"
        for ((i=lane; i<count; i+=3)); do
            seed=$((offset+i))
            if [[ "$mode" == screen ]]; then
                "$python" "$study/revision_batch_width.py" run --request "$study/request.json" --seed "$seed"
            else
                "$python" "$ops/run_frozen.py" "$ops/retention_scale.py" "$work/revision_matched_panel.py" run \
                  --request "$study/confirmation/request.json" --seed "$seed"
            fi > "$study/logs/$mode-$seed-$SLURM_JOB_ID.out" 2>&1
        done
    ) &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
