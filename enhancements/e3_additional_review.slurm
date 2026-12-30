#!/bin/bash
set -euo pipefail
[[ -n ${SLURM_JOB_ID:-} && $(hostname -s) != *login* ]]
base=$1
e3="$base/enhancements/20261228-e3"
extension="$e3/extension-resumable"
output="$e3/additional-review"
python="$base/.venv/bin/python"
cd "$output"
sha256sum -c sources.sha256
source_dir=$("$python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["source"])' "$base/control/bound_horizon.json")
export PYTHONPATH="$output:$source_dir/src"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
args=(
    --inputs "$e3/pilot" "$e3/recovery/pilot" "$extension/extension"
    --registered-review "$extension/full-review.json"
    --output "$output/eight-seed-additional-review.json"
)
exec "$python" e3_additional_review.py "${args[@]}"
