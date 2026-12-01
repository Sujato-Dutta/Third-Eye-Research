#!/bin/bash
set -euo pipefail
[[ -n ${SLURM_JOB_ID:-} && $(hostname -s) != *login* ]] || exit 1
base=$1
work="$base/revision_20261122"
dest="$work/token_loss_20261130"
python="$base/.venv/bin/python"
source=$("$python" -c 'import json,sys;print(json.load(open(sys.argv[1]))["source"])' "$base/control/bound_horizon.json")
export PYTHONPATH="$work:$work/replay_sources_20261123:$base/control:$source/src:$source/experiments"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
cd "$work"
printf '%s  %s\n' "$2" revision_adapter_geometry.py | sha256sum -c
exec "$python" revision_adapter_geometry.py --work "$work" --request "$base/control/bound_positive.json" \
  --registry "$work/qwen4_registry.json" --confirmation "$base/positive/confirmation_review.json" \
  --endpoints "$dest/endpoints" --prior "$work/saved_audit_review.json" \
  --inputs "$work/dgx_saved_outcomes.npz" "$work/lonestar_saved_outcomes.npz" \
  --output "$dest/geometry_review.json"
