#!/usr/bin/env bash
# Approved five-search pilot only. No data download, baseline training, or scale-up.
set -euo pipefail
cd /home/ml-agent-v2-20261119
export PYTHONPATH=/home/ml-agent-v2-20261119/src:/home/ml-agent/.venv/lib/python3.13/site-packages
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export MPLCONFIGDIR=/home/ml-agent-v2-20261119/.matplotlib
export RSI_REASONING_EFFORT=
export RSI_API_MAX_RETRIES=4
study_dir=studies/research-v2-mlp-pilot-20261119
run_python=/home/rsi-python-runtime/cpython-3.13.13-linux-x86_64-gnu/bin/python3.13
"$run_python" - "$study_dir" <<'PY'
import json
import sys
from pathlib import Path
p = Path(sys.argv[1]) / "provenance/api_roles_preflight_json_contract/summary.json"
receipt = json.loads(p.read_text())
assert receipt["status"] == "passed", "The three API roles must pass before training."
claim = Path(sys.argv[1]) / "provenance/launcher_started"
claim.mkdir(exist_ok=False)
PY
nvidia-smi --query-gpu=timestamp,index,uuid,utilization.gpu,memory.used,temperature.gpu,power.draw --format=csv -l 10 > "$study_dir/provenance/gpu_telemetry.csv" &
telemetry_pid=$!
trap 'kill "$telemetry_pid" 2>/dev/null || true' EXIT
set +e
"$run_python" -u -m rsi_ml.research_runner stage \
  --study "$study_dir" --gpus 0,1 \
  --env-file /home/.config/rsi_ml/api.env \
  --budget-ledger "$study_dir/provenance/luna-api-budget.sqlite" \
  --execute > "$study_dir/provenance/launcher.log" 2>&1
run_status=$?
printf '%s\n' "$run_status" > "$study_dir/provenance/launcher_exit_code.txt"
exit "$run_status"
