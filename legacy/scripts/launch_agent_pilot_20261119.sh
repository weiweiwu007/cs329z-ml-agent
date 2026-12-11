#!/usr/bin/env bash
set -u
cd /home/ml-agent-study-20261119
export PYTHONPATH=/home/ml-agent-study-20261119/src:/home/ml-agent/.venv/lib/python3.13/site-packages
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export MPLCONFIGDIR=/home/ml-agent-study-20261119/.matplotlib
mkdir -p provenance
nvidia-smi --query-gpu=timestamp,index,uuid,utilization.gpu,memory.used,temperature.gpu,power.draw --format=csv -l 10 > provenance/pilot_gpu_telemetry.csv &
telemetry_pid=$!
trap 'kill "$telemetry_pid" 2>/dev/null || true' EXIT
/home/rsi-python-runtime/cpython-3.13.13-linux-x86_64-gnu/bin/python3.13 -u scripts/run_agent_study_20261119.py \
  --protocol configs/study/cnn-text-abcd-20261119.json \
  --data /home/ml-agent-baselines-20261118/data \
  --baseline-root /home/ml-agent-baselines-20261118 \
  --out studies/cnn-text-abcd-20261119 \
  --env-file /home/.config/rsi_ml/api.env \
  --gpus 0,1 --seeds 1 --api-check --execute >> provenance/pilot_launcher.log 2>&1
run_status=$?
printf '%s\n' "$run_status" > provenance/pilot_exit_code.txt
exit "$run_status"
