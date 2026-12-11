#!/usr/bin/env bash
set -euo pipefail
cd /home/ml-agent-v3-20261123
source scripts/v3_env.sh
out="$V3_ROOT/provenance/resize-relaunch"
mkdir -p "$out"
sha256sum -c provenance/launch-source.sha256 > "$out/verified-source.txt"
nvidia-smi --query-gpu=index,name,uuid,driver_version --format=csv > "$out/gpus.csv"
[[ $(nvidia-smi --query-gpu=name --format=csv,noheader | grep -cx 'NVIDIA L4') = 4 ]]
[[ -z $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]]
[[ -f "$V3_ROOT/HOLD_NEW_JOBS" && ! -f "$out/prior-hold.txt" ]]
printf '%s\n' 'User authorized resuming on the resized VM at the new SSH address; four independent L4 jobs, frozen study data, source, GPU-second budgets, shared plans, and approved planner amendment. Reserve interrupted CIFAR B/D for separately verified reconciliation. No new experimental cells.' > "$out/scope.txt"
mv "$V3_ROOT/HOLD_NEW_JOBS" "$out/prior-hold.txt"
for gpu in 0 1 2 3; do
  tmux new-session -d -s "v3-open-$gpu" "cd '$PWD' && export CUDA_VISIBLE_DEVICES=$gpu && exec '$V3_PY' -u scripts/v3_resize_opening.py $gpu >> '$out/slot-$gpu.log' 2>&1"
done
tmux ls
