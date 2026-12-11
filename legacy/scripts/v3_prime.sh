#!/usr/bin/env bash
set -u
cd /home/ml-agent-v3-20261123 || exit 1
source scripts/v3_env.sh
for seed in 1 2 3; do
    for task in covertype sst2 cifar100; do
        "$V3_PY" -u -m rsi_ml.v3_controller --protocol "$V3_PROTOCOL" --out "$V3_ROOT" --seed "$seed" --task "$task" --arm A --gpu 0 --env-file /home/.config/rsi_ml/api.env --plan-only --execute >> "provenance/plan-only-$task-$seed.log" 2>&1
    done
done
