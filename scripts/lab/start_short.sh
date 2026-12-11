#!/bin/bash
source /local/weiwei/rsi/env.sh
echo "long-variant processes left: $(pgrep -u weiwei -f 'r3-lon[g]' | wc -l)"
tmux new-session -d -s r3short "STUDY_OUT=$R/study-20261205-r3-short CODE=code-v8 TAG=r3short ROLLOUTS=12 PRACTICE_SEED=1 $R/round.sh 'mlp covertype-e5 letter-e5 chess-e5' 'cnn cifar10-e5 cifar100-e5' 'lora mnli100k-lora-75s qnli-lora-75s sst2-lora-75s'"
cat $R/patches/log_v8.md >> ~/ml-agent/docs/RSI_STUDY_PLAN_20261205.md
sleep 30
tmux ls | cut -c1-30
tail -n 2 $R/logs/r3short-pipeline.log | cut -c1-150
echo "studies running: $(pgrep -u weiwei -f '[c]li study' | wc -l)"
for v in r3 r3apply; do tail -qn 1 $R/logs/$v-study-*.log | cut -c1-100; done
