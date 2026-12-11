#!/bin/bash
# catchup.sh : barebone agent, exam tasks, one rollout of 3 training runs WITH analyzer feedback
# (exam --runs 3, no playbook, no updater), repeats 1 2 3. Arm name barebone-3runs.
source /local/weiwei/rsi/env.sh
export CODE=code-v12 TAG=catchup RSI_OPTS=explore=1 JOBMODE=
export OUT=$R/study-20261205-catchup
export R PY DATA KEY PYTHONPATH=$R/$CODE/src
cd $R/$CODE
P=$R/logs/$TAG-pipeline.log
echo "$(date +%H:%M:%S) catch-up started | out $OUT | code $CODE $(cat $R/$CODE/CODE_HASH) | options '$RSI_OPTS'" >> $P
for task in letter-e5 chess-e5 cifar100-e5 qnli-lora-75s sst2-lora-75s; do for s in 1 2 3; do
  echo "catch-$task exam --task $task --arm barebone-3runs --seeds $s --runs 3"
done; done | xargs -P 3 -L 1 $R/job5.sh
echo "$(date +%H:%M:%S) catch-up finished" >> $P
