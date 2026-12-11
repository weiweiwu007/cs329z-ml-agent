#!/bin/bash
# only.sh LABEL "EXAMTASK..." : extra analysis added 2026-12-05 11:53 (Claude, under delegation).
# The exam with a playbook that holds a single bullet of the final playbook (arm LABEL-only-bN),
# 3 repeats per task. It complements the remove-one-bullet ablation where bullets overlap.
# Environment: STUDY_OUT, CODE, TAG, RSI_OPTS, JOBMODE, PAR (same values as the study's round).
source /local/weiwei/rsi/env.sh
export OUT=$STUDY_OUT CODE TAG PAR JOBMODE RSI_OPTS
export R PY DATA KEY PYTHONPATH=$R/$CODE/src
cd $R/$CODE
label=$1; P=$R/logs/$TAG-pipeline.log; jobs=$R/logs/$TAG-jobs-only-$label.txt
ids=$($PY $R/only_snap.py $OUT $label) || exit 1
echo "$(date +%H:%M:%S) only-one-bullet started: $label | tasks $2 | bullets $(echo $ids)" >> $P
: > $jobs
for id in $ids; do for task in $2; do for s in 1 2 3; do
  echo "only-$task-$label exam --task $task --arm $label-only-$id --playbook $OUT/study/$label/snapshots/only-$id.json --seeds $s" >> $jobs
done; done; done
xargs -P ${PAR:-6} -L 1 $R/job5.sh < $jobs
echo "$(date +%H:%M:%S) only-one-bullet finished: $label" >> $P
