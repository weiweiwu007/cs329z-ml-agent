#!/bin/bash
# curve.sh LABEL "EXAMTASK..." "K..." : the exam with the playbook as it stood after K practice
# rollouts of a finished study (arm LABEL-after-KK), 3 repeats per task.
# Environment: STUDY_OUT, CODE, TAG, RSI_OPTS, JOBMODE, PAR (same values as the study's round).
source /local/weiwei/rsi/env.sh
export OUT=$STUDY_OUT CODE TAG PAR JOBMODE RSI_OPTS
export R PY DATA KEY PYTHONPATH=$R/$CODE/src
cd $R/$CODE
label=$1; P=$R/logs/$TAG-pipeline.log; jobs=$R/logs/$TAG-jobs-curve-$label.txt
$PY $R/curve_snap.py $OUT $label $3 >> $R/logs/$TAG-curve.log 2>&1 || exit 1
echo "$(date +%H:%M:%S) curve started: $label | tasks $2 | rollouts $3" >> $P
: > $jobs
for k in $3; do kk=$(printf %02d $k); for task in $2; do for s in 1 2 3; do
  echo "curve-$task-$label exam --task $task --arm $label-after-$kk --playbook $OUT/study/$label/snapshots/after-$kk.json --seeds $s" >> $jobs
done; done; done
xargs -P ${PAR:-6} -L 1 $R/job5.sh < $jobs
echo "$(date +%H:%M:%S) curve finished: $label" >> $P
