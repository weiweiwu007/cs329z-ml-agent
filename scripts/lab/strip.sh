#!/bin/bash
# strip.sh LABEL "EXAMTASK..." SOURCE : the exam with the final playbook after its numbers were
# removed by strip_snap.py (arm LABEL-stripped), 3 repeats per task. SOURCE is playbook.json or
# snapshots/after-24.json inside the study folder. Added 2026-12-05 (user go-ahead 14:10).
# Environment: STUDY_OUT, CODE, TAG, RSI_OPTS, JOBMODE, PAR (same values as the study's round).
source /local/weiwei/rsi/env.sh
export OUT=$STUDY_OUT CODE TAG PAR JOBMODE RSI_OPTS
export R PY DATA KEY PYTHONPATH=$R/$CODE/src
cd $R/$CODE
label=$1; P=$R/logs/$TAG-pipeline.log; jobs=$R/logs/$TAG-jobs-strip-$label.txt
$PY $R/strip_snap.py $OUT $label $OUT/study/$label/$3 $KEY > $R/logs/$TAG-strip.log 2>&1 || { echo "$(date +%H:%M:%S) strip FAILED: $label" >> $P; exit 1; }
echo "$(date +%H:%M:%S) stripped-playbook exam started: $label | tasks $2 | source $3" >> $P
: > $jobs
for task in $2; do for s in 1 2 3; do
  echo "strip-$task-$label exam --task $task --arm $label-stripped --playbook $OUT/study/$label/snapshots/stripped.json --seeds $s" >> $jobs
done; done
xargs -P ${PAR:-6} -L 1 $R/job5.sh < $jobs
echo "$(date +%H:%M:%S) stripped-playbook exam finished: $label" >> $P
