#!/bin/bash
# extend.sh LABEL PRACTICE_TASK ROLLOUTS "EXAMTASK..." "K..." : continue a finished study to more
# practice rollouts (same folder, same code and options; rollouts already done are kept as they
# are), then take the exam with the playbook as it stood after each K (curve.sh).
# Environment: STUDY_OUT, CODE, TAG, RSI_OPTS, JOBMODE, PAR, PRACTICE_SEED, RUNS.
source /local/weiwei/rsi/env.sh
export OUT=$STUDY_OUT CODE TAG PAR JOBMODE RSI_OPTS
export R PY DATA KEY PYTHONPATH=$R/$CODE/src
cd $R/$CODE
echo "$(date +%H:%M:%S) extending study $1 to $3 rollouts" >> $R/logs/$TAG-pipeline.log
$R/job5.sh study-$1 study --task $2 --label $1 --rollouts $3 --runs ${RUNS:-3} ${PRACTICE_SEED:+--practice-seed $PRACTICE_SEED} || exit 1
$R/curve.sh $1 "$4" "$5"
