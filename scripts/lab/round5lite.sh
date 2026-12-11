#!/bin/bash
# round5.sh "LABEL PRACTICE_TASK EXAM_TASK..." ... : one full round (study, barebone exam, playbook
# exam, one-bullet-removed exams, figures).
# Environment: STUDY_OUT, CODE, TAG, ROLLOUTS, RUNS, PRACTICE_SEED, PAR, JOBMODE, RSI_OPTS.
source /local/weiwei/rsi/env.sh
export OUT=$STUDY_OUT CODE TAG PAR JOBMODE RSI_OPTS SEEDS
export R PY DATA KEY PYTHONPATH=$R/$CODE/src
cd $R/$CODE
P=$R/logs/$TAG-pipeline.log
echo "$(date +%H:%M:%S) round started: $* | out $OUT | code $CODE $(cat $R/$CODE/CODE_HASH) | options '${RSI_OPTS}' | rollouts ${ROLLOUTS:-3} x ${RUNS:-3} runs | practice seed ${PRACTICE_SEED:-rollout number} | job mode ${JOBMODE:-alone}" >> $P
follow=()
for spec in "$@"; do
  set -- $spec; label=$1; practice=$2; shift 2
  $R/job5.sh study-$label study --task $practice --label $label --rollouts ${ROLLOUTS:-3} --runs ${RUNS:-3} ${PRACTICE_SEED:+--practice-seed $PRACTICE_SEED} &
  for task in "$@"; do for s in ${SEEDS:-1 2 3}; do
    $R/job5.sh exam-$task-barebone exam --task $task --arm barebone --seeds $s &
  done; done
  follow+=("$label $*")
done
sleep 5
$R/pipeline5lite.sh "${follow[@]}"
wait
