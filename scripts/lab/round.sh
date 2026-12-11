#!/bin/bash
# round.sh "LABEL PRACTICE_TASK EXAM_TASK..." ... : one full round. Every job runs alone on a GPU
# that nobody else is using. Environment: STUDY_OUT, CODE, TAG, ROLLOUTS, PRACTICE_SEED, PAR.
source /local/weiwei/rsi/env.sh
export OUT=$STUDY_OUT CODE TAG
export R PY DATA KEY PYTHONPATH=$R/$CODE/src
cd $R/$CODE
P=$R/logs/$TAG-pipeline.log
echo "$(date +%H:%M:%S) round started: $* | out $OUT | code $CODE $(cat $R/$CODE/CODE_HASH) | rollouts ${ROLLOUTS:-3} x 3 | practice seed ${PRACTICE_SEED:-rollout number}" >> $P
follow=()
for spec in "$@"; do
  set -- $spec; label=$1; practice=$2; shift 2
  $R/job.sh study-$label study --task $practice --label $label --rollouts ${ROLLOUTS:-3} --runs 3 ${PRACTICE_SEED:+--practice-seed $PRACTICE_SEED} &
  for task in "$@"; do for s in 1 2 3; do
    $R/job.sh exam-$task-barebone exam --task $task --arm barebone --seeds $s &
  done; done
  follow+=("$label $*")
done
sleep 5
$R/pipeline4.sh "${follow[@]}"
wait
