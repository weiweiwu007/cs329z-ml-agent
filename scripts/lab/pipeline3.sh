#!/bin/bash
# pipeline3.sh KIND... : study -> exam (before and after) -> ablations -> figures, on a shared server.
# Every job waits for a GPU that no other user and no other job of ours is using, then holds it
# alone (training time is part of the protocol). Environment: STUDY_OUT, CODE, TAG, ROLLOUTS, RUNS.
source /local/weiwei/rsi/env.sh
OUT=${STUDY_OUT:-$OUT}; CODE=${CODE:-code-v3}; TAG=${TAG:-r2}
export PYTHONPATH=$R/$CODE/src
cd $R/$CODE
mkdir -p $R/locks
P=$R/logs/$TAG-pipeline.log
run() {  # run LOG ARGS... : blocks until a clean GPU is free
  local log=$1; shift
  local g fd used code
  while true; do
    for g in 0 1 2 3 4 5 6 7 8 9; do
      exec {fd}>$R/locks/gpu-$g.lock
      if flock -n $fd; then
        used=$(nvidia-smi -i $g --query-gpu=memory.used --format=csv,noheader,nounits)
        if [ "${used:-99999}" -lt 300 ]; then
          CUDA_VISIBLE_DEVICES=$g $PY -m rsi_ml.rsi.cli "$@" --data $DATA --out $OUT --env-file $KEY >> $R/logs/$TAG-$log.log 2>&1
          code=$?
          echo "$(date +%H:%M:%S) [exit $code] gpu $g: $*" >> $P
          exec {fd}>&-
          return $code
        fi
      fi
      exec {fd}>&-
    done
    sleep 15
  done
}
kind() {  # kind LABEL PRACTICE_TASK EXAMTASK...
  local label=$1 practice=$2; shift 2
  run study-$label study --task $practice --label $label --rollouts ${ROLLOUTS:-3} --runs ${RUNS:-3} &
  for task in "$@"; do
    run exam-$task-barebone exam --task $task --arm barebone --seeds ${SEEDS:-1,2,3} &
  done
  wait
  local pb=$OUT/study/$label/playbook.json
  for task in "$@"; do
    ( run exam-$task-$label exam --task $task --arm $label --playbook $pb --seeds ${SEEDS:-1,2,3} \
      && run ablate-$task-$label ablate --task $task --label $label --playbook $pb --seeds ${SEEDS:-1,2,3} ) &
  done
  wait
  echo "$(date +%H:%M:%S) kind $label finished" >> $P
}
echo "$(date +%H:%M:%S) pipeline started: $* | out $OUT | code $CODE $(cat $R/$CODE/CODE_HASH) | GPUs: first clean one | rollouts ${ROLLOUTS:-3} x runs ${RUNS:-3}" >> $P
for spec in "$@"; do
  case $spec in
    mlp) kind mlp covertype letter chess & ;;
    cnn) kind cnn cifar10-60s cifar100-60s & ;;
    lora) kind lora qnli-lora mnli100k-lora sst2-lora & ;;
  esac
done
wait
$PY -m rsi_ml.rsi.cli figures --out $OUT > $R/logs/$TAG-figures.log 2>&1
echo "$(date +%H:%M:%S) pipeline-finished: $*" >> $P
