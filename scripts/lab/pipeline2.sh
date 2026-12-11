#!/bin/bash
# pipeline.sh KIND... : study -> exam (before and after) -> ablations -> figures.
# Environment: STUDY_OUT (output folder), CODE (frozen code copy), TAG (log prefix), GPUS (list),
# ROLLOUTS, RUNS. Each kind uses a contiguous slice of GPUS: mlp 3, cnn 2, lora 3.
source /local/weiwei/rsi/env.sh
OUT=${STUDY_OUT:-$OUT}; CODE=${CODE:-code-v1}; TAG=${TAG:-r1}
export PYTHONPATH=$R/$CODE/src
cd $R/$CODE
P=$R/logs/$TAG-pipeline.log
run() {  # run GPU LOG ARGS...
  local gpu=$1 log=$2; shift 2
  CUDA_VISIBLE_DEVICES=$gpu $PY -m rsi_ml.rsi.cli "$@" --data $DATA --out $OUT --env-file $KEY >> $R/logs/$TAG-$log.log 2>&1
  local code=$?
  echo "$(date +%H:%M:%S) [exit $code] gpu $gpu: $*" >> $P
  return $code
}
kind() {  # kind LABEL PRACTICE_TASK STUDY_GPU EXAMTASK:GPU ...
  local label=$1 practice=$2 gpu=$3; shift 3
  run $gpu study-$label study --task $practice --label $label --rollouts ${ROLLOUTS:-3} --runs ${RUNS:-3} &
  for pair in "$@"; do
    run ${pair##*:} exam-${pair%%:*}-barebone exam --task ${pair%%:*} --arm barebone --seeds ${SEEDS:-1,2,3} &
  done
  wait
  local pb=$OUT/study/$label/playbook.json
  for pair in "$@"; do
    ( run ${pair##*:} exam-${pair%%:*}-$label exam --task ${pair%%:*} --arm $label --playbook $pb --seeds ${SEEDS:-1,2,3} \
      && run ${pair##*:} ablate-${pair%%:*}-$label ablate --task ${pair%%:*} --label $label --playbook $pb --seeds ${SEEDS:-1,2,3} ) &
  done
  wait
  echo "$(date +%H:%M:%S) kind $label finished" >> $P
}
if [ -n "$GPUS" ]; then FREE=( $GPUS ); else
  FREE=( $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F", " '$2 < 500 {print $1}') )
fi
echo "$(date +%H:%M:%S) pipeline started: $* | out $OUT | code $CODE $(cat $R/$CODE/CODE_HASH) | GPUs: ${FREE[*]} | rollouts ${ROLLOUTS:-3} x runs ${RUNS:-3}" >> $P
i=0
for spec in "$@"; do
  case $spec in
    mlp) kind mlp ${MLP_PRACTICE:-covertype} ${FREE[$i]} ${MLP_EXAM1:-letter}:${FREE[$((i+1))]} ${MLP_EXAM2:-chess}:${FREE[$((i+2))]} & i=$((i+3)) ;;
    cnn) kind cnn ${CNN_PRACTICE:-cifar10-60s} ${FREE[$i]} ${CNN_EXAM:-cifar100-60s}:${FREE[$((i+1))]} & i=$((i+2)) ;;
    lora) kind lora ${LORA_PRACTICE:-qnli-lora} ${FREE[$i]} ${LORA_EXAM1:-mnli100k-lora}:${FREE[$((i+1))]} ${LORA_EXAM2:-sst2-lora}:${FREE[$((i+2))]} & i=$((i+3)) ;;
  esac
done
wait
$PY -m rsi_ml.rsi.cli figures --out $OUT > $R/logs/$TAG-figures.log 2>&1
echo "$(date +%H:%M:%S) pipeline-finished" >> $P
