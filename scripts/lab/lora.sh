#!/bin/bash
# lora.sh : barebone screen and study for the three LoRA text tasks, from a frozen code copy.
source /local/weiwei/rsi/env.sh
export PYTHONPATH=$R/code-v2/src
cd $R/code-v2
P=$R/logs/pipeline-lora.log
run() {
  local gpu=$1 log=$2; shift 2
  CUDA_VISIBLE_DEVICES=$gpu $PY -m rsi_ml.rsi.cli "$@" --data $DATA --out $OUT --env-file $KEY >> $R/logs/$log.log 2>&1
  local code=$?
  echo "$(date +%H:%M:%S) [exit $code] gpu $gpu: $*" >> $P
  return $code
}
FREE=( "$@" )  # four GPUs given by the caller, checked idle and not reserved by another pipeline
echo "$(date +%H:%M:%S) lora screen started | GPUs: ${FREE[*]}" >> $P
[ ${#FREE[@]} -ge 4 ] || { echo "need four GPUs; not starting" >> $P; exit 1; }
i=0
for t in sst2 qnli mnli100k; do
  run ${FREE[$i]} study-lora-$t study --task $t-lora --label lora-$t --rollouts 3 --runs 3 &
  i=$((i + 1))
done
( for t in sst2 qnli mnli100k; do run ${FREE[3]} exam-$t-lora-barebone exam --task $t-lora --arm barebone --seeds 1,2,3; done ) &
wait
echo "$(date +%H:%M:%S) lora-screen-finished" >> $P
