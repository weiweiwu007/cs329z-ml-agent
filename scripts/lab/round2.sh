#!/bin/bash
# round2.sh : (re)start the three studies, each alone on a clean GPU, then the fanned-out follow-up.
source /local/weiwei/rsi/env.sh
export OUT=${STUDY_OUT:-$OUT} CODE=${CODE:-code-v3} TAG=${TAG:-r2c}
export R PY DATA KEY PYTHONPATH=$R/$CODE/src
cd $R/$CODE
echo "$(date +%H:%M:%S) round2.sh started (studies resume from saved files) | out $OUT | code $CODE $(cat $R/$CODE/CODE_HASH)" >> $R/logs/$TAG-pipeline.log
$R/job.sh study-mlp study --task covertype --label mlp --rollouts ${ROLLOUTS:-5} --runs 3 &
$R/job.sh study-cnn study --task cifar10-60s --label cnn --rollouts ${ROLLOUTS:-5} --runs 3 &
$R/job.sh study-lora study --task qnli-lora --label lora --rollouts ${ROLLOUTS:-5} --runs 3 &
sleep 5
$R/pipeline4.sh "mlp letter chess" "cnn cifar100-60s" "lora mnli100k-lora sst2-lora"
wait
