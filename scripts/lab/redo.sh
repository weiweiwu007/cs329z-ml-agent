#!/bin/bash
# redo.sh TAG OUTFOLDER TASK ARM SEED ARGS... : rerun one exam job that shared its GPU with another
# user. The disturbed output is kept under OUT/disturbed/, the job is rerun with the same command.
source /local/weiwei/rsi/env.sh
tag=$1; out=$R/study-20261205-$2; task=$3; arm=$4; seed=$5; shift 5
export CODE=code-v12 TAG=$tag RSI_OPTS=explore=1 JOBMODE= OUT=$out
export R PY DATA KEY PYTHONPATH=$R/$CODE/src
cd $R/$CODE
src=$out/exam/$task/$arm/seed-$seed
[ -d $src ] || { echo "no $src"; exit 1; }
mkdir -p $out/disturbed/$task/$arm
mv $src $out/disturbed/$task/$arm/seed-$seed-$(date +%H%M%S)
echo "$(date +%H:%M:%S) redo (shared GPU with another user): $task $arm seed $seed; disturbed copy in $out/disturbed" >> $R/logs/$tag-pipeline.log
$R/job5.sh redo-$task-$arm "$@"
