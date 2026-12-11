#!/bin/bash
# ablate_later.sh NAME LABEL "EXAMTASK..." [curve] : remove-one exams (and with "curve" the
# learning-curve arms 1 2 4 8 12 16 20) for a study that was run with the lite pipeline.
source /local/weiwei/rsi/env.sh
name=$1; label=$2; tasks=$3
export STUDY_OUT=$R/study-20261205-$name CODE=code-v12 TAG=$(echo $name | tr -d -) RSI_OPTS=explore=1 JOBMODE= PAR=4
export OUT=$STUDY_OUT R PY DATA KEY PYTHONPATH=$R/$CODE/src
cd $R/$CODE
P=$R/logs/$TAG-pipeline.log; pb=$OUT/study/$label/playbook.json; jobs=$R/logs/$TAG-jobs-ablate-$label.txt
ids=$($PY -c "import json; print(' '.join(b['id'] for b in json.load(open('$pb'))['bullets']))")
echo "$(date +%H:%M:%S) ablations started (picked study): $label | tasks $tasks | bullets $ids" >> $P
: > $jobs
for task in $tasks; do for id in $ids; do for s in 1 2 3; do
  echo "ablate-$task-$label ablate --task $task --label $label --playbook $pb --only $id --seeds $s" >> $jobs
done; done; done
xargs -P $PAR -L 1 $R/job5.sh < $jobs
echo "$(date +%H:%M:%S) ablations finished: $label" >> $P
[ "$4" = curve ] && $R/curve.sh $label "$tasks" "1 2 4 8 12 16 20"
echo "$(date +%H:%M:%S) later-finished" >> $P
