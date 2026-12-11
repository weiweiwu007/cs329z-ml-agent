#!/bin/bash
# Round 10: the chosen version (code-v12, explore=1) at 24 practice rollouts x 3 runs for every
# kind, with ablations on the final playbook and the learning curve.
source /local/weiwei/rsi/env.sh
K="1 2 4 8 12 16 20"
go() {  # go NAME MODE PAR LABEL PRACTICE EXAMS
  tmux new-session -d -s r10$1 "STUDY_OUT=$R/study-20261205-r10-$1 CODE=code-v12 TAG=r10$1 RSI_OPTS=explore=1 ROLLOUTS=24 RUNS=3 JOBMODE=$2 PAR=$3 PRACTICE_SEED=1 $R/full.sh $4 $5 '$6' '$K'"
}
go cexp  ''    6 cnn  cifar10-e5         'cifar100-e5'
go lexp  ''    6 lora mnli100k-lora-75s  'qnli-lora-75s sst2-lora-75s'
go mexpa share 8 mlp  covertype15k-e5    'letter-e5 chess-e5'
go mexpb share 8 mlp  covertype15k-e5    'letter-e5 chess-e5'
# second CNN and LoRA studies: continue the 12-rollout studies of round 8 once their exams are done
for v in "cexp cnn cifar10-e5 cifar100-e5" "lexp lora mnli100k-lora-75s qnli-lora-75s sst2-lora-75s"; do
  set -- $v; name=$1; label=$2; practice=$3; shift 3
  tmux new-session -d -s xr8$name "until grep -q pipeline-finished $R/logs/r8$name-pipeline.log; do sleep 30; done; STUDY_OUT=$R/study-20261205-r8-$name CODE=code-v12 TAG=r8$name RSI_OPTS=explore=1 JOBMODE= PAR=6 PRACTICE_SEED=1 $R/extend.sh $label $practice 24 '$*' '1 2 4 8 16 20 24'"
done
sleep 10
tmux ls | cut -d: -f1 | tr "\n" " "; echo
