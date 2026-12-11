#!/bin/bash
# Round 8: candidates for the one final version, every kind at 12 practice rollouts x 3 runs.
# code-v12. explore=1 (MLP counterpart: r7-mexpa/b/c) and explore=1,split=1 (MLP counterpart: r7-mxs).
source /local/weiwei/rsi/env.sh
go() {  # go NAME OPTS ROLLOUTS RUNS MODE PAR SPEC
  tmux new-session -d -s r8$1 "STUDY_OUT=$R/study-20261205-r8-$1 CODE=code-v12 TAG=r8$1 RSI_OPTS='$2' ROLLOUTS=$3 RUNS=$4 JOBMODE=$5 PAR=$6 PRACTICE_SEED=1 $R/round5.sh '$7'"
}
C='cnn cifar10-e5 cifar100-e5'
L='lora mnli100k-lora-75s qnli-lora-75s sst2-lora-75s'
go cexp 'explore=1'         12 3 '' 6 "$C"
go lexp 'explore=1'         12 3 '' 6 "$L"
go cxs  'explore=1,split=1' 12 3 '' 6 "$C"
go lxs  'explore=1,split=1' 12 3 '' 6 "$L"
sleep 10
tmux ls | cut -d: -f1 | tr "\n" " "; echo
