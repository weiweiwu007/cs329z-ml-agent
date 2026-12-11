#!/bin/bash
# Round 7: code-v12, option explore=1 alone. Three independent MLP studies with the user's roles
# (practice on the 15k-row Covertype sample), to see how much the result varies from study to
# study, and one with Chess as practice.
source /local/weiwei/rsi/env.sh
go() {  # go NAME OPTS ROLLOUTS RUNS MODE PAR SPEC
  tmux new-session -d -s r7$1 "STUDY_OUT=$R/study-20261205-r7-$1 CODE=code-v12 TAG=r7$1 RSI_OPTS='$2' ROLLOUTS=$3 RUNS=$4 JOBMODE=$5 PAR=$6 PRACTICE_SEED=1 $R/round5.sh '$7'"
}
M='mlp covertype15k-e5 letter-e5 chess-e5'
go mexpa 'explore=1' 12 3 share 8 "$M"
go mexpb 'explore=1' 12 3 share 8 "$M"
go mexpc 'explore=1' 12 3 share 8 "$M"
go mchessexp 'explore=1' 12 3 share 8 'mlp chess-e5 letter-e5 covertype-e5 covertype15k-e5'
sleep 15
tmux ls | cut -d: -f1 | tr "\n" " "; echo
