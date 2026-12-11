#!/bin/bash
# Round 9: MLP replicates of the two final-version candidates (code-v12), 12 x 3.
# Letter as the practice task (two studies per candidate) and one more Covertype-15k study with split.
source /local/weiwei/rsi/env.sh
go() {  # go NAME OPTS ROLLOUTS RUNS MODE PAR SPEC
  tmux new-session -d -s r9$1 "STUDY_OUT=$R/study-20261205-r9-$1 CODE=code-v12 TAG=r9$1 RSI_OPTS='$2' ROLLOUTS=$3 RUNS=$4 JOBMODE=$5 PAR=$6 PRACTICE_SEED=1 $R/round5.sh '$7'"
}
ML='mlp letter-e5 chess-e5 covertype15k-e5'
go mLexpa 'explore=1'         12 3 share 8 "$ML"
go mLexpb 'explore=1'         12 3 share 8 "$ML"
go mLxsa  'explore=1,split=1' 12 3 share 8 "$ML"
go mLxsb  'explore=1,split=1' 12 3 share 8 "$ML"
go mxsb   'explore=1,split=1' 12 3 share 8 'mlp covertype15k-e5 letter-e5 chess-e5'
sleep 10
tmux ls | cut -d: -f1 | tr "\n" " "; echo
