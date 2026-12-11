#!/bin/bash
# Round 5: code-v11 (explore=2), MLP practice-task comparison.
source /local/weiwei/rsi/env.sh
cd ~/ml-agent && $PY -m pytest -q tests/test_rsi_loop.py tests/test_rsi_playbook.py 2>&1 | tail -1
RSI_OPTS=explore=2,scale=1 PYTHONPATH=src $PY -c "from rsi_ml.rsi import prompts as p; print(p.PROMPT_VERSION, 'Refine a value only' in p.PROPOSER, '@@' in p.PROPOSER)"
rm -rf $R/code-v11 && mkdir -p $R/code-v11 && cp -r ~/ml-agent/src $R/code-v11/src && find $R/code-v11 -name __pycache__ -prune -exec rm -rf {} +
(cd $R/code-v11 && find src -name "*.py" | sort | xargs sha256sum | sha256sum | cut -c1-16 | tee CODE_HASH)
go() {  # go NAME OPTS ROLLOUTS RUNS MODE PAR SPEC
  tmux new-session -d -s r5$1 "STUDY_OUT=$R/study-20261205-r5-$1 CODE=code-v11 TAG=r5$1 RSI_OPTS='$2' ROLLOUTS=$3 RUNS=$4 JOBMODE=$5 PAR=$6 PRACTICE_SEED=1 $R/round5.sh '$7'"
}
go mchess2  'explore=2,scale=1' 12 3 share 16 'mlp chess-e5 letter-e5 covertype-e5 covertype15k-e5'
go mletter2 'explore=2,scale=1' 12 3 share 16 'mlp letter-e5 chess-e5 covertype-e5 covertype15k-e5'
go mcov2    'explore=2,scale=1' 12 3 share 16 'mlp covertype15k-e5 letter-e5 chess-e5'
go mletter1 'explore=1,scale=1' 12 3 share 16 'mlp letter-e5 chess-e5 covertype-e5 covertype15k-e5'
go mchess26 'explore=2,scale=1'  6 6 share 16 'mlp chess-e5 letter-e5 covertype-e5 covertype15k-e5'
sleep 20
tmux ls | cut -d: -f1 | tr "\n" " "; echo
