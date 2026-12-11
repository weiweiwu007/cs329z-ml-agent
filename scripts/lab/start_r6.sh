#!/bin/bash
# Round 6: code-v12. Plain prompts (as v7) on the Chess and Letter practice roles, and option split=1 on every kind.
source /local/weiwei/rsi/env.sh
cd ~/ml-agent && $PY -m pytest -q tests/test_rsi_loop.py tests/test_rsi_playbook.py 2>&1 | tail -1
for o in "" "split=1"; do RSI_OPTS=$o PYTHONPATH=src $PY -c "from rsi_ml.rsi import prompts as p; print(p.PROMPT_VERSION, 'Never put a whole recipe' in p.UPDATER, 'One\n  piece of guidance per bullet' in p.UPDATER, '@@' in p.PROPOSER + p.UPDATER)"; done
rm -rf $R/code-v12 && mkdir -p $R/code-v12 && cp -r ~/ml-agent/src $R/code-v12/src && find $R/code-v12 -name __pycache__ -prune -exec rm -rf {} +
(cd $R/code-v12 && find src -name "*.py" | sort | xargs sha256sum | sha256sum | cut -c1-16 | tee CODE_HASH)
go() {  # go NAME OPTS ROLLOUTS RUNS MODE PAR SPEC
  tmux new-session -d -s r6$1 "STUDY_OUT=$R/study-20261205-r6-$1 CODE=code-v12 TAG=r6$1 RSI_OPTS='$2' ROLLOUTS=$3 RUNS=$4 JOBMODE=$5 PAR=$6 PRACTICE_SEED=1 $R/round5.sh '$7'"
}
MC='mlp chess-e5 letter-e5 covertype-e5 covertype15k-e5'
ML='mlp letter-e5 chess-e5 covertype-e5 covertype15k-e5'
go mchess0  ''        12 3 share 16 "$MC"
go mletter0 ''        12 3 share 16 "$ML"
go mchessS  'split=1' 12 3 share 16 "$MC"
go mletterS 'split=1' 12 3 share 16 "$ML"
go cS       'split=1'  8 3 ''    10 'cnn cifar10-e5 cifar100-e5'
go lS       'split=1'  8 3 ''    10 'lora mnli100k-lora-75s qnli-lora-75s sst2-lora-75s'
sleep 20
tmux ls | cut -d: -f1 | tr "\n" " "; echo
