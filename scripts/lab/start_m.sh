#!/bin/bash
source /local/weiwei/rsi/env.sh
cd ~/ml-agent
$PY $R/patches/v9_patch.py src/rsi_ml/rsi || exit 1
PYTHONPATH=~/ml-agent/src $PY -m rsi_ml.rsi.cli data --data $DATA --tasks covertype15k-e5 2>&1 | tail -1
PYTHONPATH=~/ml-agent/src $PY -c "
from rsi_ml.rsi.tasks import build_task
from pathlib import Path
t = build_task(Path('$DATA'), 'covertype15k-e5', 1); print(t.dataset.identity, t.dataset.train_rows, t.dataset.validation_rows, t.limits.max_epochs)"
$PY -m pytest -q tests/test_rsi_loop.py tests/test_rsi_playbook.py 2>&1 | tail -1
rm -rf $R/code-v9 && mkdir -p $R/code-v9 && cp -r ~/ml-agent/src $R/code-v9/src && find $R/code-v9 -name __pycache__ -prune -exec rm -rf {} +
(cd $R/code-v9 && find src -name "*.py" | sort | xargs sha256sum | sha256sum | cut -c1-16 | tee CODE_HASH)
tmux new-session -d -s r3m1 "STUDY_OUT=$R/study-20261205-r3-m1 CODE=code-v9 TAG=r3m1 ROLLOUTS=12 PRACTICE_SEED=1 $R/round.sh 'mlp covertype15k-e5 letter-e5 chess-e5'"
tmux new-session -d -s r3m2 "STUDY_OUT=$R/study-20261205-r3-m2 CODE=code-v9 TAG=r3m2 ROLLOUTS=12 PRACTICE_SEED=1 $R/round.sh 'mlp chess-e5 letter-e5 covertype15k-e5'"
sleep 20
tmux ls | cut -c1-14 | tr "\n" " "; echo
echo "studies running: $(pgrep -u weiwei -f '[c]li study' | wc -l); waiting jobs: $(pgrep -u weiwei -f '[j]ob.sh' | wc -l)"
