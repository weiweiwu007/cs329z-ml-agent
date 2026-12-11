#!/bin/bash
# run.sh GPU SESSION ARGS... : one rsi_ml command on one GPU inside tmux, log in logs/SESSION.log
source /local/weiwei/rsi/env.sh
gpu=$1; name=$2; shift 2
tmux new-session -d -s "$name" "source $R/env.sh; cd ~/ml-agent; CUDA_VISIBLE_DEVICES=$gpu $PY -m rsi_ml.rsi.cli $* --data $DATA --out $OUT --env-file $KEY > $R/logs/$name.log 2>&1; echo \"[exit \$?]\" >> $R/logs/$name.log"
