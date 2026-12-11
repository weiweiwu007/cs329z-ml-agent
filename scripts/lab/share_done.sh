#!/bin/bash
# share_done.sh : empty gpus.share once all eight extra MLP studies have finished their exams.
R=/local/weiwei/rsi
while true; do
  n=$(grep -l "pipeline-finished" $R/logs/r10mexp[d-k]-pipeline.log 2>/dev/null | wc -l)
  [ "$n" -ge 8 ] && break
  sleep 60
done
: > $R/gpus.share
echo "$(date +%H:%M:%S) all 8 MLP studies finished; gpus.share emptied" >> $R/logs/mlp-extra.log
