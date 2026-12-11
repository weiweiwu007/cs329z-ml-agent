#!/bin/bash
# job.sh LOG ARGS... : run one rsi_ml command alone on the first GPU that nobody is using.
# Needs R, PY, DATA, KEY, OUT, TAG and PYTHONPATH from the caller.
log=$1; shift
P=$R/logs/$TAG-pipeline.log
sleep $(( RANDOM % 8 ))
while true; do
  mapfile -t used < <(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
  for g in 0 1 2 3 4 5 6 7 8 9; do
    [ "${used[$g]:-99999}" -lt 300 ] || continue
    exec {fd}>$R/locks/gpu-$g.lock
    if flock -n $fd; then
      now=$(nvidia-smi -i $g --query-gpu=memory.used --format=csv,noheader,nounits)
      if [ "${now:-99999}" -lt 300 ]; then
        CUDA_VISIBLE_DEVICES=$g $PY -m rsi_ml.rsi.cli "$@" --data $DATA --out $OUT --env-file $KEY >> $R/logs/$TAG-$log.log 2>&1
        code=$?
        echo "$(date +%H:%M:%S) [exit $code] gpu $g: $*" >> $P
        exit $code
      fi
    fi
    exec {fd}>&-
  done
  sleep $(( 10 + RANDOM % 10 ))
done
