#!/bin/bash
# pjob.sh TASK LABEL BASE OVERRIDE_JSON : one no-LLM probe alone on the first GPU nobody is using.
source /local/weiwei/rsi/env.sh
export PYTHONPATH=$R/${CODE:-code-v4}/src
cd $R/${CODE:-code-v4}
sleep $(( RANDOM % 6 ))
while true; do
  mapfile -t used < <(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
  for g in 9 8 7 6 5 4 1; do
    [ "${used[$g]:-99999}" -lt 300 ] || continue
    exec {fd}>$R/locks/gpu-$g.lock
    if flock -n $fd; then
      now=$(nvidia-smi -i $g --query-gpu=memory.used --format=csv,noheader,nounits)
      if [ "${now:-99999}" -lt 300 ]; then
        CUDA_VISIBLE_DEVICES=$g $PY $R/probe.py "$@" >> $R/logs/${PLOG:-probes2}.log 2>&1
        exit $?
      fi
    fi
    exec {fd}>&-
  done
  sleep $(( 8 + RANDOM % 8 ))
done
