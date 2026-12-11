#!/bin/bash
# hold.sh G... : keep my own jobs off these GPUs (user limit of 2026-12-05: four GPUs only).
# For each GPU it takes the share slots and the GPU lock as the jobs now running there finish,
# then holds them, so no waiting job of mine can start there. It uses no GPU itself.
R=/local/weiwei/rsi
for g in "$@"; do
  for k in 1 2 3 4 5 6 7 8; do flock -x $R/locks/gpu-$g.slot-$k sleep infinity & done
  ( flock -x $R/locks/gpu-$g.lock sh -c "echo \$(date +%H:%M:%S) gpu $g closed to my jobs >> $R/logs/hold.log; sleep infinity" ) &
done
wait
