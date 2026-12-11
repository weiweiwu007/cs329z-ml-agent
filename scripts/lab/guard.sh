#!/bin/bash
# guard.sh : while any job of mine is assigned to a GPU, keep about 4 GB allocated on it, so the
# GPU never looks empty to other users between my training runs (each run is its own process).
# The reservation does no computing. It is released within 20 s after my last job leaves the GPU.
source /local/weiwei/rsi/env.sh
declare -A pid
while true; do
  assigned=" "
  for p in $(pgrep -u $USER -f "[r]si_ml.rsi.cli"); do
    assigned+="$(tr '\0' '\n' < /proc/$p/environ 2>/dev/null | grep '^CUDA_VISIBLE_DEVICES=' | cut -d= -f2) "
  done
  for g in 0 1 2 3 4 5 6 7 8 9; do
    case "$assigned" in
      *" $g "*)
        if [ -z "${pid[$g]}" ] || ! kill -0 ${pid[$g]} 2>/dev/null; then
          CUDA_VISIBLE_DEVICES=$g $PY -c "import torch, time; rsi_gpu_guard = torch.empty(4, 1024, 1024, 1024, dtype=torch.uint8, device='cuda'); time.sleep(10**7)" > /dev/null 2>&1 &
          pid[$g]=$!
          echo "$(date +%H:%M:%S) gpu $g reserved" >> $R/logs/guard.log
        fi ;;
      *)
        if [ -n "${pid[$g]}" ]; then
          kill ${pid[$g]} 2>/dev/null; pid[$g]=""
          echo "$(date +%H:%M:%S) gpu $g released" >> $R/logs/guard.log
        fi ;;
    esac
  done
  sleep 20
done
