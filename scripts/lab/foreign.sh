#!/bin/bash
# foreign.sh : every 15 s, log any other user's computing process on a GPU that one of my jobs is
# assigned to, so training runs slowed by a shared GPU can be identified afterwards. Logs changes only.
source /local/weiwei/rsi/env.sh
declare -A last
while true; do
  mine=" "
  for p in $(pgrep -u $USER -f "[r]si_ml.rsi.cli"); do
    mine+="$(tr '\0' '\n' < /proc/$p/environ 2>/dev/null | grep '^CUDA_VISIBLE_DEVICES=' | cut -d= -f2) "
  done
  declare -A uuid2idx
  while IFS=, read i u; do uuid2idx[$(echo $u)]=$(echo $i); done < <(nvidia-smi --query-gpu=index,uuid --format=csv,noheader)
  declare -A now=()
  while IFS=, read u p m; do
    g=${uuid2idx[$(echo $u)]}; p=$(echo $p); m=$(echo $m | cut -d' ' -f1)
    owner=$(ps -o user= -p $p 2>/dev/null)
    [ -z "$owner" ] && continue; [ "$owner" = "$USER" ] && continue; [ "$m" -lt 100 ] && continue
    now[$g]+="$owner:${m}MiB "
  done < <(nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader)
  for g in 0 1 2 3 4 5 6 7 8 9; do
    case "$mine" in *" $g "*) cur="${now[$g]}" ;; *) cur="" ;; esac
    if [ "$cur" != "${last[$g]}" ]; then
      if [ -n "$cur" ]; then echo "$(date +%H:%M:%S) gpu $g shared with: $cur" >> $R/logs/foreign.log
      else echo "$(date +%H:%M:%S) gpu $g clear" >> $R/logs/foreign.log; fi
      last[$g]="$cur"
    fi
  done
  sleep 15
done
