#!/bin/bash
# idle.sh : keeps $R/gpus.allow current (user rules of 2026-12-05).
#   - The four GPUs in $R/gpus.base are always allowed (the user's four; restart after changing).
#   - Any other GPU is added once nobody has used it for 10 minutes in a row: no process of any
#     user, memory in use below 300 MiB, and no job of mine assigned to it.
#   - A GPU listed in $R/gpus.avoid is never borrowed (another user will use it later).
#   - A borrowed GPU is dropped as soon as another user's process appears on it; my job running
#     there finishes its current command and nothing new starts.
# While a GPU is not allowed, hold.sh keeps my already-waiting jobs off it.
R=/local/weiwei/rsi; BASE=$(cat $R/gpus.base); NEED=600; STEP=30
OTHER=""; for g in 0 1 2 3 4 5 6 7 8 9; do case " $BASE " in *" $g "*) ;; *) OTHER+="$g " ;; esac; done
L=$R/logs/idle.log
declare -A since borrowed holdpid
hold() { setsid $R/hold.sh $1 > /dev/null 2>&1 & holdpid[$1]=$!; }
release() { [ -n "${holdpid[$1]}" ] && kill -- -${holdpid[$1]} 2>/dev/null; holdpid[$1]=""; }
for g in $OTHER; do borrowed[$g]=0; since[$g]=""; hold $g; done
echo "$BASE" > $R/gpus.allow
echo "$(date +%H:%M:%S) started; allowed: $BASE" >> $L
trap 'for g in $OTHER; do release $g; done; exit' TERM INT HUP
while true; do
  now=$(date +%s)
  mapfile -t used < <(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
  assigned=" "
  for p in $(pgrep -u $USER -f "[r]si_ml.rsi.cli"); do
    assigned+="$(tr '\0' '\n' < /proc/$p/environ 2>/dev/null | grep '^CUDA_VISIBLE_DEVICES=' | cut -d= -f2) "
  done
  for g in $OTHER; do
    foreign=0; mine=0
    while IFS=', ' read -r pid mem; do
      [ -n "$pid" ] || continue
      if [ "$(ps -o user= -p $pid 2>/dev/null)" = "$USER" ]; then mine=$(( mine + mem )); else foreign=1; fi
    done < <(nvidia-smi -i $g --query-compute-apps=pid,used_memory --format=csv,noheader,nounits)
    rest=$(( ${used[$g]:-99999} - mine ))
    case " $(cat $R/gpus.avoid 2>/dev/null) " in *" $g "*)   # reserved by another user: never borrow
      if [ ${borrowed[$g]} = 1 ]; then borrowed[$g]=0; hold $g; echo "$(date +%H:%M:%S) gpu $g returned: listed in gpus.avoid" >> $L; fi
      since[$g]=""; continue ;; esac
    if [ ${borrowed[$g]} = 1 ]; then
      if [ $foreign = 1 ]; then   # memory alone is not used here: totals exceed the per-process sums
        borrowed[$g]=0; since[$g]=""; hold $g
        echo "$(date +%H:%M:%S) gpu $g returned: another user is on it" >> $L
      fi
    else
      case "$assigned" in *" $g "*) busy=1 ;; *) busy=0 ;; esac
      if [ $foreign = 0 ] && [ $rest -lt 300 ] && [ $mine = 0 ] && [ $busy = 0 ]; then
        [ -n "${since[$g]}" ] || since[$g]=$now
        if [ $(( now - ${since[$g]} )) -ge $NEED ]; then
          borrowed[$g]=1; release $g
          echo "$(date +%H:%M:%S) gpu $g borrowed: idle for 10 minutes" >> $L
        fi
      else
        since[$g]=""
      fi
    fi
  done
  list="$BASE"; for g in $OTHER; do [ ${borrowed[$g]} = 1 ] && list+=" $g"; done
  [ "$list" = "$(cat $R/gpus.allow)" ] || echo "$list" > $R/gpus.allow
  sleep $STEP
done
