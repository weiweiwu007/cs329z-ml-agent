#!/bin/bash
# job5.sh LOG ARGS... : run one rsi_ml command on a GPU that nobody else is using.
# Only the GPUs listed in $R/gpus.allow are ever used (user limit of 2026-12-05: four GPUs).
# Default: alone on the GPU (exclusive lock, GPU memory in use below 300 MiB); GPUs listed in
# $R/gpus.share are left to the shared jobs.
# JOBMODE=share: for small MLP tasks that finish far below the time limit. Several such jobs of
# mine share one GPU from $R/gpus.share (shared lock; slots from $R/gpus.slots, default 8).
# Needs R, PY, DATA, KEY, OUT, TAG and PYTHONPATH from the caller.
log=$1; shift
# The full-size Covertype task runs close to the time limit: it always gets a GPU alone.
case " $* " in *" covertype-e5 "*) JOBMODE= ;; esac
P=$R/logs/$TAG-pipeline.log
sleep $(( RANDOM % 8 ))
run() {
  local g=$1; shift
  local keep=""
  if [ "$JOBMODE" != share ]; then
    # A job that has the GPU alone keeps about 0.4 GB allocated for its whole life, so that other
    # users see the GPU as taken between its training runs (each run is a separate process).
    CUDA_VISIBLE_DEVICES=$g $PY -c "import torch, time; x = torch.empty(256, 1024, 1024, device='cuda'); time.sleep(10**7)" > /dev/null 2>&1 &
    keep=$!
  fi
  CUDA_VISIBLE_DEVICES=$g $PY -m rsi_ml.rsi.cli "$@" --data $DATA --out $OUT --env-file $KEY >> $R/logs/$TAG-$log.log 2>&1
  local code=$?
  [ -n "$keep" ] && kill $keep 2>/dev/null
  echo "$(date +%H:%M:%S) [exit $code] gpu $g${JOBMODE:+ $JOBMODE}: $*" >> $P
  exit $code
}
while true; do
  allow=" $(cat $R/gpus.allow 2>/dev/null) "; share=" $(cat $R/gpus.share 2>/dev/null) "
  slots=$(cat $R/gpus.slots 2>/dev/null); slots=${slots:-8}
  if [ "$JOBMODE" = share ]; then
    for g in $share; do
      case "$allow" in *" $g "*) ;; *) continue ;; esac
      exec {fd}>>$R/locks/gpu-$g.lock
      if flock -s -n $fd; then
        for k in $(seq 1 $slots); do
          exec {sfd}>>$R/locks/gpu-$g.slot-$k
          if flock -n $sfd; then
            total=$(nvidia-smi -i $g --query-gpu=memory.used --format=csv,noheader,nounits)
            mine=0; foreign=0
            while IFS=', ' read -r pid mem; do
              [ -n "$pid" ] || continue
              if [ "$(ps -o user= -p $pid 2>/dev/null)" = "$USER" ]; then mine=$(( mine + mem )); else foreign=1; fi
            done < <(nvidia-smi -i $g --query-compute-apps=pid,used_memory --format=csv,noheader,nounits)
            if [ $foreign = 0 ] && [ $(( ${total:-99999} - mine )) -lt 300 ]; then run $g "$@"; fi
            exec {sfd}>&-
            break
          fi
          exec {sfd}>&-
        done
      fi
      exec {fd}>&-
    done
  else
    mapfile -t used < <(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
    for g in $allow; do
      case "$share" in *" $g "*) continue ;; esac
      # A study runs for more than an hour: only on my own GPUs ($R/gpus.base), never on a borrowed one.
      case " $* " in *" study "*) case " $(cat $R/gpus.base 2>/dev/null) " in *" $g "*) ;; *) continue ;; esac ;; esac
      [ "${used[$g]:-99999}" -lt 300 ] || continue
      exec {fd}>>$R/locks/gpu-$g.lock
      if flock -n $fd; then
        now=$(nvidia-smi -i $g --query-gpu=memory.used --format=csv,noheader,nounits)
        if [ "${now:-99999}" -lt 300 ]; then run $g "$@"; fi
      fi
      exec {fd}>&-
    done
  fi
  sleep $(( 10 + RANDOM % 10 ))
done
