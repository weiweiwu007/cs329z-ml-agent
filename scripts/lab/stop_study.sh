#!/bin/bash
# stop_study.sh NAME... : stop my own round-10 jobs of the given names (tmux session r10NAME and
# every process below it), and mark the output folder as stopped. Outputs are kept.
source /local/weiwei/rsi/env.sh
tree() { for c in $(pgrep -P $1); do tree $c; done; echo $1; }
for n in "$@"; do
  s=r10$n
  pane=$(tmux list-panes -t $s -F '#{pane_pid}' 2>/dev/null)
  if [ -n "$pane" ]; then
    pids=$(for p in $pane; do tree $p; done)
    kill $pids 2>/dev/null; sleep 2; kill -9 $pids 2>/dev/null
    tmux kill-session -t $s 2>/dev/null
  fi
  d=$R/study-20261205-r10-$n
  [ -d $d ] && echo "Stopped $(date '+%Y-%m-%d %H:%M:%S') on the user's decision: the playbook design changed (general task-based lessons). Partial outputs; not used in any result." > $d/STOPPED.txt
  echo "$(date +%H:%M:%S) stopped $s" >> $R/logs/stopped.log
done
