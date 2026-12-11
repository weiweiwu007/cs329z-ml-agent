#!/bin/bash
# cancel_abl.sh TAG... : drop the not-yet-started one-bullet-removed exams of exploratory studies.
# Running jobs and exam jobs are left alone; only the queue (xargs) and waiting ablate jobs go.
R=/local/weiwei/rsi
for tag in "$@"; do
  n=0
  for p in $(pgrep -u $USER -x xargs); do
    [ "$(tr '\0' '\n' < /proc/$p/environ 2>/dev/null | grep '^TAG=' | cut -d= -f2)" = "$tag" ] && kill $p && n=$((n+1))
  done
  m=0
  for p in $(pgrep -u $USER -f "^/bin/bash $R/job5?.sh ablate-"); do
    [ "$(tr '\0' '\n' < /proc/$p/environ 2>/dev/null | grep '^TAG=' | cut -d= -f2)" = "$tag" ] || continue
    pgrep -P $p -f rsi_ml > /dev/null && continue   # already running: let it finish
    kill $p && m=$((m+1))
  done
  echo "$(date +%H:%M:%S) $tag: stopped $n queue(s), $m waiting ablation job(s)" | tee -a $R/logs/cancel.log
done
