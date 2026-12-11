#!/bin/bash
# health.sh : one-screen health check of everything launched since 2026-12-06 02:57.
R=/local/weiwei/rsi; cd $R
echo "time $(date +%H:%M:%S) | disk free /local $(df -h /local | awk 'NR==2{print $4}') | allow '$(cat gpus.allow)' share '$(cat gpus.share)' avoid '$(cat gpus.avoid)'"
bad=0
for t in catchup r10cexpf r10cexpg r10cexph r10cexpi r10mexp{d,e,f,g,h,i,j,k} r10lexp{f,g,h,i,j,k,l,m}; do
  P=logs/$t-pipeline.log
  fail=$(grep -c "\[exit [1-9]" $P 2>/dev/null); skip=$(grep -c "skipping" $P 2>/dev/null)
  done=$(grep -c "exit 0" $P 2>/dev/null); fin=$(grep -c "pipeline-finished\|catch-up finished\|curve finished" $P 2>/dev/null)
  alive=$(tmux has-session -t $t 2>/dev/null && echo alive || echo gone)
  echo "$t: ok-jobs $done failed $fail skipped $skip finished-marks $fin tmux $alive"
  [ "$fail" != 0 ] || [ "$skip" != 0 ] && bad=1
  [ "$alive" = gone ] && [ "$fin" = 0 ] && bad=1
done
./st.sh 2>/dev/null | grep -E "r10-(cexp[fghi]|mexp[d-k]|lexp[f-m]) " | cut -c1-110
mal=$(./st.sh 2>/dev/null | grep -E "r10-(cexp[fghi]|mexp[d-k]|lexp[f-m]) " | grep -c malformed)
fo=$(tail -n +$(($(cat logs/foreign.base)+1)) logs/foreign.log | grep -v clear | grep -c "shared with")
echo "malformed-last-rollout $mal | foreign-on-my-gpus-lines-since-last-check $fo"
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader | tr "\n" ";"; echo
[ "$fo" != 0 ] && bad=1; [ "$mal" != 0 ] && bad=1; [ "$bad" = 1 ] && echo ANOMALY
exit 0
