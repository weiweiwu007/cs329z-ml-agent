#!/bin/bash
# pipeline5.sh "LABEL EXAMTASK..." ... : after each study finishes, fan out the exam repeats and
# the one-bullet-removed exams (job5.sh), then draw the figures.
# Environment: OUT, CODE, TAG, PAR, JOBMODE, RSI_OPTS (all exported by round5.sh).
P=$R/logs/$TAG-pipeline.log
follow() {
  local label=$1; shift
  local pb=$OUT/study/$label/playbook.json jobs=$R/logs/$TAG-jobs-$label.txt
  until $PY -c "import json,sys; sys.exit(0 if json.load(open('$pb'))['finished'] else 1)" 2>/dev/null; do
    if ! pgrep -u $USER -f "[s]tudy --task .* --label $label .*--out $OUT " > /dev/null; then
      sleep 20
      $PY -c "import json,sys; sys.exit(0 if json.load(open('$pb'))['finished'] else 1)" 2>/dev/null && break
      if ! pgrep -u $USER -f "[j]ob5.sh study-$label " > /dev/null; then
        echo "$(date +%H:%M:%S) study $label is not running and not finished; skipping its exam" >> $P; return 1
      fi
    fi
    sleep 15
  done
  echo "$(date +%H:%M:%S) study $label finished; fanning out exam and ablations for: $*" >> $P
  local ids=$($PY -c "import json; print(' '.join(b['id'] for b in json.load(open('$pb'))['bullets']))")
  : > $jobs
  for task in "$@"; do for s in ${SEEDS:-1 2 3}; do
    echo "exam-$task-$label exam --task $task --arm $label --playbook $pb --seeds $s" >> $jobs
  done; done
  for task in "$@"; do for id in $ids; do for s in ${SEEDS:-1 2 3}; do
    echo "ablate-$task-$label ablate --task $task --label $label --playbook $pb --only $id --seeds $s" >> $jobs
  done; done; done
  xargs -P ${PAR:-10} -L 1 $R/job5.sh < $jobs
  echo "$(date +%H:%M:%S) kind $label finished" >> $P
}
echo "$(date +%H:%M:%S) follow-up started: $*" >> $P
for spec in "$@"; do follow $spec & done
wait
$PY -m rsi_ml.rsi.cli figures --out $OUT > $R/logs/$TAG-figures.log 2>&1
echo "$(date +%H:%M:%S) pipeline-finished (follow-up)" >> $P
