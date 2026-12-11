#!/bin/bash
# full.sh LABEL PRACTICE "EXAMTASK..." "K..." : one complete run for a model kind:
# study, barebone exam, playbook exam, one-bullet-removed exams, figures (round5.sh), then the
# exam with the playbook as it stood after each K practice rollouts (curve.sh).
# Environment as for round5.sh.
/local/weiwei/rsi/round5.sh "$1 $2 $3"
/local/weiwei/rsi/curve.sh $1 "$3" "$4"
