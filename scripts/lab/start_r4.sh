#!/bin/bash
# Round 4: code-v10, prompt options per study.
source /local/weiwei/rsi/env.sh
rm -rf $R/code-v10 && mkdir -p $R/code-v10 && cp -r ~/ml-agent/src $R/code-v10/src && find $R/code-v10 -name __pycache__ -prune -exec rm -rf {} +
(cd $R/code-v10 && find src -name "*.py" | sort | xargs sha256sum | sha256sum | cut -c1-16 | tee CODE_HASH)
go() {  # go NAME OPTS ROLLOUTS RUNS MODE SPEC
  tmux new-session -d -s r4$1 "STUDY_OUT=$R/study-20261205-r4-$1 CODE=code-v10 TAG=r4$1 RSI_OPTS='$2' ROLLOUTS=$3 RUNS=$4 JOBMODE=$5 PAR=${6:-10} PRACTICE_SEED=1 $R/round5.sh '$7'"
}
M='mlp covertype15k-e5 letter-e5 chess-e5'
go mbase  ''                  12 3 share 16 "$M"
go mexp   'explore=1'         12 3 share 16 "$M"
go mscale 'scale=1'           12 3 share 16 "$M"
go mboth  'explore=1,scale=1' 12 3 share 16 "$M"
go mboth6 'explore=1,scale=1'  6 6 share 16 "$M"
go mfull  'explore=1,scale=1'  8 3 ''    10 'mlp covertype-e5 letter-e5 chess-e5'
go cboth  'explore=1,scale=1'  8 3 ''    10 'cnn cifar10-e5 cifar100-e5'
go lboth  'explore=1,scale=1'  8 3 ''    10 'lora mnli100k-lora-75s qnli-lora-75s sst2-lora-75s'
sleep 25
tmux ls | cut -d: -f1 | tr "\n" " "; echo
echo "studies running: $(pgrep -u weiwei -f '[c]li study' | wc -l); job scripts: $(pgrep -u weiwei -f '[j]ob5?.sh' | wc -l)"
