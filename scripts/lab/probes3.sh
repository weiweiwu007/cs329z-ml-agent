#!/bin/bash
# Probes for a one-epoch text regime: barebone-like settings against tuned ones. No LLM.
source /local/weiwei/rsi/env.sh
export CODE=code-v5 PLOG=probes3
q() { $R/pjob.sh "$@" & }
ALL='"lora_targets":["query","key","value","attention_output","feedforward_intermediate","feedforward_output"]'
for t in qnli mnli100k sst2; do
  B=$R/study-20261205/exam/$t-lora/barebone/seed-1/log.jsonl
  q $t-lora-e1 bare1 $B '{"epochs":1}'
  q $t-lora-e1 bare2 $R/study-20261205/exam/$t-lora/barebone/seed-2/log.jsonl '{"epochs":1}'
  for lr in 0.001 0.002 0.003; do
    q $t-lora-e1 r16a32-lr$lr start "{$ALL,\"lora_rank\":16,\"lora_alpha\":32,\"schedule\":\"constant\",\"learning_rate\":$lr,\"epochs\":1}"
  done
  q $t-lora-e1 r16a32-lr0.001-bs16 start "{$ALL,\"lora_rank\":16,\"lora_alpha\":32,\"schedule\":\"constant\",\"learning_rate\":0.001,\"batch_size\":16,\"epochs\":1}"
  q $t-lora-e1 r32a64-lr0.001-cos start "{$ALL,\"lora_rank\":32,\"lora_alpha\":64,\"schedule\":\"cosine\",\"learning_rate\":0.001,\"epochs\":1}"
done
wait
echo probes3-finished >> $R/logs/probes3.log
