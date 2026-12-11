#!/bin/bash
# Probes for round 3: how large is the gap between a barebone-like first run and a tuned run
# under other limits? No LLM. For choosing limits only.
source /local/weiwei/rsi/env.sh
export CODE=code-v4 PLOG=probes2
O=$R/study-20261205-r2/exam
q() { $R/pjob.sh "$@" & }
# CNN at 120 s and with few epochs. Base: a round-2 barebone CIFAR-100 exam run (small network).
C=$O/cifar100-60s/barebone/seed-1/log.jsonl
for t in cifar100-120s cifar10-120s; do
  q $t bare-e15 $C '{"epochs":15}'
  q $t w64-e11 $C '{"epochs":11,"cnn_channels":[64,128,256],"learning_rate":0.1}'
  q $t w64b2-e8 $C '{"epochs":8,"cnn_channels":[64,128,256],"cnn_blocks":[2,2,2],"learning_rate":0.1}'
  q $t bare-e5 $C '{"epochs":5}'
  q $t w64-e5 $C '{"epochs":5,"cnn_channels":[64,128,256],"learning_rate":0.1}'
  q $t w128-e5 $C '{"epochs":5,"cnn_channels":[128,256,512],"learning_rate":0.1}'
done
# LoRA at 75 s: barebone-like settings (what the barebone agent chose at 90 s) against tuned ones.
ALL='"lora_targets":["query","key","value","attention_output","feedforward_intermediate","feedforward_output"]'
for t in qnli mnli100k sst2; do
  B=$O/../exam/$t-lora/barebone/seed-1/log.jsonl
  [ -f $B ] || B=$R/study-20261205/exam/$t-lora/barebone/seed-1/log.jsonl
  q $t-lora-75s bare $B '{}'
  q $t-lora-75s tuned-bs128 start "{$ALL,\"lora_rank\":16,\"lora_alpha\":16,\"batch_size\":128,\"schedule\":\"cosine\",\"learning_rate\":0.003,\"epochs\":3}"
  q $t-lora-75s tuned-bs256 start "{$ALL,\"lora_rank\":16,\"lora_alpha\":16,\"batch_size\":256,\"schedule\":\"cosine\",\"learning_rate\":0.004,\"epochs\":5}"
done
# MLP with 10 epochs: barebone-like against wide.
for t in letter chess; do
  B=$O/$t/barebone/seed-2/log.jsonl
  q $t bare-e10 $B '{"epochs":10}'
  q $t wide-e10 $B '{"epochs":10,"hidden_sizes":[1024,1024,512],"learning_rate":0.002,"schedule":"wsd"}'
  q $t bare-e5 $B '{"epochs":5}'
  q $t wide-e5 $B '{"epochs":5,"hidden_sizes":[1024,1024,512],"learning_rate":0.002,"schedule":"wsd"}'
done
wait
echo probes2-finished >> $R/logs/probes2.log
