#!/bin/bash
source /local/weiwei/rsi/env.sh
export PYTHONPATH=$R/code-v2/src
cd $R/code-v2
L=$R/logs/probes1.log
p() { gpu=$1; shift; CUDA_VISIBLE_DEVICES=$gpu $PY $R/probe.py "$@" >> $L 2>&1; }
ALL='"lora_targets":["query","key","value","attention_output","feedforward_intermediate","feedforward_output"],"lora_rank":16,"lora_alpha":16,"batch_size":128,"schedule":"cosine"'
( for lr in 0.001 0.003 0.01; do p 6 sst2-lora lr$lr start "{$ALL,\"epochs\":5,\"learning_rate\":$lr}"; done ) &
( for lr in 0.001 0.003 0.01; do p 7 qnli-lora lr$lr start "{$ALL,\"epochs\":3,\"learning_rate\":$lr}"; done ) &
( for lr in 0.001 0.003 0.01; do p 8 mnli100k-lora lr$lr start "{$ALL,\"epochs\":4,\"learning_rate\":$lr}"; done ) &
C100=$OUT/exam/cifar100-60s/cnn/seed-1/log.jsonl
( p 9 cifar100-60s e7 $C100 '{"epochs":7}'
  p 9 cifar100-60s w64-e7 $C100 '{"epochs":7,"cnn_channels":[64,128,256]}'
  p 9 cifar100-60s w96-e7 $C100 '{"epochs":7,"cnn_channels":[96,192,384]}'
  p 9 cifar100-60s w64-e6-bs256 $C100 '{"epochs":8,"cnn_channels":[64,128,256],"batch_size":256,"learning_rate":0.2}' ) &
( p 5 cifar10-60s e7 $C100 '{"epochs":7}'
  p 5 cifar10-60s w64-e7 $C100 '{"epochs":7,"cnn_channels":[64,128,256]}'
  p 5 cifar10-60s w96-e7 $C100 '{"epochs":7,"cnn_channels":[96,192,384]}' ) &
L20=$OUT/exam/letter/mlp/seed-1/log.jsonl
( p 2 letter wide $L20 '{"hidden_sizes":[1024,1024,512],"learning_rate":0.002}'; p 2 letter wide2 $L20 '{"hidden_sizes":[2048,1024,512],"learning_rate":0.003,"batch_size":64}'; p 3 chess wide /local/weiwei/rsi/study-20261205/exam/chess/mlp/seed-1/log.jsonl '{"hidden_sizes":[1024,1024,512],"learning_rate":0.002}'; p 3 chess wide2 /local/weiwei/rsi/study-20261205/exam/chess/mlp/seed-1/log.jsonl '{"hidden_sizes":[2048,1024,512],"learning_rate":0.003,"batch_size":64}' ) &
wait
echo probes1-finished >> $L
