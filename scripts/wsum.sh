#!/bin/bash
# pb-8x: build the (W) adapter sums from wsum_w2.txt, then evaluate them on the first idle GPU.
cd /home/ubuntu/rlpb
ad=""
while read tag rest; do
  [ -z "$tag" ] && continue
  (cd /home/ubuntu/rlpb && .venv/bin/python src/sum_lora.py --out runs/$tag --adapters $rest) >> logs/wsum.log 2>&1
  ad="$ad $tag=../runs/$tag"
done < wsum_w2.txt
while true; do
  g=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2<2000{print $1; exit}')
  [ -n "$g" ] && break; sleep 30
done
export PATH=/home/ubuntu/rlpb/.venv-vllm/bin:$PATH
cd src && CUDA_VISIBLE_DEVICES=$g VLLM_MAX_LORA_RANK=64 ../.venv-vllm/bin/python evalpanel.py --model Qwen/Qwen2.5-1.5B-Instruct \
  --out ../results/panel --adapters $ad >> ../logs/wsum.log 2>&1
echo WSUM_DONE >> ../logs/wsum.log
