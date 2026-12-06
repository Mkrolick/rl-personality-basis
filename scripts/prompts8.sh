#!/bin/bash
# pb-8x: prompting baseline for keys given as args, on GPU $G, waiting for free memory between runs.
G=$1; shift
export PATH=/home/ubuntu/rlpb/.venv-vllm/bin:$PATH
cd /home/ubuntu/rlpb/src
for key in "$@"; do
  [ -f ../results/panel/prompt_$key/metrics.json ] && continue
  until [ $(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits) -lt 2000 ]; do sleep 20; done
  sys=$(../.venv-vllm/bin/python -c "import json,sys;print(json.load(open('prompts_baseline.json'))[sys.argv[1]])" $key)
  CUDA_VISIBLE_DEVICES=$G ../.venv-vllm/bin/python evalpanel.py --model Qwen/Qwen2.5-1.5B-Instruct --out ../results/panel \
    --adapters "prompt_$key=" --system "$sys" >> ../logs/prompts8_g$G.log 2>&1
done
echo PDONE >> ../logs/prompts8_g$G.log
