#!/bin/bash
# Run on a training box: one worker per GPU. A worker waits until its GPU is idle (no training),
# then evaluates every finished run (final adapter + checkpoint-100) not yet in results/panel.
# Claims a run with mkdir results/panel_claims/<tag>. Exits when no train_queue is running and nothing is left.
# Usage: bash eval_watch.sh <n_gpus>
G=${1:-8}
cd /home/ubuntu/rlpb
export PATH=/home/ubuntu/rlpb/.venv-vllm/bin:$PATH
mkdir -p results/panel results/panel_claims logs
worker() {
  g=$1
  while true; do
    used=$(nvidia-smi -i $g --query-gpu=memory.used --format=csv,noheader,nounits)
    if [ "$used" -lt 2000 ]; then
      did=0
      for d in runs/*/final; do
        [ -d "$d" ] || continue
        tag=$(basename $(dirname $d))
        [ -f results/panel/$tag/metrics.json ] && continue
        mkdir results/panel_claims/$tag 2>/dev/null || continue
        ad="$tag=../runs/$tag/final"
        [ -d runs/$tag/checkpoint-100 ] && ad="$ad ${tag}_ck100=../runs/$tag/checkpoint-100"
        echo "$(date -u +%H:%M) gpu$g eval $tag"
        (cd src && CUDA_VISIBLE_DEVICES=$g ../.venv-vllm/bin/python evalpanel.py \
            --model Qwen/Qwen2.5-1.5B-Instruct --out ../results/panel --adapters $ad > ../logs/eval_$tag.log 2>&1) \
          || echo "eval FAILED $tag (claim kept; see logs/eval_$tag.log)"
        did=1
        break
      done
      if [ $did = 0 ] && ! tmux ls 2>/dev/null | grep -q "^w1"; then
        echo "$(date -u +%H:%M) gpu$g done"; return
      fi
    fi
    sleep 60
  done
}
for g in $(seq 0 $((G-1))); do worker $g & done
wait
echo EVAL_WATCH_DONE
