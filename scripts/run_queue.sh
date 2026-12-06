#!/usr/bin/env bash
# Train + evaluate each job in a queue file, skipping jobs that already have results.
# Queue line format:  <tag> | <train_grpo.py args>
#   brevity_s0 | --rewards brevity --seed 0
# Usage (repo root, inside tmux): scripts/run_queue.sh queue.txt
# Touch STOP in the repo root to stop after the current job.
set -uo pipefail
Q=${1:-queue.txt}
mkdir -p logs results/eval
PY=$(pwd)/.venv/bin/python
QWEN=Qwen/Qwen2.5-0.5B-Instruct
base_eval() {  # base-model eval, once per model: results/eval/base (Qwen) or base_<model>
  local model=$1 dir=base
  [ "$model" != "$QWEN" ] && dir=base_$(basename "$model")
  if [ ! -f "results/eval/$dir/summary.json" ]; then
    (cd src && $PY evaluate.py --model "$model" --out ../results/eval/$dir > ../logs/eval_$dir.log 2>&1)
  fi
}
while IFS='|' read -r tag args; do
  tag=$(echo "$tag" | xargs)
  if [ -z "$tag" ] || [[ "$tag" == \#* ]]; then continue; fi
  if [ -f "results/eval/$tag/summary.json" ]; then echo "skip $tag"; continue; fi
  if [ -f STOP ]; then echo "STOP file present"; exit 0; fi
  model=$(echo "$args" | sed -nE 's/.*--model ([^ ]+).*/\1/p'); model=${model:-$QWEN}
  base_eval "$model"
  echo "== $tag: $args ($(date))"
  if ! (cd src && $PY train_grpo.py $args --out-root ../runs > ../logs/train_$tag.log 2>&1); then
    echo "train failed: $tag"; continue
  fi
  adapter=$(ls -dt runs/*/final | head -1)
  (cd src && $PY evaluate.py --model "$model" --adapter ../$adapter --out ../results/eval/$tag > ../logs/eval_$tag.log 2>&1) || echo "eval failed: $tag"
  echo "$tag -> $adapter" >> results/eval/index.txt
done < "$Q"
echo "queue done $(date)"
