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
if [ ! -f results/eval/base/summary.json ]; then
  (cd src && $PY evaluate.py --out ../results/eval/base > ../logs/eval_base.log 2>&1)
fi
while IFS='|' read -r tag args; do
  tag=$(echo "$tag" | xargs)
  if [ -z "$tag" ] || [[ "$tag" == \#* ]]; then continue; fi
  if [ -f "results/eval/$tag/summary.json" ]; then echo "skip $tag"; continue; fi
  if [ -f STOP ]; then echo "STOP file present"; exit 0; fi
  echo "== $tag: $args ($(date))"
  if ! (cd src && $PY train_grpo.py $args --out-root ../runs > ../logs/train_$tag.log 2>&1); then
    echo "train failed: $tag"; continue
  fi
  adapter=$(ls -dt runs/*/final | head -1)
  (cd src && $PY evaluate.py --adapter ../$adapter --out ../results/eval/$tag > ../logs/eval_$tag.log 2>&1) || echo "eval failed: $tag"
  echo "$tag -> $adapter" >> results/eval/index.txt
done < "$Q"
echo "queue done $(date)"
