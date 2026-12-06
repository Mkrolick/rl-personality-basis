#!/usr/bin/env bash
# Run merge_eval.py for each line of merge_queue.txt. Adapters are the seed-0
# single-environment Qwen adapters under $ADAPTERS/<run>/final.
# Usage (repo root): ADAPTERS=runs_import scripts/merge_queue.sh merge_queue.txt
set -uo pipefail
Q=${1:-merge_queue.txt}
A=$(cd "${ADAPTERS:-runs}" && pwd)
PY=$(pwd)/.venv/bin/python
mkdir -p logs results/eval
envs=(brevity informality hedging follow_up)
while IFS='|' read -r tag coefs; do
  tag=$(echo "$tag" | xargs)
  if [ -z "$tag" ] || [[ "$tag" == \#* ]]; then continue; fi
  if [ -f "results/eval/$tag/summary.json" ]; then echo "skip $tag"; continue; fi
  read -r -a c <<< "$coefs"
  ad=(); co=()
  for i in 0 1 2 3; do
    if [ "${c[$i]}" != "0" ]; then ad+=("$A/Qwen2.5-0.5B-Instruct__${envs[$i]}__s0/final"); co+=("${c[$i]}"); fi
  done
  echo "== $tag: ${co[*]} ($(date))"
  (cd src && $PY merge_eval.py --adapters "${ad[@]}" --coefs "${co[@]}" --out ../results/eval/$tag > ../logs/merge_$tag.log 2>&1) || echo "merge failed: $tag"
done < "$Q"
echo "merge queue done $(date)"
