#!/usr/bin/env bash
# Train every job in a queue file, P jobs at a time on one GPU. Evaluation is separate (evalpanel.py).
# Queue line:  <tag> | <train_grpo.py args>      e.g.  anti_syco_s0 | --envs anti_syco --seed 0
# Usage (repo root, in tmux): scripts/train_queue.sh queue.txt 3
# A job is skipped if runs/<tag>/final exists. Touch STOP to stop launching new jobs.
set -uo pipefail
Q=${1:-queue.txt}; P=${2:-3}
mkdir -p logs runs
PY=$(pwd)/.venv/bin/python
job() {
  tag=$(echo "$1" | cut -d'|' -f1 | xargs); args=$(echo "$1" | cut -d'|' -f2-)
  [ -z "$tag" ] && return; [[ "$tag" == \#* ]] && return
  [ -d "runs/$tag/final" ] && { echo "skip $tag"; return; }
  [ -f STOP ] && { echo "STOP: not starting $tag"; return; }
  echo "== start $tag: $args ($(date -u +%H:%M))"
  if (cd src && $PY train_grpo.py $args --tag "$tag" --out-root ../runs_tmp > ../logs/train_$tag.log 2>&1); then
    mv runs_tmp/*__"$tag"__s* "runs/$tag" 2>/dev/null || mv runs_tmp/*"$tag"* "runs/$tag"
    echo "== done $tag ($(date -u +%H:%M))"
  else
    echo "== FAILED $tag ($(date -u +%H:%M))"
  fi
}
export -f job; export PY
grep -v '^\s*$' "$Q" | xargs -P "$P" -I{} bash -c 'job "$@"' _ {}
echo "queue done $(date -u)"
