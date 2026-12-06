#!/bin/bash
# pb_bringup.sh <ip>: wait for ssh, copy repo + raw data, install the TRL and vLLM venvs (in parallel).
IP=$1
SRC=/Users/mkrolick/Code/rl-personality-basis/.claude/worktrees/nlp-finals/
until ssh -o BatchMode=yes -o ConnectTimeout=5 -o StrictHostKeyChecking=accept-new ubuntu@$IP true 2>/dev/null; do sleep 15; done
rsync -az --exclude .git --exclude .venv --exclude .venv-vllm --exclude runs --exclude __pycache__ --exclude .claude \
  --exclude results/eval_final "$SRC" ubuntu@$IP:rlpb/
ssh -o BatchMode=yes ubuntu@$IP "mkdir -p rlpb/data/raw"; rsync -az /Users/mkrolick/nlp-box/data/raw/ ubuntu@$IP:rlpb/data/raw/
ssh -o BatchMode=yes ubuntu@$IP "cd rlpb && mkdir -p logs && (bash scripts/box_setup.sh > logs/setup.log 2>&1 &) ; bash scripts/box_setup_vllm.sh > logs/setup_vllm.log 2>&1; tail -1 logs/setup_vllm.log; wait; sleep 1; while pgrep -f box_setup.sh >/dev/null; do sleep 10; done; tail -1 logs/setup.log"
