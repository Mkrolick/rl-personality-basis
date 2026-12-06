#!/bin/bash
# pb_push.sh <ip>: sync code (src, scripts) and data/filtered to a box.
IP=$1
SRC=/Users/mkrolick/Code/rl-personality-basis/.claude/worktrees/nlp-finals
rsync -az --exclude __pycache__ $SRC/src/ $SRC/scripts ubuntu@$IP:rlpb/ --relative 2>/dev/null
rsync -az --exclude __pycache__ $SRC/src/ ubuntu@$IP:rlpb/src/
rsync -az $SRC/scripts/ ubuntu@$IP:rlpb/scripts/
[ -d /Users/mkrolick/nlp-box/data/filtered ] && rsync -az /Users/mkrolick/nlp-box/data/filtered/ ubuntu@$IP:rlpb/data/filtered/
echo pushed
