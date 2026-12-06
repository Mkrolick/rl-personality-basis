#!/bin/bash
# pb_launch.sh <ip> <queue file (local)> <n_gpus> <jobs per gpu>
# Splits the queue round-robin over GPUs and starts one tmux session per GPU running train_queue.sh.
IP=$1; Q=$2; G=$3; P=$4
name=$(basename "$Q" .txt)
tmp=$(mktemp -d)
grep -v '^\s*$' "$Q" | grep -v '^#' | awk -v G="$G" -v d="$tmp" -v n="$name" '{print > (d "/" n "_g" (NR-1)%G ".txt")}'
scp -q "$tmp"/*.txt ubuntu@$IP:rlpb/
for i in $(seq 0 $((G-1))); do
  [ -f "$tmp/${name}_g$i.txt" ] || continue
  ssh -o BatchMode=yes ubuntu@$IP "cd rlpb && tmux new -d -s ${name}_g$i 'CUDA_VISIBLE_DEVICES=$i bash scripts/train_queue.sh ${name}_g$i.txt $P 2>&1 | tee -a logs/${name}_g$i.log'"
done
ssh -o BatchMode=yes ubuntu@$IP "tmux ls"
rm -rf "$tmp"
