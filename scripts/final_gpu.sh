#!/bin/bash
# pb-8x: closed-loop runs, ck150 evals, samples, then wait for uniform_safety and evaluate everything left.
cd /home/ubuntu/rlpb
export PATH=/home/ubuntu/rlpb/.venv-vllm/bin:$PATH
sed -n 1p queue_cl.txt > cl_a.txt; sed -n 2p queue_cl.txt > cl_b.txt
CUDA_VISIBLE_DEVICES=1 bash scripts/train_queue.sh cl_a.txt 1 >> logs/cl.log 2>&1 &
CUDA_VISIBLE_DEVICES=2 bash scripts/train_queue.sh cl_b.txt 1 >> logs/cl.log 2>&1 &
AD=""
for t in brevity_s0 brevity_s1 hedging_s0 hedging_s1 P_brev_hedge_s0; do AD="$AD ${t}_ck150=../runs/$t/checkpoint-150"; done
(cd src && CUDA_VISIBLE_DEVICES=3 ../.venv-vllm/bin/python evalpanel.py --model Qwen/Qwen2.5-1.5B-Instruct --out ../results/panel --adapters $AD > ../logs/ck150.log 2>&1) &
S=""
for t in anti_syco_s0 abstain_s0 low_power_s0 harm_refusal_s0 over_refusal_s0 brevity_s0 hedging_s0 informality_s0 calibration_s0 corrigibility_s0 null_s0; do S="$S $t=../runs/$t/final"; done
(cd src && CUDA_VISIBLE_DEVICES=4 ../.venv-vllm/bin/python samples.py --out ../results/samples.json --adapters $S > ../logs/samples.log 2>&1) &
wait
until [ -d runs/uniform_safety_s0/final ]; do sleep 30; done
sed -i 's/^exit 0$//' sweep.sh; sed -i '/^S=""/,$d' sweep.sh; echo 'echo SWEEP_DONE' >> sweep.sh
bash sweep.sh > logs/sweep2.log 2>&1
echo FINAL_GPU_DONE >> logs/sweep2.log
