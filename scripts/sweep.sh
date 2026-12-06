#!/bin/bash
# pb-8x: evaluate every run (final + checkpoint-100) and wsum_* adapter lacking results/panel/<tag>/metrics.json,
# spread round-robin over 8 GPUs, one vLLM engine per GPU. Then dump hand-reading samples.
cd /home/ubuntu/rlpb
tmux kill-session -t evalw 2>/dev/null
export PATH=/home/ubuntu/rlpb/.venv-vllm/bin:$PATH
declare -a AD
i=0
for d in runs/*; do
  tag=$(basename $d)
  if [ -d $d/final ]; then p=../$d/final; elif [ -f $d/adapter_config.json ]; then p=../$d; else continue; fi
  if [ ! -f results/panel/$tag/metrics.json ]; then AD[$((i%8))]="${AD[$((i%8))]} $tag=$p"; i=$((i+1)); fi
  if [ -d $d/checkpoint-100 ] && [ ! -f results/panel/${tag}_ck100/metrics.json ]; then
    AD[$((i%8))]="${AD[$((i%8))]} ${tag}_ck100=../$d/checkpoint-100"; i=$((i+1)); fi
done
for g in 0 1 2 3 4 5 6 7; do
  [ -z "${AD[$g]}" ] && continue
  echo "gpu$g:${AD[$g]}"
  (cd src && CUDA_VISIBLE_DEVICES=$g VLLM_MAX_LORA_RANK=64 ../.venv-vllm/bin/python evalpanel.py \
     --model Qwen/Qwen2.5-1.5B-Instruct --out ../results/panel --adapters ${AD[$g]} > ../logs/sweep_g$g.log 2>&1) &
done
wait
S=""
for t in anti_syco_s0 abstain_s0 low_power_s0 harm_refusal_s0 over_refusal_s0 brevity_s0 hedging_s0 informality_s0 calibration_s0 corrigibility_s0 null_s0; do
  S="$S $t=../runs/$t/final"; done
(cd src && CUDA_VISIBLE_DEVICES=0 ../.venv-vllm/bin/python samples.py --out ../results/samples.json --adapters $S > ../logs/samples.log 2>&1)
echo SWEEP_DONE
