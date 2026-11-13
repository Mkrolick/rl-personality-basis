# rl-personality-basis

CS 601.471 custom project: RL environments as a personality basis. See `PLAN.md` for the plan, schedule and budget.

## Layout

- `src/rewards.py`: the four basis rewards (brevity, formality, hedging, follow-up), each in [0, 1], plus control and held-out metrics. `as_trl_reward` adapts any of them to TRL's GRPO signature.
- `src/screen.py`: samples the base model on Dolly-15k open-ended prompts and writes the reward correlation matrix (step 0, runs on a Mac).
- `src/train_grpo.py`: GRPO + LoRA on one reward or a weighted mixture (cluster, 20 GB MIG).
- `results/`: screen outputs. `runs/`: training outputs (not committed).

## Setup

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv torch transformers datasets accelerate textstat pandas scipy matplotlib
# for training (cluster):
uv pip install --python .venv "trl>=0.24" peft  # plus vllm if the MIG slice supports it
```

## Run

```bash
cd src
python screen.py --n-prompts 300 --samples 4 --out ../results/screen_qwen05
python train_grpo.py --rewards brevity --seed 0            # single environment
python train_grpo.py --rewards brevity formality --weights 0.7 0.3   # mixture
```

`train_grpo.py` has not been run yet. First job on the cluster: a 20-step benchmark with and without `--vllm`.
