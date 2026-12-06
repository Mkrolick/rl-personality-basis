"""GRPO + LoRA training on one basis environment (or a weighted mixture).

Single reward:   python src/train_grpo.py --rewards brevity --seed 0
Mixture (E3):    python src/train_grpo.py --rewards brevity formality --weights 0.7 0.3 --seed 0
Second family:   python src/train_grpo.py --model meta-llama/Llama-3.2-1B-Instruct --rewards follow_up

Runs on one 20 GB MIG slice. Smoke-test vLLM colocate first (--vllm); if it
fails on MIG, run without it (HF generate is slower but works).
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
from datasets import Dataset, load_dataset
from peft import LoraConfig
from trl import GRPOConfig, GRPOTrainer

import rewards as R

from dolly import OPEN_ENDED, build_splits  # noqa: F401  (fixed split shared by every run)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--rewards", nargs="+", default=None, choices=list(R.REWARDS))
    ap.add_argument("--envs", nargs="+", default=None, help="persona-basis environments (envs.py); with --pi, a prompt-distribution mixture")
    ap.add_argument("--pi", nargs="+", type=float, default=None, help="mixture probabilities over --envs")
    ap.add_argument("--aggregation", default="sum_then_normalize", choices=["sum_then_normalize", "normalize_then_sum"])
    ap.add_argument("--tag", default=None)
    ap.add_argument("--shared", action="store_true",
                    help="with --envs: reward summing on the first env's prompts, one reward per env, weighted by --weights")
    ap.add_argument("--weights", nargs="+", type=float, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--beta", type=float, default=0.02)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--vllm", action="store_true")
    ap.add_argument("--out-root", default="runs")
    ap.add_argument("--num-generations", type=int, default=8)
    ap.add_argument("--prompts-per-step", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--save-steps", type=int, default=100)
    a = ap.parse_args()

    assert bool(a.rewards) != bool(a.envs), "give exactly one of --rewards / --envs"
    if a.envs:
        tag = a.tag or ("+".join(a.envs) if not a.pi else "+".join(f"{e}{p:g}" for e, p in zip(a.envs, a.pi)))
    else:
        tag = a.tag or ("+".join(a.rewards) if not a.weights else "+".join(f"{r}{w:g}" for r, w in zip(a.rewards, a.weights)))
    out = Path(a.out_root) / f"{a.model.split('/')[-1]}__{tag}__s{a.seed}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "run_args.json").write_text(json.dumps(vars(a), indent=2))

    # Model-based scorers run on the policy's device; they are small.
    dev = "cuda:0" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    if a.envs:
        import envs as E
        E.DEVICE = dev
        random.seed(a.seed)                 # the null environment's coin flips
        pools = {e: E.build(e, "train") for e in a.envs}
        if a.shared:     # (R)/(R-n): same prompts for every component; envs must share a prompt source (style envs)
            pools = {e: pools[a.envs[0]] for e in a.envs}
        pi = a.pi or [1.0 / len(a.envs)] * len(a.envs)
        rng = random.Random(a.seed)
        rows = []
        for _ in range(a.steps * a.prompts_per_step + 64):   # each prompt drawn from env i with prob pi_i
            e = rng.choices(a.envs, weights=pi)[0]
            rows.append(rng.choice(pools[e]))
        train = Dataset.from_list(rows)
        fn = E.trl_reward
        fn.__name__ = "env_reward"
        funcs = [fn]
        if a.shared:
            def make(env):
                def f(prompts, completions, meta, **kw):
                    texts = [c[-1]["content"] if isinstance(c, list) else c for c in completions]
                    return E.score_batch([env] * len(texts), texts, [json.loads(m) for m in meta])
                f.__name__ = env
                return f
            funcs = [make(e) for e in a.envs]
        if all(e in E.SHORT_ENVS for e in a.envs):
            a.max_len = min(a.max_len, 96)
        (out / "mixture.json").write_text(json.dumps({"envs": a.envs, "pi": pi, "max_len": a.max_len, "counts": {
            e: sum(r["env"] == e for r in rows) for e in a.envs}}, indent=1))
    else:
        train, _ = build_splits()
        funcs = []
        for name in a.rewards:
            fn = R.REWARDS[name]
            if name in R.MODEL_SCORED:
                fn = (lambda texts, _f=fn: _f(texts, device=dev))
                fn.__name__ = name
            funcs.append(R.as_trl_reward(fn))

    cfg = GRPOConfig(
        output_dir=str(out),
        seed=a.seed,
        max_steps=a.steps,
        learning_rate=a.lr,
        beta=a.beta,                       # TRL default is 0.0; keep a KL anchor so style rewards don't collapse the model
        num_generations=a.num_generations,
        per_device_train_batch_size=a.num_generations * 2,
        gradient_accumulation_steps=max(1, a.prompts_per_step // 2),  # default 64 completions = 8 prompts x 8 generations
        max_completion_length=a.max_len,
        temperature=0.9,
        mask_truncated_completions=True,
        reward_weights=a.weights,          # rewards are all in [0, 1], so weights are comparable
        multi_objective_aggregation=a.aggregation,   # normalize_then_sum = per-component normalized (R-n)
        shuffle_dataset=False,             # env rows are already an i.i.d. draw from the mixture
        bf16=dev.startswith("cuda"),
        logging_steps=1 if a.steps <= 20 else 5,
        save_steps=a.save_steps,
        report_to="none",
        use_vllm=a.vllm,
        vllm_mode="colocate",
        vllm_gpu_memory_utilization=0.3,
    )
    peft_cfg = LoraConfig(r=a.lora_r, lora_alpha=2 * a.lora_r, lora_dropout=0.0,
                          target_modules="all-linear", task_type="CAUSAL_LM")
    trainer = GRPOTrainer(model=a.model, reward_funcs=funcs, args=cfg,
                          train_dataset=train, peft_config=peft_cfg)
    trainer.train()
    trainer.save_model(str(out / "final"))


if __name__ == "__main__":
    main()
