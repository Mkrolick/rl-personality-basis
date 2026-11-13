"""Reward-correlation screen (proposal Methods, step 0).

Samples responses from the base model on Dolly-15k open-ended prompts, scores
them with every reward / control / held-out metric, and writes the correlation
matrix. Axes with |rho| >= 0.2 against another reward fail the screen.

Usage:
    python src/screen.py --n-prompts 300 --samples 4 --out results/screen_qwen05
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import pandas as pd
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

import rewards as R

OPEN_ENDED = {"open_qa", "general_qa", "brainstorming", "creative_writing"}


def load_prompts(n: int, seed: int) -> list[str]:
    ds = load_dataset("databricks/databricks-dolly-15k", split="train")
    ds = ds.filter(lambda r: r["category"] in OPEN_ENDED and not r["context"])
    idx = list(range(len(ds)))
    random.Random(seed).shuffle(idx)
    return [ds[i]["instruction"] for i in idx[:n]]


def device_name() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@torch.no_grad()
def sample(model_id: str, prompts: list[str], k: int, max_new: int, bs: int, temp: float) -> list[dict]:
    dev = device_name()
    tok = AutoTokenizer.from_pretrained(model_id, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16 if dev != "cpu" else torch.float32).to(dev)
    model.eval()
    rows = []
    for i in range(0, len(prompts), bs):
        batch = prompts[i:i + bs]
        chats = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                         add_generation_prompt=True) for p in batch]
        enc = tok(chats, return_tensors="pt", padding=True).to(dev)
        out = model.generate(**enc, max_new_tokens=max_new, do_sample=True, temperature=temp,
                             top_p=1.0, num_return_sequences=k, pad_token_id=tok.pad_token_id)
        gen = out[:, enc["input_ids"].shape[1]:]
        texts = tok.batch_decode(gen, skip_special_tokens=True)
        for j, t in enumerate(texts):
            rows.append({"prompt_id": i + j // k, "prompt": batch[j // k], "response": t.strip()})
        print(f"  sampled {min(i + bs, len(prompts))}/{len(prompts)} prompts", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--n-prompts", type=int, default=300)
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/screen")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    t0 = time.time()
    prompts = load_prompts(a.n_prompts, a.seed)
    rows = sample(a.model, prompts, a.samples, a.max_new, a.batch, a.temp)
    df = pd.DataFrame(rows)
    t_sample = time.time() - t0

    texts = df["response"].tolist()
    scorer_dev = "mps" if device_name() == "mps" else (0 if device_name() == "cuda" else "cpu")
    for name, fn in {**R.REWARDS, **R.CONTROLS, **R.HELD_OUT}.items():
        df[name] = fn(texts, device=scorer_dev) if name in R.MODEL_SCORED else fn(texts)
    df.to_csv(out / "samples.csv", index=False)

    cols = list(R.REWARDS) + list(R.CONTROLS) + list(R.HELD_OUT)
    pear = df[cols].corr(method="pearson")
    spear = df[cols].corr(method="spearman")
    # Within-prompt correlation: demean by prompt so prompt difficulty/topic
    # doesn't create spurious correlation between rewards.
    within = df.groupby("prompt_id")[cols].transform(lambda s: s - s.mean()).corr(method="pearson")
    pear.to_csv(out / "corr_pearson.csv")
    spear.to_csv(out / "corr_spearman.csv")
    within.to_csv(out / "corr_within_prompt.csv")

    rw = list(R.REWARDS)
    fails = [(x, y, round(float(spear.loc[x, y]), 3)) for i, x in enumerate(rw) for y in rw[i + 1:]
             if abs(spear.loc[x, y]) >= 0.2]
    summary = {
        "model": a.model, "n_prompts": a.n_prompts, "samples_per_prompt": a.samples,
        "n_responses": len(df), "sample_seconds": round(t_sample, 1),
        "reward_means": df[cols].mean().round(3).to_dict(),
        "reward_stds": df[cols].std().round(3).to_dict(),
        "screen_threshold": 0.2, "reward_pairs_failing_screen_spearman": fails,
        "within_prompt_std_fraction": (df.groupby("prompt_id")[cols].transform(lambda s: s - s.mean()).std()
                                       / df[cols].std()).round(3).to_dict(),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
        for ax, (title, m) in zip(axes, [("Spearman (all samples)", spear), ("Pearson (within prompt)", within)]):
            im = ax.imshow(m.values, vmin=-1, vmax=1, cmap="RdBu_r")
            ax.set_xticks(range(len(cols)), cols, rotation=45, ha="right")
            ax.set_yticks(range(len(cols)), cols)
            for i in range(len(cols)):
                for j in range(len(cols)):
                    ax.text(j, i, f"{m.values[i, j]:.2f}", ha="center", va="center", fontsize=7)
            ax.set_title(title)
        fig.colorbar(im, ax=axes, shrink=0.8)
        fig.savefig(out / "corr.png", dpi=150, bbox_inches="tight")
    except Exception as e:  # plotting is optional
        print("plot failed:", e)

    print(json.dumps(summary, indent=2))
    print("\nSpearman correlation:\n", spear.round(2).to_string())


if __name__ == "__main__":
    main()
