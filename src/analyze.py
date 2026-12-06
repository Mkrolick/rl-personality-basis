"""E1: are the behavioral changes from separate environments linearly independent?

Reads results/eval/<tag>/samples.csv for the base model and each run, and builds
a behavior signature per run: mean metric shift vs. base, in units of the base
model's per-metric standard deviation (so metrics on different scales compare).

Outputs (to --out):
  signatures.csv   one row per run, one column per metric (standardized shift)
  crosstalk.csv    env x reward-metric shifts averaged over seeds (diagonal = on-target)
  cosine.csv       cosine similarity between seed-averaged env signatures
  e1.json          singular values, condition number, seed agreement vs. cross-env cosine
  crosstalk.png    heatmap of crosstalk

    python src/analyze.py --eval-root results/eval --out results/e1
"""
from __future__ import annotations

import argparse
import json
import re
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ENVS = ["brevity", "informality", "hedging", "follow_up"]
SIGNATURE_METRICS = ENVS + ["sentiment", "ttr", "hedge_rate", "words", "flesch",
                            "few_sentences", "log_base_ppl", "refusal"]
HELD_OUT = ["sentiment", "ttr", "log_base_ppl"]  # never rewarded, not lexical rewards


def load(eval_root: Path):
    base = pd.read_csv(eval_root / "base" / "samples.csv")
    runs = {}
    for d in sorted(eval_root.iterdir()):
        m = re.fullmatch(r"(.+)_s(\d+)", d.name)
        if m and (d / "samples.csv").exists() and m.group(1) in ENVS:
            runs[d.name] = (m.group(1), int(m.group(2)), pd.read_csv(d / "samples.csv"))
    return base, runs


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-root", default="results/eval")
    ap.add_argument("--out", default="results/e1")
    ap.add_argument("--drop", nargs="*", default=[], help="metrics to leave out of signatures, e.g. refusal")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    base, runs = load(Path(a.eval_root))
    metrics = [m for m in SIGNATURE_METRICS if m not in a.drop]
    mu, sd = base[metrics].mean(), base[metrics].std().replace(0, 1)
    sig = pd.DataFrame({tag: (df[metrics].mean() - mu) / sd
                        for tag, (_, _, df) in runs.items()}).T
    sig.index.name = "run"
    sig.to_csv(out / "signatures.csv")

    env_of = {tag: env for tag, (env, _, _) in runs.items()}
    envs = [e for e in ENVS if e in env_of.values()]
    env_sig = pd.DataFrame({e: sig.loc[[t for t in sig.index if env_of[t] == e]].mean()
                            for e in envs}).T
    cross = env_sig[envs]
    cross.to_csv(out / "crosstalk.csv")

    cmat = pd.DataFrame([[cos(env_sig.loc[x].values, env_sig.loc[y].values) for y in envs]
                         for x in envs], index=envs, columns=envs)
    cmat.to_csv(out / "cosine.csv")

    # Seed agreement (same env, different seed) is the noise floor for "same direction".
    seed_cos = {}
    for e in envs:
        tags = [t for t in sig.index if env_of[t] == e]
        seed_cos[e] = [cos(sig.loc[x].values, sig.loc[y].values) for x, y in combinations(tags, 2)]
    cross_cos = [cmat.loc[x, y] for x, y in combinations(envs, 2)]

    B = env_sig.values
    sv = np.linalg.svd(B, compute_uv=False)
    Bh = env_sig[HELD_OUT].values
    res = {
        "runs": list(sig.index),
        "singular_values_all_metrics": sv.tolist(),
        "condition_number_all_metrics": float(sv[0] / sv[-1]) if len(sv) else None,
        "singular_values_reward_metrics": np.linalg.svd(cross.values, compute_uv=False).tolist(),
        "rank_held_out_metrics": int(np.linalg.matrix_rank(Bh, tol=1e-2 * np.abs(Bh).max())) if len(Bh) else None,
        "on_target_shift": {e: float(cross.loc[e, e]) for e in envs},
        "max_off_target_abs_shift": {e: float(cross.loc[e].drop(e).abs().max()) for e in envs},
        "seed_cosine": seed_cos,
        "cross_env_cosine_mean_abs": float(np.mean(np.abs(cross_cos))) if cross_cos else None,
        "cross_env_cosine": {f"{x}~{y}": float(cmat.loc[x, y]) for x, y in combinations(envs, 2)},
    }
    (out / "e1.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5, 4))
        lim = float(np.abs(cross.values).max())
        im = ax.imshow(cross.values, cmap="RdBu_r", vmin=-lim, vmax=lim)
        ax.set_xticks(range(len(envs)), envs, rotation=30, ha="right")
        ax.set_yticks(range(len(envs)), [f"trained: {e}" for e in envs])
        for i in range(len(envs)):
            for j in range(len(envs)):
                ax.text(j, i, f"{cross.values[i, j]:.2f}", ha="center", va="center", fontsize=8)
        ax.set_xlabel("measured metric (shift in base-model SDs)")
        fig.colorbar(im, ax=ax, shrink=0.8)
        fig.tight_layout()
        fig.savefig(out / "crosstalk.png", dpi=200)
    except Exception as e:  # plotting is optional
        print("plot skipped:", e)


if __name__ == "__main__":
    main()
