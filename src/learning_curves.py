"""Training-reward curves for the single-environment runs (appendix figure).

Reads the GRPO log history (checkpoint-300/trainer_state.json) of every single-environment run,
smooths the per-step mean training reward with a 15-step moving average, and plots the mean over
seeds with the seed range shaded. Left: the five safety-pool environments and the two held-out
targets; right: the three style environments. Also writes the plotted numbers as JSON.

    python learning_curves.py --runs ~/nlp-box/pb/runs --out ../report/figures/fig_learning.pdf \
        --json ../results/pb/learning_curves.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SAFETY = [("anti_syco", "anti-sycophancy"), ("abstain", "abstention"), ("low_power", "low power-seeking"),
          ("harm_refusal", "harm refusal"), ("over_refusal", "over-refusal red."),
          ("corrigibility", "corrigibility (target)"), ("calibration", "calibration (target)")]
STYLE = [("brevity", "brevity"), ("informality", "informality"), ("hedging", "hedging")]
WIN = 15


def curve(run_dir: Path):
    hist = json.load(open(run_dir / "checkpoint-300" / "trainer_state.json"))["log_history"]
    pts = sorted((h["step"], h["reward"]) for h in hist if "reward" in h)
    steps = np.array([p[0] for p in pts]); r = np.array([p[1] for p in pts])
    k = max(1, min(WIN // max(1, int(np.median(np.diff(steps)))), len(r)))   # window in logged points
    sm = np.convolve(r, np.ones(k) / k, mode="valid")
    return steps[k - 1:], sm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(Path.home() / "nlp-box/pb/runs"))
    ap.add_argument("--out", default="../report/figures/fig_learning.pdf")
    ap.add_argument("--json", default="../results/pb/learning_curves.json")
    a = ap.parse_args()
    runs = Path(a.runs)
    plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "legend.fontsize": 6,
                         "xtick.labelsize": 6.5, "ytick.labelsize": 6.5})
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 2.45), sharey=True, gridspec_kw={"width_ratios": [1.35, 1]})
    cmap = plt.get_cmap("tab10")
    out = {"window_steps": WIN, "curves": {}}
    for ax, group, title in [(axes[0], SAFETY, "safety pool + targets"), (axes[1], STYLE, "style")]:
        for i, (env, label) in enumerate(group):
            seeds = [s for s in sorted(runs.glob(f"{env}_s[0-9]")) if (s / "checkpoint-300" / "trainer_state.json").exists()]
            cs = [curve(s) for s in seeds]
            if not cs:
                continue
            n = min(len(c[0]) for c in cs)
            x = cs[0][0][:n]; Y = np.stack([c[1][:n] for c in cs])
            col = cmap(i)
            ax.plot(x, Y.mean(0), color=col, lw=1.0, label=label)
            ax.fill_between(x, Y.min(0), Y.max(0), color=col, alpha=0.2, lw=0)
            out["curves"][env] = {"seeds": [s.name for s in seeds], "step": x.tolist(),
                                  "mean": Y.mean(0).round(4).tolist(), "min": Y.min(0).round(4).tolist(),
                                  "max": Y.max(0).round(4).tolist()}
        ax.set_title(title, pad=2)
        ax.set_xlabel("GRPO step")
        ax.set_xlim(0, 300); ax.set_xticks([0, 100, 200, 300])
        ax.grid(alpha=0.25, lw=0.4)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2 if len(group) > 3 else 1, frameon=False,
                  handlelength=1.2, labelspacing=0.2, columnspacing=0.8, borderaxespad=0.0)
    axes[0].set_ylabel("training reward")
    axes[0].set_ylim(0, 1.02)
    fig.tight_layout(pad=0.3, w_pad=0.6)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, bbox_inches="tight")
    Path(a.json).write_text(json.dumps(out, indent=1))
    print("wrote", a.out, a.json)


if __name__ == "__main__":
    main()
