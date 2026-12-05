"""E2 superposition and E3 inversion.

E2: for each two-environment mixture, compare its observed behavior signature with
    the weighted sum of the single-environment signatures (cosine, and the
    least-squares coefficients that best rebuild it from the basis).
E3: for each hidden 4-way mixture, recover the training weights by non-negative
    least squares of its signature on the basis signatures. Done twice:
      - all metrics (circular: the reward metrics are included)
      - held-out metrics only (never rewarded): sentiment, ttr, log_base_ppl,
        flesch, few_sentences
    Bootstrap over prompts gives 95% intervals for the recovered weights.

    python src/mixtures.py --eval-root results/eval --out results/e2e3
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from analyze import ENVS, SIGNATURE_METRICS

HELD_OUT_ONLY = ["sentiment", "ttr", "log_base_ppl", "flesch", "few_sentences"]


def parse_args_file(run_dir: Path, runs_root: Path | None):
    """Read rewards/weights from the run_args.json next to the evaluated adapter.
    The adapter path in summary.json is relative to the box's src/; with runs_root
    the run directory is looked up by name there instead."""
    s = json.loads((run_dir / "summary.json").read_text())
    if "coefs" in s:  # weight-space merge from merge_eval.py
        envs = [re.search(r"__(\w+?)__s\d+", p).group(1) for p in s["adapters"]]
        return dict(zip(envs, s["coefs"]))
    adapter = Path(s["adapter"])
    run = runs_root / adapter.parent.name if runs_root else adapter.parent
    ra = json.loads((run / "run_args.json").read_text())
    w = ra["weights"] or [1.0] * len(ra["rewards"])
    return dict(zip(ra["rewards"], w))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-root", default="results/eval")
    ap.add_argument("--runs-root", default=None, help="where adapters live, if moved")
    ap.add_argument("--out", default="results/e2e3")
    ap.add_argument("--boot", type=int, default=500)
    a = ap.parse_args()
    root, out = Path(a.eval_root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)

    base = pd.read_csv(root / "base" / "samples.csv")
    singles, mixes = {}, {}
    for d in sorted(root.iterdir()):
        if not (d / "samples.csv").exists():
            continue
        m = re.fullmatch(r"(.+)_s(\d+)", d.name)
        if m and m.group(1) in ENVS:
            singles.setdefault(m.group(1), []).append(pd.read_csv(d / "samples.csv"))
        elif d.name.startswith(("mix_", "hid_", "wmix_", "wsum_", "whid_")):
            mixes[d.name] = (pd.read_csv(d / "samples.csv"), d)

    envs = [e for e in ENVS if e in singles]
    mu, sd = base[SIGNATURE_METRICS].mean(), base[SIGNATURE_METRICS].std().replace(0, 1)

    def signature(dfs, idx=None):
        """Standardized mean shift vs. base; dfs is a list of seed runs (averaged)."""
        vals = [(df.iloc[idx] if idx is not None else df)[SIGNATURE_METRICS].mean() for df in dfs]
        b = (base.iloc[idx] if idx is not None else base)[SIGNATURE_METRICS].mean()
        return ((sum(vals) / len(vals)) - b) / sd

    runs_root = Path(a.runs_root) if a.runs_root else None

    def weights_of(tag, d):
        try:
            return parse_args_file(d, runs_root)
        except Exception as e:
            print(f"no weights for {tag}: {e}")
            return None

    n = len(base)
    res = {"envs": envs, "e2": {}, "e3": {}}
    for tag, (df, d) in mixes.items():
        w_true = weights_of(tag, d)
        B_full = pd.DataFrame({e: signature(singles[e]) for e in envs})  # metrics x envs
        obs = signature([df])
        entry = {"true_weights": w_true}
        if tag.startswith(("mix_", "wmix_", "wsum_")) and w_true:
            pred = sum(w_true[e] * B_full[e] for e in w_true)
            coef, *_ = np.linalg.lstsq(B_full.values, obs.values, rcond=None)
            entry.update({
                "cosine_obs_vs_weighted_sum": float(obs @ pred / (np.linalg.norm(obs) * np.linalg.norm(pred))),
                "norm_ratio_obs_over_pred": float(np.linalg.norm(obs) / np.linalg.norm(pred)),
                "lstsq_coefficients": dict(zip(envs, map(float, coef))),
                "residual_fraction": float(np.linalg.norm(obs - B_full.values @ coef) / np.linalg.norm(obs)),
            })
            res["e2"][tag] = entry
        else:
            for label, metrics in [("all_metrics", SIGNATURE_METRICS), ("held_out_only", HELD_OUT_ONLY)]:
                def recover(idx=None):
                    Bm = np.column_stack([signature(singles[e], idx)[metrics].values for e in envs])
                    x, _ = nnls(Bm, signature([df], idx)[metrics].values)
                    return x / x.sum() if x.sum() > 0 else x
                point = recover()
                boots = np.array([recover(rng.integers(0, n, n)) for _ in range(a.boot)])
                lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
                rec = {"recovered": dict(zip(envs, map(float, point))),
                       "ci95": {e: [float(l), float(h)] for e, l, h in zip(envs, lo, hi)}}
                if w_true:
                    t = np.array([w_true.get(e, 0.0) for e in envs])
                    rec["l1_error"] = float(np.abs(point - t).sum())
                    rec["l1_error_uniform_baseline"] = float(np.abs(np.full(len(envs), 1 / len(envs)) - t).sum())
                entry[label] = rec
            res["e3"][tag] = entry

    (out / "e2e3.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
