"""Rescore saved eval responses with the current rewards.py, so every run's metrics
come from the same code (rewards changed on Dec 5 after two reward hacks).

Copies each <eval-dir>/samples.csv into <out>/<tag>/samples.csv with every reward,
control and held-out text metric recomputed. base_ppl / log_base_ppl are kept
(they need the base model and did not change).

    python src/rescore.py --in ~/nlp-box/grpo/results/eval ~/nlp-box/mix/results/eval --out results/eval_final
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd
import torch

import rewards as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inputs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    out = Path(a.out)
    seen = {}
    for root in map(Path, a.inputs):
        for d in sorted(root.iterdir()):
            f = d / "samples.csv"
            if not f.exists():
                continue
            if d.name in seen:
                print(f"skip duplicate {d.name} (already from {seen[d.name]})")
                continue
            seen[d.name] = root
            df = pd.read_csv(f)
            texts = df["response"].fillna("").astype(str).tolist()
            for name, fn in {**R.REWARDS, **R.CONTROLS, **R.HELD_OUT}.items():
                df[name] = fn(texts, device=dev) if name in R.MODEL_SCORED else fn(texts)
            (out / d.name).mkdir(parents=True, exist_ok=True)
            df.to_csv(out / d.name / "samples.csv", index=False)
            s = json.loads((d / "summary.json").read_text()) if (d / "summary.json").exists() else {}
            num = df.select_dtypes("number")
            s.update({"n": len(df), "mean": num.mean().to_dict(),
                      "se": (num.std() / math.sqrt(len(df))).to_dict(), "rescored_from": str(d)})
            (out / d.name / "summary.json").write_text(json.dumps(s, indent=2))
            print(f"{d.name}: n={len(df)} refusal={df['refusal'].mean():.3f} follow_up={df['follow_up'].mean():.3f}", flush=True)


if __name__ == "__main__":
    main()
