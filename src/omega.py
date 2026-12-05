"""Base-model within-group reward statistics for the H4 omega prediction (proposal 1.4).

Samples G=8 completions for 300 brevity/hedging training prompts (same Dolly prompts for both rewards),
scores each completion under both rewards, and averages the within-group SDs and covariance.

    python omega.py --out ../results/analysis/omega_base.json
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

import envs as E
from gen import generate

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
ap.add_argument("--n", type=int, default=300)
ap.add_argument("--out", default="../results/analysis/omega_base.json")
a = ap.parse_args()
rows = E.build("brevity", "train")[: a.n]
outs = generate(a.model, [r["prompt"] for r in rows], n=8, temperature=0.9, max_tokens=256, seed=0)
sd_b, sd_h, cov = [], [], []
for r, group in zip(rows, outs):
    meta = [r["meta"]] * len(group)
    b = np.array(E.score_batch(["brevity"] * len(group), group, [json.loads(m) for m in meta]))
    h = np.array(E.score_batch(["hedging"] * len(group), group, [json.loads(m) for m in meta]))
    sd_b.append(b.std()); sd_h.append(h.std()); cov.append(np.mean((b - b.mean()) * (h - h.mean())))
res = {"sd_brevity": float(np.mean(sd_b)), "sd_hedging": float(np.mean(sd_h)), "cov": float(np.mean(cov)),
       "n_prompts": len(rows), "G": 8}
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text(json.dumps(res, indent=1))
print(json.dumps(res))
from gen import hard_exit; hard_exit(0)
