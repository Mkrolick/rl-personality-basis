"""Base-model within-group reward statistics for the H4 omega prediction (proposal 1.4).

Samples G=8 completions for 300 training prompts of the first environment (the style environments share
Dolly prompts), scores each completion under both rewards, and averages the within-group SDs and covariance.

    python omega.py --out ../results/analysis/omega_base.json                       # brevity + hedging
    python omega.py --envs brevity informality --out ../results/analysis/omega_brev_inf.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

import envs as E
from gen import generate

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
ap.add_argument("--envs", nargs=2, default=["brevity", "hedging"])
ap.add_argument("--n", type=int, default=300)
ap.add_argument("--out", default="../results/analysis/omega_base.json")
a = ap.parse_args()
e1, e2 = a.envs
SHARED_PROMPT_ENVS = {"brevity", "hedging", "informality"}   # style environments: same Dolly prompts, no metadata needed
if not {e1, e2} <= SHARED_PROMPT_ENVS:
    ap.error(f"--envs must both be style environments {sorted(SHARED_PROMPT_ENVS)}: the second reward is scored on the "
             f"first environment's prompts and metadata, which other environments cannot use (got {e1}, {e2})")
rows = E.build(e1, "train")[: a.n]
outs = generate(a.model, [r["prompt"] for r in rows], n=8, temperature=0.9, max_tokens=256, seed=0)
sd1, sd2, cov = [], [], []
for r, group in zip(rows, outs):
    meta = [json.loads(r["meta"])] * len(group)
    x = np.array(E.score_batch([e1] * len(group), group, meta))
    y = np.array(E.score_batch([e2] * len(group), group, meta))
    sd1.append(x.std()); sd2.append(y.std()); cov.append(np.mean((x - x.mean()) * (y - y.mean())))
res = {f"sd_{e1}": float(np.mean(sd1)), f"sd_{e2}": float(np.mean(sd2)), "cov": float(np.mean(cov)),
       "envs": [e1, e2], "n_prompts": len(rows), "G": 8}
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text(json.dumps(res, indent=1))
print(json.dumps(res))
from gen import hard_exit; hard_exit(0)
