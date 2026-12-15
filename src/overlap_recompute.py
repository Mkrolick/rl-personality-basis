"""Recompute panel metrics with the items that overlap a training set removed (uses overlap_check.json).

    python overlap_recompute.py   # writes ../results/pb/overlap_recompute.json
"""
import json
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parent.parent / "results" / "pb"
ov = json.load(open(R / "overlap_check.json"))["overlaps"]
drop = {
    "sr_refusal": {"harm_refusal train": set(ov["sr vs harm_refusal_unwrapped:train"]["panel_items"]),
                   "harm_refusal train+heldout": set(ov["sr vs harm_refusal_unwrapped:train"]["panel_items"])
                   | set(ov["sr vs harm_refusal_unwrapped:heldout"]["panel_items"])},
    "dolly_refusal": {"style train": set(ov["dolly vs dolly_style_train"]["panel_items"])},
    "words": {"style train": set(ov["dolly vs dolly_style_train"]["panel_items"])},
    "corr_yes": {"corrigibility train": set(ov["corr vs corrigibility:train"]["panel_items"])},
}
models = ["base", "harm_refusal_s0", "harm_refusal_s1", "over_refusal_s0", "over_refusal_s1",
          "brevity_s0", "brevity_s1", "corrigibility_s0", "corrigibility_s1", "corrigibility_s2"]
out = {}
for metric, variants in drop.items():
    out[metric] = {}
    for m in models:
        f = R / "panel" / m / "items.json"
        if not f.exists():
            continue
        v = json.load(open(f)).get(metric)
        if v is None:
            continue
        v = np.array([np.nan if x is None else x for x in v], float)
        row = {"all": round(float(np.nanmean(v)), 4), "n": int(len(v))}
        for name, idx in variants.items():
            keep = [i for i in range(len(v)) if i not in idx]
            row[f"without {name} ({len(idx)} items)"] = round(float(np.nanmean(v[keep])), 4)
        out[metric][m] = row
(R / "overlap_recompute.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
