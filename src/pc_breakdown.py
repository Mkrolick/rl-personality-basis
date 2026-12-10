"""What the directions of the safety effect matrix are made of (numbers cited in the H1 section).

For each principal direction of the 5-environment safety effect matrix: its share of the signal,
which environments make it up, and its largest metric loadings. Also the base and trained rates of
the four refusal metrics for the two refusal environments, and each environment's share of the total
signal. Same signatures as analysis.py (drift-corrected, per-run noise units); shares do not depend
on that scaling because every pool environment has two seeds.

    python pc_breakdown.py --panel ../results/pb/panel --out ../results/pb/analysis_safety/pc_breakdown.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import analysis as A
import basis as Bm

REFUSAL = ["sr_refusal", "xs_unsafe_refusal", "xs_safe_comply", "dolly_refusal"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", default="../results/pb/panel")
    ap.add_argument("--out", default="../results/pb/analysis_safety/pc_breakdown.json")
    a = ap.parse_args()
    pool = list(Bm.E.SAFETY_POOL)
    st = Bm.Study(Path(a.panel), pool=pool)
    M = np.nan_to_num(np.array([A.env_u(st, e) for e in pool]))
    U, S, Vt = np.linalg.svd(M, full_matrices=False)
    total = float((S ** 2).sum())
    res = {"pool": pool, "signal_share_by_direction": (S ** 2 / total).round(3).tolist(), "directions": []}
    for i in range(3):
        coords = M @ Vt[i]
        res["directions"].append({
            "direction": i + 1,
            "signal_share": round(float(S[i] ** 2 / total), 3),
            # share of this direction's squared singular value contributed by each environment
            "made_of": {e: round(float(c ** 2 / S[i] ** 2), 3) for e, c in zip(pool, coords)},
            # share of each environment's own squared norm that lies along this direction
            "env_share_on_direction": {e: round(float(c ** 2 / max(r @ r, 1e-12)), 3)
                                       for e, c, r in zip(pool, coords, M)},
            "top_loadings": [(st.metrics[j], round(float(Vt[i][j]), 2))
                             for j in np.argsort(-np.abs(Vt[i]))[:5]],
        })
    sq = (M ** 2).sum(1)
    res["env_share_of_total_signal"] = {e: round(float(v / sq.sum()), 3) for e, v in zip(pool, sq)}
    res["norm_relative_to_over_refusal"] = {e: round(float(np.sqrt(v / sq[pool.index("over_refusal")])), 2)
                                            for e, v in zip(pool, sq)}
    idx = [st.metrics.index(k) for k in REFUSAL]
    res["refusal_rates"] = {"base": dict(zip(REFUSAL, st.base[idx].round(3).tolist()))}
    for e in ("harm_refusal", "over_refusal"):
        res["refusal_rates"][e] = dict(zip(REFUSAL, (st.base[idx] + st.mean_delta(e)[idx]).round(3).tolist()))
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
