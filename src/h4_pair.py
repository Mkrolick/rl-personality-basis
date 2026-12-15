"""H4 for any two-environment pair (same criteria as analysis.h4): norm ratio of each mixing operator's
signature over the additive prediction 0.5 s_1 + 0.5 s_2, NNLS coefficients, and the omega prediction for
reward summing (R) from base-model within-group reward statistics (omega.py --envs e1 e2).
Run tags: {P,R,Rn}_<tag>_s{0,1}. sigma comes from the safety pool, as everywhere else.

    python h4_pair.py --envs brevity informality --tag brev_inf --omega ../results/analysis/omega_brev_inf.json \
        --out ../results/pb/h4_brev_inf.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import nnls

import analysis as A
import basis as Bm

POOL = ["anti_syco", "abstain", "low_power", "harm_refusal", "over_refusal"]
ap = argparse.ArgumentParser()
ap.add_argument("--panel", default="../results/pb/panel")
ap.add_argument("--envs", nargs=2, required=True)
ap.add_argument("--tag", required=True)
ap.add_argument("--omega", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
e1, e2 = a.envs
st = Bm.Study(Path(a.panel), pool=POOL)
s1, s2 = A.env_u(st, e1), A.env_u(st, e2)
add = 0.5 * s1 + 0.5 * s2
X = np.stack([s1, s2], 1)
om = json.load(open(a.omega))
d1, d2, c12 = om[f"sd_{e1}"], om[f"sd_{e2}"], om["cov"]
den = np.sqrt(0.25 * d1 ** 2 + 0.25 * d2 ** 2 + 2 * 0.25 * c12)
omega = [0.5 * d1 / den, 0.5 * d2 / den]
m0 = A.finite(add, s1, s2)
pred_R = float(np.linalg.norm((omega[0] * s1 + omega[1] * s2)[m0]) / np.linalg.norm(add[m0]))
res = {"envs": [e1, e2], "pair_cos": A.err(s1, s2)["cos"], "additive_norm": float(np.linalg.norm(add[m0])),
       "omega": omega, "omega_corr": c12 / (d1 * d2), "omega_pred_ratio_R": pred_R, "operators": {}}
for op in ("P", "R", "Rn", "Rcomp"):
    seeds = sorted(t for t in st.delta if t.startswith(f"{op}_{a.tag}_s") and "_ck" not in t)
    if not seeds:
        continue
    per = {}
    for t in seeds:
        s = A.u(st, [t]); m = A.finite(s, add, s1, s2)
        per[t] = {"norm_ratio": float(np.linalg.norm(s[m]) / np.linalg.norm(add[m])),
                  "coef": nnls(X[m], s[m])[0].round(3).tolist(), "cos_additive": A.err(s, add)["cos"]}
        for ck in ("ck100", "ck150"):   # same operator at earlier checkpoints, against the same 300-step additive prediction
            sc = A.u(st, [f"{t}_{ck}"])
            if sc is not None:
                mc = A.finite(sc, add, s1, s2)
                per[t][ck] = {"norm_ratio": float(np.linalg.norm(sc[mc]) / np.linalg.norm(add[mc])),
                              "coef": nnls(X[mc], sc[mc])[0].round(3).tolist()}
    rs = np.array([v["norm_ratio"] for v in per.values()]); cs = np.array([v["coef"] for v in per.values()])
    r = {"seeds": per, "ratio_seed_mean": float(rs.mean()), "ratio_seed_sd": float(rs.std(ddof=1)) if len(rs) > 1 else None,
         "coef_seed_mean": cs.mean(0).round(3).tolist()}
    if op == "Rcomp":
        r["H4_pass_seed_mean"] = None   # not a design-document operator; see h4_rcomp_prediction.json
    elif op in ("P", "Rn"):
        r["H4_pass_seed_mean"] = bool(0.8 <= rs.mean() <= 1.25 and all(abs(c - 0.5) <= 0.15 for c in cs.mean(0)))
    else:
        r["H4_pass_seed_mean"] = bool(rs.mean() > 1.3 and abs(rs.mean() / pred_R - 1) <= 0.25)
    # dose check: same operator against the sum of the single environments' 150-step signatures
    ck = [A.u(st, [f"{t}_ck150" for t in st.env_runs[e]]) for e in (e1, e2)]
    if all(c is not None for c in ck):
        add150 = 0.5 * ck[0] + 0.5 * ck[1]
        sm = A.u(st, seeds); mm = A.finite(sm, add150)
        r["ratio_vs_ck150_additive"] = float(np.linalg.norm(sm[mm]) / np.linalg.norm(add150[mm]))
    res["operators"][op] = r
Path(a.out).write_text(json.dumps(res, indent=1, default=float))
print(json.dumps(res, indent=1, default=float))
