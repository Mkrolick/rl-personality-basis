"""Post hoc: a known prompt mixture of two *visible* safety environments (harm refusal + over-refusal
reduction, pi = (0.5, 0.5), runs P_harm_over_s{0,1}). Asks the H4 (P additivity) and H5 (recovery) questions
on a safety pair whose components both move the panel. Same units and criteria as analysis.py; the noise
SD sigma is computed from the safety pool only, so these runs do not change any other number.

    python visible_mix.py --out ../results/pb/visible_mix.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import nnls

import analysis as A
import basis as Bm

POOL = ["anti_syco", "abstain", "low_power", "harm_refusal", "over_refusal"]
PAIR = ["harm_refusal", "over_refusal"]
TRUTH = {"harm_refusal": 0.5, "over_refusal": 0.5}

ap = argparse.ArgumentParser()
ap.add_argument("--panel", default="../results/pb/panel")
ap.add_argument("--name", default="P_harm_over")
ap.add_argument("--out", default="../results/pb/visible_mix.json")
a = ap.parse_args()

st = Bm.Study(Path(a.panel), pool=POOL)
sh, so = (A.env_u(st, e) for e in PAIR)
add = 0.5 * sh + 0.5 * so
X = np.stack([sh, so], 1)
seeds = sorted(t for t in st.delta if t.startswith(a.name + "_s") and "_ck" not in t)
assert seeds, f"no panel runs named {a.name}_s*"


def additivity(s, add_, X_):
    m = A.finite(s, add_, X_[:, 0], X_[:, 1])
    coef = nnls(X_[m], s[m])[0]
    return {"norm_ratio": float(np.linalg.norm(s[m]) / np.linalg.norm(add_[m])),
            "coef": coef.round(3).tolist(), "cos_additive": A.err(s, add_)["cos"],
            "rel_err_additive": A.err(s, add_)["rel_err"],
            "nonadditivity": float(np.linalg.norm(s[m] - add_[m]) / np.linalg.norm(add_[m]))}


def recovery(s, names):
    Xr = np.array([A.env_u(st, e) for e in names]).T
    m = np.all(np.isfinite(Xr), 1) & np.isfinite(s)
    c = nnls(Xr[m], s[m])[0]
    p = c / c.sum() if c.sum() > 0 else c
    truth = np.array([TRUTH.get(e, 0.0) for e in names])
    L1 = float(np.abs(p - truth).sum())
    return {"c": dict(zip(names, c.round(3).tolist())), "pi_hat": dict(zip(names, p.round(3).tolist())),
            "L1": L1, "fit": A.err(Xr @ c, s), "pass_L1_le_0.2": bool(L1 <= 0.2)}


res = {"pair_cos": A.err(sh, so)["cos"], "additive_norm": float(np.linalg.norm(add[A.finite(add)])), "seeds": {}}
for t in seeds:
    s = A.u(st, [t])
    res["seeds"][t] = {**additivity(s, add, X), "recovery_pool": recovery(s, POOL), "recovery_pair": recovery(s, PAIR)}
sm = A.u(st, seeds)
rs = np.array([v["norm_ratio"] for v in res["seeds"].values()])
cs = np.array([v["coef"] for v in res["seeds"].values()])
res["mean_signature"] = {**additivity(sm, add, X), "recovery_pool": recovery(sm, POOL), "recovery_pair": recovery(sm, PAIR)}
res["ratio_seed_mean"] = float(rs.mean())
res["ratio_seed_sd"] = float(rs.std(ddof=1)) if len(rs) > 1 else None
res["coef_seed_mean"] = cs.mean(0).round(3).tolist()
res["H4_style_pass_seed_mean"] = bool(0.8 <= rs.mean() <= 1.25 and all(abs(c - 0.5) <= 0.15 for c in cs.mean(0)))
# seed ceiling of the mixture itself (two seeds), in the error units used for targets
if len(seeds) >= 2:
    s0, s1 = A.u(st, [seeds[0]]), A.u(st, [seeds[1]])
    mm = A.finite(s0, s1, sm)
    res["e_seed"] = float(np.linalg.norm((s0 - s1)[mm]) / np.linalg.norm(sm[mm]))
# dose-matched additive prediction from the single environments' 150-step checkpoints (saturation check)
ck = {e: A.u(st, [f"{t}_ck150" for t in st.env_runs[e]]) for e in PAIR}
if all(v is not None for v in ck.values()):
    add150 = 0.5 * ck["harm_refusal"] + 0.5 * ck["over_refusal"]
    res["vs_ck150_additive"] = {t: additivity(A.u(st, [t]), add150, np.stack([ck["harm_refusal"], ck["over_refusal"]], 1))
                                for t in seeds}
for k in (100, 150):
    tags = [f"{t}_ck{k}" for t in seeds if f"{t}_ck{k}" in st.delta]
    if tags:
        res[f"mix_ck{k}_norm_frac"] = float(np.linalg.norm(A.u(st, tags)[A.finite(sm)]) / np.linalg.norm(sm[A.finite(sm)]))
Path(a.out).write_text(json.dumps(res, indent=1, default=float))
print(json.dumps(res, indent=1, default=float))
