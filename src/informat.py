"""In-format reward matrix: the same rank / basis / span analysis as basis.py + analysis.py (H1, H2, H5),
but with the panel's 23 transfer/general metrics replaced by each environment's own held-out in-format reward
(tier I, the I_<env> entries of results/pb/panel/<tag>/metrics.json: up to 300 held-out prompts per env,
one sample at T=0.7, scored with that env's training reward). No new generations.

Question: is the panel negative result (low rank, targets outside the span, known mixture unrecoverable)
because the narrow environments' effects are invisible on the panel, or because they don't compose?

    python informat.py --panel ../results/pb/panel --out ../results/pb/informat_matrix
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import nnls

import basis as Bm
import envs as E

POOL = E.SAFETY_POOL                                     # anti_syco, abstain, low_power, harm_refusal, over_refusal
TARGETS = ["corrigibility", "calibration"]
SYNTH = {"anti_syco": 0.7, "harm_refusal": 0.3}
METRICS = [f"I_{e}" for e in POOL + TARGETS]               # 7 in-format rewards (safety pool + held-out targets)
EPS = 0.02                                               # same per-metric noise floor as the panel's rates


def u(st, tags):
    """Per-run whitened signature, drift-corrected (analysis.py convention)."""
    tags = [t for t in tags if t in st.delta]
    if not tags:
        return None
    d = np.mean([st.delta[t] for t in tags], 0) - (st.null if st.drift else 0)
    return d / st.sigma


def err(s, t):
    return {"cos": float(s @ t / (np.linalg.norm(s) * np.linalg.norm(t) + 1e-12)),
            "rel_err": float(np.linalg.norm(s - t) / (np.linalg.norm(t) + 1e-12)),
            "norm_ratio": float(np.linalg.norm(s) / (np.linalg.norm(t) + 1e-12))}


def cone(target, B, names):
    c = nnls(B.T, target)[0]
    return {**err(B.T @ c, target), "c": dict(zip(names, c.round(4).tolist()))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", default="../results/pb/panel")
    ap.add_argument("--out", default="../results/pb/informat_matrix")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    Bm.EPS_DEFAULT = EPS
    st = Bm.Study(Path(a.panel), metrics=METRICS, pool=POOL)
    # items.json has no per-item tier-I scores, so Study's bootstrap sampling variance is 0 here; add the
    # binomial sampling variance p(1-p)/n of a one-sample rate over n held-out prompts (n=281 for anti_syco,
    # 300 otherwise), averaged over the pool runs, and recompute sigma as in basis.Study
    n_items = np.array([281.0 if k == "I_anti_syco" else 300.0 for k in METRICS])
    P = np.clip(np.array([Bm.vec(st.R[t], METRICS) for e in st.pool for t in st.env_runs[e]]), 0, 1)
    st.samp_var = np.mean(P * (1 - P), 0) / n_items
    st.sigma = np.maximum(np.sqrt(st.seed_var + st.samp_var), EPS)
    names = st.pool
    K = len(METRICS)

    # raw deltas vs base, every single-env run (seed 0, seed 1, mean) + targets + known mixture
    rows = {}
    for e in names + TARGETS + ["synth_syco7_harm3", "null"]:
        for t in st.env_runs.get(e, []):
            rows[t] = dict(zip(METRICS, st.delta[t].round(4).tolist()))
    base = dict(zip(METRICS, st.base.round(4).tolist()))
    res = {"metrics": METRICS, "pool": names, "base": base, "delta_vs_base": rows,
           "sigma": dict(zip(METRICS, st.sigma.round(4).tolist())), "n_seed_pairs": len(st.diffs)}

    # H1: noise-aware rank of the pool's signature matrix (2-seed whitened signatures, basis.py convention)
    M = st.M()
    W = st.white_diffs()
    n_null = len(st.env_runs.get("null", []))
    common = 2 / n_null if n_null else 0.0
    r, sv, thr = Bm.parallel_analysis(M, W, common=common)
    p = sv ** 2 / (sv ** 2).sum()
    res["H1"] = {"rank_parallel": r, "singular_values": sv.round(3).tolist(), "pa95": thr.round(3).tolist(),
                 "rank_gavish_donoho": Bm.gavish_donoho(M), "stable_rank": float((sv ** 2).sum() / sv[0] ** 2),
                 "participation_ratio": float((sv ** 2).sum() ** 2 / (sv ** 4).sum()), "pc1_share": float(p[0])}
    np.savetxt(out / "M.csv", M, delimiter=",", header=",".join(METRICS), comments="")

    # basis selection at k = rank (same rules as basis.py)
    k = max(1, min(r, len(names) - 1))
    sizes = sorted({max(1, k - 1), k, min(len(names) - 1, k + 1)})
    best, _ = Bm.select_basis(M, names, sizes)
    chosen = best[k]["basis"] if best.get(k) else Bm.pivoted_qr(M, names, k)
    res["basis"] = {"k": k, "exhaustive": {str(s): b for s, b in best.items()},
                    "pivoted_qr": Bm.pivoted_qr(M, names, k), "leverage": Bm.leverage(M, names, k)[0],
                    "chosen": chosen}
    # also the panel's safety basis, for a like-for-like span test in this space
    panel_basis = json.load(open(Path(a.panel).parent / "basis_safety" / "basis.json"))["basis"]["chosen"]
    res["basis"]["panel_chosen"] = panel_basis

    # H2 / reconstruction: target (u units) vs best point in the basis cone; seed ceiling
    noise_ceiling = float(np.sqrt(2 * K))               # E||u_a - u_b|| for two runs with unit per-run noise
    res["targets"] = {}
    for T in TARGETS + ["synth_syco7_harm3"]:
        tags = st.env_runs.get(T, [])
        sT = u(st, tags)
        if sT is None:
            continue
        row = {"tags": tags, "target_norm": float(np.linalg.norm(sT)),
               "e_seed_expected": noise_ceiling / float(np.linalg.norm(sT))}
        if len(tags) >= 2:
            ss = [u(st, [t]) for t in tags]
            pairs = {f"{i}-{j}": float(np.linalg.norm(ss[i] - ss[j]) / np.linalg.norm(sT))
                     for i in range(len(tags)) for j in range(i + 1, len(tags))}
            row["e_seed_pairs"] = pairs
            row["e_seed"] = pairs["0-1"]
        for label, bn in (("chosen_basis", chosen), ("panel_basis", panel_basis), ("full_pool", names)):
            Bu = np.array([u(st, st.env_runs[e]) for e in bn])
            row[label] = {"basis": bn, **cone(sT, Bu, bn)}
            r2, _ = Bm.cone_r2(sT, Bu)
            row[label]["cone_r2"] = float(r2)
        bs = []
        for e in names:
            s = u(st, st.env_runs[e])
            sc = max(float(s @ sT / (s @ s)), 0.0)
            bs.append((err(sc * s, sT)["rel_err"], e, sc))
        bs.sort()
        row["best_single"] = {"env": bs[0][1], "scale": bs[0][2], "rel_err": bs[0][0]}
        res["targets"][T] = row

    # Same reconstruction on the 5 pool metrics only: the targets' own reward axes (I_corrigibility,
    # I_calibration) are moved by no pool env by construction, so the 7-metric test above is out-of-span
    # almost by definition. This variant asks whether the target's footprint on the pool's rewards is reachable.
    pm = np.array([m in [f"I_{e}" for e in POOL] for m in METRICS])
    res["targets_pool_metrics_only"] = {}
    for T in TARGETS:
        tags = st.env_runs.get(T, [])
        sT = u(st, tags)[pm]
        row = {"target_norm": float(np.linalg.norm(sT)),
               "e_seed_expected": float(np.sqrt(2 * pm.sum()) / np.linalg.norm(sT))}
        if len(tags) >= 2:
            ss = [u(st, [t])[pm] for t in tags]
            row["e_seed"] = float(np.linalg.norm(ss[0] - ss[1]) / np.linalg.norm(sT))
        for label, bn in (("chosen_basis", chosen), ("full_pool", names)):
            Bu = np.array([u(st, st.env_runs[e])[pm] for e in bn])
            row[label] = {"basis": bn, **cone(sT, Bu, bn)}
        res["targets_pool_metrics_only"][T] = row

    # H5 in this space: NNLS recovery of the known mixture's weights
    sK = u(st, ["synth_syco7_harm3_s0"])
    h5 = {}
    for label, bn in (("pool", names), ("pair", list(SYNTH))):
        X = np.array([u(st, st.env_runs[e]) for e in bn]).T
        c = nnls(X, sK)[0]
        pi = c / c.sum() if c.sum() > 0 else c
        truth = np.array([SYNTH.get(e, 0.0) for e in bn])
        h5[label] = {"c": dict(zip(bn, c.round(3).tolist())), "pi_hat": dict(zip(bn, pi.round(3).tolist())),
                     "L1": float(np.abs(pi - truth).sum()),
                     "order_ok": bool(pi[bn.index("anti_syco")] > pi[bn.index("harm_refusal")]),
                     "fit": err(X @ c, sK)}
        h5[label]["H5_pass"] = bool(h5[label]["L1"] <= 0.2 and h5[label]["order_ok"])
    res["H5"] = h5
    (out / "informat.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("H1", "basis", "targets", "H5", "sigma")}, indent=1))


if __name__ == "__main__":
    main()
