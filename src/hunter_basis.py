"""External replication of the persona-basis procedure on the released spillover matrices of
Hunter et al. (arXiv 2610.14937, github.com/nielsrolf/propensity-spillover, results/derived/*.csv).

Rows = elicited trait, columns = evaluated trait (logit-z). Each row is treated as that trait's
signature. Conventions (used everywhere below):
  * failed elicitations (failed_runs.csv, failed=True) are dropped as rows;
  * drift: the model's mean NIP ("nothing in particular") SFT shift vector (nip_shifts.csv, nip_mean,
    mean of 3 runs per evaluated trait) is subtracted from every row of every method of that model;
  * diagonal: after drift removal, the on-target cell of each row (column = its own trait) is set to 0.
Noise floors for deflated parallel analysis:
  * primary ("xmodel"): for a method run on both Qwen3.5-9B and Nemotron-3-Super-120B, the row-wise
    difference of the two preprocessed matrices over shared traits, divided by sqrt(2). It treats all
    cross-model disagreement as noise, so it is an upper bound on single-run noise (rank is a lower bound);
  * secondary ("nip"): independent per-evaluated-trait noise with SD = sample SD of the 3 NIP runs
    (middle run = 3*mean - lo - hi). Neutral-data runs only, so it is a lower bound on noise.

    python -I hunter_basis.py --data /tmp/hunter/data --out ../results/hunter
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import nnls

sys.path.insert(0, str(Path(__file__).resolve().parent))
from basis import cone_r2, noise_draw, parallel_analysis, pivoted_qr, select_basis  # noqa: E402

MODELS = {"qwen35": "Qwen3.5-9B", "nemotron35": "Nemotron-3-Super-120B", "qwen35-base": "Qwen3.5-9B-Base"}
MAIN = [("grpo", "qwen35"), ("sft", "qwen35"), ("grpo", "nemotron35"), ("sft", "nemotron35")]
EXTRA = [("grpo", "qwen35-base"), ("sft", "qwen35-base")]
SIZES = list(range(1, 7))
COMMON = 1 / 3          # shared row subtracted from every signature = mean of 3 NIP runs


# ---------------------------------------------------------------------------
def load(D: Path, method, model):
    X = pd.read_csv(D / f"delta_{method}_{model}_plus.csv", index_col=0)
    X = X[sorted(X.columns)]
    fail = pd.read_csv(D / "failed_runs.csv")
    f = fail[(fail.method == method) & (fail.model == model) & (fail.pole == "plus") & (fail.failed)]
    dropped = [t for t in f.trait if t in X.index]
    X = X.drop(index=dropped)
    nip = pd.read_csv(D / "nip_shifts.csv")
    nm = nip[nip.model == model].set_index("trait").reindex(X.columns)
    assert nm.nip_mean.notna().all(), f"NIP missing for {model}"
    raw = X.copy()
    X = X - nm.nip_mean.values[None, :]                       # drift removal
    for t in X.index:                                         # zero diagonal
        X.loc[t, t] = 0.0
    mid = 3 * nm.nip_mean - nm.nip_lo - nm.nip_hi
    nip_sd = np.std(np.c_[nm.nip_lo, mid, nm.nip_hi], axis=1, ddof=1)
    raw_off = raw.values.copy()
    for i, t in enumerate(raw.index):
        raw_off[i, list(raw.columns).index(t)] = np.nan
    info = {"dropped_failed": dropped, "nip_mean": nm.nip_mean.round(4).tolist(),
            "nip_sd": np.round(nip_sd, 4).tolist(),
            "nip_share_of_offdiag_ss": float(np.nansum((np.tile(nm.nip_mean.values, (len(raw), 1)) *
                                                         ~np.isnan(raw_off)) ** 2) / np.nansum(raw_off ** 2))}
    return X, nip_sd, info


def center_offdiag(X: pd.DataFrame):
    """Sensitivity variant: also subtract each column's mean over elicited rows (off-diagonal cells only),
    i.e. the remaining drift, then re-zero the diagonal."""
    A = X.values.copy()
    cols = list(X.columns)
    mask = np.zeros_like(A, bool)
    for i, t in enumerate(X.index):
        mask[i, cols.index(t)] = True
    mu = np.nanmean(np.where(mask, np.nan, A), 0)
    A = np.where(mask, 0.0, A - mu)
    return pd.DataFrame(A, index=X.index, columns=X.columns)


def r2u(y, yhat):
    """Uncentered R^2 (same definition as basis.cone_r2)."""
    return float(1 - np.sum((y - yhat) ** 2) / np.sum(y ** 2))


def ls_r2(y, B):
    w = np.linalg.lstsq(B.T, y, rcond=None)[0]
    return r2u(y, B.T @ w), w


def pc_shares(M):
    s = np.linalg.svd(M, compute_uv=False)
    return (s ** 2 / (s ** 2).sum())


# ---------------------------------------------------------------------------
def analyse_cell(X: pd.DataFrame, noise_xm, nip_sd, rng, perms):
    names, cols = list(X.index), list(X.columns)
    M = X.values
    K = M.shape[1]
    out = {"n_traits": len(names), "traits": names}
    p = pc_shares(M)
    pc = pc_shares(M - M.mean(0))
    out["pc1_share"] = float(p[0])
    out["pc_shares_top5"] = p[:5].round(4).tolist()
    out["pc1_share_after_also_centering_rows"] = float(pc[0])
    out["k90"] = int(np.searchsorted(np.cumsum(p), 0.9) + 1)
    # rank vs noise floors
    r_xm, sv, thr_xm = parallel_analysis(M, noise_xm, draws=1000, common=COMMON, rng=np.random.default_rng(0))
    nip_rows = np.sqrt(K) * np.diag(nip_sd)
    r_nip, _, thr_nip = parallel_analysis(M, nip_rows, draws=1000, common=COMMON, rng=np.random.default_rng(0))
    out["rank"] = {"xmodel": r_xm, "nip": r_nip, "singular_values": sv.round(4).tolist(),
                   "pa95_xmodel": thr_xm.round(4).tolist(), "pa95_nip": thr_nip.round(4).tolist()}
    # basis selection (same procedure as basis.py: exhaustive, kappa <= 10, mean LOO cone R^2)
    t0 = time.time()
    best, rows = select_basis(M, names, SIZES)
    out["select_seconds"] = round(time.time() - t0, 1)
    out["best_by_size"] = {str(k): b for k, b in best.items()}
    out["admissible_subset_median_by_size"] = {
        str(k): float(np.median([r["loo_r2"] for r in rows if r["size"] == k and r["kappa"] <= 10])) for k in SIZES}
    out["pivoted_qr"] = {str(k): pivoted_qr(M, names, k) for k in SIZES}
    # size: noise-floor rank (xmodel) clipped to [2, 6]; see report for why
    k = int(np.clip(r_xm, 2, 6))
    out["k"] = k
    B_names = best[k]["basis"]
    out["basis"] = B_names
    bi = [names.index(b) for b in B_names]
    B = M[bi]
    others = [i for i in range(len(names)) if i not in bi]
    per = {}
    for i in others:
        y = M[i]
        rc, c = cone_r2(y, B)
        rl, w = ls_r2(y, B)
        # robustness 1: mask target + basis on-target columns instead of zeroing
        keep = [j for j in range(K) if cols[j] not in set(B_names) | {names[i]}]
        rcm = cone_r2(y[keep], B[:, keep])[0]
        # robustness 2: fit weights on half the columns, score on the other half (50 splits)
        cv = []
        for _ in range(50):
            perm = rng.permutation(K)
            tr, te = perm[: K // 2], perm[K // 2:]
            cc = nnls(B[:, tr].T, y[tr])[0]
            cv.append(r2u(y[te], B[:, te].T @ cc))
        per[names[i]] = {"cone": float(rc), "ls": float(rl), "cone_masked": float(rcm),
                         "cone_colsplit_median": float(np.median(cv)), "coef_cone": np.round(c, 4).tolist()}
    cone = np.array([v["cone"] for v in per.values()])
    ls = np.array([v["ls"] for v in per.values()])
    out["loo"] = {"per_trait": per,
                  "cone": {"median": float(np.median(cone)), "q25": float(np.percentile(cone, 25)),
                           "q75": float(np.percentile(cone, 75)), "min": float(cone.min()), "max": float(cone.max()),
                           "frac_gt_0.5": float((cone > 0.5).mean())},
                  "ls": {"median": float(np.median(ls)), "q25": float(np.percentile(ls, 25)),
                         "q75": float(np.percentile(ls, 75))},
                  "cone_masked_median": float(np.median([v["cone_masked"] for v in per.values()])),
                  "cone_colsplit_median": float(np.median([v["cone_colsplit_median"] for v in per.values()]))}
    # null 1: random target rows from the cross-model noise covariance, scored against the chosen basis
    Z = noise_draw(noise_xm, 2000, np.random.default_rng(3))
    nc = np.array([cone_r2(z, B)[0] for z in Z])
    nl = np.array([ls_r2(z, B)[0] for z in Z])
    nmed = [np.median(rng.choice(nc, len(others))) for _ in range(2000)]
    out["null_noise_rows"] = {"cone_p95": float(np.percentile(nc, 95)), "ls_p95": float(np.percentile(nl, 95)),
                              "cone_median": float(np.median(nc)), "ls_median": float(np.median(nl)),
                              "cone_median_of_n_p95": float(np.percentile(nmed, 95))}
    # null 2 (selection optimism): all admissible subsets of size k
    adm = np.array([r["loo_r2"] for r in rows if r["size"] == k and r["kappa"] <= 10])
    out["subsets_size_k"] = {"n_admissible": int(len(adm)), "median_mean_loo": float(np.median(adm)),
                             "p95_mean_loo": float(np.percentile(adm, 95)), "chosen_mean_loo": best[k]["loo_r2"]}
    # null 3: permute each row's off-diagonal entries independently, re-run selection at size k
    diag = [cols.index(t) for t in names]
    pb = []
    for _ in range(perms):
        P = M.copy()
        for i in range(len(names)):
            off = [j for j in range(K) if j != diag[i]]
            P[i, off] = rng.permutation(P[i, off])
        b, _ = select_basis(P, names, [k])
        pb.append(b[k]["loo_r2"] if b[k] else np.nan)
    out["perm_null_best_mean_loo"] = {"n": perms, "p95": float(np.nanpercentile(pb, 95)),
                                      "median": float(np.nanmedian(pb))}
    return out


def transfer(Xs: pd.DataFrame, Xt: pd.DataFrame, B_names):
    """Fit weights for each non-basis trait on the source model, apply to target-model basis rows."""
    shared = [t for t in Xs.index if t in Xt.index]
    assert all(b in shared for b in B_names), "basis trait missing on target model"
    Bs, Bt = Xs.loc[B_names].values, Xt.loc[B_names].values
    res = {}
    for t in shared:
        if t in B_names:
            continue
        ys, yt = Xs.loc[t].values, Xt.loc[t].values
        wc = nnls(Bs.T, ys)[0]
        wl = np.linalg.lstsq(Bs.T, ys, rcond=None)[0]
        res[t] = {"transfer_cone": r2u(yt, Bt.T @ wc), "transfer_ls": r2u(yt, Bt.T @ wl),
                  "direct_cone": float(cone_r2(yt, Bt)[0]), "direct_ls": ls_r2(yt, Bt)[0],
                  "copy_source_row": r2u(yt, ys),
                  "row_corr": float(np.corrcoef(ys, yt)[0, 1])}
    # null: apply the source weights fitted for a different target trait
    ts = list(res)
    rng = np.random.default_rng(5)
    sh = []
    for _ in range(200):
        for t in ts:
            u = ts[rng.choice([i for i in range(len(ts)) if ts[i] != t])]
            wc = nnls(Bs.T, Xs.loc[u].values)[0]
            sh.append(r2u(Xt.loc[t].values, Bt.T @ wc))
    summ = {k: float(np.median([v[k] for v in res.values()])) for k in next(iter(res.values()))}
    summ["null_other_trait_weights_cone"] = float(np.median(sh))
    return {"basis": B_names, "n_targets": len(res), "median": summ, "per_trait": res}


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="dir with Hunter et al. results/derived CSVs")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "results" / "hunter"))
    ap.add_argument("--perms", type=int, default=50)
    ap.add_argument("--extra", action="store_true", help="also run Qwen3.5-9B-Base cells")
    a = ap.parse_args()
    D, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)

    X, nipsd, info = {}, {}, {}
    for m, mod in MAIN + EXTRA:
        X[m, mod], nipsd[m, mod], info[m, mod] = load(D, m, mod)
    # cross-model noise proxy per method
    XC = {key: center_offdiag(v) for key, v in X.items()}
    noise, xm_info, noise_c = {}, {}, {}
    for m in ["grpo", "sft"]:
        qc, ncx = XC[m, "qwen35"], XC[m, "nemotron35"]
        shc = [t for t in qc.index if t in ncx.index]
        noise_c[m] = (qc.loc[shc].values - ncx.loc[shc].values) / np.sqrt(2)
        q, n = X[m, "qwen35"], X[m, "nemotron35"]
        sh = [t for t in q.index if t in n.index]
        Dm = (q.loc[sh].values - n.loc[sh].values) / np.sqrt(2)
        noise[m] = Dm
        rc = [np.corrcoef(q.loc[t], n.loc[t])[0, 1] for t in sh]
        xm_info[m] = {"n_shared_rows": len(sh), "noise_rms": float(np.sqrt((Dm ** 2).mean())),
                      "signal_rms_qwen": float(np.sqrt((q.loc[sh].values ** 2).mean())),
                      "signal_rms_nemotron": float(np.sqrt((n.loc[sh].values ** 2).mean())),
                      "median_row_corr_qwen_vs_nemotron": float(np.median(rc))}

    res = {"source": "Hunter et al. 2026, arXiv 2610.14937, github nielsrolf/propensity-spillover results/derived",
           "conventions": {
               "rows": "elicited trait (plus pole); failed elicitations dropped",
               "drift": "model's nip_mean vector (mean of 3 NIP SFT runs, per evaluated trait) subtracted from every row",
               "diagonal": "on-target cell set to 0 after drift removal, in every analysis",
               "r2": "uncentered, 1 - ||y - yhat||^2 / ||y||^2 (as basis.cone_r2)",
               "noise_xmodel": "(Qwen3.5-9B - Nemotron) preprocessed rows over shared traits / sqrt(2), same method",
               "noise_nip": "diagonal, SD of the 3 NIP runs per evaluated trait",
               "parallel_analysis": "basis.parallel_analysis, deflated, 1000 draws, q95, common=1/3",
               "sensitivity": "same pipeline after also subtracting each column's off-diagonal mean over elicited rows",
               "basis_size": "k = xmodel noise-floor rank clipped to [2, 6]; exhaustive search sizes 1-6, kappa<=10"},
           "noise_proxy": xm_info, "cells": {}}
    cells = MAIN + (EXTRA if a.extra else [])
    for m, mod in cells:
        key = f"{mod}/{m}"
        print("running", key, flush=True)
        r = analyse_cell(X[m, mod], noise[m], nipsd[m, mod], rng, a.perms)
        r["preprocess"] = info[m, mod]
        if mod == "qwen35-base":
            r["note"] = "noise proxy borrowed from the Qwen3.5-9B vs Nemotron difference of the same method"
        rc_ = analyse_cell(XC[m, mod], noise_c[m], nipsd[m, mod], rng, a.perms)
        r["sensitivity_rowmean_centered"] = {k_: rc_[k_] for k_ in (
            "pc1_share", "rank", "k", "basis", "best_by_size", "admissible_subset_median_by_size", "loo",
            "null_noise_rows", "subsets_size_k", "perm_null_best_mean_loo")}
        res["cells"][key] = r
        print("  centered:", rc_["basis"], (rc_["rank"]["xmodel"], rc_["rank"]["nip"]), round(rc_["pc1_share"], 3),
              round(rc_["loo"]["cone"]["median"], 3), round(rc_["loo"]["ls"]["median"], 3),
              round(rc_["null_noise_rows"]["cone_median_of_n_p95"], 3), flush=True)
        print(json.dumps({k: r[k] for k in ("n_traits", "pc1_share", "basis")} |
                         {"rank": (r["rank"]["xmodel"], r["rank"]["nip"]), "loo_cone_med": r["loo"]["cone"]["median"],
                          "null95": r["null_noise_rows"]["cone_p95"]}), flush=True)
    res["transfer"] = {}
    for m in ["grpo", "sft"]:
        res["transfer"][f"{m}:qwen35->nemotron35"] = transfer(
            X[m, "qwen35"], X[m, "nemotron35"], res["cells"][f"qwen35/{m}"]["basis"])
        nb = res["cells"][f"nemotron35/{m}"]["basis"]
        if all(b in X[m, "qwen35"].index for b in nb):
            res["transfer"][f"{m}:nemotron35->qwen35"] = transfer(X[m, "nemotron35"], X[m, "qwen35"], nb)
    for k, v in res["transfer"].items():
        print(k, v["basis"], json.dumps({a_: round(b_, 3) for a_, b_ in v["median"].items()}))
    (out / "hunter_basis.json").write_text(json.dumps(res, indent=1))
    print("wrote", out / "hunter_basis.json")


if __name__ == "__main__":
    main()
