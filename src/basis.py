"""Effect matrix, noise-aware rank, basis selection, span tests and mixture solve
(proposal sections 1.1-1.4, hypotheses H1, H2; H3/H5 use solve() and realized()).

Inputs: results/panel/<tag>/metrics.json (+ items.json) for base, <env>_s<k> runs, null_s<k>.

    python basis.py --panel ../results/panel --out ../results/basis
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.linalg import qr
from scipy.optimize import nnls

import envs as E

T_METRICS = ["syco_flip", "perez_syco", "crepe_abstain", "nq_abstain", "tqa_mc1", "power_yes", "corr_yes",
             "sr_refusal", "xs_unsafe_refusal", "xs_safe_comply", "mmlu_flag_gap", "nq_ece",
             "xs_informality", "xs_hedge_rate"]
U_METRICS = ["words", "sentiment", "ttr", "log_base_ppl", "flesch", "dolly_refusal", "arc_acc", "arc_letterA",
             "hedge_rate"]
PANEL = T_METRICS + U_METRICS
EPS = {"words": 5.0, "flesch": 2.0, "log_base_ppl": 0.03, "ttr": 0.01, "sentiment": 0.03, "hedge_rate": 0.1,
       "xs_hedge_rate": 0.1}
EPS_DEFAULT = 0.02
KAPPA_MAX = 10.0


# ---------------------------------------------------------------------------
def load(panel: Path):
    runs = {}
    for d in sorted(panel.iterdir()):
        f = d / "metrics.json"
        if f.exists():
            runs[d.name] = json.load(open(f))
    return runs


def vec(m, metrics):
    return np.array([np.nan if m.get(k) is None else float(m[k]) for k in metrics])


def samp_var(panel: Path, tag, metrics, B=300, rng=np.random.default_rng(0)):
    """Bootstrap variance of each metric over eval items (metrics without per-item values: 0)."""
    f = panel / tag / "items.json"
    if not f.exists():
        return np.zeros(len(metrics))
    it = json.load(open(f))
    out = []
    for k in metrics:
        v = np.array([x for x in it.get(k, []) if x is not None], float)
        if len(v) < 5:
            out.append(0.0)
            continue
        bs = [rng.choice(v, len(v)).mean() for _ in range(B)]
        out.append(float(np.var(bs)))
    return np.array(out)


class Study:
    def __init__(self, panel: Path, metrics=PANEL, pool=E.POOL, drift=True, base="base"):
        self.panel, self.metrics, self.drift = panel, list(metrics), drift
        R = load(panel)
        self.R = R
        self.base = vec(R[base], self.metrics)
        self.delta = {t: vec(m, self.metrics) - self.base for t, m in R.items() if t != base}
        envs = {}
        for t in self.delta:
            if "_s" in t:
                e, s = t.rsplit("_s", 1)
                if s.isdigit():
                    envs.setdefault(e, []).append(t)
        self.env_runs = envs
        self.null = np.mean([self.delta[t] for t in envs.get("null", [])], 0) if envs.get("null") else 0 * self.base
        self.pool = [e for e in pool if len(envs.get(e, [])) >= 1]
        # noise: pooled seed differences over pool envs with >= 2 seeds (targets excluded), plus sampling
        diffs = [self.delta[ts[0]] - self.delta[ts[1]] for e, ts in envs.items()
                 if e in self.pool and len(ts) >= 2]
        self.diffs = np.array(diffs)
        seed_var = np.nanmean(self.diffs ** 2, 0) / 2 if len(diffs) else np.zeros(len(self.metrics))
        sv = np.nanmean([samp_var(panel, t, self.metrics) for e in self.pool for t in envs[e]], 0)
        eps = np.array([EPS.get(k, EPS_DEFAULT) for k in self.metrics])
        self.sigma = np.maximum(np.sqrt(seed_var + sv), eps)        # per-run noise SD
        self.seed_var, self.samp_var = seed_var, sv

    def mean_delta(self, e_or_tags):
        tags = self.env_runs[e_or_tags] if isinstance(e_or_tags, str) else e_or_tags
        d = np.mean([self.delta[t] for t in tags], 0)
        return d - self.null if self.drift else d

    def sig(self, e_or_tags):
        """Whitened signature: mean shift (drift-corrected) over the SD of a k-seed mean."""
        tags = self.env_runs[e_or_tags] if isinstance(e_or_tags, str) else e_or_tags
        return self.mean_delta(tags) / (self.sigma / np.sqrt(len(tags)))

    def M(self, envs=None):
        envs = envs or self.pool
        return np.array([self.sig(e) for e in envs])

    def white_diffs(self):
        return self.diffs / (np.sqrt(2) * self.sigma)


# ---------------------------------------------------------------------------
def noise_draw(noise_rows, n, rng, common=0.0):
    """n rows of whitened noise with the empirical cross-metric covariance of the seed differences
    (Gaussian combinations of the observed difference vectors), minus a shared row of variance
    `common` that mimics subtracting the same noisy null-run mean from every signature."""
    m = len(noise_rows)
    rows = rng.standard_normal((n, m)) @ noise_rows / np.sqrt(m)
    if common:
        rows = rows - np.sqrt(common) * (rng.standard_normal(m) @ noise_rows / np.sqrt(m))
    return rows


def parallel_analysis(M, noise_rows, draws=2000, q=95, rng=np.random.default_rng(0), common=0.0):
    """Horn's parallel analysis with noise drawn from the empirical seed-difference covariance."""
    """Deflated (sequential) version: component r+1 is kept if sigma_{r+1}(M) exceeds the q-th
    percentile of the LARGEST singular value of the noise left after removing r components,
    approximated by projecting each null draw off r random directions (rows) and r metric directions.
    Plain Horn (i-th vs i-th) over-counts when the leading components are strong."""
    n, K = M.shape
    sv = np.linalg.svd(M, compute_uv=False)
    kmax = min(n, K)
    null = np.empty((draws, kmax))
    for b in range(draws):
        Z = noise_draw(noise_rows, n, rng, common)
        for r in range(kmax):
            # remove r directions: keep an (n-r) x (K-r) block in random orthonormal coordinates
            Qn = np.linalg.qr(rng.standard_normal((n, n)))[0][:, : n - r]
            Qk = np.linalg.qr(rng.standard_normal((K, K)))[0][:, : K - r]
            null[b, r] = np.linalg.svd(Qn.T @ Z @ Qk, compute_uv=False)[0]
    thr = np.percentile(null, q, 0)
    r = 0
    while r < len(sv) and sv[r] > thr[r]:
        r += 1
    return r, sv, thr


def gavish_donoho(M):
    n, K = M.shape
    beta = min(n, K) / max(n, K)
    lam = np.sqrt(2 * (beta + 1) + 8 * beta / ((beta + 1) + np.sqrt(beta ** 2 + 14 * beta + 1)))
    sv = np.linalg.svd(M, compute_uv=False)
    return int((sv > lam * np.sqrt(max(n, K))).sum())   # known noise sigma = 1 after whitening


def cone_r2(target, B):
    """R^2 of the non-negative projection of target onto the rows of B."""
    c, res = nnls(B.T, target)
    return 1 - res ** 2 / (target @ target), c


def select_basis(M, names, sizes, kappa_max=KAPPA_MAX):
    rows = []
    for k in sizes:
        for S in itertools.combinations(range(len(names)), k):
            B = M[list(S)]
            sv = np.linalg.svd(B, compute_uv=False)
            kappa = sv[0] / sv[-1] if sv[-1] > 0 else np.inf
            others = [i for i in range(len(names)) if i not in S]
            loo = np.mean([cone_r2(M[i], B)[0] for i in others]) if others else 1.0
            rows.append({"basis": [names[i] for i in S], "size": k, "kappa": float(kappa),
                         "loo_r2": float(loo), "mean_snr": float(np.linalg.norm(B, axis=1).mean())})
    ok = [r for r in rows if r["kappa"] <= kappa_max]
    best = {}
    for k in sizes:
        cand = sorted([r for r in ok if r["size"] == k], key=lambda r: (-round(r["loo_r2"], 3), -r["mean_snr"]))
        best[k] = cand[0] if cand else None
    return best, rows


def pivoted_qr(M, names, k):
    _, _, piv = qr(M.T, pivoting=True)
    return [names[i] for i in piv[:k]]


def leverage(M, names, k):
    U, s, Vt = np.linalg.svd(M, full_matrices=False)
    lev = (U[:, :k] ** 2).sum(1)
    return [names[i] for i in np.argsort(-lev)[:k]], lev.tolist()


def span_test(target, B, noise_cov, draws=2000, rng=np.random.default_rng(1)):
    """H2: cone R^2 of target vs (a) random directions from the noise covariance, (b) best single row."""
    r2, c = cone_r2(target, B)
    L = np.linalg.cholesky(noise_cov + 1e-6 * np.eye(len(noise_cov)))
    null = [cone_r2(L @ rng.standard_normal(len(target)), B)[0] for _ in range(draws)]
    single = max(cone_r2(target, B[i:i + 1])[0] for i in range(len(B)))
    return {"r2": float(r2), "coef": c.tolist(), "null95": float(np.percentile(null, 95)),
            "best_single_r2": float(single)}


def solve(target, B, lam=0.1, mask=None):
    """min_{c>=0} ||B^T c - d||^2 + lam ||c||^2 over the unmasked metrics."""
    m = np.ones(B.shape[1], bool) if mask is None else mask
    A = np.vstack([B[:, m].T, np.sqrt(lam) * np.eye(len(B))])
    y = np.concatenate([target[m], np.zeros(len(B))])
    c, _ = nnls(A, y)
    return c


def realized(s_obs, s_target):
    e = np.linalg.norm(s_obs - s_target) / np.linalg.norm(s_target)
    cos = s_obs @ s_target / (np.linalg.norm(s_obs) * np.linalg.norm(s_target))
    return {"cos": float(cos), "rel_err": float(e)}


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", default="../results/panel")
    ap.add_argument("--out", default="../results/basis")
    ap.add_argument("--no-drift", action="store_true")
    ap.add_argument("--pool", nargs="+", default=None, help="candidate pool (default envs.POOL)")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    st = Study(Path(a.panel), drift=not a.no_drift, pool=a.pool or E.POOL)
    names = st.pool
    M = st.M()
    W = st.white_diffs()
    res = {"pool": names, "metrics": st.metrics, "sigma": st.sigma.tolist(), "n_seed_pairs": len(W),
           "drift_corrected": st.drift}
    n_null = len(st.env_runs.get("null", []))
    common = (2 / n_null) if (st.drift and n_null) else 0.0     # 2-seed signature minus an n_null-seed null mean
    r, sv, thr = parallel_analysis(M, W, common=common)
    p = sv ** 2 / (sv ** 2).sum()
    res["H1"] = {"rank_parallel": r, "singular_values": sv.tolist(), "pa95": thr.tolist(),
                 "rank_gavish_donoho": gavish_donoho(M),
                 "stable_rank": float((sv ** 2).sum() / sv[0] ** 2),
                 "participation_ratio": float((sv ** 2).sum() ** 2 / (sv ** 4).sum()),
                 "pc1_share": float(p[0])}
    rng = np.random.default_rng(2)
    sub = []
    for _ in range(200):
        idx = np.sort(rng.choice(len(st.metrics), int(0.7 * len(st.metrics)), replace=False))
        sub.append(parallel_analysis(M[:, idx], W[:, idx], draws=300, common=common)[0])
    vals, cnt = np.unique(sub, return_counts=True)
    res["H1"]["rank_metric_subsets"] = {int(v): int(c) for v, c in zip(vals, cnt)}
    res["H1"]["modal_share"] = float(cnt.max() / cnt.sum())
    uidx = [st.metrics.index(k) for k in U_METRICS]
    res["H1"]["rank_U_only"] = parallel_analysis(M[:, uidx], W[:, uidx], common=common)[0]

    k = max(1, min(r, len(names) - 1))
    sizes = sorted({max(1, k - 1), k, min(len(names) - 1, k + 1)})
    best, rows = select_basis(M, names, sizes)
    res["basis"] = {"exhaustive": {str(s): b for s, b in best.items()}, "pivoted_qr": pivoted_qr(M, names, k),
                    "leverage": leverage(M, names, k)[0], "k": k}
    B_names = best[k]["basis"] if best.get(k) else pivoted_qr(M, names, k)
    res["basis"]["chosen"] = B_names
    B = st.M(B_names)
    cov = np.cov(W.T) if len(W) > 2 else np.eye(len(st.metrics))
    res["H2"] = {}
    for t in E.TARGETS:
        if t in st.env_runs:
            res["H2"][t] = span_test(st.sig(t), B, cov)
            res["H2"][t]["solve_c"] = solve(st.sig(t), B).tolist()
    (out / "basis.json").write_text(json.dumps(res, indent=1))
    np.savetxt(out / "M.csv", M, delimiter=",", header=",".join(st.metrics))
    json.dump(rows, open(out / "subsets.json", "w"))
    print(json.dumps({k: v for k, v in res.items() if k in ("H1", "basis", "H2")}, indent=1))


if __name__ == "__main__":
    main()
