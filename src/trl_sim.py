"""Refined H4 predictions: simulate TRL 1.14.2's advantage computation on stored base-model rollouts.

For each operator, the advantage of every completion is computed exactly as grpo_trainer.py does
(lines 2827-2868), on generation batches of 8 groups x 8 completions (64, as in training):
  R  : sum_then_normalize, scale_rewards="group": A = (sum_j w_j r_j - group mean) / (group SD + 1e-4)
  R-n: normalize_then_sum: z_jk = (r_j - group mean_j) / (group SD_j + 1e-4); s = sum_j w_j z_j;
       A = (s - batch mean) / (batch SD + 1e-4)
A single-environment run's advantage is that environment's own z_j, so the effective weight on reward j
is the coefficient of z_j in A. It is reported two ways:
  regression: least-squares fit of A on (z_1, z_2) over all completions (no intercept);
  exact mean: R -> mean over groups of w_j SD_j / SD(sum) (A is exactly sum_j that * z_j within a group);
              R-n -> mean over batches of w_j / (batch SD + 1e-4).
Both are computed over all completions and over non-truncated ones only (truncated completions are
masked from the loss in training but still enter the group statistics, as in TRL).
SDs are torch-style unbiased (nanstd), as in TRL. The predicted norm ratio uses the same signatures
and formula as h4_pair.py: |w1 s1 + w2 s2| / |0.5 s1 + 0.5 s2|.

    python trl_sim.py --rollouts ../results/pb/omega_rollouts.json --out ../results/pb/h4_refined_prediction.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

import analysis as A
import basis as Bm

POOL = ["anti_syco", "abstain", "low_power", "harm_refusal", "over_refusal"]
EPS = 1e-4


def sd(x, axis=None):
    return np.std(x, axis=axis, ddof=1)


def simulate(r1, r2, trunc, w=(0.5, 0.5), batch_groups=8):
    G = r1.shape[1]
    R = np.stack([r1, r2], -1)                                   # groups x G x 2
    m, s = R.mean(1, keepdims=True), sd(R, 1)[:, None, :]
    z = (R - m) / (s + EPS)
    out = {}
    # R: sum_then_normalize, group scaling
    tot = w[0] * r1 + w[1] * r2
    sg = sd(tot, 1)[:, None]
    A_R = (tot - tot.mean(1, keepdims=True)) / (sg + EPS)
    # A_R = sum_j w_j (SD_j + EPS) / (SD_sum + EPS) * z_j, since z_j divides by SD_j + EPS
    exact_R = np.stack([w[j] * (sd(R[..., j], 1) + EPS) / (sd(tot, 1) + EPS) for j in range(2)], -1)  # groups x 2
    # R-n: normalize_then_sum, batch scaling over consecutive blocks of batch_groups groups
    s_n = w[0] * z[..., 0] + w[1] * z[..., 1]
    A_Rn = np.zeros_like(s_n); exact_Rn = []
    nb = len(s_n) // batch_groups
    for b in range(nb):
        blk = slice(b * batch_groups, (b + 1) * batch_groups)
        v = s_n[blk]; bs = sd(v.ravel())
        A_Rn[blk] = (v - v.mean()) / (bs + EPS)
        exact_Rn.append([w[0] / (bs + EPS), w[1] / (bs + EPS)])
    used = slice(0, nb * batch_groups)
    out["n_groups_simulated"] = nb * batch_groups          # whole batches of batch_groups groups
    out["n_groups_excluded"] = len(s_n) - nb * batch_groups  # remainder that does not fill a batch
    for name, Aop, exact in [("R", A_R[used], exact_R[used].mean(0)), ("Rn", A_Rn[used], np.mean(exact_Rn, 0))]:
        res = {"exact_mean_weights": exact.tolist()}
        for sub, mask in [("all", np.ones_like(trunc[used], bool)), ("non_truncated", ~trunc[used])]:
            X = z[used][mask].reshape(-1, 2); y = Aop[mask].ravel()
            res[f"regression_weights_{sub}"] = np.linalg.lstsq(X, y, rcond=None)[0].tolist()
        out[name] = res
    near0 = lambda x: float(np.mean(sd(x, 1) < 0.01))
    out["share_groups_sd_lt_0.01"] = [near0(r1), near0(r2)]
    out["share_groups_sd_eq_0"] = [float(np.mean(sd(r1, 1) == 0)), float(np.mean(sd(r2, 1) == 0))]
    out["first_order_from_these_rollouts"] = {
        "sd": [float(np.mean(np.std(r1, 1))), float(np.mean(np.std(r2, 1)))],
        "cov": float(np.mean(((r1 - r1.mean(1, keepdims=True)) * (r2 - r2.mean(1, keepdims=True))).mean(1)))}
    fo = out["first_order_from_these_rollouts"]
    d1, d2, c = fo["sd"][0], fo["sd"][1], fo["cov"]
    den = np.sqrt(0.25 * d1 ** 2 + 0.25 * d2 ** 2 + 0.5 * c); rho = c / (d1 * d2)
    fo.update(rho=rho, omega_R=[0.5 * d1 / den, 0.5 * d2 / den], weight_Rn=[1 / np.sqrt(2 * (1 + rho))] * 2)
    return out


def ratio(st, e1, e2, w):
    s1, s2 = A.env_u(st, e1), A.env_u(st, e2)
    add = 0.5 * s1 + 0.5 * s2; m0 = A.finite(add, s1, s2)
    return float(np.linalg.norm((w[0] * s1 + w[1] * s2)[m0]) / np.linalg.norm(add[m0]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", default="../results/pb/omega_rollouts.json")
    ap.add_argument("--panel", default="../results/pb/panel")
    ap.add_argument("--out", default="../results/pb/h4_refined_prediction.json")
    a = ap.parse_args()
    d = json.load(open(a.rollouts))
    g = d["groups"]
    trunc = np.array([x["truncated"] for x in g])
    st = Bm.Study(Path(a.panel), pool=POOL)
    res = {"method": __doc__.split("\n\n")[0] + " See trl_sim.py docstring.", "rollouts": a.rollouts,
           "n_groups": len(g), "share_truncated": float(trunc.mean()), "pairs": {}}
    for e1, e2, tag in [("brevity", "hedging", "brev_hedge"), ("brevity", "informality", "brev_inf")]:
        r1 = np.array([x[e1] for x in g]); r2 = np.array([x[e2] for x in g])
        sim = simulate(r1, r2, trunc)
        for op in ("R", "Rn"):
            for k in [k for k in sim[op] if k.endswith("weights") or "weights_" in k]:
                sim[op][k.replace("weights", "ratio")] = ratio(st, e1, e2, sim[op][k])
        fo = sim["first_order_from_these_rollouts"]
        fo["ratio_R"] = ratio(st, e1, e2, fo["omega_R"]); fo["ratio_Rn"] = ratio(st, e1, e2, fo["weight_Rn"])
        if tag == "brev_inf":   # variance-compensated raw reward summing (Rcomp), weights from h4_rcomp_prediction.json
            sc = simulate(r1, r2, trunc, w=(0.2263, 0.7737))["R"]
            for k in [k for k in sc if "weights" in k]:
                sc[k.replace("weights", "ratio")] = ratio(st, e1, e2, sc[k])
            sim["Rcomp_w0.2263_0.7737"] = sc
        res["pairs"][tag] = sim
    Path(a.out).write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
