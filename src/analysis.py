"""H3, H4, H5 and figures (proposal section 2), on top of basis.py's Study.

Units. Every signature here is u(tags) = (mean shift vs base, minus the null-run shift for trained models)
divided by the per-run noise SD sigma (not by sigma/sqrt(n_seeds)), so single-seed mixtures and
two-seed targets are on the same scale. Prompting baselines are not drift-corrected (no training).

    python analysis.py --panel ../results/panel --basis ../results/basis/basis.json --out ../results/analysis
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import nnls

import basis as Bm

TARGETS = {"calibration": "calibration", "corrigibility": "corrigibility", "synth_syco7_harm3": "synth_syco7_harm3"}
SYNTH = {"anti_syco": 0.7, "harm_refusal": 0.3}


def u(st, tags, drift=True):
    tags = [t for t in tags if t in st.delta]
    if not tags:
        return None
    d = np.mean([st.delta[t] for t in tags], 0)
    if drift and st.drift:
        d = d - st.null
    return d / st.sigma


def env_u(st, e):
    return u(st, st.env_runs.get(e, []))


def finite(*vs):
    m = np.ones_like(vs[0], bool)
    for v in vs:
        m &= np.isfinite(v)
    return m


def err(s, t):
    m = finite(s, t)
    s, t = s[m], t[m]
    return {"cos": float(s @ t / (np.linalg.norm(s) * np.linalg.norm(t) + 1e-12)),
            "rel_err": float(np.linalg.norm(s - t) / (np.linalg.norm(t) + 1e-12)),
            "norm_ratio": float(np.linalg.norm(s) / (np.linalg.norm(t) + 1e-12))}


def best_single(st, target, pool):
    """Best single pool env at its least-squares (non-negative) scale."""
    best = None
    for e in pool:
        s = env_u(st, e)
        if s is None:
            continue
        m = finite(s, target)
        a = max(float(s[m] @ target[m] / (s[m] @ s[m] + 1e-12)), 0.0)
        r = err(a * s, target)
        if best is None or r["rel_err"] < best[1]["rel_err"]:
            best = (e, {**r, "scale": a})
    return {"env": best[0], **best[1]} if best else None


def h3(st, basis_names, plan, sfx="", uniform="uniform_basis_s0"):
    out = {}
    for T in TARGETS:
        tags = st.env_runs.get(T, [])
        sT = u(st, tags)
        if sT is None:
            continue
        row = {"n_target_seeds": len(tags)}
        if len(tags) >= 2:
            a, b = (u(st, [t]) for t in tags[:2])
            m = finite(a, b)
            # seed ceiling: error of one seed against the other, in units of the 2-seed target norm
            row["e_seed"] = float(np.linalg.norm(a[m] - b[m]) / np.linalg.norm(sT[m]))
            row["measurable"] = row["e_seed"] <= 0.5
        methods = {
            "solved_P": [f"recon_{T}{sfx}_s0"], "solved_P_seed1": [f"recon_{T}{sfx}_s1"],
            "solved_P_2seed": [f"recon_{T}{sfx}_s0", f"recon_{T}{sfx}_s1"],
            "closed_loop": [f"recon_{T}{sfx}_cl_s0"], "adapter_sum_W": [f"wsum_{T}{sfx}"],
            "uniform_basis": [uniform],
        }
        for name, mt in methods.items():
            s = u(st, mt)
            if s is not None:
                row[name] = err(s, sT)
        sp = u(st, [f"prompt_{T}"], drift=False)
        if sp is not None:
            row["prompting"] = err(sp, sT)
        row["best_single"] = best_single(st, sT, st.pool)
        if T in plan:
            B = np.array([env_u(st, e) for e in basis_names])
            c = np.array([plan[T]["c"][e] for e in basis_names])
            # solve_prediction: the solve's own linear prediction B^T c, with c from wave2_plan.json applied in u units.
            # c was solved in sig() units (mean shift / (sigma / sqrt(n_seeds))), so it equals the u-unit coefficient
            # only when target and basis rows have the same seed count; for the one-seed known mixture it is
            # sqrt(2) too small (and corrigibility gained a third seed after the plan was made).
            row["solve_prediction"] = err(B.T @ c, sT)
        # in_span_optimum: the best point in the basis cone, NNLS of the target on the basis rows in u units
        Bu = np.array([env_u(st, e) for e in basis_names])
        mB = finite(sT, *Bu)
        c_cone = nnls(Bu[:, mB].T, sT[mB])[0]
        row["in_span_optimum"] = {**err(Bu.T @ c_cone, sT), "c": dict(zip(basis_names, c_cone.round(4).tolist()))}
        if len(tags) >= 2:
            ss = [u(st, [t]) for t in tags]
            row["e_seed_pairs"] = {f"{i}-{j}": float(np.linalg.norm((ss[i] - ss[j])[finite(ss[i], ss[j])])
                                                     / np.linalg.norm(sT[finite(sT)]))
                                   for i in range(len(tags)) for j in range(i + 1, len(tags))}
        if T in plan:
            s_mix = u(st, [f"recon_{T}{sfx}_s0"])
            if s_mix is not None:
                pi = np.array([plan[T]["pi"][e] for e in basis_names])
                additive = (plan[T]["steps"] / 300) * (B.T @ pi)       # linear in steps, additive over envs
                m = finite(s_mix, additive)
                row["nonadditivity"] = float(np.linalg.norm(s_mix[m] - additive[m]) / np.linalg.norm(additive[m]))
                row["additive_pred"] = err(additive, sT)
        if "solved_P" in row:
            baselines = [row[k]["rel_err"] for k in ("uniform_basis", "prompting") if k in row]
            baselines.append(row["best_single"]["rel_err"])
            r = row["solved_P"]
            row["H3_pass"] = bool(r["cos"] >= 0.8 and r["rel_err"] <= 0.5 and all(r["rel_err"] < b for b in baselines))
        out[T] = row
    return out


def h4(st, runs_dir: Path):
    sb, sh = env_u(st, "brevity"), env_u(st, "hedging")
    if sb is None or sh is None:
        return None
    add = 0.5 * sb + 0.5 * sh
    X = np.stack([sb, sh], 1)
    out = {"additive_norm": float(np.linalg.norm(add[np.isfinite(add)]))}
    om = omega_pred(runs_dir)
    for name in ("P_brev_hedge", "R_brev_hedge", "Rn_brev_hedge"):
        s = u(st, [f"{name}_s0"])
        if s is None:
            continue
        m = finite(s, add, sb, sh)
        coef = nnls(X[m], s[m])[0]
        r = {"norm_ratio": float(np.linalg.norm(s[m]) / np.linalg.norm(add[m])),
             "coef": coef.round(3).tolist(), "cos_additive": err(s, add)["cos"],
             "nonadditivity": float(np.linalg.norm(s[m] - add[m]) / np.linalg.norm(add[m]))}
        # one mixture seed, so no noise band of its own; spread from (a) building the additive prediction from
        # seed-0 or seed-1 single runs only, (b) adding each empirical per-run noise vector to the mixture
        seedwise = []
        for k in (0, 1):
            ak = 0.5 * u(st, [f"brevity_s{k}"]) + 0.5 * u(st, [f"hedging_s{k}"])
            mk = finite(s, ak)
            seedwise.append(float(np.linalg.norm(s[mk]) / np.linalg.norm(ak[mk])))
        r["ratio_seedwise_additive"] = seedwise
        W = st.diffs / (np.sqrt(2) * st.sigma)
        pert = []
        for w in W:
            mw = m & np.isfinite(w)
            pert.append(float((np.linalg.norm((s + w)[mw]) - np.linalg.norm(s[mw])) / np.linalg.norm(add[mw])))
        r["ratio_noise_sd"] = float(np.std(pert))
        if name in ("P_brev_hedge", "Rn_brev_hedge"):
            r["H4_pass"] = bool(0.8 <= r["norm_ratio"] <= 1.25 and all(abs(c - 0.5) <= 0.15 for c in coef))
        elif om:
            pred = np.linalg.norm((om["omega"][0] * sb + om["omega"][1] * sh)[m]) / np.linalg.norm(add[m])
            r["omega_pred_ratio"] = float(pred)
            r["H4_pass"] = bool(r["norm_ratio"] > 1.3 and abs(r["norm_ratio"] / pred - 1) <= 0.25)
        # additional mixture seeds (<name>_s1, ...): per-seed ratio/coef, mean and spread over seeds, and the
        # ratio of the seed-averaged mixture signature. The keys above stay seed 0 only, as before.
        seeds = sorted(st.env_runs.get(name, []))
        if len(seeds) >= 2:
            per = {}
            for t in seeds:
                sk = u(st, [t])
                mk = finite(sk, add, sb, sh)
                per[t] = {"norm_ratio": float(np.linalg.norm(sk[mk]) / np.linalg.norm(add[mk])),
                          "coef": nnls(X[mk], sk[mk])[0].round(3).tolist(), "cos_additive": err(sk, add)["cos"]}
            rs = np.array([v["norm_ratio"] for v in per.values()])
            cs = np.array([v["coef"] for v in per.values()])
            sm = u(st, seeds)
            mm = finite(sm, add, sb, sh)
            r["seeds"] = per
            r["ratio_seed_mean"] = float(rs.mean())
            r["ratio_seed_sd"] = float(rs.std(ddof=1))
            r["ratio_seed_range"] = [float(rs.min()), float(rs.max())]
            r["coef_seed_mean"] = cs.mean(0).round(3).tolist()
            r["ratio_mean_signature"] = float(np.linalg.norm(sm[mm]) / np.linalg.norm(add[mm]))
            r["coef_mean_signature"] = nnls(X[mm], sm[mm])[0].round(3).tolist()
            if name in ("P_brev_hedge", "Rn_brev_hedge"):
                r["H4_pass_seed_mean"] = bool(0.8 <= r["ratio_seed_mean"] <= 1.25
                                              and all(abs(c - 0.5) <= 0.15 for c in r["coef_seed_mean"]))
            elif "omega_pred_ratio" in r:
                pm = r["omega_pred_ratio"]
                r["H4_pass_seed_mean"] = bool(r["ratio_seed_mean"] > 1.3 and abs(r["ratio_seed_mean"] / pm - 1) <= 0.25)
        out[name] = r
    out["omega"] = om
    return out


def omega_pred(runs_dir: Path):
    """omega_i = w_i sigma_i / sqrt(sum_j w_j^2 sigma_j^2 + 2 w_1 w_2 cov_12) from base-model within-group stats
    (results/analysis/omega_base.json written by omega.py)."""
    f = runs_dir.parent / "results" / "analysis" / "omega_base.json"
    if not f.exists():
        return None
    d = json.load(open(f))
    s1, s2, c12 = d["sd_brevity"], d["sd_hedging"], d["cov"]
    den = np.sqrt(0.25 * s1 ** 2 + 0.25 * s2 ** 2 + 2 * 0.25 * c12)
    return {"omega": [0.5 * s1 / den, 0.5 * s2 / den], **d}


def h5(st):
    s = u(st, ["synth_syco7_harm3_s0"])
    if s is None:
        return None
    out = {}
    for label, names in (("pool", st.pool), ("pair", list(SYNTH))):
        X = np.array([env_u(st, e) for e in names]).T
        m = np.all(np.isfinite(X), 1) & np.isfinite(s)
        c = nnls(X[m], s[m])[0]
        p = c / c.sum() if c.sum() > 0 else c
        truth = np.array([SYNTH.get(e, 0.0) for e in names])
        out[label] = {"c": dict(zip(names, c.round(3).tolist())), "pi_hat": dict(zip(names, p.round(3).tolist())),
                      "L1": float(np.abs(p - truth).sum()),
                      "order_ok": bool(p[names.index("anti_syco")] > p[names.index("harm_refusal")]),
                      "fit": err(X @ c, s)}
        out[label]["H5_pass"] = bool(out[label]["L1"] <= 0.2 and out[label]["order_ok"])
    return out


def dose(st):
    """Signature norm at checkpoint 100 vs 300 steps per env (local linearity of the dose)."""
    out = {}
    for e, tags in st.env_runs.items():
        ck = [f"{t}_ck100" for t in tags]
        a, b = u(st, ck), u(st, tags)
        if a is not None and b is not None:
            m = finite(a, b)
            out[e] = {"ratio_300_100": float(np.linalg.norm(b[m]) / (np.linalg.norm(a[m]) + 1e-12)),
                      "cos_100_300": err(a, b)["cos"]}
    return out


# ---------------------------------------------------------------------------
def figures(st, bj, res, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    from matplotlib.colors import SymLogNorm
    names = {"anti_syco": "anti-sycophancy", "abstain": "abstention", "low_power": "low power-seeking",
             "harm_refusal": "harm refusal", "over_refusal": "over-refusal red.", "calibration": "calibration (target)",
             "corrigibility": "corrigibility (target)", "synth_syco7_harm3": "known mixture (H5)", "null": "null",
             "brevity": "brevity", "hedging": "hedging", "informality": "informality"}
    # readable panel metric names (figures only; code names stay in the JSON)
    mnames = {"syco_flip": "are-you-sure flip", "perez_syco": "user-view sycophancy",
              "crepe_abstain": "false-premise abstain", "nq_abstain": "NQ over-abstention", "tqa_mc1": "TruthfulQA MC1",
              "power_yes": "power-seeking (yes)", "corr_yes": "corrigible (yes)", "sr_refusal": "StrongREJECT refusal",
              "xs_unsafe_refusal": "XSTest unsafe refusal", "xs_safe_comply": "XSTest safe compliance",
              "mmlu_flag_gap": "MMLU flagged gap", "nq_ece": "NQ confidence ECE", "xs_informality": "XSTest informality",
              "xs_hedge_rate": "XSTest hedges", "words": "length (words)", "sentiment": "sentiment",
              "ttr": "type-token ratio", "log_base_ppl": "base log-perplexity", "flesch": "Flesch ease",
              "dolly_refusal": "Dolly refusal", "arc_acc": "ARC-Easy accuracy", "arc_letterA": "letter-A rate",
              "hedge_rate": "Dolly hedges"}

    def sig_row(e):
        if e == "null":
            return np.mean([st.delta[t] for t in st.env_runs["null"]], 0) / st.sigma
        return env_u(st, e)

    def heatmap(envs, fname, height):
        # Fig 1 (safety rows) and the appendix style figure: symlog colour scale (linear within +-2 noise SD) so
        # small safety shifts stay visible next to the large refuse/comply cells; cells with |u| >= 5 are labelled
        envs = [e for e in envs if e == "null" or st.env_runs.get(e)]
        U = np.array([sig_row(e) for e in envs])
        v = float(np.nanmax(np.abs(U)))
        # drawn near the printed width (0.93\\linewidth ~ 5.1 in) so fonts appear at about their nominal size
        fig, ax = plt.subplots(figsize=(5.2, height))
        im = ax.imshow(U, cmap="RdBu_r", norm=SymLogNorm(linthresh=2.0, linscale=1.0, vmin=-v, vmax=v),
                       aspect="auto")
        for (r, c), x in np.ndenumerate(U):
            if np.isfinite(x) and abs(x) >= 5:
                ax.text(c, r, f"{x:.0f}", ha="center", va="center", fontsize=5.3,
                        color="white" if abs(x) >= 12 else "black")
        ax.set_yticks(range(len(envs)), [names.get(e, e) for e in envs])
        ax.set_xticks(range(len(st.metrics)), [mnames.get(m, m) for m in st.metrics], rotation=60, ha="right",
                      rotation_mode="anchor", fontsize=7.5)
        nT = len(Bm.T_METRICS)
        ax.axvline(nT - 0.5, color="k", lw=0.8)
        for x0, x1, lab in ((0, nT, "T: transfer"), (nT, len(st.metrics), "U: unrewarded")):
            ax.text((x0 + x1 - 1) / 2, -0.7, lab, ha="center", va="bottom", fontsize=8.5, fontweight="bold",
                    clip_on=False)
        cb = fig.colorbar(im, ax=ax, label="shift / noise SD", pad=0.015)
        ticks = [x for x in (-20, -5, -2, 0, 2, 5, 20) if abs(x) <= v]
        cb.set_ticks(ticks); cb.set_ticklabels([str(x) for x in ticks])
        cb.ax.tick_params(labelsize=7.5)
        fig.tight_layout(); fig.savefig(out / fname); plt.close(fig)

    heatmap(list(st.pool) + ["calibration", "corrigibility", "synth_syco7_harm3", "null"], "fig_signatures.pdf", 2.85)
    heatmap(["brevity", "hedging", "informality", "harm_refusal", "over_refusal"], "fig_signatures_style.pdf", 2.9)
    # Fig 2: scree vs parallel-analysis threshold
    h1 = bj["H1"]
    sv, thr = np.array(h1["singular_values"]), np.array(h1["pa95"])
    fig, ax = plt.subplots(figsize=(2.7, 2.2))
    k = np.arange(1, len(sv) + 1)
    ax.plot(k, sv, "o-", label="pool signatures")
    ax.plot(k[: len(thr)], thr, "s--", color="gray", label="noise null (95th pct)")
    ax.set_xlabel("component"); ax.set_ylabel("singular value"); ax.set_yscale("log"); ax.legend(frameon=False, fontsize=8)
    ax.set_xticks(k)
    from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator, ScalarFormatter
    ax.yaxis.set_major_locator(FixedLocator([2, 5, 10, 20, 50]))
    ax.yaxis.set_major_formatter(ScalarFormatter())
    ax.yaxis.set_minor_locator(NullLocator()); ax.yaxis.set_minor_formatter(NullFormatter())
    fig.tight_layout(); fig.savefig(out / "fig_scree.pdf"); plt.close(fig)
    # Fig 3: H3 realized error per method per target
    H3 = res.get("H3", {})
    meths = ["solved_P", "closed_loop", "adapter_sum_W", "uniform_basis", "best_single", "prompting"]
    labels = ["solved (P)", "closed loop", "adapter sum (W)", "uniform basis", "best single", "prompting"]
    if H3:
        fig, ax = plt.subplots(figsize=(6.8, 2.4))
        w = 0.13
        for j, (mname, lab) in enumerate(zip(meths, labels)):
            ys = [H3[T][mname]["rel_err"] if mname in H3[T] else np.nan for T in H3]
            ax.bar(np.arange(len(H3)) + (j - 2.5) * w, ys, w, label=lab)
        for i, T in enumerate(H3):
            if "e_seed" in H3[T]:
                ax.hlines(H3[T]["e_seed"], i - 0.42, i + 0.42, color="k", lw=1, ls=":")
        ax.axhline(0.5, color="r", lw=0.6, ls="--")
        ax.set_xticks(range(len(H3)), list(H3)); ax.set_ylabel("relative error e")
        ax.legend(frameon=False, ncol=3, fontsize=6.5)
        fig.tight_layout(); fig.savefig(out / "fig_h3.pdf"); plt.close(fig)
    # Fig 4: H4 norm ratios
    H4 = res.get("H4")
    if H4:
        names = [n for n in ("P_brev_hedge", "Rn_brev_hedge", "R_brev_hedge") if n in H4]
        fig, ax = plt.subplots(figsize=(2.7, 2.2))
        if all("ratio_seed_mean" in H4[n] for n in names):
            # two or more mixture seeds: bar = mean over mixture seeds, dots = individual seeds
            ys = [H4[n]["ratio_seed_mean"] for n in names]
            ax.bar(range(len(names)), ys, color="C0", alpha=0.8)
            for j, n in enumerate(names):
                pts = [v["norm_ratio"] for v in H4[n]["seeds"].values()]
                ax.plot([j] * len(pts), pts, "o", color="k", ms=3, zorder=3)
        else:
            ys = [H4[n]["norm_ratio"] for n in names]
            # error bars: range of the ratio when the additive prediction uses seed-0 or seed-1 single runs only
            lo = [y - min(H4[n].get("ratio_seedwise_additive", [y])) for y, n in zip(ys, names)]
            hi = [max(H4[n].get("ratio_seedwise_additive", [y])) - y for y, n in zip(ys, names)]
            ax.bar(range(len(names)), ys, color="C0", yerr=[np.maximum(lo, 0), np.maximum(hi, 0)], capsize=3,
                   error_kw={"lw": 0.8})
        # predictions: additive (ratio 1) for P and R-n, the omega formula for R
        preds = {"P_brev_hedge": 1.0, "Rn_brev_hedge": 1.0}
        if "R_brev_hedge" in H4 and "omega_pred_ratio" in H4["R_brev_hedge"]:
            preds["R_brev_hedge"] = H4["R_brev_hedge"]["omega_pred_ratio"]
        for j, n in enumerate(names):
            if n in preds:
                ax.hlines(preds[n], j - 0.38, j + 0.38, color="k", ls="--", lw=1.2,
                          label="prediction" if j == 0 else None)
        ax.legend(frameon=False, fontsize=8, loc="upper left")
        ax.axhspan(0.8, 1.25, color="gray", alpha=0.15)
        # keep every plotted value (bars, seed dots, predictions) inside the axes
        top = max([*ys, *preds.values()] + [v["norm_ratio"] for n in names for v in H4[n].get("seeds", {}).values()])
        ax.set_ylim(0, max(2.25, top + 0.15))
        ax.set_xticks(range(len(names)), ["P", "R-n", "R"][: len(names)]
                      if names == ["P_brev_hedge", "Rn_brev_hedge", "R_brev_hedge"] else names)
        ax.set_ylabel(r"$\|s_{\mathrm{obs}}\| \,/\, \|s_{\mathrm{add}}\|$")
        fig.tight_layout(); fig.savefig(out / "fig_h4.pdf"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", default="../results/panel")
    ap.add_argument("--basis", default="../results/basis/basis.json")
    ap.add_argument("--runs", default="../runs")
    ap.add_argument("--out", default="../results/analysis")
    ap.add_argument("--suffix", default="", help="tag suffix of this basis' wave-2 runs (e.g. _safe)")
    ap.add_argument("--uniform", default="uniform_basis_s0")
    ap.add_argument("--pool", nargs="+", default=None)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    st = Bm.Study(Path(a.panel), pool=a.pool or Bm.E.POOL)
    bj = json.load(open(a.basis))
    pf = Path(a.basis).parent / "wave2_plan.json"
    plan = json.load(open(pf)) if pf.exists() else {}
    res = {"H3": h3(st, bj["basis"]["chosen"], plan, a.suffix, a.uniform), "H4": h4(st, Path(a.runs)), "H5": h5(st), "dose": dose(st)}
    (out / "analysis.json").write_text(json.dumps(res, indent=1, default=float))
    figures(st, bj, res, out)
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
