"""H4 for two environment pairs side by side (full text width): brevity+hedging and brevity+informality.

Per pair, the three mixing operators in the order P (prompt mixing), R (raw reward summing), R-n (normalized
reward summing): bar = mean of the mixture seeds' norm ratios, dots = the seeds, dashed = predicted ratio
(1 for P and R-n; the omega prediction for R), shaded = pass band [0.8, 1.25], drawn only over P and R-n.

The observed ratio of a mixture run is ||s_obs|| / ||0.5 s_1 + 0.5 s_2||, computed as in analysis.h4 and
h4_pair.py: signatures from analysis.u / analysis.env_u on a Study with the safety pool's sigma, the same
finite mask, one ratio per run. Mixture runs are read from the panel directory as {P,R,Rn}_<tag>_s<k>
(checkpoint runs *_ck* are not used). An operator without runs gets its prediction only; a pair without any
mixture run gets a "runs pending" note. Nothing needs to change here when the runs arrive. Reads results/
only; writes the PDF (and, with --json, the plotted numbers).

    python src/fig_h4_pairs.py --out report/figures/fig_h4_pairs.pdf
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import analysis as A
import basis as Bm
import envs as E

ROOT = Path(__file__).resolve().parent.parent
# omega: base-model reward statistics written by omega.py; prediction: a committed prediction file whose
# omega_pred_ratio_R is plotted for R (when absent, the ratio is computed here from the omega statistics)
PAIRS = [
    {"envs": ("brevity", "hedging"), "tag": "brev_hedge", "title": "brevity + hedging",
     "omega": "results/pb/omega_base.json", "prediction": None},
    {"envs": ("brevity", "informality"), "tag": "brev_inf", "title": "brevity + informality",
     "omega": "results/pb/omega_brev_inf.json", "prediction": "results/pb/h4_brev_inf_prediction.json"},
]
HEIGHT = 1.5      # inches; the figure is FIG_W["fig_h4_pairs"] (the text width) wide


def pair_h4(st, e1, e2, tag, omega_stats=None):
    """Per-operator norm ratios of the mixture runs of one pair, and the omega prediction for R."""
    s1, s2 = A.env_u(st, e1), A.env_u(st, e2)
    out = {"runs": {}, "obs": {}, "omega_pred_ratio_R": None}
    if s1 is None or s2 is None:
        return out
    add = 0.5 * s1 + 0.5 * s2
    if omega_stats:
        d1, d2, c12 = omega_stats[f"sd_{e1}"], omega_stats[f"sd_{e2}"], omega_stats["cov"]
        den = np.sqrt(0.25 * d1 ** 2 + 0.25 * d2 ** 2 + 2 * 0.25 * c12)
        m0 = A.finite(add, s1, s2)
        out["omega_pred_ratio_R"] = float(np.linalg.norm((0.5 * d1 / den * s1 + 0.5 * d2 / den * s2)[m0])
                                          / np.linalg.norm(add[m0]))
    for op, _ in A.H4_OPS:
        seeds = sorted(st.env_runs.get(f"{op}_{tag}", []))      # <op>_<tag>_s<k>, final checkpoints only
        if not seeds:
            continue
        per = {}
        for t in seeds:
            s = A.u(st, [t])
            m = A.finite(s, add, s1, s2)
            per[t] = float(np.linalg.norm(s[m]) / np.linalg.norm(add[m]))
        out["runs"][op] = per
        out["obs"][op] = {"mean": float(np.mean(list(per.values()))), "seeds": list(per.values())}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", default=str(ROOT / "results/pb/panel"))
    ap.add_argument("--out", default=str(ROOT / "report/figures/fig_h4_pairs.pdf"))
    ap.add_argument("--json", default=None, help="optional: also write the plotted numbers here")
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update(A.STYLE)

    st = Bm.Study(Path(a.panel), pool=E.SAFETY_POOL)
    panels, report = [], {}
    for p in PAIRS:
        e1, e2 = p["envs"]
        of = ROOT / p["omega"]
        r = pair_h4(st, e1, e2, p["tag"], json.load(open(of)) if of.exists() else None)
        preds = {"P": 1.0, "Rn": 1.0}
        pred_R, src = r["omega_pred_ratio_R"], p["omega"]
        pf = ROOT / p["prediction"] if p["prediction"] else None
        if pf and pf.exists():
            committed = json.load(open(pf))["omega_pred_ratio_R"]
            if pred_R is not None and abs(pred_R - committed) > 1e-6:
                print(f"note: {p['tag']}: recomputed R prediction {pred_R:.6f} differs from {p['prediction']} "
                      f"({committed:.6f}); plotting the committed value")
            pred_R, src = committed, p["prediction"]
        if pred_R is not None:
            preds["R"] = pred_R
        missing = [lab for op, lab in A.H4_OPS if op not in r["obs"]]
        note = None if not missing else "runs pending" if len(missing) == len(A.H4_OPS) else "pending: " + ", ".join(missing)
        panels.append((p, r["obs"], preds, note))
        report[p["tag"]] = {"envs": [e1, e2], "runs": r["runs"], "seed_mean": {op: o["mean"] for op, o in r["obs"].items()},
                            "predictions": preds, "R_prediction_source": src, "pass_band": {op: list(A.H4_BAND) for op in A.H4_BAND_OPS},
                            "expected_runs": [f"{op}_{p['tag']}_s{k}" for op, _ in A.H4_OPS for k in (0, 1)],
                            "pending_operators": missing}

    fig, axes = A.new_figure(plt, A.FIG_W["fig_h4_pairs"], HEIGHT, ncols=len(panels), sharey=True)
    top = A.h4_top([(obs, preds) for _, obs, preds, _ in panels])
    legend = ([], [])
    for ax, (p, obs, preds, note) in zip(np.atleast_1d(axes), panels):
        h, l = A.draw_h4(ax, obs, preds, note=note, bar=0.5)
        if len(l) > len(legend[1]):
            legend = (h, l)
        ax.set_title(p["title"], loc="left", fontsize=A.FS_LABEL, pad=3)
        ax.set_ylim(0, top)
    np.atleast_1d(axes)[0].set_ylabel(A.H4_YLABEL, fontsize=A.FS_MATH)
    fig.legend(*legend, loc="outside right center", frameon=False, fontsize=A.FS_SMALL, handlelength=1.7,
               handletextpad=0.5, labelspacing=0.6, borderpad=0.0, borderaxespad=0.2)
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out); plt.close(fig)
    if a.json:
        Path(a.json).write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
