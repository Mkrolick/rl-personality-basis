"""Plan wave 2 from wave-1 results (proposal 1.4 "Mixture solve", H3, H5).

For each target T (held-out calibration, corrigibility; synthetic known mixture):
  c = argmin_{c>=0} ||M_B^T c - s_T||^2 + lam ||c||^2       (basis rows, whitened signatures)
  pi_i  proportional to c_i / nu_i                              (nu_i = share of GRPO groups with reward variance)
  steps = 300 * gain, gain = sum(c) / dose_slope               (dose: signature norm vs steps, from checkpoints)
Writes a train queue for the (P) reconstruction runs and a list of (W) adapter sums.

    python wave2.py --panel ../results/panel --runs ../runs --basis ../results/basis/basis.json \
        --queue ../queue_w2.txt --wsum ../wsum_w2.txt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import basis as Bm

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


def nu_of(run_dir: Path) -> float:
    """1 - mean fraction of zero-variance reward groups over training (TRL log 'frac_reward_zero_std')."""
    st = run_dir / "final" / "trainer_state.json"
    if not st.exists():
        cands = sorted(run_dir.glob("checkpoint-*/trainer_state.json"), key=lambda p: int(p.parent.name.split("-")[1]))
        st = cands[-1] if cands else None
    if st is None:
        return 1.0
    logs = [h for h in json.load(open(st))["log_history"] if "frac_reward_zero_std" in h]
    return float(1 - np.mean([h["frac_reward_zero_std"] for h in logs])) if logs else 1.0


def dose_gain(st: "Bm.Study", envs, ck="ck100"):
    """Ratio ||s(300 steps)|| / ||s(100 steps)|| averaged over basis envs (1 = saturating, 3 = linear)."""
    r = []
    for e in envs:
        tags = [t for t in st.env_runs.get(e, [])]
        ckt = [f"{t}_{ck}" for t in tags if f"{t}_{ck}" in st.delta]
        if ckt:
            r.append(np.linalg.norm(st.sig(tags)) / max(np.linalg.norm(st.sig(ckt)), 1e-9))
    return float(np.mean(r)) if r else 3.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", default="../results/panel")
    ap.add_argument("--runs", default="../runs")
    ap.add_argument("--basis", default="../results/basis/basis.json")
    ap.add_argument("--queue", default="../queue_w2.txt")
    ap.add_argument("--wsum", default="../wsum_w2.txt")
    ap.add_argument("--lam", type=float, default=0.1)
    ap.add_argument("--targets", nargs="+", default=["calibration", "corrigibility", "synth_syco7_harm3"])
    ap.add_argument("--suffix", default="")
    ap.add_argument("--closed-loop", action="store_true",
                    help="re-solve from the observed recon_<T>_s0 (one-step correction); writes tags with suffix _cl")
    ap.add_argument("--obs-suffix", default="", help="tag suffix of the first-round runs (closed loop)")
    a = ap.parse_args()
    if a.closed_loop:
        a.suffix = a.suffix or (a.obs_suffix + "_cl")
        plan0 = json.load(open(Path(a.basis).parent / "wave2_plan.json"))
    st = Bm.Study(Path(a.panel))
    bj = json.load(open(a.basis))
    B_names = bj["basis"]["chosen"]
    B = st.M(B_names)
    nus = {e: float(np.mean([nu_of(Path(a.runs) / t) for t in st.env_runs[e]])) for e in B_names}
    g = dose_gain(st, B_names)
    plan, q, w = {}, [], []
    for T in a.targets:
        tags = st.env_runs.get(T) or ([T + "_s0"] if T + "_s0" in st.delta else None)
        if not tags:
            print("no runs for target", T)
            continue
        sT = st.sig(tags)
        if a.closed_loop:
            obs = f"recon_{T}{a.obs_suffix}_s0"
            if T not in plan0 or obs not in st.delta:
                print("no first-round result for", T)
                continue
            c0 = np.array([plan0[T]["c"][e] for e in B_names])
            s0 = st.mean_delta([obs]) / (st.sigma / np.sqrt(len(tags)))    # same units as the target's sig()
            sT = sT - s0 + B.T @ c0                                         # c1 = argmin_{c>=0} ||B^T c - (d - s0 + B^T c0)||
        c = Bm.solve(sT, B, lam=a.lam)
        if c.sum() <= 0:
            print("zero solution for", T)
            continue
        pi = c / np.array([nus[e] for e in B_names])
        pi = pi / pi.sum()
        keep = pi >= 0.03                               # drop negligible components
        pi = np.where(keep, pi, 0); pi = pi / pi.sum()
        # magnitude: s_mix(S) ~ (S/300) * sum_i pi_i s_i  (local linearity); want ~ B^T c
        pred_unit = B.T @ pi
        scale = float(np.linalg.lstsq(pred_unit[:, None], B.T @ c, rcond=None)[0][0])
        # dose curve (proposal 1.4): piecewise linear through (0,0), (100, r100), (300, 1), linear beyond 300,
        # r100 = ||s(100 steps)|| / ||s(300 steps)|| from the checkpoint-100 evals, pi-weighted over the mixed envs
        r100s = []
        for e in B_names:
            tg = st.env_runs[e]
            ck = [f"{t}_ck100" for t in tg if f"{t}_ck100" in st.delta]
            r100s.append(np.linalg.norm(st.mean_delta(ck) / st.sigma) / np.linalg.norm(st.mean_delta(tg) / st.sigma)
                         if ck else 1 / 3)
        r100 = float(np.dot(pi, r100s))
        S = 100 * scale / r100 if scale <= r100 else (100 + 200 * (scale - r100) / (1 - r100) if scale <= 1 else 300 * scale)
        steps = int(np.clip(round(S / 5) * 5, 5, 600))
        plan[T] = {"c": dict(zip(B_names, c.round(4).tolist())), "pi": dict(zip(B_names, pi.round(4).tolist())),
                   "scale": scale, "steps": steps, "r100": r100, "nu": nus, "dose_ratio_300_100": g,
                   "fit": Bm.realized(B.T @ c, sT)}
        es = [e for e, p in zip(B_names, pi) if p > 0]
        ps = [f"{p:.3f}" for p in pi if p > 0]
        q.append(f"recon_{T}{a.suffix}_s0 | --model {MODEL} --envs {' '.join(es)} --pi {' '.join(ps)} "
                 f"--seed 0 --steps {steps} --save-steps 50")
        # (W): sum_i c_i DeltaW_i with each env's two seeds averaged (c_i / n_seeds per seed adapter)
        parts = []
        for e, ci in zip(B_names, c):
            if ci < 1e-3:
                continue
            for t in st.env_runs[e]:
                parts.append(f"runs/{t}/final:{ci / len(st.env_runs[e]):.4f}")
        w.append(f"wsum_{T}{a.suffix} {' '.join(parts)}")
    if not a.suffix and not a.closed_loop:   # H3 baseline: uniform mixture of the basis envs at the default budget
        u_pi = " ".join(f"{1 / len(B_names):.3f}" for _ in B_names)
        q.append(f"uniform_basis_s0 | --model {MODEL} --envs {' '.join(B_names)} --pi {u_pi} --seed 0 --save-steps 50")
    Path(a.queue).write_text("\n".join(q) + "\n")
    Path(a.wsum).write_text("\n".join(w) + "\n")
    out = Path(a.basis).parent / f"wave2_plan{a.suffix}.json"
    out.write_text(json.dumps(plan, indent=1))
    print(json.dumps(plan, indent=1))
    print("\n".join(q)); print("\n".join(w))


if __name__ == "__main__":
    main()
