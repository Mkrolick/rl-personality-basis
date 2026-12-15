"""Learning-speed test of the omega account (H4).

If reward j enters a mixture with effective weight omega_j, then to first order its own training-reward
curve inside the mixture is its single-environment curve with the step axis scaled by omega_j:
    r_j_mix(t) = r_j_single(omega_j * t).
Curves come from trainer_state.json log_history (logged every 5 steps; rewards/<name>/mean is the batch mean
of reward function <name>, logged separately for R and R-n; P logs one mixed reward, so P is not testable).
Each curve is smoothed with a 15-step (3-point) moving average; single curves are the seed mean, linearly
interpolated in steps (flat after step 300, flat at the step-5 value before step 5).

  predict: python omega_speed.py predict --pair brevity informality --omega R=0.933,0.273 Rn=0.672,0.672 --out ...
  fit:     python omega_speed.py fit --pair brevity hedging --mix R=dir0,dir1 Rn=dir0,dir1 --out ...
"""
import argparse
import json
from pathlib import Path

import numpy as np

RUNS = [Path.home() / "nlp-box/pb/runs", Path.home() / "nlp-box/h4s1/box1/runs"]
GRID = np.round(np.arange(0.02, 1.501, 0.005), 4)


def curve(run_dir, name):
    """run_dir: a run directory with checkpoint-300/trainer_state.json, or a training stdout log (*.log), whose
    printed log dicts (every 5 steps, in order) carry the same rewards/<name>/mean values."""
    p = Path(run_dir)
    if p.suffix == ".log":
        import re
        y = np.array([float(v) for v in re.findall(rf"'rewards/{name}/mean': '?([0-9.eE+-]+)", p.read_text())])
        t = 5.0 * np.arange(1, len(y) + 1)
    else:
        h = [x for x in json.load(open(p / "checkpoint-300" / "trainer_state.json"))["log_history"] if f"rewards/{name}/mean" in x]
        t = np.array([x["step"] for x in h], float)
        y = np.array([x[f"rewards/{name}/mean"] for x in h], float)
    ys = np.convolve(np.pad(y, 1, mode="edge"), np.ones(3) / 3, mode="valid")
    return t, ys


def find(tag):
    for r in RUNS:
        if (r / tag).exists():
            return r / tag
    raise FileNotFoundError(tag)


def single(env, seeds=(0, 1)):
    cs = [curve(find(f"{env}_s{s}"), "env_reward") for s in seeds]
    return cs[0][0], np.mean([c[1] for c in cs], 0), cs


def at(t_single, y_single, t):
    return np.interp(t, t_single, y_single)


def fit_scale(t_mix, y_mix, t_single, y_single):
    sse = [np.sum((y_mix - at(t_single, y_single, a * t_mix)) ** 2) for a in GRID]
    return float(GRID[int(np.argmin(sse))])


def final_window(t, y):
    m = (t >= 276) & (t <= 300)
    return float(np.mean(y[m]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["predict", "fit"])
    ap.add_argument("--pair", nargs=2, required=True)
    ap.add_argument("--omega", nargs="*", default=[])
    ap.add_argument("--mix", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = {"pair": a.pair, "method": __doc__.split("\n\n")[1], "grid": [float(GRID[0]), float(GRID[-1]), 0.005]}
    S = {e: single(e) for e in a.pair}
    # noise reference: seed-1 single curve fitted to seed-0 single curve
    res["single_seed1_vs_seed0_scale"] = {e: fit_scale(S[e][2][1][0], S[e][2][1][1], S[e][2][0][0], S[e][2][0][1]) for e in a.pair}
    res["single_final_window"] = {e: final_window(S[e][0], S[e][1]) for e in a.pair}
    if a.mode == "predict":
        res["predicted"] = {}
        steps = np.arange(5, 301, 5, dtype=float)
        for spec in a.omega:
            op, w = spec.split("="); w = [float(x) for x in w.split(",")]
            res["predicted"][op] = {e: {"omega": wj, "final_window": final_window(steps, at(S[e][0], S[e][1], wj * steps)),
                                         "curve": [round(float(v), 5) for v in at(S[e][0], S[e][1], wj * steps)]}
                                    for e, wj in zip(a.pair, w)}
        res["steps"] = steps.tolist()
    else:
        res["fitted"] = {}
        for spec in a.mix:
            op, dirs = spec.split("=")
            res["fitted"][op] = {}
            for k, d in enumerate(dirs.split(",")):
                res["fitted"][op][f"s{k}"] = {}
                for e in a.pair:
                    t, y = curve(d, e)
                    res["fitted"][op][f"s{k}"][e] = {"scale": fit_scale(t, y, S[e][0], S[e][1]), "final_window": final_window(t, y)}
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k not in ("steps",)}, indent=1,
                     default=lambda o: o)[:4000])


if __name__ == "__main__":
    main()
