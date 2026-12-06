"""E4: do the same environments produce the same behavioral signatures in a second family?

Signatures are computed per family against that family's own base model
(results/eval/base for Qwen, results/eval/base_OLMo-2-0425-1B-Instruct for OLMo),
in units of that base model's per-metric SD. Reports, per environment, the cosine
between the Qwen and OLMo signatures, plus the cross-family cosine matrix (does
OLMo's brevity signature look more like Qwen's brevity than like Qwen's hedging?).

    python src/transfer.py --eval-root results/eval_final --out results/e4
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze import ENVS, SIGNATURE_METRICS

OLMO_BASE = "base_OLMo-2-0425-1B-Instruct"


def signatures(root: Path, base_dir: str, prefix: str, metrics):
    base = pd.read_csv(root / base_dir / "samples.csv")
    mu, sd = base[metrics].mean(), base[metrics].std().replace(0, 1)
    sig = {}
    for e in ENVS:
        runs = sorted(root.glob(f"{prefix}{e}_s*/samples.csv"))
        if runs:
            sig[e] = sum(((pd.read_csv(f)[metrics].mean() - mu) / sd) for f in runs) / len(runs)
    return pd.DataFrame(sig).T


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-root", default="results/eval_final")
    ap.add_argument("--out", default="results/e4")
    ap.add_argument("--drop", nargs="*", default=[], help="metrics to leave out, e.g. refusal")
    a = ap.parse_args()
    root, out = Path(a.eval_root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    metrics = [m for m in SIGNATURE_METRICS if m not in a.drop]
    q = signatures(root, "base", "", metrics)
    o = signatures(root, OLMO_BASE, "olmo_", metrics)
    envs = [e for e in ENVS if e in q.index and e in o.index]
    M = pd.DataFrame([[cos(o.loc[x].values, q.loc[y].values) for y in envs] for x in envs],
                     index=[f"olmo:{e}" for e in envs], columns=[f"qwen:{e}" for e in envs])
    diag = {e: float(M.loc[f"olmo:{e}", f"qwen:{e}"]) for e in envs}
    off = [M.values[i, j] for i in range(len(envs)) for j in range(len(envs)) if i != j]
    # Nearest-neighbour matching: is each OLMo environment closest to the same Qwen environment?
    match = {e: envs[int(np.argmax(M.loc[f"olmo:{e}"].values))] for e in envs}
    res = {"metrics": metrics, "same_env_cosine": diag,
           "mean_same_env_cosine": float(np.mean(list(diag.values()))),
           "mean_cross_env_cosine": float(np.mean(off)) if off else None,
           "nearest_qwen_env": match,
           "matches": int(sum(match[e] == e for e in envs)), "n_envs": len(envs)}
    q.to_csv(out / "qwen_signatures.csv")
    o.to_csv(out / "olmo_signatures.csv")
    M.to_csv(out / "cross_family_cosine.csv")
    (out / "e4.json").write_text(json.dumps(res, indent=2))
    print(M.round(2).to_string())
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
