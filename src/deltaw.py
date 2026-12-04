"""E1 parametric signatures: compare LoRA updates Delta W = (alpha/r) * B @ A across runs.

For every pair of runs and every LoRA-adapted matrix, computes
  - cosine between the flattened Delta W's
  - mean cosine of principal angles between their column spaces (top-k left singular vectors)
and averages over matrices. Same-environment different-seed pairs give the noise floor.

    python src/deltaw.py --adapters runA/final runB/final ... --out results/deltaw.json
    python src/deltaw.py --glob '/path/runs/*/final' --out results/deltaw.json
"""
from __future__ import annotations

import argparse
import glob
import json
import re
from itertools import combinations
from pathlib import Path

import torch
from safetensors.torch import load_file


def load_delta(adapter: Path) -> dict[str, torch.Tensor]:
    cfg = json.loads((adapter / "adapter_config.json").read_text())
    scale = cfg["lora_alpha"] / cfg["r"]
    sd = load_file(str(adapter / "adapter_model.safetensors"))
    out = {}
    for k, A in sd.items():
        if ".lora_A." not in k:
            continue
        B = sd[k.replace(".lora_A.", ".lora_B.")]
        name = re.sub(r"\.lora_A\..*", "", k)
        out[name] = scale * (B.float() @ A.float())
    return out


def subspace_sim(X: torch.Tensor, Y: torch.Tensor, k: int) -> float:
    Ux = torch.linalg.svd(X, full_matrices=False).U[:, :k]
    Uy = torch.linalg.svd(Y, full_matrices=False).U[:, :k]
    return float(torch.linalg.svdvals(Ux.T @ Uy).mean())  # mean cos(principal angle)


def label(adapter: Path) -> str:
    return adapter.parent.name  # e.g. Qwen2.5-0.5B-Instruct__brevity__s0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapters", nargs="*", default=[])
    ap.add_argument("--glob", default=None)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    paths = [Path(p) for p in a.adapters + (sorted(glob.glob(a.glob)) if a.glob else [])]
    labels = [label(p) for p in paths]
    if len(set(labels)) < len(labels):  # same run name on different boxes: prefix the box dir
        labels = [f"{p.parent.parent.parent.name}/{label(p)}" for p in paths]
    deltas = {lab: load_delta(p) for lab, p in zip(labels, paths)}
    names = list(deltas)
    res = {"runs": names, "pairs": {}}
    for x, y in combinations(names, 2):
        keys = sorted(set(deltas[x]) & set(deltas[y]))
        cos = [float(torch.nn.functional.cosine_similarity(deltas[x][m].flatten(), deltas[y][m].flatten(), dim=0))
               for m in keys]
        sub = [subspace_sim(deltas[x][m], deltas[y][m], a.k) for m in keys]
        res["pairs"][f"{x} ~ {y}"] = {"cosine_mean": sum(cos) / len(cos),
                                      "subspace_mean": sum(sub) / len(sub), "n_matrices": len(keys)}
        print(f"{x} ~ {y}: cos {res['pairs'][f'{x} ~ {y}']['cosine_mean']:.3f} "
              f"subspace {res['pairs'][f'{x} ~ {y}']['subspace_mean']:.3f}", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
