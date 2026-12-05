"""Operator (W): one LoRA adapter equal to sum_i c_i * Delta W_i, by stacking ranks.

Delta W_i = (alpha_i / r_i) B_i A_i. With A = [A_1; A_2; ...] and B = [c_1 s_1/s B_1, c_2 s_2/s B_2, ...]
(s = alpha/r of the new adapter), B A = sum_i c_i Delta W_i exactly. Coefficients may be negative.

    python sum_lora.py --out ../runs/wsum_x --adapters path1:0.7 path2:0.3
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--adapters", nargs="+", required=True, help="path:coef")
    a = ap.parse_args()
    specs = [(Path(s.rsplit(":", 1)[0]), float(s.rsplit(":", 1)[1])) for s in a.adapters]
    cfgs = [json.load(open(p / "adapter_config.json")) for p, _ in specs]
    sds = [load_file(str(p / "adapter_model.safetensors")) for p, _ in specs]
    r_tot = sum(c["r"] for c in cfgs)
    scale_new = 2.0                                  # new alpha = 2 * r_tot
    out = {}
    for k in sds[0]:
        if "lora_A" not in k:
            continue
        kb = k.replace("lora_A", "lora_B")
        As, Bs = [], []
        for (p, coef), cfg, sd in zip(specs, cfgs, sds):
            s = cfg["lora_alpha"] / cfg["r"]
            As.append(sd[k].float())
            Bs.append(sd[kb].float() * coef * s / scale_new)
        out[k] = torch.cat(As, 0).to(torch.bfloat16).contiguous()
        out[kb] = torch.cat(Bs, 1).to(torch.bfloat16).contiguous()
    o = Path(a.out)
    o.mkdir(parents=True, exist_ok=True)
    save_file(out, str(o / "adapter_model.safetensors"))
    cfg = dict(cfgs[0], r=r_tot, lora_alpha=int(scale_new * r_tot))
    (o / "adapter_config.json").write_text(json.dumps(cfg, indent=1))
    (o / "sum_spec.json").write_text(json.dumps([[str(p), c] for p, c in specs]))
    print("wrote", o, "rank", r_tot)


if __name__ == "__main__":
    main()
