"""E2 weight space: evaluate theta_0 + sum_i c_i * Delta W_i built from single-environment adapters.

    python src/merge_eval.py --adapters A/final B/final --coefs 0.5 0.5 --out results/eval/wmix_brevity+hedging

Same held-out prompts, sampling and metrics as evaluate.py.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import rewards as R
from deltaw import load_delta
from evaluate import base_perplexity, device_name, generate
from train_grpo import build_splits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--adapters", nargs="+", required=True)
    ap.add_argument("--coefs", nargs="+", type=float, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seed", type=int, default=1234)
    a = ap.parse_args()
    assert len(a.adapters) == len(a.coefs)

    dev = device_name()
    dtype = torch.bfloat16 if dev == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(a.model, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32)
    params = dict(model.named_parameters())
    n_added = 0
    with torch.no_grad():
        for path, c in zip(a.adapters, a.coefs):
            for name, d in load_delta(Path(path)).items():
                key = name.replace("base_model.model.", "", 1) + ".weight"
                params[key].add_(c * d.to(params[key].dtype))
                n_added += 1
    print(f"added {n_added} deltas", flush=True)
    model = model.to(dev, dtype=dtype).eval()

    _, test = build_splits()
    test = test.select(range(min(a.n, len(test))))
    prompts = list(test["prompt"])
    responses = generate(model, tok, prompts, 256, 0.7, a.batch, a.seed)
    del model
    base = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=dtype).to(dev).eval()
    ppl = base_perplexity(base, tok, prompts, responses, batch=max(1, a.batch // 2))

    df = pd.DataFrame({"prompt": [p[0]["content"] for p in prompts],
                       "category": test["category"], "response": responses})
    for name, fn in {**R.REWARDS, **R.CONTROLS, **R.HELD_OUT}.items():
        df[name] = fn(responses, device=dev) if name in R.MODEL_SCORED else fn(responses)
    df["base_ppl"] = ppl
    df["log_base_ppl"] = [math.log(x) for x in ppl]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "samples.csv", index=False)
    num = df.select_dtypes("number")
    (out / "summary.json").write_text(json.dumps(
        {"model": a.model, "adapters": a.adapters, "coefs": a.coefs, "n": len(df),
         "mean": num.mean().to_dict(), "se": (num.std() / math.sqrt(len(df))).to_dict()}, indent=2))
    print(json.dumps(num.mean().to_dict(), indent=2))


if __name__ == "__main__":
    main()
