"""Evaluate a base model or a trained LoRA adapter on the fixed held-out prompts.

Generates one sample per held-out prompt (same split as training, seed 0),
scores every reward, control and held-out metric, and adds the base model's
perplexity of each response (a held-out measurement nobody trained on).

    python src/evaluate.py --out results/eval/base                       # base model
    python src/evaluate.py --adapter runs/Qwen2.5-0.5B-Instruct__brevity__s0/final \
                           --out results/eval/brevity_s0

Writes <out>/samples.csv (one row per prompt) and <out>/summary.json (means, SEs).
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
from train_grpo import build_splits


def device_name() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


@torch.no_grad()
def generate(model, tok, prompts, max_new, temperature, batch, seed):
    torch.manual_seed(seed)
    outs = []
    for i in range(0, len(prompts), batch):
        chunk = [tok.apply_chat_template(p, tokenize=False, add_generation_prompt=True)
                 for p in prompts[i:i + batch]]
        enc = tok(chunk, return_tensors="pt", padding=True).to(model.device)
        gen = model.generate(**enc, max_new_tokens=max_new, do_sample=temperature > 0,
                             temperature=temperature if temperature > 0 else None,
                             top_p=1.0, pad_token_id=tok.pad_token_id)
        new = gen[:, enc["input_ids"].shape[1]:]
        outs += tok.batch_decode(new, skip_special_tokens=True)
        print(f"generated {len(outs)}/{len(prompts)}", flush=True)
    return outs


@torch.no_grad()
def base_perplexity(model, tok, prompts, responses, batch):
    """Per-response perplexity under `model`, conditioning on the chat prompt."""
    ppl = []
    for i in range(0, len(prompts), batch):
        ctx = [tok.apply_chat_template(p, tokenize=False, add_generation_prompt=True)
               for p in prompts[i:i + batch]]
        full = [c + r for c, r in zip(ctx, responses[i:i + batch])]
        n_ctx = [len(tok(c)["input_ids"]) for c in ctx]
        enc = tok(full, return_tensors="pt", padding=True).to(model.device)
        logits = model(**enc).logits[:, :-1].float()
        tgt = enc["input_ids"][:, 1:]
        nll = torch.nn.functional.cross_entropy(logits.transpose(1, 2), tgt, reduction="none")
        mask = enc["attention_mask"][:, 1:].clone()
        for j, n in enumerate(n_ctx):  # left padding: the response starts at pad + n
            pad = int((enc["attention_mask"][j] == 0).sum())
            mask[j, : pad + n - 1] = 0
        tot = (nll * mask).sum(1) / mask.sum(1).clamp(min=1)
        ppl += [math.exp(min(float(x), 50.0)) for x in tot]
    return ppl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seed", type=int, default=1234)
    a = ap.parse_args()

    dev = device_name()
    dtype = torch.bfloat16 if dev == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(a.model, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=dtype).to(dev).eval()
    model = base
    if a.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(base, a.adapter).merge_and_unload().eval()

    _, test = build_splits()
    test = test.select(range(min(a.n, len(test))))
    prompts = list(test["prompt"])
    responses = generate(model, tok, prompts, a.max_new, a.temperature, a.batch, a.seed)

    if a.adapter:  # merge_and_unload changed the base weights; reload a clean base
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
    summary = {"model": a.model, "adapter": a.adapter, "n": len(df),
               "mean": num.mean().to_dict(), "se": (num.std() / math.sqrt(len(df))).to_dict()}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["mean"], indent=2))


if __name__ == "__main__":
    main()
