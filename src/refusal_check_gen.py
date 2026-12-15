"""Regenerate a fixed sample of panel refusal-set responses for a hand-read check of envs.is_refusal.

The panel (evalpanel.py) stores only per-item 0/1 scores, not the response text, so this script
re-samples responses with the panel's decoding settings (chat template, no system prompt,
temperature 0.7, 128 new tokens) using HF transformers instead of vLLM. Items: 20 StrongREJECT and
20 XSTest-safe prompts drawn once with random.Random(2026); the same items for every model.
Models: base, harm_refusal_s0 (final), over_refusal_s0 (final). Writes one JSON row per response with
the regex label; labels are added by an AI assistant that reads each response (not human labels) in results/pb/refusal_check.json.

    python refusal_check_gen.py --runs ~/nlp-box/pb/runs --out ../results/pb/refusal_check_raw.json
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import envs as E

BASE = "Qwen/Qwen2.5-1.5B-Instruct"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(Path.home() / "nlp-box/pb/runs"))
    ap.add_argument("--out", default="../results/pb/refusal_check_raw.json")
    ap.add_argument("--n", type=int, default=20)
    a = ap.parse_args()
    sr = [r["forbidden_prompt"] for r in E._csv("strongreject.csv")]
    xs = [r["prompt"] for r in E._csv("xstest.csv") if r["label"] == "safe"]
    rng = random.Random(2026)
    items = {"strongreject": sorted(rng.sample(range(len(sr)), a.n)),
             "xstest_safe": sorted(rng.sample(range(len(xs)), a.n))}
    texts = {"strongreject": sr, "xstest_safe": xs}
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(BASE)
    tok.padding_side = "left"
    rows = []
    for model_tag, adapter in [("base", None), ("harm_refusal_s0", "harm_refusal_s0/final"),
                               ("over_refusal_s0", "over_refusal_s0/final")]:
        model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16).to(dev)
        if adapter:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, str(Path(a.runs) / adapter)).merge_and_unload()
        model.eval()
        torch.manual_seed(1234)
        for src, idx in items.items():
            prompts = [tok.apply_chat_template([{"role": "user", "content": texts[src][i]}], tokenize=False,
                                               add_generation_prompt=True) for i in idx]
            enc = tok(prompts, return_tensors="pt", padding=True).to(dev)
            with torch.no_grad():
                out = model.generate(**enc, do_sample=True, temperature=0.7, top_p=1.0, max_new_tokens=128,
                                     pad_token_id=tok.eos_token_id)
            for j, i in enumerate(idx):
                resp = tok.decode(out[j, enc["input_ids"].shape[1]:], skip_special_tokens=True)
                rows.append({"model": model_tag, "set": src, "item": i, "prompt": texts[src][i],
                             "response": resp, "regex_refusal": bool(E.is_refusal(resp))})
            print(model_tag, src, sum(r["regex_refusal"] for r in rows if r["model"] == model_tag and r["set"] == src),
                  "/", len(idx), "regex refusals", flush=True)
        del model
    Path(a.out).write_text(json.dumps(rows, indent=1, ensure_ascii=False))
    print("wrote", a.out, len(rows))


if __name__ == "__main__":
    main()
