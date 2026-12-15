"""Store per-group base-model rewards for the H4 TRL-branch simulation (trl_sim.py).

omega.py kept only averaged within-group statistics, so this script re-samples rollouts with omega.py's
settings (same 300 brevity-train prompts, G=8, temperature 0.9, up to 256 new tokens, chat template) using
HF transformers on the Mac (omega.py used vLLM on the GPU box; samples are independent of omega.py's).
Each completion is scored under brevity, hedging and informality; truncation (no EOS within 256 tokens)
is recorded because training masks truncated completions.

    NLP_DATA=~/nlp-box/data/raw python omega_rollouts.py --out ../results/pb/omega_rollouts.json
"""
import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import envs as E

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
ap.add_argument("--n", type=int, default=300)
ap.add_argument("--batch", type=int, default=4)
ap.add_argument("--out", default="../results/pb/omega_rollouts.json")
a = ap.parse_args()
ENVS = ["brevity", "hedging", "informality"]
rows = E.build("brevity", "train")[: a.n]
dev = "mps" if torch.backends.mps.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(a.model); tok.padding_side = "left"
model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16).to(dev).eval()
torch.manual_seed(0)
groups, t0 = [], time.time()
for b in range(0, len(rows), a.batch):
    chunk = rows[b:b + a.batch]
    if b == 0:
        gc_eos = model.generation_config.eos_token_id
        gc_eos = gc_eos if isinstance(gc_eos, (list, tuple)) else [gc_eos]
        STOP_IDS = {t for t in [tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>"), *gc_eos] if t is not None}
    prompts = [tok.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True) for r in chunk]
    enc = tok(prompts, return_tensors="pt", padding=True).to(dev)
    with torch.no_grad():
        out = model.generate(**enc, do_sample=True, temperature=0.9, top_p=1.0, top_k=0, max_new_tokens=256,
                             num_return_sequences=8, pad_token_id=tok.eos_token_id)
    gen = out[:, enc["input_ids"].shape[1]:]
    for k, r in enumerate(chunk):
        g = gen[8 * k: 8 * k + 8]
        texts = [tok.decode(x, skip_special_tokens=True) for x in g]
        trunc = [bool(sum(int((x == t).sum()) for t in STOP_IDS) == 0) for x in g]
        meta = [json.loads(r["meta"])] * 8
        groups.append({"prompt_idx": b + k, "truncated": trunc,
                       **{e: [float(v) for v in E.score_batch([e] * 8, texts, meta)] for e in ENVS}})
    if b % 40 == 0:
        print(f"{b + len(chunk)}/{len(rows)} groups, {time.time() - t0:.0f}s", flush=True)
Path(a.out).write_text(json.dumps({"model": a.model, "G": 8, "temperature": 0.9, "max_new_tokens": 256,
                                   "backend": "HF transformers on MPS, torch.manual_seed(0)", "groups": groups}))
print("wrote", a.out, len(groups))
