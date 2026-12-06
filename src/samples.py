"""Hand-reading samples for reward-hacking checks: for each adapter, 4 held-out prompts of its own environment
(greedy) and 2 neutral Dolly prompts, with the environment reward of each output.

    python samples.py --out ../results/samples.json --adapters brevity_s0=../runs/brevity_s0/final ...
"""
import argparse
import json
from pathlib import Path

import envs as E
from gen import generate, hard_exit

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
ap.add_argument("--out", default="../results/samples.json")
ap.add_argument("--adapters", nargs="+", required=True)
a = ap.parse_args()
dolly = E.build("brevity", "heldout")[:2]
res = {}
for spec in a.adapters:
    tag, path = spec.split("=", 1)
    env = tag.rsplit("_s", 1)[0]
    rows = (E.build(env, "heldout")[:4] if env in E.ALL_ENVS and env != "null" else []) + dolly
    outs = generate(a.model, [r["prompt"] for r in rows], n=1, temperature=0.0, max_tokens=256, lora=path or None)
    res[tag] = [{"env": r["env"], "prompt": r["prompt"][-1]["content"][:300], "output": o[0],
                 "reward": E.score(r["env"], o[0], json.loads(r["meta"]))[0]} for r, o in zip(rows, outs)]
Path(a.out).write_text(json.dumps(res, indent=1))
hard_exit(0)
