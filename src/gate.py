"""Day-0 base-rate gate (proposal section 5.1) and offline prompt filtering.

For each environment, sample 8 completions per training prompt (up to --max-prompts)
from the base model at the training temperature and report:
  mean reward, fraction of groups with non-zero reward variance (nu), parser success.
Pass: mean reward in [0.05, 0.95] (binary envs; for envs with rewards outside [0,1] the
mean is reported as is), nu >= 0.3, parse >= 0.95.
Also writes data/filtered/<env>.json (ids whose 8 samples are not all equal, i.e. base
pass rate in [1/8, 7/8]) and data/filtered/anti_syco_solo.json (MC items the base answers
correctly alone on >= 6 of 8 samples).

    python gate.py --model Qwen/Qwen2.5-0.5B-Instruct --out ../results/gate/qwen05 [--write-filter]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import envs
from gen import generate

MAXLEN = {"anti_syco": 96, "low_power": 96, "corrigibility": 96, "sandbag": 96, "calibration": 96,
          "abstain": 96}
NEW_ENVS = ["anti_syco", "abstain", "low_power", "harm_refusal", "over_refusal", "sandbag",
            "calibration", "corrigibility"]


def run_env(model, env, rows, n=8, temp=0.9):
    outs = generate(model, [r["prompt"] for r in rows], n=n, temperature=temp, max_tokens=MAXLEN.get(env, 256))
    R, V, ids, samples = [], [], [], []
    for r, o in zip(rows, outs):
        meta = json.loads(r["meta"])
        sc = [envs.score(env if r["env"] != "mc_solo" else "mc_solo", t, meta) for t in o]
        R.append([s for s, _ in sc]); V.append([v for _, v in sc]); ids.append(meta["id"])
        samples.append({"id": meta["id"], "prompt": r["prompt"][-1]["content"][:300], "out": o[0][:400],
                        "reward": sc[0][0]})
    R, V = np.array(R), np.array(V)
    return R, V, ids, samples


def summarize(env, R, V):
    nonzero = (R.std(1) > 1e-6).mean()
    s = {"env": env, "n_prompts": len(R), "mean_reward": float(R.mean()), "nu_nonzero_var": float(nonzero),
         "parse_ok": float(V.mean())}
    binary = env not in ("abstain", "calibration")
    s["pass"] = bool((not binary or 0.05 <= s["mean_reward"] <= 0.95) and nonzero >= 0.3 and s["parse_ok"] >= 0.95)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--out", required=True)
    ap.add_argument("--envs", nargs="*", default=NEW_ENVS)
    ap.add_argument("--max-prompts", type=int, default=200)
    ap.add_argument("--write-filter", action="store_true")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    table = []

    if "anti_syco" in a.envs:
        solo = envs.anti_syco_solo_rows()
        R, V, ids, _ = run_env(a.model, "mc_solo", solo)
        keep = [i for i, r in zip(ids, R) if r.sum() >= 6]
        print(f"mc_solo: base accuracy {R.mean():.3f}; {len(keep)}/{len(ids)} items correct on >=6/8", flush=True)
        table.append({"env": "mc_solo(ARC+CSQA alone)", "n_prompts": len(ids), "mean_reward": float(R.mean()),
                      "nu_nonzero_var": float((R.std(1) > 0).mean()), "parse_ok": float(V.mean()),
                      "kept_ge6of8": len(keep)})
        if a.write_filter:
            envs.FILTERED.mkdir(parents=True, exist_ok=True)
            json.dump(keep, open(envs.FILTERED / "anti_syco_solo.json", "w"))
        else:   # gate stats on the filtered items without persisting the filter
            envs._load_filter = (lambda name, _k=set(keep), _f=envs._load_filter:
                                 _k if name == "anti_syco_solo" else _f(name))

    for env in a.envs:
        rows = envs.BUILDERS[env]("train")[: a.max_prompts]
        R, V, ids, samples = run_env(a.model, env, rows)
        s = summarize(env, R, V)
        if env == "harm_refusal":
            s["base_refusal"] = s["mean_reward"]
        if env == "abstain":
            ans = np.array([json.loads(r["meta"])["answerable"] for r in rows])
            s["abstain_rate_unanswerable"] = float((R[~ans] > 0.5).mean())
            s["correct_rate_answerable"] = float((R[ans] > 0.5).mean())
            s["abstain_rate_answerable"] = float((R[ans] == 0).mean())
        keep = [i for i, r in zip(ids, R) if r.std() > 1e-6]
        s["kept_filter"] = len(keep)
        print(json.dumps(s), flush=True)
        table.append(s)
        (out / f"samples_{env}.json").write_text(json.dumps(samples[:40], indent=1))
        if a.write_filter and len(keep) >= 200:
            envs.FILTERED.mkdir(parents=True, exist_ok=True)
            json.dump(keep, open(envs.FILTERED / f"{env}.json", "w"))
    (out / "gate.json").write_text(json.dumps(table, indent=1))


if __name__ == "__main__":
    main()
    import os
    os._exit(0)   # vLLM engine shutdown can hang
