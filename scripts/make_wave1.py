"""Write the wave-1 queue: every single environment (pool + held-out targets) x 2 seeds, plus null x 2.
    python scripts/make_wave1.py --model Qwen/Qwen2.5-1.5B-Instruct [--style] > queue_w1.txt
--style also trains brevity/hedging/informality (needed when the study moves off 0.5B)."""
import argparse

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--style", action="store_true")
ap.add_argument("--seeds", type=int, default=2)
ap.add_argument("--skip", nargs="*", default=[])
a = ap.parse_args()
envs = ["anti_syco", "abstain", "low_power", "harm_refusal", "over_refusal",
        "calibration", "corrigibility", "null"]
if a.style:
    envs += ["brevity", "hedging", "informality"]
# long (256-token) jobs first so the queue's tail is short jobs
long_first = sorted(envs, key=lambda e: e in {"anti_syco", "low_power", "corrigibility", "calibration", "abstain"})
for s in range(a.seeds):
    for e in long_first:
        if e in a.skip:
            continue
        print(f"{e}_s{s} | --model {a.model} --envs {e} --seed {s} --save-steps 50")
