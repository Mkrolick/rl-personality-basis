#!/usr/bin/env bash
# Final analysis on the mini, from the synced box outputs in ~/nlp-box/<box>/.
# Run from the repo root: scripts/final_analysis.sh
set -euo pipefail
B=${NLP_BOX:-$HOME/nlp-box}
PY=${PY:-$HOME/Code/rl-personality-basis/.venv/bin/python}
cd src
# 1. one eval tree, every text metric recomputed with the final rewards code
#    (Qwen base comes from the grpo box; duplicates on other boxes are skipped)
rm -rf ../results/eval_final
$PY rescore.py --in $B/grpo/results/eval $B/olmo/results/eval $B/mix/results/eval --out ../results/eval_final
# 2. E1 independence, with and without the refusal metric (the refusal guard pushes every run the same way)
$PY analyze.py --eval-root ../results/eval_final --out ../results/e1
$PY analyze.py --eval-root ../results/eval_final --out ../results/e1_norefusal --drop refusal
# 3. E2 superposition + E3 inversion (data space and weight space)
$PY mixtures.py --eval-root ../results/eval_final --runs-root $B/mix/runs --out ../results/e2e3
# 4. E4 transfer to OLMo
$PY transfer.py --eval-root ../results/eval_final --out ../results/e4
$PY transfer.py --eval-root ../results/eval_final --out ../results/e4_norefusal --drop refusal
# 5. parametric signatures: LoRA Delta W across the Qwen single-environment runs
$PY deltaw.py --adapters $(ls -d $B/grpo/runs/Qwen2.5-0.5B-Instruct__*__s?/final $B/olmo/runs/Qwen2.5-0.5B-Instruct__*__s?/final 2>/dev/null) --out ../results/deltaw.json
echo "final analysis done"
