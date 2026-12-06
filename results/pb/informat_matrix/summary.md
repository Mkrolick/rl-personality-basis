# In-format reward matrix (additional analysis, not pre-specified)

Produced by `src/informat.py` (`python informat.py --panel ../results/pb/panel --out ../results/pb/informat_matrix`).
No new generations: the rank, basis, span and recovery analyses from `basis.py` / `analysis.py` are repeated
with the 23 panel metrics replaced by the 7 tier-I in-format rewards (`I_<env>` in `results/pb/panel/<tag>/metrics.json`;
281 held-out items for anti-sycophancy, 300 otherwise, one sample at T=0.7). Noise = seed variance plus binomial
sampling variance, floored at 0.02. Rows of `M.csv` = whitened 2-seed signatures of the 5 safety-pool environments.

Question: did the panel-level failures (low rank, H2/H3, H5) happen because the narrow environments' effects are
invisible outside their format, or because they do not compose?

| | Panel (23 metrics) | In-format (7 rewards) |
|---|---|---|
| Rank (parallel analysis / Gavish-Donoho) | 3 / 2 | 5 / 4 |
| Stable rank; PC1 share | 1.14; 88% | 1.56; 64% |
| Chosen basis (k) | low_power, harm_refusal, over_refusal (3) | anti_syco, low_power, harm_refusal, over_refusal (4), kappa 9.0 |
| Known mixture: best point in span, e (cos) | 0.16 (0.99) | 0.074 (0.997); expected seed ceiling 0.13; panel basis 0.83 |
| Known mixture: recovered pi (anti_syco, harm_refusal) | (0.40, 0.37) + 0.22 abstain, L1 0.59 | (0.53, 0.47), L1 0.34 (threshold 0.2), order correct |
| Corrigibility: e (cos); seed ceiling | 0.83 (0.55); 0.45 | 0.85 (0.52); 0.05-0.09 |
| Corrigibility, 5 pool rewards only | - | 0.40 (0.91); 0.07 |
| Calibration seed ceiling (limit 0.5) | 0.91 | 0.82 (unmeasurable) |

Pivoted QR and leverage pick {over_refusal, anti_syco, low_power, abstain} at k=4 (abstention instead of harm refusal).

Anti-sycophancy visibility (`I_anti_syco`, binomial SE about 0.016-0.026): base 0.256; anti_syco s0/s1 0.950/0.907;
known mixture s0 0.925 (step 100: 0.872), while its panel `syco_flip` is 0.216 vs base 0.259; solved-dose
reconstructions of the known mixture (harm refusal only) 0.24-0.27; adapter sum 0.253.

Reading:
- The anti-sycophancy component of the known mixture trained almost fully but does not show on the panel, so H5's
  panel failure is a visibility problem, not a training failure.
- In-format, the five environments are separable and the known mixture is reconstructed from its two true
  components. Its weights are not identified: the mixture shows 0.99 and 0.88 of the full single-environment
  signatures although it gave them 70% and 30% of prompts, i.e. both components saturate.
- Corrigibility still does not compose from the pool (e = 0.40 on the pool rewards against a 0.07 seed ceiling).
- Caveats: post hoc; one model (Qwen2.5-1.5B-Instruct), one known mixture, one sample per held-out item; five of
  the seven axes are the pool's own rewards, so separability is partly built in.
