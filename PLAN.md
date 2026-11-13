# RL Environments as a Personality Basis: project plan

CS 601.471 (Khashabi), custom project. Team: Malcolm Krolick, Issac Cissna.

## Premise

Pick k RL environments (same Dolly-15k prompt pool, one reward each) whose rewards are uncorrelated on the base model. Train one LoRA+GRPO run per environment. Test whether the resulting changes in the model are also linearly independent, whether they add when environments are mixed, whether the mixture can be recovered from behavior, and whether the same environments give the same behavioral changes on a second model family. Probes, steering vectors and persona vectors live inside one model. An environment is just prompts and a reward, so it can be run on any model.

## Deadlines

| Milestone | Date | Weight (of project) |
|---|---|---|
| Proposal (2 pages + refs, Gradescope) | Fri Nov 13, 11:59 PM (extended) | 20% |
| Midway report (≤5 pages, real results) | not posted yet; plan for ~Dec 1 | 20% |
| Final report (≤8 pages + refs, Contributions section) | **Thu Dec 10, 11:59 PM (Gradescope)** | 40% |
| Poster | Tue Dec 15 (time conflicts on site vs slides, re-check) | 20% |

## What the research changed

**Closest prior work (must cite and position against):**
- *Predicting how model propensities generalize OOD* (arXiv 2610.14937, Oct 2026): trains 24 propensities with SFT and GRPO, measures spillover. They measure coupling; we try to build a basis that avoids it, then test superposition and inversion.
- *Do Personality Traits Interfere?* (2602.15847): Big Five steering vectors are coupled even after orthogonalization. This is the activation-level result we compare against.
- *DPA / Arithmetic Control* (2402.18571), *Rewards-in-Context* (2402.10207), *MOD* (2406.18853), *Rewarded Soups*: reward-weighted steering is known. Our question is whether separately trained single-reward updates compose and can be inverted, not how to train a weight-conditioned policy.
- *Linear Representation Transferability* (2506.00653), *Activation Space Interventions Can Be Transferred* (2503.04429): steering transfer across models needs a learned map. Behavior-space signatures need no map, which is our transfer argument.
- *Data Mixture Inference* (2407.16607) and *Insights from the Inverse* (2410.12491): related inversion problems. Ours is easier because the basis is known and finite; say so.

**Changes to the design:**
1. **Avoid circular inversion.** The rewards are behavior metrics, so recovering mixture weights from the same metrics is circular. Do the E3 inversion on held-out measurements as well: sentiment, type-token ratio, base-model perplexity, plus a held-out persona eval (TRAIT, arXiv 2406.14703, or Anthropic's model-written persona evals).
2. **Make "model-agnostic" testable.** Claim that behavior signatures transfer while activation and weight signatures cannot be compared across models. Show both.
3. **Add one semantic environment (stretch).** All four rewards are surface style, so a reviewer will say independence is built in. One judge-scored trait (e.g., agreeableness or sycophancy) tests whether independence survives beyond lexical rewards.
4. **Report principal angles between per-reward LoRA ΔW = BA** against a same-reward different-seed baseline. No prior work found doing this for GRPO.

## Reward-correlation screen (done, Nov 13)

`results/screen_qwen05/`: Qwen2.5-0.5B-Instruct, 300 Dolly prompts × 4 samples, 256 max tokens, temperature 1.0.

- **Passes.** All pairwise reward correlations |ρ| ≤ 0.12 (Spearman), ≤ 0.14 within-prompt.
- **Formality is at its ceiling** (mean P(formal) = 0.87), so the environment is now **informality** (1 − P).
- **Follow-up is rare**: 14 of 1,200 samples (1.2%). With 8 generations per prompt most GRPO groups have zero variance and no signal. Options: shaped reward (any question anywhere = 0.25), more generations (16), or a short best-of-n SFT warm start. Decide after the first 50 training steps.
- **Collinear control is weak.** Flesch vs formality ρ = −0.22. Sentence count vs brevity ρ = 0.39, but it also correlates 0.42 with formality. Still need a cleaner deliberately-correlated pair (candidates: brevity in characters vs words is too trivial; "hedging" vs a second uncertainty lexicon may work).
- **Half the samples hit the 256-token limit** (604 of 1,200 at ≥ 180 words). `mask_truncated_completions=True` is set; consider 384 tokens if memory allows.

## Training setup (from current TRL docs)

- TRL GRPO defaults to `beta=0.0` (no KL). Use `beta≈0.02` so style rewards don't collapse a 0.5B model.
- All rewards scaled to [0, 1] in `src/rewards.py`, so `reward_weights` mixtures are comparable.
- Reward-hacking guards are built in: brevity gives 0 below 8 words; hedging is capped and zeroed on repetitive text; generic tack-on questions ("Anything else?") get 0.25.
- Config: 8 generations, 8 prompts/step, 256 max tokens, LoRA r=16 all-linear, lr 1e-5, 300 steps. See `src/train_grpo.py`.
- vLLM colocate on a MIG slice is unverified. Smoke-test it first; HF generate is the fallback.
- Llama-3.2-1B-Instruct is gated (accept Meta's license on HF). Ungated fallback from a different family: `allenai/OLMo-2-0425-1B-Instruct`.

## Compute budget (estimates, unverified until a 20-step benchmark)

| Item | Runs | GPU-h |
|---|---|---|
| Single-reward GRPO, Qwen (4 rewards × 2 seeds) | 8 | 12–24 |
| Rejection-sampling SFT baseline | 4 | 2–5 |
| Hidden-mixture GRPO (E3) | 4 | 6–12 |
| Data-space mixtures (E2) | 2–4 | 3–12 |
| Second-family single-reward runs | 4 | 12–24 |
| Eval + activations + ΔW | – | 4–8 |
| **Total** | | **~40–85** |

Cut order if short: data-space mixtures → second-family formality/hedging runs → mixtures 4→2 → second seeds for formality/hedging. Keep the SFT baseline (cheap).

## Schedule

**Week 1 (Nov 13–19)**
- [ ] Submit proposal tonight (Fri Nov 13).
- [x] Reward-correlation screen on Qwen (`src/screen.py`, runs on a Mac). Swap or redefine any reward pair with |ρ| ≥ 0.2.
- [ ] Cluster setup: `nvidia-smi -L` to see the MIG profile; install trl/peft; 20-step GRPO benchmark with and without vLLM.
- [ ] Request Llama-3.2 access on HF (or switch to OLMo-2).
- [ ] Write `src/evaluate.py`: generate on the 500 held-out prompts and compute all metrics.

**Week 2 (Nov 20–26)**
- [ ] 8 single-reward Qwen runs (4 rewards × 2 seeds). Check samples by hand for reward hacking after each.
- [ ] E1 on behavior signatures: B matrix, singular values, condition number, crosstalk matrix vs. seed noise floor.
- [ ] Activation signatures (per-layer mean residual shift, plain hooks) and ΔW = BA principal angles.

**Week 3 (Nov 27–Dec 3) — midway report**
- [ ] E2 superposition: weight-space and activation-space mixing (no extra training).
- [ ] Start second-family runs.
- [ ] Midway report: screen + E1 results + E2 first results.

**Week 4 (Dec 4–10)**
- [ ] E3 hidden mixtures + NNLS inversion (on behavior, held-out metrics, and activations).
- [ ] E4 transfer: compare B across families; apply Qwen-fit weights to the second model.
- [ ] SFT baseline (E5) if time.

**Week 5 (Dec 11–15)**
- [ ] Final report (8 pages, Contributions section), poster.

## Suggested split (to agree with Issac)

- **Malcolm:** rewards + screen, evaluation pipeline, signatures/analysis (E1, E3 inversion), writing.
- **Issac:** cluster setup + GRPO runs, mixtures (E2/E3 training), second-family runs (E4), SFT baseline.
- Both: midway, final report, poster.

## Open decisions

- Llama-3.2-1B (gated) or OLMo-2-1B for the second family.
- Whether to add a semantic (judge-scored) environment.
- Which held-out persona eval to use for non-circular inversion.
