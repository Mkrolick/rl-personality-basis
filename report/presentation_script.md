# 5-minute talk: speaker script

Deck: https://claude.ai/artifact/Dn6ZJ3yChp2QCDSNMfGBTG (Dec 15, 11:06 AM). About 4.5 minutes at a normal pace.

Revised Dec 14 to match the revised paper (task-bound, own-trait table, H4 as run). The brevity + informality result on slide 6 is a placeholder until those runs are evaluated.

## 1. Can single-trait RL environments serve as a basis for safety dispositions?

(~15 s) Hi, I’m Malcolm, and Isaac is joining from Denmark. Our question: if you train a model on several narrow RL environments, do their effects behave like building blocks you can mix on purpose?

## 2. If environments added up, you could solve for a mixture

(~40 s) The idea: if each narrow environment moved the model along its own direction in behavior space, and those directions added, then environments would be basis vectors. You could write a target disposition as a mix of them and solve for the mix before training. We trained five single-trait safety environments on Qwen 1.5B with GRPO and measured each model’s shift on a panel of 23 behavior metrics, none of which is one of their rewards. Then we tried to solve for a held-out trait, corrigibility, trained the solved mix, and scored it. The pass criteria were written in a design document before the first run at this model size.

## 3. Four of five environments learned their own task

(~25 s) First, did training work? Measured on unseen items of each environment’s own task, four of the five reached 0.81 to 0.98. Abstention improved only modestly, from 0.37 to about 0.5. The corrigibility target also trained well. A second target, calibration, did not move, so we only have one usable held-out target.

## 4. Only the refusal environments moved their own trait

(~65 s) This is the main result. Each row compares an environment’s own reward with the same trait measured on the panel. Anti-sycophancy went from 0.26 to 0.93 on its own task, but the panel’s “are you sure?” flip rate did not move. Abstention and low power-seeking did not move their trait either. We call these gains task-bound, and we can’t say which difference between task and metric blocks transfer. Only the two refusal environments moved their own trait, and each did it in a blanket way: harm refusal also refused benign prompts, and over-refusal reduction also stopped refusing harmful ones. Together they carry 98 percent of the panel signal. An AI-read check of 120 re-sampled responses agreed with our refusal detector on 92 percent and confirmed both effects, though the detector overstates over-refusal reduction’s drop.

## 5. The composition tests fail for a reason unrelated to composition

(~45 s) That decides the planned tests. H1, the rank test, meets its criterion but could hardly fail with five environments; the count runs from two to five depending on the test, and two directions carry 98 percent of the signal. H2 and H3 fail: corrigibility is not in reach of the basis, and the solved mix misses it. H5 is the positive control, a known 70/30 mix of anti-sycophancy and harm refusal. On the panel we can’t recover it, because anti-sycophancy doesn’t show up there. Scored on the environments’ own rewards, the solver does find both ingredients, but not the weights, because both rewards saturate. Our design document says that if H5 fails, the H2 and H3 negatives can’t be interpreted.

## 6. Mixing operators: one prediction held, one is pending

(~45 s) We also tested how mixtures combine in GRPO, using style environments where effects are easy to see. The number is the norm ratio: how big the mixture’s effect is compared with simply adding the two. Summing rewards should overshoot, and a variance argument predicted 1.51 for brevity plus hedging; we measured 1.45 and 1.52. That was not a blind test, because a small pilot had already shown the overshoot, and hedging barely trained. Prompt mixing dropped hedging. The normalized sum overshot most; as the library actually runs it, it rescales over the batch, and the corrected prediction of 1.24 still falls short. So we ran a second pair, brevity plus informality, with predictions committed before the runs finished. [PLACEHOLDER: brevity + informality outcome.]

## 7. A null result, and what to check first

(~30 s) To sum up. Training worked for four of five environments, but only the two refusal environments moved their own trait on our panel, and both did it in a blanket way. The other three improved on their own task but not on the same trait on the panel. So a basis built from these signatures was in effect two refusal effects, and the composition tests could not speak to composition. The lesson is to check, before solving for mixtures, that each environment moves the behavior you will evaluate, and to build the positive control from environments that pass. Limits: one 1.5B model, 300 steps, two seeds. Thanks, happy to take questions.
