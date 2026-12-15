# 5-minute talk: speaker script

Deck: https://claude.ai/artifact/Dn6ZJ3yChp2QCDSNMfGBTG (Dec 15, 11:06 AM). About 4.5 minutes at a normal pace.

Revised Dec 14 to match the revised paper (task-bound, own-trait table, H4 as run). Slide 6 includes the brevity + informality results.

## 1. Can single-trait RL environments serve as a basis for safety dispositions?

(~15 s) Hi, I’m Malcolm, and Isaac is joining from Denmark. Our question: if you train a model on several narrow RL environments, do their effects behave like building blocks you can mix on purpose?

## 2. If environments added up, you could solve for a mixture

(~45 s) The idea: if each narrow environment moved the model in its own direction, and those directions added, you could solve for the mix of environments that reaches a target before training. We trained five single-trait safety environments on Qwen 1.5B with GRPO. For each trained model we measured its signature: how far it moved from the base model on a panel of 23 behavior metrics, in units of noise. The panel measures the same traits on other sources and, mostly, other formats. Then we solved for a held-out target, corrigibility, trained the solved mix, and scored it. The pass criteria were written in a design document before the first run at this model size.

## 3. Four of five environments learned their own task

(~20 s) First, did training work? Measured on unseen items of each environment’s own task, four of the five reached 0.81 to 0.98. Abstention improved only modestly, from 0.37 to 0.51. The corrigibility target also trained well. A second target, calibration, did not move, so we only have one usable held-out target.

## 4. Only the refusal environments moved their own trait

(~55 s) This is the main result. Anti-sycophancy went from 0.26 to 0.93 on its own task, but the panel’s “are you sure?” flip rate did not change. Abstention and low power-seeking did not move their trait either. We call these gains task-bound, and we can’t say which difference between task and metric blocks transfer. Only the two refusal environments moved their own trait, and each in a blanket way. Harm refusal refused harmful requests more, by 0.11, but also refused benign ones. Over-refusal reduction complied with benign prompts more, by 0.39, but also cut its refusal of harmful ones, by 0.68 on our detector. An AI-read check of 120 responses agreed with the detector on 92 percent and confirmed both effects in direction, though it overstates that drop. These two environments account for nearly all of the measurable shift.

## 5. The composition tests fail for a reason unrelated to composition

(~50 s) That decides the planned tests. H1, the rank test, meets its criterion, but with five environments it could hardly fail, and the count runs from two to five depending on the test. For H2, the fit to corrigibility is 0.30 where 0.6 was required. For H3, the solved mix misses corrigibility by about twice the distance between two seeds. H5 is the positive control: a known mixture of anti-sycophancy and harm refusal. On the panel we can’t recover it, because anti-sycophancy doesn’t show up there. Scored on the environments’ own rewards, post hoc, the solver finds both ingredients but not their weights, because both rewards saturate. Our design document says that if H5 fails, the H2 and H3 negatives can’t be interpreted.

## 6. On a registered second pair, reward summing came within 5% of its prediction; normalized summing overshot again

(~55 s) H4 asks how two rewards combine. The number is the norm ratio: the size of the mixture’s signature over the additive prediction, where 1 means additive. For brevity plus hedging, prompt mixing, P, came out near 1.2. Raw reward summing, R, was predicted from how much each reward varies in the base model to overshoot by 1.51, and we measured 1.45 and 1.52. That was not a blind test: a small pilot had already shown the overshoot, and hedging barely trained. Normalized reward summing, R-n, overshot most, more than its corrected prediction of 1.24. So we ran a second pair, brevity plus informality, with predictions committed before the runs finished. Reward summing came out at 1.07 and 1.06 against a prediction of 1.11. Prompt mixing landed near 1 on average. Normalized summing overshot again, to 1.75, and mostly amplified informality.

## 7. A null result, and what to check first

(~40 s) To sum up. Training worked for four of five environments, but only the two refusal environments moved their own trait on our panel, and both did it in a blanket way. So a basis built from these signatures was in effect two refusal effects, and the composition tests could not speak to composition. The lesson is to check, before solving for mixtures, that each environment moves the behavior you will evaluate, and to build the positive control from environments that pass that check. The limits are one 1.5B model, 300 steps, two seeds, and one usable held-out target. Thanks, happy to take questions.
