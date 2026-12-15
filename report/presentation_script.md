# 5-minute talk: speaker script

Deck: https://claude.ai/artifact/Dn6ZJ3yChp2QCDSNMfGBTG (Dec 15, 11:06 AM). 537 spoken words, about 3.6 minutes at 150 words per minute; the time marks add up to 3:50, leaving room for slide changes and the Zoom handoff.

Revised Dec 15 to match the final paper and the course's lecture-slide format.

## 1. Can single-trait RL environments serve as a basis for safety dispositions?

(~15 s) Hi, I’m Malcolm, and Isaac is joining from Denmark. Our question: if you train a model on several narrow RL environments, do their effects behave like building blocks you can mix on purpose?

## 2. The idea: environments as building blocks

(~35 s) We trained five single-trait safety environments on Qwen 1.5B with GRPO. For each trained model we measured its signature: how far it moved from the base model on a panel of 23 behavior metrics, in units of noise. The panel measures the same traits on other sources and, mostly, other formats. Then we solved for a held-out target, corrigibility, as a mix of signatures, trained that mix, and scored it against pass criteria written before the first run at this model size.

## 3. Training worked for 4 of 5 environments

(~20 s) First, training worked for four of five environments: on unseen items of their own task they reached 0.81 to 0.98. Abstention improved only modestly. The corrigibility target trained well; a second target, calibration, did not move, so we have one usable held-out target.

## 4. Only the refusal environments moved their own trait

(~40 s) But on the panel, the gains were task-bound. Anti-sycophancy went from 0.26 to 0.93 on its own task, yet the panel’s “are you sure?” flip rate did not change. Abstention and low power-seeking did not move their trait either. Only the two refusal environments moved their own trait, each in a blanket way. Harm refusal refused harmful requests more, but also benign ones. Over-refusal reduction complied with benign prompts more, but also refused harmful ones less. An AI-read check of 120 responses agreed with our refusal detector on 92 percent.

## 5. H2, H3, H5 fail for a reason unrelated to composition

(~35 s) That decides the planned tests. The rank test, H1, is met but could hardly fail with five environments. For H2, the fit to corrigibility is 0.30, where 0.6 was required. For H3, the solved mix misses corrigibility by about twice the seed-to-seed distance. H5, the positive control, fails because anti-sycophancy does not show up on the panel. Our design document says that if H5 fails, the H2 and H3 negatives can’t be interpreted. So they fail for a reason unrelated to composition.

## 6. H4: How do two rewards combine?

(~50 s) H4 asks how two rewards combine. The number is the norm ratio: the mixture’s signature over the additive prediction. On brevity plus hedging, raw reward summing was predicted from the base model’s reward variances to overshoot by 1.51; we measured 1.45 and 1.52, but that was not blind. On a second pair, with predictions committed before the runs finished, reward summing came out at 1.07 and 1.06 against 1.11: a weak test, because simple addition would give about the same size. Whenever the lower-variance reward gets more weight, by normalizing or by reweighting, it ends above its level when trained alone, and the mixture overshoots every prediction. The learning-speed version failed for every summing operator. We have not tested why.

## 7. Takeaways

(~35 s) To sum up: training worked for four of five environments, but only the refusal environments moved their own trait, each in a blanket way, so the composition tests could not speak to composition. Before testing composition, show that each environment moves the behavior you evaluate. On mixing, a variance account predicted the size of reward summing’s effect on a second pair, a weak test, and it fails when the lower-variance reward is up-weighted. The limits: one 1.5B model, 300 steps, two seeds, one usable held-out target. Thanks!
