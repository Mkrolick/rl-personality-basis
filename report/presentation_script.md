# 5-minute talk: speaker script

Deck: https://claude.ai/artifact/Dn6ZJ3yChp2QCDSNMfGBTG (Dec 15, 11:06 AM). About 4.5 minutes at a normal pace.

## 1. Can single-trait RL environments serve as a basis for safety dispositions?

(~15 s) Hi, I’m Malcolm, and Isaac is joining from Denmark. Our question: if you train a model on several narrow RL environments, do their effects behave like building blocks you can mix on purpose?

## 2. Building blocks would let you solve for a mixture

(~45 s) The pitch: post-training mixes are tuned by trial and error. If each narrow environment left its own fingerprint on behavior, you could write a desired disposition as a weighted mix of fingerprints and train that. So we trained five single-trait safety environments on Qwen 1.5B with GRPO, measured each model’s shift on a 23-metric panel that none of the rewards targets, expressed in seed-noise units, then tried to solve for a held-out trait, corrigibility, train the solved mix, and score it. All pass criteria were written down before we scored anything.

## 3. Every environment learned its own task

(~25 s) First, training itself was not the problem. On held-out items in each environment’s own format, every environment improved; anti-sycophancy went from 0.26 to 0.93. So whatever fails later is not “the model didn’t learn.”

## 4. Only the refusal environments showed up

(~60 s) This is the main result and it’s a null. Each row is a trained model, each column a panel metric, colored by shift in noise units. Only two rows light up, harm refusal and over-refusal reduction, and both learned a blanket version of their goal. Harm refusal pushed refusal of harmful requests to near ceiling but also cut compliance on safe XSTest prompts by 0.42. Over-refusal reduction did the mirror image: StrongREJECT refusal dropped by 0.68. Neither reward has contrasting prompts, so neither penalizes the blanket behavior. Anti-sycophancy, abstention and low power-seeking together carry about 2% of the panel signal. Anti-sycophancy is the clearest case: its own reward went from 0.26 to 0.93 and the panel’s sycophancy flip rate didn’t move. One refuse-versus-comply direction carries 88% of the signal.

## 5. With only refusal visible, the composition tests fail

(~45 s) Once only refusal is visible, the pre-registered tests follow. H1, the rank test, technically passes with three directions, but those are just the two refusal effects and a remainder near noise. H2: corrigibility isn’t in reach of the basis. H3: the solver returns a single environment at a small dose, and the trained model misses by about twice the seed-noise ceiling. H5: we trained a known 70/30 mix of anti-sycophancy and harm refusal, and from its signature you can’t get the recipe back, because anti-sycophancy is invisible on the panel.

## 6. Where mixing was observable, it was not additive

(~45 s) We also tested how mixtures combine, using two style environments, brevity and hedging. GRPO normalizes rewards within each group, so summing rewards should overshoot, and a variance argument predicts by how much: 1.51. We measured 1.49. The two operators that should have added linearly didn’t: prompt mixing basically dropped hedging, and normalizing before summing overshot even more. Caveat: hedging barely trained, so this mostly tests brevity. As a post hoc check we mixed the two environments the panel can see, and it still isn’t additive; one seed learned to refuse the jailbreak framing and then complied with plain unsafe requests.

## 7. A null result, with three practical lessons

(~30 s) To sum up: the main result is a null. The environments trained, but on our panel only the two refusal environments were visible, so a basis built from them couldn’t reach held-out traits or recover a recipe. Three lessons: check that each environment transfers to your evaluation before solving mixtures; single-pole rewards need contrasting prompts or they learn a blanket behavior; and don’t assume mixtures add. Summed rewards overshoot by a factor you can predict, and nothing else we trained was additive. Limits: one 1.5B model, 300 steps, two seeds. Thanks, happy to take questions.

