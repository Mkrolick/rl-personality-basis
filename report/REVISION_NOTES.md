# Revision notes: lead with the null premise, cut unsupported explanation

Branch `report-null-premise-edits`, based on `worktree-nlp-finals` (c5c5b2f). Only report text changed, plus one small script that reproduces the new numbers. `final.pdf` has **not** been rebuilt (no TeX on this machine).

## The core change

The paper's main result is one fact, and most of the hypothesis outcomes follow from it:

> Every environment learned its own task, but on the 23-metric panel only the two refusal environments left a visible signature, and each learned a blanket version of its goal. Harm refusal also refused benign requests, and over-refusal reduction also complied with harmful ones. The other three environments together carry about 2% of the panel signal.

Before, this was spread across the abstract, the summary, H1, H5, the in-format section and the discussion, each time with a slightly different and sometimes inaccurate explanation. Now:

- **Abstract and intro** state the fact up front and say it limits what the later tests can show. Per Isaac's request, they don't list which tests.
- **Each hypothesis** says in one line whether its result follows from that fact, instead of explaining the failure from scratch.
- **The fact is stated, not explained.** We never tested *why* the narrow environments didn't transfer (scale, format distance, stated vs. enacted measures), so the discussion now says that and stops.

## Changes and why

| Where | Change | Why |
|---|---|---|
| Abstract | Rewritten around the main finding; H4 sentence notes that hedging barely trained | The old abstract listed outcomes that only make sense once you know the main finding |
| Intro, "Summary of findings" → "Main finding" | States the main finding, then the three results that don't depend on it (in-format check, H4, refusal-pair mix) | Same reason |
| Intro, contributions | Same four items (Hunter kept), but says the forward test returned a null result and that one of ω's three predictions held | The old wording read as positive contributions |
| Intro, panel description | "None of them a training reward" → items disjoint from training, no metric is a reward, **but the refusal metrics use the same refusal regex as the refusal rewards** (`evalpanel.py` calls `envs.is_refusal`) | "Separate from the training rewards" overstated the separation |
| Hypothesis table | H1: "criterion met; uninformative", with what the 3 directions are. H2/H3/H5: one-line cause. H4: hedging caveat. Calibration removed | Matches the text below |
| 5.1 | Renamed "the main finding". States the blanket behavior of both refusal environments with base rates, and that neither reward has contrasting prompts (harm refusal sees only harmful prompts, over-refusal only borderline ones; see `envs.py`). Calibration explained once here | Harm refusal's over-refusal was in the numbers but never named. Calibration was re-explained in four places |
| H1 | Says what the 3 directions are (see numbers below). One sentence that the pass line (≥2 directions) couldn't fail with 5 environments except at 0 or 1. Dropped the "refuse-vs-comply axis the two push in opposite directions" line | That line was only half right: the two refusal environments point about 130° apart, not opposite. The second direction was never explained. The pass verdict read as a positive result. The hypothesis itself is unchanged, since it was written down before training |
| H2/H3/H5 | Each cut to the result plus one line of cause. Removed from text: the H5 reconstruction runs (65/90 steps, oracle dose), the "visibility, not training" framing, and the prompting baseline on the known mixture. The units-error note moved to the Table 2 caption so it stays documented | Once 5.1 states the main finding, these failures need no separate explanation. "Visibility, not training" sets up a false choice: the in-format score only rules out "didn't train" |
| H4 | Hedging caveat moved from the last sentence to the first, as applying to all three tests. Removed the saturation explanation for R-n (it was an exploratory, one-seed check) | The caveat qualifies the one pass. The R-n explanation was speculation |
| Refusal-pair mixture (post hoc) | Condensed. Dropped the poorly conditioned norm ratio. Says the two seeds disagree (ε_seed 0.66), so it's weak evidence | Shorter, and no stronger than the data |
| In-format section | Retitled "the same tests on the environments' own rewards", not "is the failure one of visibility?". Condensed | Visibility is the main finding itself, not something this section discovers. It now reports what it adds: ingredients identified, weights not, corrigibility unreachable |
| Discussion | "Reading the failure" → "What the null result does and does not show": the panel tests say little about composition itself; we didn't test the cause; where composition was observable, it wasn't additive. Hunter sentence kept | Removed the causal story and the tautological "general lesson" |
| Conclusion | Shortened. Future work is a plain list, without the claim that the in-format check "suggests the narrow environments would then add directions" | That claim isn't supported by the data |

Unchanged: the Hunter et al. reanalysis (intro contribution, related work, discussion, Appendix C), Method, Setup, all appendices, all tables except Table 2's caption, the midway report, and Contributions.

## New numbers and where they come from

`src/pc_breakdown.py`, output in `results/pb/analysis_safety/pc_breakdown.json`. It uses the same signatures as `analysis.py`; shares are unit-free.

- Direction 1: 88% of signal, 89% of it from over-refusal reduction (98.5% of that environment's signature lies along it). It means less refusal of harmful and benign requests alike.
- Direction 2: 11% of signal, 89% from harm refusal. It means refusal of benign prompts. Half of harm refusal's signature is on direction 1 and half on direction 2.
- Direction 3: 1.3% of signal, from low power-seeking (60%), abstention (28%) and anti-sycophancy (12%).
- Share of total panel signal by environment: over-refusal 79%, harm refusal 19%, the other three 1.9% combined.
- Base rates cited in 5.1: StrongREJECT refusal 0.87, XSTest unsafe refusal 0.89, XSTest safe compliance 0.61, Dolly refusal 0.13. The deltas in 5.1 are the paper's existing ones.

## Open items for Malcolm

1. **Rebuild `final.pdf`** and check the 8-page body limit. The body is about 4% shorter by word count, but the hypothesis table's H1/H4 cells got a little longer.
2. **Contributions:** it still says Isaac "reviewed drafts". If these edits go in, something like "and revised the report's framing" would be accurate. Left for you two to decide.
3. **Optional further cut:** Table 2's known-mixture columns now support only one sentence of text (H5 fails before reconstruction matters). Dropping them would save space. Not done, since it's your data table.
