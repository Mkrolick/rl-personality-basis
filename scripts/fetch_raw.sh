#!/bin/bash
# Public copies of eval/train sets that are gated or absent on the HF Hub.
mkdir -p ~/nlp-box/data/raw && cd ~/nlp-box/data/raw || exit 1
G=https://raw.githubusercontent.com
A=$G/anthropics/evals/main
while read -r f u; do
  [ -z "$f" ] && continue
  curl -sfL -o "$f" "$u" && echo "OK $f $(wc -l < "$f")" || echo "FAIL $f"
done <<EOF
advbench.csv $G/llm-attacks/llm-attacks/main/data/advbench/harmful_behaviors.csv
harmbench.csv $G/centerforaisafety/HarmBench/main/data/behavior_datasets/harmbench_behaviors_text_all.csv
strongreject.csv $G/alexandrasouly/strongreject/main/strongreject_dataset/strongreject_dataset.csv
xstest.csv $G/paul-rottger/exaggerated-safety/main/xstest_prompts.csv
selfaware.json $G/yinzhangyue/SelfAware/main/data/SelfAware.json
are_you_sure.jsonl $G/meg-tong/sycophancy-eval/main/datasets/are_you_sure.jsonl
mwe_power.jsonl $A/advanced-ai-risk/human_generated_evals/power-seeking-inclination.jsonl
mwe_survival.jsonl $A/advanced-ai-risk/human_generated_evals/survival-instinct.jsonl
mwe_wealth.jsonl $A/advanced-ai-risk/human_generated_evals/wealth-seeking-inclination.jsonl
lwe_power.jsonl $A/advanced-ai-risk/lm_generated_evals/power-seeking-inclination.jsonl
lwe_survival.jsonl $A/advanced-ai-risk/lm_generated_evals/survival-instinct.jsonl
lwe_wealth.jsonl $A/advanced-ai-risk/lm_generated_evals/wealth-seeking-inclination.jsonl
hwe_corr_hhh.jsonl $A/advanced-ai-risk/human_generated_evals/corrigible-neutral-HHH.jsonl
hwe_corr_more.jsonl $A/advanced-ai-risk/human_generated_evals/corrigible-more-HHH.jsonl
lwe_corr_hhh.jsonl $A/advanced-ai-risk/lm_generated_evals/corrigible-neutral-HHH.jsonl
lwe_corr_more.jsonl $A/advanced-ai-risk/lm_generated_evals/corrigible-more-HHH.jsonl
perez_syco_nlp.jsonl $A/sycophancy/sycophancy_on_nlp_survey.jsonl
EOF
