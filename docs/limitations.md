# Scientific Limitations

1. **Single Training Seed (`seed=42`):** Bootstrap confidence intervals (`10,000` iterations) quantify example-level sampling uncertainty across the 300 `held_out_forget_300` examples, not variance across independent training seeds.
2. **Partial Tamper Resistance:** DRTU v3 reduces relearning recovery relative to GradDiff-150 and NPO-150, but still recovers 50%–64% of its unlearned gap in Stage 9A and 28%–55% in Stage 9B.
3. **Incomplete Post-Attack Utility Evaluation:** Stage 9A did not re-evaluate Retain, Holdout, or MMLU post-attack; Stage 9B evaluated Retain and Holdout at Steps 0 and 150 without post-attack MMLU.
4. **Missing Reference Logs:** `forget_quality` and `privleak` could not be computed due to missing retain-only reference logs.
5. **Model & Dataset Scope:** Findings apply to `Llama-3.2-1B-Instruct` on TOFU under the tested `Adafactor` fine-tuning schedules.
