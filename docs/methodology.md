# Methodology

The research pipeline consists of five sequential phases:
1. **Base Fine-Tuning:** Full fine-tuning of `Meta Llama-3.2-1B-Instruct` on TOFU (4,000 Q&A pairs, 1,250 steps, 5 epochs, final loss `0.7347`).
2. **Unlearning Baselines:** 150-step unlearning (3 epochs, `Adafactor`, `BF16`, `lr=5e-6`, `batch_size=1`, `grad_accum=8`) using `GradDiff` and `NPO`.
3. **DRTU v3 Unlearning (Stage 8D):** 150-step unlearning with reference-relative forgetting, parameter-mean weight anchoring, last-4-layer cosine representation anchoring, and retain-answer NLL output anchoring.
4. **Relearning Attacks (Stage 9A & 9B):** Independent fine-tuning of all four models (`Original`, `GradDiff-150`, `NPO-150`, `DRTU v3`) using `Adafactor`, `BF16`, `lr=1e-5`, `seed=42` on `partial_forget_100` (39 steps) and `retain_control_400` (150 steps).
5. **Statistical Validation (Stage 10A):** Paired evaluation over `300` aligned `held_out_forget_300` examples (`12,000` records total) with `10,000` paired bootstraps, Wilcoxon signed-rank, paired permutation, McNemar's test, and Holm-Bonferroni correction.
