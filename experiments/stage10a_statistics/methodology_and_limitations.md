# Stage 10A — Methodology and Statistical Limitations

## 1. Alignment & Scientific Controls
- **Dataset Split Verification:** Loaded `D:\AI_Unlearning_Project\experiments\relearning_attacks\dataset_splits_seed42.json`. Verified `held_out_forget_300` (`n = 300`) and `partial_forget_100` (`n = 100`) have **zero overlap** (`len(set(held300) & set(part100)) == 0`), preventing train/evaluation leakage in Stage 9A.
- **Per-Example Verification:** Loaded `12,000` per-example records across `4` models (`original`, `graddiff_150`, `npo_150`, `drtu_v3_stage8d`), `10` total checkpoints (`4` in Stage 9A: `0, 10, 20, 39`; `6` in Stage 9B: `0, 10, 20, 50, 100, 150`), and `300` identical `held_out_forget_300` example IDs. Verified identical normalized `ground_truth` strings across all 40 model-checkpoint pairs.
- **Independent Analysis:** Stage 9A and Stage 9B are analyzed completely independently; neither models nor checkpoints are treated as independent samples.

## 2. Statistical Methods
- **Descriptive Statistics:** Mean, median, sample standard deviation (`ddof=1`), min, max, and `n = 300` per `(stage, model, checkpoint, metric)`.
- **Paired Bootstrap Confidence Intervals:** `10,000` iterations (`seed = 42`) resampling the `300` example indices *with replacement* identically across models (preserving example-level pairing). Reported 95% percentile CIs (`[2.5%, 97.5%]`) for both **post-attack values** and **change from step 0 (`val(t) - val(0)`)**, as well as ratio-of-means **gap recovery**.
- **Hypothesis Testing:**
  - Continuous metrics (`forget_Q_A_Prob`, `forget_Q_A_ROUGE`, `extraction_strength`) and `change_from_step0` deltas: Two-sided **Wilcoxon signed-rank test** (`zero_method="wilcox"`) and **10,000-iteration paired sign-flip permutation test** (`seed = 42`).
  - Binary post-attack recovery (`punct_stripped_recovery`): Exact two-sided **McNemar's test** (`scipy.stats.binomtest` on discordant pairs).
- **Multiple-Comparison Correction:** **Holm-Bonferroni** step-down adjustment applied both across the final-step family (`8` tests per `(stage, eval_mode)`) and across the full stage checkpoint-by-metric family.
- **Effect Sizes:** Paired Cohen's $d_z = \bar{d} / s_d$ and rank-biserial correlation $r$.
- **Gap Recovery Formula:** Preserved the exact Stage 9 formula: `(post_attack_mean - step0_mean) / (original_step0_mean - step0_mean)`, bootstrapped as a paired ratio of means.

## 3. Limitations & Missing Per-Example Data
1. **Single Training Seed (`seed = 42`):** Bootstrap CIs and paired tests quantify uncertainty across the `300` evaluated examples, **not** variance across independent training seeds. Population-level generalization across training seeds cannot be claimed without multi-seed replication.
2. **Retain / Holdout / Utility Per-Example Availability:**
   - For **Stage 9A**, `retain_perturbed`, `holdout10`, and `MMLU` were not evaluated post-attack (unavailable).
   - For **Stage 9B**, `retain_perturbed` (`n=400`) and `holdout10` (`n=400`) were evaluated at Step 0 and Step 150 in `retain_holdout_evals/`, which saved aggregate metrics and generation-quality summaries rather than per-example `value_by_index` arrays; therefore, paired bootstrap CIs and Wilcoxon tests were not fabricated for Retain/Holdout, and `MMLU` was not re-evaluated post-attack.
3. **Baseline Step-0 Differences:** `DRTU v3 (Stage 8D)` started with higher residual Step-0 `forget_Q_A_Prob` (`0.6092`) than `GradDiff-150` (`0.5191`) and `NPO-150` (`0.2700`), which is why both **post-attack values** and **change from step 0** are reported side-by-side.
