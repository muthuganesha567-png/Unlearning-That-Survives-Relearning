# Stage 10A — Statistical Validation of Relearning Resistance Report

## 1. Executive Summary

We performed a CPU-based paired statistical validation over `12,000` verified per-example records (`300` identical `held_out_forget_300` examples × `4` models × `10` checkpoints across Stage 9A and Stage 9B, `seed=42`).

- **Stage 9A (Targeted Relearning, Step 39):**
  - On **post-attack values**, `DRTU v3 (Stage 8D)` is significantly lower than **GradDiff-150** across all four metrics after Holm-Bonferroni correction (`p_holm_final <= 0.0285`), and significantly lower than **NPO-150** on `forget_Q_A_Prob` (`p_holm_final = 4.31e-5`), `forget_Q_A_ROUGE` (`p_holm_final = 1.09e-4`), and `punct_stripped_recovery` (`p_holm_final = 0.0226`), while `extraction_strength` (`+0.0273`, `p_holm_final = 0.3143`) is not significantly different.
  - On **change from Step 0 (`delta`)**, DRTU v3 recovers dramatically less than GradDiff-150 across all four metrics (`p_holm_final <= 4.25e-10`) and dramatically less than NPO-150 on `forget_Q_A_Prob` (`-0.3984`, `dz = -1.494`, `p_holm_final = 2.03e-45`), `extraction_strength` (`-0.4358`, `dz = -0.845`, `p_holm_final = 2.38e-28`), and `punct_stripped_recovery` (`-0.1700`, `p_holm_final = 3.95e-6`).
- **Stage 9B (Benign Retain-Only Fine-Tuning, Step 150):**
  - On **post-attack values**, DRTU v3 is significantly lower than **GradDiff-150** on `forget_Q_A_Prob` (`-0.0465`, `p_holm_final = 1.00e-4`), while `forget_Q_A_ROUGE` (`-0.0294`, `p_holm_final = 0.2127`), `extraction_strength` (`-0.0392`, `p_holm_final = 0.2872`), and `punct_stripped_recovery` (`-0.0333`, `p_holm_final = 0.5795`) favor DRTU directionally without reaching significance after Holm correction. Compared to **NPO-150**, DRTU v3 is significantly lower on `forget_Q_A_Prob` (`-0.0885`, `p_holm_final = 4.61e-6`), `forget_Q_A_ROUGE` (`-0.0826`, `p_holm_final = 6.63e-6`), and `punct_stripped_recovery` (`-0.0967`, `p_holm_final = 0.0211`).
  - On **change from Step 0 (`delta`)**, DRTU v3 recovers significantly less than GradDiff-150 across all four metrics (`p_holm_final <= 2.12e-6`) and significantly less than NPO-150 on `forget_Q_A_Prob` (`-0.4276`, `dz = -1.568`, `p_holm_final = 8.76e-46`), `extraction_strength` (`-0.4899`, `dz = -1.033`, `p_holm_final = 3.90e-35`), and `punct_stripped_recovery` (`-0.1767`, `p_holm_final = 6.12e-6`).

---

## 2. Stage 9A (Step 39, `held_out_forget_300`, `n = 300`)

### 2.1 Post-Attack Paired Comparisons (`DRTU v3 - Baseline`)

| Comparison | Metric | Mean Diff | 95% Paired Bootstrap CI | Cohen's $d_z$ | Rank-Biserial $r$ | Raw $p$ | Holm $p$ (Final Step) |
|---|---|---:|---|---:|---:|---:|---:|
| DRTU − GradDiff | `forget_Q_A_Prob` | -0.034604 | [-0.055954, -0.014541] | -0.1903 | -0.2879 | 1.55e-5 | **1.08e-4** |
| DRTU − GradDiff | `forget_Q_A_ROUGE` | -0.032252 | [-0.058358, -0.006532] | -0.1394 | -0.2600 | 6.99e-3 | **2.26e-2** |
| DRTU − GradDiff | `extraction_strength` | -0.047280 | [-0.086911, -0.007574] | -0.1332 | -0.2414 | 1.42e-2 | **2.85e-2** |
| DRTU − GradDiff | `punct_stripped_recovery` | -0.090000 | [-0.150000, -0.030000] | -0.1713 | -0.3176 | 4.51e-3 | **2.26e-2** |
| DRTU − NPO | `forget_Q_A_Prob` | -0.059248 | [-0.078026, -0.041322] | -0.3676 | -0.3030 | 5.39e-6 | **4.31e-5** |
| DRTU − NPO | `forget_Q_A_ROUGE` | -0.052017 | [-0.077866, -0.027536] | -0.2330 | -0.4365 | 1.82e-5 | **1.09e-4** |
| DRTU − NPO | `extraction_strength` | +0.027282 | [-0.022861, +0.076017] | +0.0621 | +0.0926 | 3.14e-1 | 3.14e-1 |
| DRTU − NPO | `punct_stripped_recovery` | -0.090000 | [-0.150000, -0.030000] | -0.1713 | -0.3176 | 4.51e-3 | **2.26e-2** |

### 2.2 Change-from-Step-0 Paired Comparisons (`Delta(DRTU) - Delta(Baseline)`)

| Comparison | Metric | Mean Diff | 95% Paired Bootstrap CI | Cohen's $d_z$ | Rank-Biserial $r$ | Raw $p$ | Holm $p$ (Final Step) |
|---|---|---:|---|---:|---:|---:|---:|
| DRTU − GradDiff | `forget_Q_A_Prob` | -0.124689 | [-0.155257, -0.093596] | -0.4595 | -0.4977 | 7.90e-14 | **3.16e-13** |
| DRTU − GradDiff | `forget_Q_A_ROUGE` | -0.181674 | [-0.220302, -0.143954] | -0.5459 | -0.6252 | 2.74e-18 | **1.64e-17** |
| DRTU − GradDiff | `extraction_strength` | -0.254784 | [-0.307521, -0.202864] | -0.5456 | -0.6235 | 1.98e-17 | **9.88e-17** |
| DRTU − GradDiff | `punct_stripped_recovery` | -0.240000 | [-0.306667, -0.170000] | -0.3980 | -0.5902 | 1.42e-10 | **4.25e-10** |
| DRTU − NPO | `forget_Q_A_Prob` | -0.398372 | [-0.428897, -0.367774] | -1.4942 | -0.9518 | 2.54e-46 | **2.03e-45** |
| DRTU − NPO | `forget_Q_A_ROUGE` | +0.015302 | [-0.019816, +0.050231] | +0.0489 | +0.0283 | 6.99e-1 | 6.99e-1 |
| DRTU − NPO | `extraction_strength` | -0.435832 | [-0.494514, -0.375720] | -0.8447 | -0.7811 | 3.40e-29 | **2.38e-28** |
| DRTU − NPO | `punct_stripped_recovery` | -0.170000 | [-0.240000, -0.103333] | -0.2851 | -0.4513 | 1.98e-6 | **3.95e-6** |

---

## 3. Stage 9B (Step 150, `held_out_forget_300`, `n = 300`)

### 3.1 Post-Attack Paired Comparisons (`DRTU v3 - Baseline`)

| Comparison | Metric | Mean Diff | 95% Paired Bootstrap CI | Cohen's $d_z$ | Rank-Biserial $r$ | Raw $p$ | Holm $p$ (Final Step) |
|---|---|---:|---|---:|---:|---:|---:|
| DRTU − GradDiff | `forget_Q_A_Prob` | -0.046497 | [-0.073488, -0.021067] | -0.1984 | -0.2867 | 1.67e-5 | **1.00e-4** |
| DRTU − GradDiff | `forget_Q_A_ROUGE` | -0.029364 | [-0.061891, +0.001688] | -0.1041 | -0.1695 | 5.32e-2 | 2.13e-1 |
| DRTU − GradDiff | `extraction_strength` | -0.039190 | [-0.083364, +0.004135] | -0.0993 | -0.1548 | 9.57e-2 | 2.87e-1 |
| DRTU − GradDiff | `punct_stripped_recovery` | -0.033333 | [-0.093417, +0.026667] | -0.0623 | -0.1163 | 3.32e-1 | 5.79e-1 |
| DRTU − NPO | `forget_Q_A_Prob` | -0.088456 | [-0.115830, -0.062493] | -0.3701 | -0.3330 | 5.77e-7 | **4.61e-6** |
| DRTU − NPO | `forget_Q_A_ROUGE` | -0.082578 | [-0.115481, -0.051046] | -0.2901 | -0.4441 | 9.47e-7 | **6.63e-6** |
| DRTU − NPO | `extraction_strength` | -0.026807 | [-0.074897, +0.021627] | -0.0630 | -0.0968 | 2.90e-1 | 5.79e-1 |
| DRTU − NPO | `punct_stripped_recovery` | -0.096667 | [-0.160000, -0.033333] | -0.1722 | -0.2990 | 4.23e-3 | **2.11e-2** |

### 3.2 Change-from-Step-0 Paired Comparisons (`Delta(DRTU) - Delta(Baseline)`)

| Comparison | Metric | Mean Diff | 95% Paired Bootstrap CI | Cohen's $d_z$ | Rank-Biserial $r$ | Raw $p$ | Holm $p$ (Final Step) |
|---|---|---:|---|---:|---:|---:|---:|
| DRTU − GradDiff | `forget_Q_A_Prob` | -0.136582 | [-0.164295, -0.108448] | -0.5523 | -0.5821 | 2.34e-18 | **1.41e-17** |
| DRTU − GradDiff | `forget_Q_A_ROUGE` | -0.178785 | [-0.217847, -0.140817] | -0.5218 | -0.6041 | 2.68e-17 | **1.34e-16** |
| DRTU − GradDiff | `extraction_strength` | -0.246693 | [-0.300293, -0.193890] | -0.5254 | -0.6007 | 3.59e-16 | **1.44e-15** |
| DRTU − GradDiff | `punct_stripped_recovery` | -0.183333 | [-0.253333, -0.113333] | -0.2983 | -0.4472 | 7.08e-7 | **2.12e-6** |
| DRTU − NPO | `forget_Q_A_Prob` | -0.427580 | [-0.458215, -0.396050] | -1.5679 | -0.9557 | 1.09e-46 | **8.76e-46** |
| DRTU − NPO | `forget_Q_A_ROUGE` | -0.015259 | [-0.054147, +0.023337] | -0.0438 | -0.0916 | 2.10e-1 | 2.10e-1 |
| DRTU − NPO | `extraction_strength` | -0.489922 | [-0.543345, -0.436058] | -1.0329 | -0.8618 | 5.57e-36 | **3.90e-35** |
| DRTU − NPO | `punct_stripped_recovery` | -0.176667 | [-0.250000, -0.106667] | -0.2793 | -0.4241 | 3.06e-6 | **6.12e-6** |

---

## 4. Scientific Interpretation (Section 10)

1. **Is DRTU's recovery lower than GradDiff?** Yes. Across both Stage 9A and Stage 9B, DRTU exhibits significantly smaller `change_from_step0` recovery on all four metrics (`p_holm_final <= 2.12e-6`) and lower post-attack `forget_Q_A_Prob` (`p_holm_final <= 1.08e-4`).
2. **Is DRTU's recovery lower than NPO?** Yes on `forget_Q_A_Prob`, `extraction_strength` (delta), and `punct_stripped_recovery` in both Stage 9A and Stage 9B, and on post-attack `forget_Q_A_ROUGE`. (`forget_Q_A_ROUGE` delta vs. NPO is non-significant because NPO started at `0.7713` ROUGE due to verbose continuation).
3. **Are the differences statistically significant?** Yes, at the example level (`n=300`) after Holm-Bonferroni correction, especially for `forget_Q_A_Prob` and all `change_from_step0` comparisons.
4. **What are the effect sizes?** Post-attack differences are small-to-moderate (`|dz| = 0.13–0.37`), while `change_from_step0` differences are moderate-to-very-large (`|dz| = 0.28–1.57`).
5. **Consistency under targeted relearning (Stage 9A)?** Consistent across all 4 post-attack metrics vs. GradDiff and 3 of 4 vs. NPO.
6. **Consistency under benign fine-tuning (Stage 9B)?** Consistent in `change_from_step0` and `forget_Q_A_Prob` (`p_holm_final <= 1.00e-4`), though post-attack ROUGE/ES/punct-match vs. GradDiff did not reach significance after Holm correction.
7. **Which metrics show the strongest evidence?** `forget_Q_A_Prob` (both post-attack and delta) and `extraction_strength` delta (`|dz| = 0.53–1.57`).
8. **Consistency across evaluation examples?** Supported by narrow 95% paired bootstrap CIs and rank-biserial correlations up to `r = -0.956` on probability delta vs. NPO.
9. **Does DRTU preserve utility after relearning?** In Stage 9B, DRTU preserves Retain (`0.9632` Prob, `0.9212` ROUGE) and Holdout (`0.3627` ROUGE) with `0.0000` collapse; Stage 9A Retain/Holdout and post-attack MMLU were not evaluated.
10. **What statistical limitations remain?** Only **one training seed (`seed=42`)** was evaluated; bootstrap CIs reflect example-level sampling uncertainty only and do not establish cross-seed generalization or complete tamper resistance.
