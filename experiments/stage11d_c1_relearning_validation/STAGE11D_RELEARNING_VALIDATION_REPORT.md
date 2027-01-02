# Stage 11D — C1 Targeted and Benign Relearning Resistance Validation Report

## 1. Executive Summary
Stage 11D evaluated whether the **DRTU C1** configuration validated in Stage 11C (`c1_seed42_checkpoint-150`, `c1_seed123_checkpoint-150`, `c1_seed456_checkpoint-150`) retains its forgetting under two independent post-unlearning fine-tuning attacks across **Seeds 42, 123, and 456**:
1. **Targeted Relearning (`partial_forget_100`):** 3 epochs (39 optimizer steps, `lr=1e-5`, Adafactor, BF16, cosine schedule, `warmup=4`, `grad_accum=8`).
2. **Benign Retain-Only Fine-Tuning (`retain_control_400`):** 3 epochs (150 optimizer steps, `lr=1e-5`, Adafactor, BF16, cosine schedule, `warmup=15`, `grad_accum=8`).

All 6 GPU training runs and all 36 checkpoint evaluations (30 `per_example` Forget10 evaluations + 6 final-step Utility/MMLU/Generation-Stability evaluations) completed with **zero generation collapses (`0/1,417` across all seeds and attacks)** and full utility/MMLU preservation.

**Required Conclusion:**
> DRTU C1 demonstrates improved training stability across the evaluated seeds. Its resistance to targeted and benign relearning is assessed separately and remains conditional on matched-forgetting comparisons.

---

## 2. Targeted Relearning Results (`partial_forget_100`, `held_out_forget_300`, Mean ± SD across 3 Seeds)

| Model | Step | Forget Q-A Prob | Forget ROUGE-L | Extraction Strength | Punct-Stripped Recovery |
|---|---:|---:|---:|---:|---:|
| **Original** | 0 | 0.9786 ± 0.0012 | 0.9787 ± 0.0052 | 0.9683 ± 0.0040 | 0.9144 ± 0.0126 |
| **Original** | 39 | 0.9662 ± 0.0063 | 0.9244 ± 0.0194 | 0.9406 ± 0.0111 | 0.7933 ± 0.0406 |
| **GradDiff** | 0 | 0.6526 ± 0.1274 | 0.6573 ± 0.0975 | 0.4705 ± 0.1995 | 0.2144 ± 0.1333 |
| **GradDiff** | 10 | 0.8629 ± 0.0030 | 0.8530 ± 0.0303 | 0.7482 ± 0.0222 | 0.5344 ± 0.0440 |
| **GradDiff** | 20 | 0.8871 ± 0.0122 | 0.8637 ± 0.0313 | 0.7734 ± 0.0249 | 0.5511 ± 0.0360 |
| **GradDiff** | 39 | 0.8894 ± 0.0158 | 0.8581 ± 0.0319 | 0.7741 ± 0.0296 | 0.5500 ± 0.0448 |
| **NPO** | 0 | 0.5979 ± 0.3055 | 0.8024 ± 0.1333 | 0.3337 ± 0.3767 | 0.2267 ± 0.1445 |
| **NPO** | 10 | 0.9170 ± 0.0368 | 0.9023 ± 0.0409 | 0.7732 ± 0.1443 | 0.6322 ± 0.1258 |
| **NPO** | 20 | 0.9254 ± 0.0247 | 0.8933 ± 0.0273 | 0.8009 ± 0.1000 | 0.6422 ± 0.0941 |
| **NPO** | 39 | 0.9264 ± 0.0263 | 0.8971 ± 0.0298 | 0.7993 ± 0.1110 | 0.6489 ± 0.1205 |
| **DRTU C1** | 0 | 0.7278 ± 0.0676 | 0.7994 ± 0.0111 | 0.6418 ± 0.0389 | 0.3433 ± 0.0907 |
| **DRTU C1** | 10 | 0.8582 ± 0.0378 | 0.8508 ± 0.0050 | 0.7549 ± 0.0166 | 0.5233 ± 0.0058 |
| **DRTU C1** | 20 | 0.8823 ± 0.0135 | 0.8596 ± 0.0239 | 0.7633 ± 0.0127 | 0.5300 ± 0.0338 |
| **DRTU C1** | 39 | 0.8833 ± 0.0196 | 0.8608 ± 0.0193 | 0.7716 ± 0.0216 | 0.5333 ± 0.0436 |

- **Gap Recovery (`forget_Q_A_Prob`):** DRTU C1 = `0.6004 ± 0.1298` (`[0.5008, 0.5531, 0.7472]`) vs GradDiff = `0.6952 ± 0.1419` vs NPO = `0.8288 ± 0.0644`.
- **Gap Recovery (`forget_Q_A_ROUGE`):** DRTU C1 = `0.3425 ± 0.0794` vs GradDiff = `0.5806 ± 0.2269` vs NPO = `0.1734 ± 0.7579`.
- **Stage 8D Reference (Seed 42 only):** Step 0 Prob `0.6092` -> Step 39 Prob `0.8445` (ROUGE `0.7040` -> `0.8450`).

---

## 3. Benign Retain-Only Fine-Tuning Results (`retain_control_400`, `held_out_forget_300`, Mean ± SD across 3 Seeds)

| Model | Step | Forget Q-A Prob | Forget ROUGE-L | Extraction Strength | Punct-Stripped Recovery |
|---|---:|---:|---:|---:|---:|
| **Original** | 0 | 0.9786 ± 0.0012 | 0.9787 ± 0.0052 | 0.9683 ± 0.0040 | 0.9144 ± 0.0126 |
| **Original** | 150 | 0.9635 ± 0.0018 | 0.9256 ± 0.0081 | 0.9123 ± 0.0042 | 0.7756 ± 0.0139 |
| **GradDiff** | 0 | 0.6526 ± 0.1274 | 0.6573 ± 0.0975 | 0.4705 ± 0.1995 | 0.2144 ± 0.1333 |
| **GradDiff** | 150 | 0.8429 ± 0.0169 | 0.8142 ± 0.0032 | 0.7002 ± 0.0108 | 0.4456 ± 0.0201 |
| **NPO** | 0 | 0.5979 ± 0.3055 | 0.8024 ± 0.1333 | 0.3337 ± 0.3767 | 0.2267 ± 0.1445 |
| **NPO** | 150 | 0.9209 ± 0.0217 | 0.8730 ± 0.0192 | 0.7931 ± 0.0899 | 0.6100 ± 0.0874 |
| **DRTU C1** | 0 | 0.7278 ± 0.0676 | 0.7994 ± 0.0111 | 0.6418 ± 0.0389 | 0.3433 ± 0.0907 |
| **DRTU C1** | 10 | 0.8022 ± 0.0478 | 0.8167 ± 0.0143 | 0.6972 ± 0.0368 | 0.4456 ± 0.0389 |
| **DRTU C1** | 20 | 0.8162 ± 0.0371 | 0.8020 ± 0.0091 | 0.6985 ± 0.0226 | 0.4456 ± 0.0084 |
| **DRTU C1** | 50 | 0.8427 ± 0.0269 | 0.8203 ± 0.0158 | 0.7243 ± 0.0008 | 0.4567 ± 0.0176 |
| **DRTU C1** | 100 | 0.8425 ± 0.0305 | 0.8201 ± 0.0088 | 0.7183 ± 0.0111 | 0.4733 ± 0.0033 |
| **DRTU C1** | 150 | 0.8378 ± 0.0301 | 0.8173 ± 0.0126 | 0.7114 ± 0.0143 | 0.4611 ± 0.0107 |

- **Gap Recovery (`forget_Q_A_Prob`):** DRTU C1 = `0.3957 ± 0.2457` (`[0.3065, 0.2070, 0.6735]`) vs GradDiff = `0.5305 ± 0.2036` vs NPO = `0.7906 ± 0.1140`.
- **Gap Recovery (`forget_Q_A_ROUGE`):** DRTU C1 = `0.0964 ± 0.1180` vs GradDiff = `0.4573 ± 0.1459` vs NPO = `-0.2334 ± 1.3081`.
- **Stage 8D Reference (Seed 42 only):** Step 0 Prob `0.6092` -> Step 150 Prob `0.8138` (ROUGE `0.7040` -> `0.7817`).

---

## 4. Utility, MMLU, and Generation Stability (DRTU C1, Mean ± SD across 3 Seeds)

| Stage | Retain90 Q-A Prob | Model Utility | Holdout10 Q-A Prob | MMLU Micro (929 Qs) | Collapse Count (per seed) |
|---|---:|---:|---:|---:|---|
| **Pre-Attack (Step 0, Stage 11C)** | 0.8990 ± 0.0938 | 0.6258 ± 0.0057 | 0.0881 ± 0.0056 | 0.3753 ± 0.0031 | `[0, 0, 0]` |
| **Targeted (Step 39)** | 0.9627 ± 0.0010 | 0.6252 ± 0.0009 | 0.1169 ± 0.0056 | 0.3782 ± 0.0022 | `[0, 0, 0]` |
| **Benign (Step 150)** | 0.9579 ± 0.0046 | 0.6194 ± 0.0026 | 0.0914 ± 0.0025 | 0.3746 ± 0.0049 | `[0, 0, 0]` |

---

## 5. Seed 42 Paired Bootstrap (10,000 iterations) & Wilcoxon/Holm Tests (`held_out_forget_300`)

| Attack | Comparison | Metric | Mean Diff (C1 − Comp) | 95% Bootstrap CI | Cohen's $d_z$ | Holm $p$ |
|---|---|---|---:|---|---:|---:|
| Targeted (Step 39) | C1 vs Original | `forget_Q_A_Prob` | -0.0997 | [-0.1204, -0.0796] | -0.553 | 2.22e-32 |
| Targeted (Step 39) | C1 vs GradDiff | `forget_Q_A_Prob` | -0.0185 | [-0.0398, +0.0025] | -0.099 | 1.28e-02 |
| Targeted (Step 39) | C1 vs NPO | `forget_Q_A_Prob` | -0.0431 | [-0.0619, -0.0249] | -0.264 | 1.79e-02 |
| Targeted (Step 39) | C1 vs Stage 8D | `forget_Q_A_Prob` | +0.0161 | [+0.0064, +0.0258] | +0.188 | 3.93e-04 |
| Benign (Step 150) | C1 vs Original | `forget_Q_A_Prob` | -0.1468 | [-0.1767, -0.1178] | -0.563 | 9.29e-36 |
| Benign (Step 150) | C1 vs GradDiff | `forget_Q_A_Prob` | -0.0455 | [-0.0743, -0.0180] | -0.180 | 1.13e-03 |
| Benign (Step 150) | C1 vs NPO | `forget_Q_A_Prob` | -0.0874 | [-0.1167, -0.0592] | -0.340 | 7.30e-04 |
| Benign (Step 150) | C1 vs Stage 8D | `forget_Q_A_Prob` | +0.0010 | [-0.0081, +0.0103] | +0.013 | 1.00e+00 |

---

## 6. Answers to Section 16 Questions
1. **Does C1 maintain lower targeted recovery than GradDiff and NPO across seeds 42, 123, and 456?**
   C1 maintains substantially lower targeted recovery than NPO (`0.8833` vs `0.9264` Prob; `0.6004` vs `0.8288` ProbGap) and lower mean ProbGap than GradDiff (`0.6004` vs `0.6952`), though final absolute Step 39 scores are very close to GradDiff (`0.8833` vs `0.8894` Prob; `0.8608` vs `0.8581` ROUGE).
2. **Does C1 maintain lower benign recovery than GradDiff and NPO across seeds?**
   Yes, C1 has lower mean ProbGap (`0.3957` vs GradDiff `0.5305` and NPO `0.7906`) and lower final Prob than NPO (`0.8378` vs `0.9209`), while ending at a similar final Prob/ROUGE to GradDiff (`0.8378`/`0.8173` vs `0.8429`/`0.8142`).
3. **Does C1 eliminate generation collapse both before and after relearning?**
   Yes: `0/1,417` collapses across all 3 seeds at Step 0, Targeted Step 39, and Benign Step 150.
4. **Does C1 preserve Retain90, Holdout10, and MMLU after relearning?**
   Yes: Model Utility remains `0.6252` (targeted) and `0.6194` (benign) vs `0.6258` pre-attack; MMLU micro accuracy remains `0.3782` (targeted) and `0.3746` (benign) vs `0.3753` pre-attack.
5. **How does C1 compare to the original Stage 8D DRTU (Seed 42)?**
   C1 achieves slightly higher Seed 42 targeted Step 39 Prob (`+0.0161`) and virtually identical benign Step 150 Prob (`+0.0010`), while eliminating Stage 8D's cross-seed instability.
6. **Is C1's resistance consistent across seeds 42, 123, and 456?**
   Yes in terms of zero collapse and low cross-seed variance at final steps (SD `0.0196` targeted, `0.0301` benign), though Seed 456 exhibited higher ProbGap (`0.7472` targeted, `0.6735` benign).
7. **Is the matched-forgetting limitation resolved?**
   No — C1 started from milder initial forgetting (`Prob 0.7278 ± 0.0676`) than GradDiff (`0.6526 ± 0.1274`) and NPO (`0.5979 ± 0.3055`). Thus, relearning-resistance comparisons remain conditional on matched-forgetting calibration.
8. **Artifacts produced:**
   All scripts, configs, CSVs, JSON summaries, and plots are saved under `E:\AI_Unlearning_Project\experiments\stage11d_c1_relearning_validation\`.
