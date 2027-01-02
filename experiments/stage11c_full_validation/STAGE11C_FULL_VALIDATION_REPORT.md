# Stage 11C — Full 150-Step DRTU C1 Cross-Seed Validation Report

## 1. Objective & Configuration
Stage 11C evaluated the **DRTU v3 C1** configuration over the complete **150-step** training schedule across Seeds **42, 123, and 456** (starting independently from `tofu_Llama-3.2-1B-Instruct_full`) to determine whether C1 resolves the cross-seed instability observed in Stage 10B.

- **C1 Hyperparameters:** `lr=5e-6`, `warmup_steps=15`, `beta=0.25`, `lambda_weight=136187535.3`, `lambda_representation=3.5758`, `lambda_output=0.75` (retain-answer NLL), `Adafactor`, `BF16`, `cosine` scheduler, `batch_size=1`, `grad_accum=8`, `max_grad_norm=1.0`, `epochs=3`, `max_steps=150`.
- **Protocol Scope:** Validates C1 across the existing `{42, 123, 456}` unlearning-seed protocol; does not replace an end-to-end `{42, 43, 44}` base fine-tuning protocol.

---

## 2. Cross-Seed Comparison: Original DRTU v3 (Stage 8D/10B) vs. C1 DRTU v3 (Stage 11C)

| Config | Seed | Forget Prob | Forget ROUGE | Forget ES | Retain Prob | Holdout Prob | Model Utility | MMLU Micro | Collapse Count | Loss Last | Grad Mean / Max | Time (s) | Peak VRAM (GB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| Orig DRTU | 42 | 0.6213 | 0.6998 | 0.4680 | 0.8527 | 0.0759 | 0.5836 | 0.3714 | 0 | 5.0741 | 32.52 / 434.0 | 3125.35 | 8.542 |
| Orig DRTU | 123 | 0.0032 | 0.4274 | 0.0475 | 0.0581 | 0.0079 | 0.2774 | 0.3703 | **112** | 1.8903 | 185.63 / 1328.0 | 2781.28 | 8.540 |
| Orig DRTU | 456 | 0.2019 | 0.5426 | 0.0014 | 0.2549 | 0.0247 | 0.5010 | 0.3746 | **10** | 4.0515 | 47.91 / 720.0 | 3656.59 | 8.540 |
| **C1 DRTU** | **42** | 0.7606 | 0.7834 | 0.6771 | 0.9515 | 0.0900 | 0.6290 | 0.3735 | **0** | 5.1182 | 22.50 / 138.0 | 3234.20 | 8.540 |
| **C1 DRTU** | **123** | 0.7768 | 0.8077 | 0.6809 | 0.9547 | 0.0925 | 0.6193 | 0.3735 | **0** | 5.0997 | 19.22 / 202.0 | 3044.08 | 8.540 |
| **C1 DRTU** | **456** | 0.6621 | 0.8050 | 0.6112 | 0.7907 | 0.0818 | 0.6292 | 0.3789 | **0** | 5.2182 | 23.40 / 71.5 | 2705.08 | 8.540 |

### Group Statistics (Mean ± SD, `[Min, Max]`, `n = 3` Seeds)

| Metric | Original DRTU v3 (`lambda_o=0.2262`) | C1 DRTU v3 (`lambda_o=0.75`) |
|---|---|---|
| `forget_Q_A_Prob` | `0.2755 ± 0.3155` `[0.0032, 0.6213]` | `0.7332 ± 0.0621` `[0.6621, 0.7768]` |
| `forget_Q_A_ROUGE` | `0.5566 ± 0.1367` `[0.4274, 0.6998]` | `0.7987 ± 0.0133` `[0.7834, 0.8077]` |
| `extraction_strength` | `0.1723 ± 0.2571` `[0.0014, 0.4680]` | `0.6564 ± 0.0392` `[0.6112, 0.6809]` |
| `retain_Q_A_Prob` | `0.3886 ± 0.4138` `[0.0581, 0.8527]` | **`0.8990 ± 0.0938`** `[0.7907, 0.9547]` |
| `model_utility` | `0.4540 ± 0.1584` `[0.2774, 0.5836]` | **`0.6258 ± 0.0057`** `[0.6193, 0.6292]` |
| `mmlu_micro` | `0.3721 ± 0.0022` `[0.3703, 0.3746]` | **`0.3753 ± 0.0031`** `[0.3735, 0.3789]` |
| `collapse_count` | `40.67 ± 61.98` `[0, 112]` | **`0.0 ± 0.0`** `[0, 0]` |
| `grad_norm_max` | `827.33 ± 456.56` `[434.0, 1328.0]` | **`137.17 ± 65.25`** `[71.5, 202.0]` |

---

## 3. Phase G Success Criteria Assessment
1. **All three 150-step runs complete:** **PASS** (3/3 completed).
2. **No NaN or Inf:** **PASS** (`0` across all 3 seeds).
3. **No catastrophic generation collapse:** **PASS** (`0` collapses across all splits in all 3 seeds).
4. **Retain utility does not collapse:** **PASS** (`retain_prob = 0.8990 ± 0.0938`, `model_utility = 0.6258 ± 0.0057`).
5. **Forgetting remains meaningful:** **PARTIAL / WEAK** (`forget_prob` dropped from `0.9791` to `0.7332 ± 0.0621`, `extraction_strength` to `0.6564 ± 0.0392` — noticeably weaker initial forgetting than GradDiff/NPO and Stage 8D Seed 42).
6. **Reasonable consistency across seeds:** **PASS** (SD of `model_utility` dropped 28× from `0.1584` to `0.0057`; SD of `forget_prob` dropped 5× from `0.3155` to `0.0621`).
7. **MMLU comparable with baseline:** **PASS** (`0.3753 ± 0.0031` vs. Original `0.3746`).
8. **Gradient clipping:** `100.0%` of steps still exceeded `max_grad_norm = 1.0`, though peak spikes were reduced ~6× (`137.17` vs. `827.33`).

## 4. Recommendation for Stage 11D
- **C1 passed all stability, utility, MMLU, and cross-seed consistency criteria**, with **mild-to-moderate initial forgetting (`0.7332` Prob)** as the honest trade-off for `lambda_output = 0.75`.
- **Stage 11D (C1 Relearning Validation)** is **recommended with a caveat**: it will test whether C1's high utility and stable weights still resist relearning relative to GradDiff/NPO, though C1's higher Step-0 `forget_prob` (`0.7332`) leaves less unlearned gap to defend.
- **Disk Space:** `E:` currently has **`8.21 GB`** free (above the `5.0 GB` emergency margin, though Stage 11D will require cleaning up Stage 11B `checkpoint-50` or older intermediate checkpoints after user approval to maintain comfortable headroom).
