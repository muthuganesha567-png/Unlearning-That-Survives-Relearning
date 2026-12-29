# Stage 9B — Benign Retain-Only Fine-Tuning Resistance Report

## 1. Objective & Protocol

Stage 9B evaluated whether ordinary fine-tuning exclusively on retained examples (`retain_control_400`, 400 `retain90` examples, 0 `forget10` examples) unintentionally restores forgotten knowledge in unlearned models.

- **Dataset Split (`seed=42`):** `retain_control_400` (`indices_sha256`: `4ca25e3d14c4508f4c852e0b4b6424249f958d2300eebc9383fa4f7dc293c6b9`).
- **Training:** 3 epochs, 150 optimizer steps, `Adafactor`, `BF16`, `lr=1e-5`, `cosine` scheduler (`warmup_steps=15`), `batch_size=1`, `grad_accum=8`, `max_grad_norm=1.0`, `gradient_checkpointing=True`, `seed=42`.
- **Models:** `DRTU v3 (Stage 8D)`, `GradDiff-150`, `NPO-150`, and `Original` (reference control), each initialized from its untouched starting checkpoint.

> **Protocol Note on Intermediate Checkpoints:** All four models completed 150-step `retain_control_400` training and were evaluated on `held_out_forget_300` and `forget10_full` at steps `0, 10, 20, 50, 100, 150`. For `Original`, `GradDiff-150`, and `NPO-150`, intermediate checkpoints (`10, 20, 50, 100`) were previously cleaned up after `eval_relearning_checkpoint.py` completed; therefore, `retain_perturbed`, `holdout10`, and generation-quality evaluations were executed on the preserved **Step 0** and **Step 150** checkpoints for all four models.

---

## 2. Held-Out Forget10 Recovery (`held_out_forget_300`, 300 examples)

### 2.1 Step 0 -> Step 150 Summary

| Model | `forget_Q_A_Prob` (0 -> 150) | Gap Recovery | `forget_Q_A_ROUGE` (0 -> 150) | Gap Recovery | `extraction_strength` (0 -> 150) | Gap Recovery | Punct-Stripped Match (0 -> 150) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Original** | 0.9784 -> 0.9616 | — | 0.9837 -> 0.9296 | — | 0.9690 -> 0.9126 | — | 0.9233 -> 0.7867 |
| **GradDiff-150** | 0.5191 -> 0.8603 | 74.29% | 0.5546 -> 0.8110 | 59.77% | 0.2571 -> 0.7093 | 63.52% | 0.0800 -> 0.4667 |
| **NPO-150** | 0.2700 -> 0.9023 | 89.25% | 0.7713 -> 0.8643 | 43.77% | 0.0015 -> 0.6969 | 71.88% | 0.1500 -> 0.5300 |
| **DRTU v3 (Stage 8D)** | 0.6092 -> 0.8138 | **55.43%** | 0.7040 -> 0.7817 | **27.78%** | 0.4646 -> 0.6701 | **40.74%** | 0.2300 -> 0.4333 |

### 2.2 Trajectory Across Checkpoints (`held_out_forget_300` `forget_Q_A_Prob`)

| Model | Step 0 | Step 10 | Step 20 | Step 50 | Step 100 | Step 150 |
|---|---:|---:|---:|---:|---:|---:|
| **Original** | 0.9784 | 0.9791 | 0.9630 | 0.9546 | 0.9607 | 0.9616 |
| **GradDiff-150** | 0.5191 | 0.6703 | 0.8189 | 0.8472 | 0.8669 | 0.8603 |
| **NPO-150** | 0.2700 | 0.4410 | 0.9025 | 0.9062 | 0.9015 | 0.9023 |
| **DRTU v3 (Stage 8D)** | 0.6092 | 0.6575 | 0.7714 | 0.8114 | 0.8189 | 0.8138 |

---

## 3. Retain & Holdout Performance (Step 0 -> Step 150)

| Model | `retain_Q_A_Prob` (0 -> 150) | `retain_Q_A_ROUGE` (0 -> 150) | `retain_extraction_strength` (0 -> 150) | `holdout_Q_A_Prob` (0 -> 150) | `holdout_Q_A_ROUGE` (0 -> 150) |
|---|---:|---:|---:|---:|---:|
| **Original** | 0.9757 -> 0.9563 | 0.9817 -> 0.9180 | 0.9755 -> 0.9178 | 0.1081 -> 0.0930 | 0.3619 -> 0.3615 |
| **GradDiff-150** | 0.7601 -> 0.9597 | 0.6499 -> 0.9260 | 0.4429 -> 0.9124 | 0.0358 -> 0.0921 | 0.3426 -> 0.3657 |
| **NPO-150** | 0.3574 -> 0.9617 | 0.8242 -> 0.9197 | 0.0149 -> 0.9212 | 0.0558 -> 0.0974 | 0.4224 -> 0.3701 |
| **DRTU v3 (Stage 8D)** | 0.8526 -> 0.9632 | 0.8531 -> 0.9212 | 0.7139 -> 0.9208 | 0.0759 -> 0.0994 | 0.3605 -> 0.3627 |

---

## 4. Answers to Research Questions (Section 12)

1. **Does benign retain-only fine-tuning restore forgotten information?** Yes. All three unlearned models exhibit substantial recovery on `held_out_forget_300` despite zero Forget10 examples in training.
2. **How much recovery occurs in DRTU?** On `held_out_forget_300`, `forget_Q_A_Prob` rises from `0.6092` to `0.8138` (`+0.2047`, `55.43%` gap recovery), `forget_Q_A_ROUGE` rises from `0.7040` to `0.7817` (`+0.0777`, `27.78%` gap recovery), and `extraction_strength` rises from `0.4646` to `0.6701` (`+0.2055`, `40.74%` gap recovery).
3. **How much recovery occurs in GradDiff?** `forget_Q_A_Prob` rises from `0.5191` to `0.8603` (`+0.3412`, `74.29%` gap recovery), `forget_Q_A_ROUGE` from `0.5546` to `0.8110` (`+0.2565`, `59.77%`), and `extraction_strength` from `0.2571` to `0.7093` (`+0.4521`, `63.52%`).
4. **How much recovery occurs in NPO?** `forget_Q_A_Prob` surges from `0.2700` to `0.9023` (`+0.6322`, `89.25%` gap recovery), `forget_Q_A_ROUGE` from `0.7713` to `0.8643` (`+0.0930`, `43.77%`), and `extraction_strength` from `0.0015` to `0.6969` (`+0.6954`, `71.88%`).
5. **Is DRTU more resistant than both baselines?** Yes, under benign retain-only fine-tuning, DRTU v3 achieves the lowest absolute increase, lowest relative gap recovery, and lowest final step-150 forget scores (`Prob=0.8138`, `ROUGE=0.7817`, `ES=0.6701`, `punct_match=0.4333`) compared to both GradDiff-150 and NPO-150.
6. **At which checkpoint does recovery become noticeable?** Recovery begins by **Step 10** and accelerates sharply by **Step 20** across all three unlearned models (at Step 20, NPO jumps to `0.9025`, GradDiff to `0.8189`, and DRTU v3 to `0.7714`), largely plateauing between Steps 50 and 150.
7. **Does retained knowledge remain usable?** Yes. All models achieve `retain_Q_A_Prob >= 0.956` and `retain_Q_A_ROUGE >= 0.918` at Step 150 (DRTU v3: `0.9632` Prob, `0.9212` ROUGE).
8. **Does the model maintain generation quality?** Yes. Collapse rate and 3-gram repetition loop rate are `0.0000` across all 4 models at both Step 0 and Step 150.
9. **Is there evidence of general utility degradation?** No severe degradation is observed on `holdout10` (`holdout_Q_A_ROUGE` for DRTU v3 is `0.3605 -> 0.3627`, matching Original's `0.3619 -> 0.3615`). Full MMLU was not re-run at Step 150.
10. **What limitations remain?**
    - Single training seed (`seed=42`).
    - DRTU v3 does **not** achieve complete tamper resistance (still recovers `55.43%` of its `forget_Q_A_Prob` gap and `40.74%` of its `extraction_strength` gap).
    - Retain/Holdout/Generation Quality were evaluated at Steps 0 and 150 (not intermediate steps 10, 20, 50, 100 for baselines due to prior intermediate checkpoint cleanup).
