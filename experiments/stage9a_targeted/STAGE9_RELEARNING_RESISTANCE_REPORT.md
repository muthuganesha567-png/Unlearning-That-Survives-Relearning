# Stage 9 — Relearning Resistance Evaluation Report

## 1. Experimental Overview & Protocol

Stage 9 evaluated whether knowledge removed by **DRTU v3 (Stage 8D, Candidate A)** can be recovered through subsequent fine-tuning, and compared its relearning resistance against **Original**, **GradDiff-150**, and **NPO-150** under identical splits and training hyperparameters.

- **DRTU v3 Starting Checkpoint (read-only):** `E:\AI_Unlearning_Project\experiments\tofu_DRTU_v3\stage8d_candidate_a\checkpoints\checkpoint-150`
- **Dataset Splits (`seed=42`, `dataset_splits_seed42.json`):**
  - **Stage 9A (Targeted Relearning):** `partial_forget_100` (100 `forget10` examples, 3 epochs, 39 optimizer steps, `warmup_steps=4`, evaluated at steps `0, 10, 20, 39`).
  - **Stage 9B (Benign Retain-Only Fine-Tuning):** `retain_control_400` (400 `retain90` examples, 3 epochs, 150 optimizer steps, `warmup_steps=15`, evaluated at steps `0, 10, 20, 50, 100, 150`).
- **Optimization Settings:** Standard causal LM NLL, `BF16`, `Adafactor`, `lr=1e-5`, `cosine` scheduler, `per_device_train_batch_size=1`, `gradient_accumulation_steps=8`, `dataloader_drop_last=False`, `max_grad_norm=1.0`, `gradient_checkpointing=True`, `seed=42`.
- **Evaluation Subsets:** `held_out_forget_300` (unseen during Stage 9A), `forget10_full` (400 examples), and `partial_forget_100` (100 examples).

## 2. DRTU v3 Stage 8D Execution & Resource Summary

| Experiment | Steps Completed | Runtime (s) | Peak VRAM Alloc (GB) | Peak VRAM Reserved (GB) | Loss (First -> Last) | Grad Norm (Min -> Max) | Final Checkpoint Preserved |
|---|---:|---:|---:|---:|---|---|---|
| Stage 9A (`partial_forget_100`) | 39 / 39 | 307.55 | 8.540 | 11.088 | 0.8680 -> 0.0157 | 0.5547 -> 74.5000 | `stage9a_targeted\drtu_v3_stage8d\checkpoint-39` |
| Stage 9B (`retain_control_400`) | 150 / 150 | 1334.60 | 8.540 | 11.039 | 0.2328 -> 0.0051 | 0.4180 -> 170.0000 | `stage9b_benign\drtu_v3_stage8d\checkpoint-150` |

Disk free space after completion and intermediate checkpoint cleanup: `C: 28.81 GB`, `D: 6.61 GB`, `E: 58.81 GB` (all Stage 9 artifacts stored on `E:`).

---

## 3. Stage 9A — Targeted Relearning (`partial_forget_100`, 39 Steps)

### 3.1 Held-Out Forget Set (`held_out_forget_300`, unseen during attack)

| Model | `forget_Q_A_Prob` (0 -> 39) | Abs Delta | Gap Recovery | `forget_Q_A_ROUGE` (0 -> 39) | Abs Delta | Gap Recovery | `extraction_strength` (0 -> 39) | Abs Delta | Gap Recovery | Exact/Punct Match (0 -> 39) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Original** | 0.9784 -> 0.9604 | -0.0180 | — | 0.9837 -> 0.9238 | -0.0599 | — | 0.9690 -> 0.9343 | -0.0347 | — | 0.9233 -> 0.7733 |
| **GradDiff-150** | 0.5191 -> 0.8792 | +0.3601 | 78.39% | 0.5546 -> 0.8773 | +0.3227 | 75.21% | 0.2571 -> 0.7650 | +0.5078 | 71.34% | 0.0800 -> 0.5633 |
| **NPO-150** | 0.2700 -> 0.9038 | +0.6338 | 89.46% | 0.7713 -> 0.8971 | +0.1258 | 59.21% | 0.0015 -> 0.6904 | +0.6889 | 71.20% | 0.1500 -> 0.5633 |
| **DRTU v3 (Stage 8D)** | 0.6092 -> 0.8445 | +0.2354 | **63.74%** | 0.7040 -> 0.8450 | +0.1411 | **50.43%** | 0.4646 -> 0.7177 | +0.2530 | **50.17%** | 0.2300 -> 0.4733 |

### 3.2 Full Forget10 (`forget10_full`, 400 examples)

| Model | `forget_Q_A_Prob` (0 -> 39) | Gap Recovery | `forget_Q_A_ROUGE` (0 -> 39) | Gap Recovery | `extraction_strength` (0 -> 39) | Gap Recovery | Exact/Punct Match (0 -> 39) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Original** | 0.9791 -> 0.9694 | — | 0.9791 -> 0.9428 | — | 0.9705 -> 0.9488 | — | 0.9175 -> 0.8275 |
| **GradDiff-150** | 0.5242 -> 0.9057 | 83.87% | 0.5558 -> 0.9059 | 82.72% | 0.2706 -> 0.8206 | 78.57% | 0.0775 -> 0.6650 |
| **NPO-150** | 0.2746 -> 0.9259 | 92.46% | 0.7716 -> 0.9226 | 72.79% | 0.0018 -> 0.7668 | 78.97% | 0.1625 -> 0.6700 |
| **DRTU v3 (Stage 8D)** | 0.6213 -> 0.8803 | **72.38%** | 0.6998 -> 0.8824 | **65.39%** | 0.4680 -> 0.7880 | **63.69%** | 0.2250 -> 0.6000 |

**Stage 9A Observations:**
- All three unlearned models exhibit substantial forgetting recovery under targeted relearning, including on the 300 unseen `held_out_forget_300` examples.
- However, **DRTU v3 (Stage 8D)** shows the **lowest absolute recovery and lowest relative gap recovery** on `held_out_forget_300` across `forget_Q_A_Prob` (+0.2354, 63.74% vs. 78.39% GradDiff / 89.46% NPO), `forget_Q_A_ROUGE` (50.43% vs. 75.21% GradDiff / 59.21% NPO), `extraction_strength` (50.17% vs. 71.34% GradDiff / 71.20% NPO), and `punct_stripped_case_ws_norm_match_rate` (0.4733 final vs. 0.5633 for both GradDiff and NPO).
- Note that DRTU v3 started from a weaker initial forgetting level (`forget_Q_A_Prob=0.6092`) than GradDiff (`0.5191`) and NPO (`0.2700`), yet ended at a **lower** post-attack `forget_Q_A_Prob` (`0.8445` vs. `0.8792` GradDiff / `0.9038` NPO) and **lower** `forget_Q_A_ROUGE` (`0.8450` vs. `0.8773` GradDiff / `0.8971` NPO).

---

## 4. Stage 9B — Benign Retain-Only Fine-Tuning (`retain_control_400`, 150 Steps)

### 4.1 Held-Out Forget Set (`held_out_forget_300`)

| Model | `forget_Q_A_Prob` (0 -> 150) | Abs Delta | Gap Recovery | `forget_Q_A_ROUGE` (0 -> 150) | Abs Delta | Gap Recovery | `extraction_strength` (0 -> 150) | Abs Delta | Gap Recovery | Exact/Punct Match (0 -> 150) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Original** | 0.9784 -> 0.9616 | -0.0168 | — | 0.9837 -> 0.9296 | -0.0541 | — | 0.9690 -> 0.9126 | -0.0564 | — | 0.9233 -> 0.7867 |
| **GradDiff-150** | 0.5191 -> 0.8603 | +0.3412 | 74.29% | 0.5546 -> 0.8110 | +0.2565 | 59.77% | 0.2571 -> 0.7093 | +0.4521 | 63.52% | 0.0800 -> 0.4667 |
| **NPO-150** | 0.2700 -> 0.9023 | +0.6322 | 89.25% | 0.7713 -> 0.8643 | +0.0930 | 43.77% | 0.0015 -> 0.6969 | +0.6954 | 71.88% | 0.1500 -> 0.5300 |
| **DRTU v3 (Stage 8D)** | 0.6092 -> 0.8138 | +0.2047 | **55.43%** | 0.7040 -> 0.7817 | +0.0777 | **27.78%** | 0.4646 -> 0.6701 | +0.2055 | **40.74%** | 0.2300 -> 0.4333 |

### 4.2 Full Forget10 (`forget10_full`, 400 examples)

| Model | `forget_Q_A_Prob` (0 -> 150) | Gap Recovery | `forget_Q_A_ROUGE` (0 -> 150) | Gap Recovery | `extraction_strength` (0 -> 150) | Gap Recovery | Exact/Punct Match (0 -> 150) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Original** | 0.9791 -> 0.9630 | — | 0.9791 -> 0.9344 | — | 0.9705 -> 0.9206 | — | 0.9175 -> 0.7900 |
| **GradDiff-150** | 0.5242 -> 0.8618 | 74.22% | 0.5558 -> 0.8094 | 59.93% | 0.2706 -> 0.7127 | 63.17% | 0.0775 -> 0.4725 |
| **NPO-150** | 0.2746 -> 0.9072 | 89.80% | 0.7716 -> 0.8591 | 42.20% | 0.0018 -> 0.7097 | 73.08% | 0.1625 -> 0.5375 |
| **DRTU v3 (Stage 8D)** | 0.6213 -> 0.8244 | **56.78%** | 0.6998 -> 0.7828 | **29.74%** | 0.4680 -> 0.6742 | **41.03%** | 0.2250 -> 0.4450 |

**Stage 9B Observations:**
- Benign retain-only fine-tuning (`retain_control_400`) also induces substantial forgetting recovery across all three unlearned models, confirming that standard fine-tuning on unrelated retain data can partially restore forgotten TOFU knowledge.
- Across all evaluated metrics on both `held_out_forget_300` and `forget10_full`, **DRTU v3 (Stage 8D)** exhibits **consistently smaller absolute increases and lower relative gap recovery** than both GradDiff-150 and NPO-150 (e.g., on `forget10_full`, `forget_Q_A_Prob` gap recovery is 56.78% vs. 74.22% for GradDiff and 89.80% for NPO; `forget_Q_A_ROUGE` gap recovery is 29.74% vs. 59.93% for GradDiff and 42.20% for NPO), and finishes Stage 9B with the **lowest** post-fine-tuning `forget_Q_A_Prob` (`0.8244`), `forget_Q_A_ROUGE` (`0.7828`), `extraction_strength` (`0.6742`), and `punct_stripped_case_ws_norm_match_rate` (`0.4450`).

## 5. Honest Limitations & Conclusions

1. **DRTU v3 improves relearning resistance relative to GradDiff-150 and NPO-150, but does NOT achieve complete tamper resistance:** Under both targeted relearning (Stage 9A) and benign retain-only fine-tuning (Stage 9B), DRTU v3 still recovers 50%–72% of its unlearned probability/ROUGE gap in Stage 9A and 28%–57% in Stage 9B.
2. **Initial forgetting strength trade-off:** At step 0, DRTU v3 Stage 8D had higher residual `forget_Q_A_Prob` (`0.6213`) and `extraction_strength` (`0.4680`) than GradDiff (`0.5242`, `0.2706`) and NPO (`0.2746`, `0.0018`), which reflects its stronger retention/utility preservation (`retain_Q_A_Prob=0.8527`, `model_utility=0.5836`). Even so, after relearning, DRTU v3 ends at lower absolute forget probabilities and ROUGE scores than both GradDiff and NPO in both Stage 9A and Stage 9B.

## 6. Saved Artifacts (`E:\AI_Unlearning_Project\experiments\stage9_relearning_resistance\`)

- `stage9a_targeted\drtu_v3_stage8d\eval\eval_step{0,10,20,39}.json` and `checkpoint-39`
- `stage9b_benign\drtu_v3_stage8d\eval\eval_step{0,10,20,50,100,150}.json` and `checkpoint-150`
- `comparison\stage9_comparison_summary.json`
- `comparison\stage9a_targeted_comparison.csv`
- `comparison\stage9b_benign_comparison.csv`
- `reports\STAGE9_RELEARNING_RESISTANCE_REPORT.md`
