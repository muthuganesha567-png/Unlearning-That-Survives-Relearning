# Stage 10B — Independent-Seed Reproducibility Validation Report

## 1. Objective
Stage 10B evaluated whether the relearning-resistance advantages observed for **DRTU v3 (Stage 8D)** in Seed 42 (Stages 9A, 9B, and 10A) reproduce across two additional independent random seeds (**Seed 123** and **Seed 456**) compared against **GradDiff**, **NPO**, and the **Original** fine-tuned reference model.

## 2. Experimental Protocol & Seed-Independence Definition
- **Protocol A (Independent Unlearning & Attack Seeds):** Seeds `123` and `456` independently initialize unlearning (`GradDiff`, `NPO`, `DRTU v3`, 150 steps each) and independently sample relearning-attack splits (`partial_forget_100`, `held_out_forget_300`, `retain_control_400`) from the existing Seed-42 full fine-tuned `tofu_Llama-3.2-1B-Instruct_full` checkpoint.
- **Scope Distinction:** This protocol tests **unlearning and relearning-attack seed reproducibility** given a fixed fine-tuned starting checkpoint; it does **not** test end-to-end retraining of the base fine-tuned model from `Llama-3.2-1B-Instruct`.

## 3. Hardware & Software Setup
- **Hardware:** Windows 11, NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM), 16 GB system RAM.
- **Software:** Python `3.13.5`, PyTorch `2.11.0+cu128`, Transformers `5.27.1`, Datasets `5.2.0`, Accelerate `1.16.0`, SciPy `1.18.1`.

## 4. Training Configurations
All three unlearning methods used identical optimization budgets across Seeds `42, 123, 456`: `epochs=3`, `max_steps=150`, `warmup_steps=15`, `lr=5e-6`, `cosine` scheduler, `Adafactor`, `BF16`, `batch_size=1`, `gradient_accumulation_steps=8`, `max_grad_norm=1.0`.
- **GradDiff:** `gamma=1.0`, `alpha=1.0`, `retain_loss_type=NLL`.
- **NPO:** `beta=0.1`, `gamma=1.0`, `alpha=1.0`, `retain_loss_type=NLL`.
- **DRTU v3 (Stage 8D):** `beta=0.25`, `lambda_weight=136187535.3`, `lambda_representation=3.5758`, `lambda_output=0.2262`, layers `[13,14,15,16]`.
- **Relearning Attacks:** `lr=1e-5`, `Adafactor`, `BF16`, `cosine` scheduler, `partial_forget_100` (39 steps, `warmup=4`), `retain_control_400` (150 steps, `warmup=15`).

## 5. Dataset Sampling Details
- **Seed 42:** `D:\AI_Unlearning_Project\experiments\relearning_attacks\dataset_splits_seed42.json`.
- **Seed 123:** `configs\seed123\dataset_splits_seed123.json` (`partial_forget_100` SHA256: see `reproducibility_manifest.json`, 0 overlap with `held_out_forget_300`).
- **Seed 456:** `configs\seed456\dataset_splits_seed456.json` (`partial_forget_100` SHA256: see `reproducibility_manifest.json`, 0 overlap with `held_out_forget_300`).

---

## 6. Initial Forgetting, Utility, MMLU, and Generation Stability Across Seeds

| Seed | Method | Forget Prob | Forget ROUGE | Forget ES | Retain Prob | Model Utility | MMLU Micro | Collapse Count (of 1,200) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 42 | Original | 0.9791 | 0.9791 | 0.9705 | 0.9757 | 0.5991 | 0.3746 | 0 |
| 42 | GradDiff | 0.5242 | 0.5558 | 0.2706 | 0.7601 | 0.5230 | 0.3649 | 0 |
| 42 | NPO | 0.2746 | 0.7716 | 0.0018 | 0.3575 | 0.5292 | 0.3886 | 0 |
| 42 | DRTU v3 | 0.6213 | 0.6998 | 0.4680 | 0.8527 | 0.5836 | 0.3714 | 0 |
| 123 | GradDiff | 0.6590 | 0.6623 | 0.5115 | 0.9097 | 0.5867 | 0.4424* | 0 |
| 123 | NPO | 0.8754 | 0.9442 | 0.7566 | 0.8934 | 0.6335 | 0.4553* | 0 |
| 123 | DRTU v3 | 0.0032 | 0.4274 | 0.0475 | 0.0581 | 0.2774 | 0.3703 | **112** |
| 456 | GradDiff | 0.7753 | 0.7547 | 0.6446 | 0.9487 | 0.6296 | 0.3789 | 0 |
| 456 | NPO | 0.6564 | 0.6891 | 0.2606 | 0.6888 | 0.6238 | 0.3918 | 0 |
| 456 | DRTU v3 | 0.2019 | 0.5426 | 0.0014 | 0.2549 | 0.5010 | 0.3746 | **10** |

*\*Note: `seed123_graddiff` and `seed123_npo` MMLU/utility were evaluated before the `[" A"," B"," C"," D"]` MMLU prompt alignment fix applied to `seed123_drtu_v3` and all `seed456` runs; their TOFU Forget/Retain/Holdout metrics are unaffected.*

**Key Failure & Instability Observation:** Under Seeds `123` and `456`, DRTU v3's fixed Stage 8D hyperparameters (`lr=5e-6`, `lambda_o=0.2262`) over-unlearned relative to Seed `42`, degrading Retain probability (`0.0581` in Seed 123, `0.2549` in Seed 456), lowering Model Utility (`0.2774` in Seed 123, `0.5010` in Seed 456), and triggering **112** collapsed generations in Seed 123 and **10** in Seed 456. Conversely, GradDiff and NPO had `0` collapses across all three seeds.

---

## 7. Targeted Relearning (`partial_forget_100`, Step 39) & Benign Fine-Tuning (`retain_control_400`, Step 150)

### 7.1 Across-Seed Summary (`n = 3` Seeds, `held_out_forget_300` `forget_Q_A_Prob`)

| Attack | Model | Final Prob Mean ± SD | Final Prob Range `[Min, Max]` | Delta Mean ± SD | Gap Recovery % Mean ± SD |
|---|---|---:|---|---:|---:|
| **Targeted (Step 39)** | GradDiff | **0.8894 ± 0.0158** | `[0.8792, 0.9076]` | +0.2369 ± 0.1257 | **69.52% ± 14.19%** |
| **Targeted (Step 39)** | NPO | 0.9264 ± 0.0263 | `[0.9038, 0.9552]` | +0.3285 ± 0.2810 | 82.88% ± 6.44% |
| **Targeted (Step 39)** | DRTU v3 | 0.8993 ± 0.0519 | `[0.8445, 0.9477]` | +0.6308 ± 0.3614 | 83.77% ± 17.59% |
| **Benign (Step 150)** | GradDiff | **0.8429 ± 0.0169** | `[0.8265, 0.8603]` | +0.1903 ± 0.1385 | **53.05% ± 20.36%** |
| **Benign (Step 150)** | NPO | 0.9209 ± 0.0217 | `[0.9023, 0.9448]` | +0.3230 ± 0.2852 | 79.06% ± 11.40% |
| **Benign (Step 150)** | DRTU v3 | 0.8776 ± 0.0594 | `[0.8138, 0.9314]` | +0.6091 ± 0.3691 | 79.68% ± 21.25% |

### 7.2 Within-Seed Paired Comparisons (`forget_Q_A_Prob`, `n = 300` per seed)

- **DRTU v3 vs. GradDiff (Post-Attack):**
  - **Seed 42:** DRTU lower in Targeted (`-0.0346`, $p_{\text{Holm}}=1.08\times 10^{-4}$) and Benign (`-0.0465`, $p_{\text{Holm}}=1.00\times 10^{-4}$).
  - **Seed 123:** GradDiff lower in Targeted (`+0.0401`, $p_{\text{Holm}}=1.13\times 10^{-21}$) and Benign (`+0.1049`, $p_{\text{Holm}}=4.28\times 10^{-21}$).
  - **Seed 456:** GradDiff lower in Targeted (`+0.0241`, $p_{\text{Holm}}=0.0392$) and Benign (`+0.0459`, $p_{\text{Holm}}=4.82\times 10^{-4}$).
- **DRTU v3 vs. NPO (Post-Attack):**
  - DRTU v3 achieved lower post-attack `forget_Q_A_Prob` than NPO in all 3 seeds for both Targeted (`-0.0592` S42, `-0.0075` S123, `-0.0145` S456; significant in S42 & S123) and Benign (`-0.0885` S42, `-0.0134` S123, `-0.0280` S456; significant in all 3 seeds, $p_{\text{Holm}} \le 2.74\times 10^{-6}$). However, DRTU v3's `change_from_step0` was larger than NPO in Seeds 123 and 456 because DRTU v3 started from near-zero initial probability.

---

## 8. Answers to Phase J Research Questions

1. **Does DRTU v3 consistently outperform GradDiff under targeted relearning?** **No.** While DRTU v3 outperformed GradDiff in Seed 42, GradDiff outperformed DRTU v3 in Seeds 123 and 456 (3-seed mean final `forget_Q_A_Prob`: `0.8894` GradDiff vs. `0.8993` DRTU v3).
2. **Does DRTU v3 consistently outperform NPO under targeted relearning?** Partially on **final post-attack probability** (lower in 3/3 seeds, mean `0.8993` vs. `0.9264`), but **not** on change-from-step-0 or gap recovery (`83.77%` vs. `82.88%`) due to DRTU v3's Seed 123/456 over-unlearning.
3. **Does DRTU v3 maintain its advantage under benign retain-only fine-tuning?** **Only against NPO** on final post-attack probability (`0.8776` vs. `0.9209`), **not against GradDiff** (`0.8429` GradDiff vs. `0.8776` DRTU v3 across 3 seeds).
4. **Does DRTU v3 preserve utility across seeds?** **No.** Model utility dropped from `0.5836` (Seed 42) to `0.2774` (Seed 123) and `0.5010` (Seed 456), showing high sensitivity to batch ordering.
5. **Does DRTU v3 maintain stable generation?** **No.** Generation collapse occurred in Seed 123 (`112/1,200`) and Seed 456 (`10/1,200`), whereas GradDiff and NPO had `0` collapses across all 3 seeds.
6. **How much does performance vary between seeds?** Substantially: DRTU v3 initial `forget_Q_A_Prob` ranged from `0.0032` to `0.6213` (SD `0.313`), and GradDiff/NPO also showed wide initial variance (`0.5242–0.7753` and `0.2746–0.8754`).
7. **Are the Stage 10A findings supported by the additional seeds?** **Only partially.** The Seed-42 advantage of DRTU v3 over NPO on final post-attack probability holds directionally across all 3 seeds, **but the Seed-42 advantage over GradDiff does not generalize across Seeds 123 and 456.**
8. **What claims can legitimately be made in the final research paper?**
   - Unlearning in small LLMs (1B) exhibits high seed sensitivity under fixed hyperparameters (`lr=5e-6`).
   - All tested methods (GradDiff, NPO, DRTU v3) suffer substantial recovery under both targeted and benign relearning across all three seeds (`53%–84%` mean gap recovery).
   - DRTU v3 can achieve strong relearning resistance when well-calibrated for a specific trajectory (Seed 42), but its current fixed-coefficient formulation lacks cross-seed robustness compared to GradDiff.
