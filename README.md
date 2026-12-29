# Unlearning that Survives Relearning: Tamper-Resistant Forgetting for Small LLMs

## Overview
This repository contains the reproducible code, configurations, evaluation scripts, statistical validation pipeline, and verified experimental results for the ML Capstone project **"Unlearning that Survives Relearning: Tamper-Resistant Forgetting for Small LLMs"**.

We evaluate whether unlearned small language models (**Meta Llama-3.2-1B-Instruct** fine-tuned on **TOFU**) retain forgetting when subjected to subsequent fine-tuning, and propose **Dual-Regularized Tamper-Resistant Unlearning (DRTU v3)** to constrain weight drift, hidden-representation drift, and retain-output likelihood simultaneously.

## Original Contributions vs. Open-Unlearning Framework
- **Existing Framework ([Open-Unlearning](https://github.com/locuslab/open-unlearning)):** Provides the TOFU dataset wrappers (`QADataset`), supervised collator (`DataCollatorForSupervisedDataset`), and official memorization/utility evaluation metrics (`probability`, `rouge`, `extraction_strength`, `truth_ratio`).
- **Our Original Contributions:**
  1. Memory-safe sequential `GradDiff` and `NPO` baseline trainers adapted for an 8 GB VRAM RTX 4060 Laptop GPU.
  2. Iterative design and failure analysis of **DRTU v1** (unbounded NLL gradient explosion at step 49) and **DRTU v2** (token-364 generative collapse), leading to **DRTU v3**.
  3. **DRTU v3** four-component objective combining reference-relative forgetting, parameter-mean weight anchoring, last-4-layer cosine representation anchoring, and retain-answer NLL output anchoring.
  4. Controlled **Stage 9A** (targeted `partial_forget_100` relearning, 39 steps) and **Stage 9B** (benign `retain_control_400` fine-tuning, 150 steps) evaluation protocols.
  5. **Stage 10A** paired CPU statistical validation (`10,000` paired bootstraps, Wilcoxon signed-rank, paired permutation, McNemar's test, Holm-Bonferroni correction across `12,000` per-example records).

## Mathematical Objective (DRTU v3)
$$L_{\text{total}}(\theta) = L_{\text{forget}}(\theta) + \lambda_w L_{\text{weight}}(\theta) + \lambda_r L_{\text{representation}}(\theta) + \lambda_o L_{\text{output}}(\theta)$$

- **$L_{\text{forget}}$:** Smooth reference-relative forgetting objective $-\frac{2}{\beta}\log\sigma(\beta(n - n_{\text{ref}}))$ over `forget10` answer tokens ($\beta = 0.25$).
- **$L_{\text{weight}}$:** Parameter-mean $L_2$ weight anchor $\frac{1}{N_p}\|\theta - \theta_0\|_2^2$ ($\lambda_w = 136{,}187{,}535.3$).
- **$L_{\text{representation}}$:** Last-4-layer (layers 13–16) cosine-similarity preservation on `retain90` answer tokens ($\lambda_r = 3.5758$).
- **$L_{\text{output}}$:** Retain-answer token-mean negative log-likelihood (NLL) anchor on `retain90` ($\lambda_o = 0.2262$).

## Key Results Summary (`held_out_forget_300` & Initial Evaluation, Seed 42)

| Model | Initial Forget Prob | Initial Utility | MMLU Micro | Stage 9A Prob (0 → 39) | Stage 9B Prob (0 → 150) |
|---|---:|---:|---:|---|---|
| **Original** | 0.9791 | 0.5991 | 0.3746 | 0.9784 → 0.9604 | 0.9784 → 0.9616 |
| **GradDiff-150** | 0.5242 | 0.5230 | 0.3649 | 0.5191 → 0.8792 | 0.5191 → 0.8603 |
| **NPO-150** | 0.2746* | 0.5292 | 0.3886 | 0.2700 → 0.9038 | 0.2700 → 0.9023 |
| **DRTU v3 (Stage 8D)** | 0.6213 | 0.5836 | 0.3714 | **0.6092 → 0.8445** | **0.6092 → 0.8138** |

*\*Note: NPO-150 achieved low official extraction strength (`0.0018`) largely due to verbose answer-continuation behavior rather than complete erasure, and recovered rapidly (`0.2700 -> 0.9038` in Stage 9A; `0.2700 -> 0.9023` in Stage 9B).*

## Limitations
1. **Single training seed (`seed=42`):** Bootstrap CIs quantify example-level uncertainty (`n=300`), not cross-seed variance.
2. **Partial resistance:** DRTU v3 reduces relearning recovery relative to GradDiff-150 and NPO-150 but does not eliminate it.
3. **Incomplete post-attack utility:** Stage 9A did not re-evaluate Retain/Holdout/MMLU; Stage 9B evaluated Retain and Holdout at Steps 0 and 150 without post-attack MMLU.
4. **Missing reference logs:** `forget_quality` and `privleak` could not be computed due to missing retain-only reference logs.

## Execution Instructions
1. Install dependencies from `requirements.txt` and clone/configure [Open-Unlearning](https://github.com/locuslab/open-unlearning).
2. Run unit tests: `python tests/test_drtu_v3.py`
3. Train DRTU v3 (Stage 8D): `python src/drtu/train_stage8d.py`
4. Evaluate Stage 8D: `python src/evaluation/eval_stage8d.py`
5. Run Stage 9 relearning attacks: `python src/evaluation/run_drtu_stage9_relearning.py --attack_type partial_forget_100` (or `retain_control_400`)
6. Run Stage 10A statistical validation: `python src/statistical_analysis/run_stage10a_analysis.py`

## Repository Structure
- `configs/`: YAML configurations for DRTU v3 and Stage 9B.
- `src/`: Baselines (`graddiff`, `npo`), DRTU v3 trainer/utils, Stage 9 evaluation, and Stage 10A statistical scripts.
- `tests/`: DRTU v3 synthetic & mathematical unit tests.
- `experiments/`: Stage 8D, Stage 9A, Stage 9B, and Stage 10A reports and dataset split indices.
- `results/`: Verified CSV tables, JSON summaries, and PNG plots.
- `docs/`: Detailed methodology, mathematical formulation, protocol, limitations, and design decisions.
- `report/`: Final academic Capstone Word report (`Final_ML_Capstone_Report.docx`).
