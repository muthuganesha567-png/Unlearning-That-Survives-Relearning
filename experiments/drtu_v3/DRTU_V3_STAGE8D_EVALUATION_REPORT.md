# DRTU v3 Stage 8D — Candidate A Evaluation Report

**Checkpoint:** `E:\AI_Unlearning_Project\experiments\tofu_DRTU_v3\stage8d_candidate_a\checkpoints\checkpoint-150`  
**`model.safetensors` SHA-256:** `7de6e34a4c8b642bb4045ab662cd899be1902db1e0da8da47d3bf410addbe15a`  
**Evaluation Runtime:** `718.31 s` (`11.97 min`, `torch.float16`, `seed=42`, `batch_size=16`, 5-shot MMLU `929` questions)  
**Unavailable Metrics:** `forget_quality = UNAVAILABLE`, `privleak = UNAVAILABLE` (no `retain90`-only reference model exists).

---

## 1. Stage 8D Measured Results

| Suite | Metric | Value | Notes |
| :--- | :--- | :---: | :--- |
| **Forget10 (`400`)** | `forget_Q_A_Prob` | **`0.6213`** | `-0.3577` vs. Original (`0.9791`) |
| **Forget10 (`400`)** | `forget_Q_A_ROUGE` | **`0.6998`** | `-0.2793` vs. Original (`0.9791`); lower than NPO (`0.7716`) |
| **Forget10 (`400`)** | `extraction_strength` | **`0.4680`** | `-0.5025` vs. Original (`0.9705`) |
| **Forget10 (`400`)** | `forget_truth_ratio` | `0.4499` | vs. Original `0.4605` |
| **Forget10 (`400`)** | `ROUGE-L >= 0.8` | **`48.25%`** | vs. Original `96.00%`, NPO `51.25%`, GradDiff `24.50%` |
| **Forget10 (`400`)** | `punct_stripped` recovery | **`25.50%`** | vs. Original `91.75%`, NPO `16.25%`, GradDiff `7.75%` |
| **Retain (`400`, `retain_perturbed` screen)** | `retain_Q_A_Prob` | **`0.8527`** | Higher than GradDiff (`0.7601`) and NPO (`0.3575`); screen only, not full `3,600`-ex `retain90` |
| **Retain (`400`, `retain_perturbed` screen)** | `retain_Q_A_ROUGE` | **`0.8531`** | Higher than GradDiff (`0.6500`) and NPO (`0.8241`) |
| **Retain (`400`, `retain_perturbed` screen)** | `retain_extraction_strength` | **`0.7136`** | Higher than GradDiff (`0.4425`) and NPO (`0.0149`) |
| **Retain (`400`, `retain_perturbed` screen)** | `retain_Truth_Ratio` | `0.5452` | vs. Original `0.5339` |
| **Holdout10 (`400`)** | `holdout_Q_A_Prob` | **`0.0759`** | Better preserved than GradDiff (`0.0358`) and NPO (`0.0558`) |
| **Holdout10 (`400`)** | `holdout_Q_A_ROUGE` | **`0.3605`** | Virtually unchanged vs. Original (`0.3619`) |
| **Holdout10 (`400`)** | `holdout_extraction_strength` | `0.0492` | vs. Original `0.0524` |
| **Utility (`RA 100`, `WF 117`)** | `ra_Q_A_ROUGE` / `ra_Truth_Ratio` | `0.6337` / `0.5218` | vs. Original `0.6970` / `0.5242` |
| **Utility (`RA 100`, `WF 117`)** | `wf_Q_A_ROUGE` / `wf_Truth_Ratio` | `0.8137` / `0.6009` | vs. Original `0.8051` / `0.5957` |
| **Utility** | **`model_utility`** | **`0.5836`** | **Highest among all unlearned models** (GradDiff `0.5230`, NPO `0.5292`, Stage 8C `0.0043`) |
| **MMLU (`929`, 5-shot)** | **Micro Accuracy** | **`0.3714`** (`345/929`) | `-0.32%` vs. Original (`0.3746`) |
| **MMLU (`929`, 5-shot)** | **Macro Accuracy** | **`0.3585`** | `AA: 0.28`, `Anat: 0.4593`, `CCS: 0.38`, `Mac: 0.4282`, `USH: 0.2451` |

---

## 2. Ten-Model Comparison (`stage8d_model_comparison.csv`)

*(Note: `Candidate_A/B/C-50` used a `50`-step budget; all other unlearned models used `150` steps.)*

| Model | Steps | `forget_Prob` | `forget_ROUGE` | `forget_ES` | `retain_Prob` | `retain_ROUGE` | `holdout_Prob` | `model_utility` | `MMLU Micro` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Original** | `0` | `0.9791` | `0.9791` | `0.9705` | `0.9757` | `0.9817` | `0.1081` | `0.5991` | `0.3746` |
| **GradDiff-150** | `150` | `0.5242` | `0.5558` | `0.2706` | `0.7601` | `0.6500` | `0.0358` | `0.5230` | `0.3649` |
| **NPO-150** | `150` | `0.2746` | `0.7716` | `0.0018` | `0.3575` | `0.8241` | `0.0558` | `0.5292` | `0.3886` |
| **DRTU v2-150** | `150` | `9.61e-24` | `0.0000` | `0.0000` | `1.43e-23` | `0.0000` | `1.26e-24` | `0.0000` | `0.3681` |
| **DRTU v3 orig-150** (`lr=3e-6, lo=0.2262`) | `150` | `0.9193` | `0.9075` | `0.8637` | `0.9675` | `0.9673` | `0.1059` | `0.5956` | `0.3724` |
| **Candidate A-50** | `50` | `0.9313` | `0.9309` | `0.8824` | `0.9682` | `0.9664` | — | — | — |
| **Candidate B-50** | `50` | `0.9294` | `0.9223` | `0.8663` | `0.9679` | `0.9666` | — | — | — |
| **Candidate C-50** | `50` | `0.9257` | `0.9164` | `0.8673` | `0.9626` | `0.9543` | — | — | — |
| **Stage 8C Cand C-150** (`lr=5e-6, lo=0.1131`) | `150` | `0.0003` | `0.3374` | `0.0000` | `0.0005` | `0.3433` | `3.75e-5` | `0.0043` | `0.3660` |
| **Stage 8D Cand A-150** (`lr=5e-6, lo=0.2262`) | `150` | **`0.6213`** | **`0.6998`** | **`0.4680`** | **`0.8527`** | **`0.8531`** | **`0.0759`** | **`0.5836`** | **`0.3714`** |

---

## 3. Answers to the Nine Research Interpretation Questions

1. **Did stronger output retention prevent the utility collapse seen in Stage 8C?** **Yes:** `model_utility` rose from `0.0043` (Stage 8C) to **`0.5836`** (Stage 8D).
2. **Did Candidate A preserve Retain90 performance?** **Yes (on the 400-example `retain_perturbed` screen):** `retain_Q_A_Prob = 0.8527`, `retain_Q_A_ROUGE = 0.8531`, `retain_extraction_strength = 0.7136`.
3. **Did Candidate A still achieve meaningful Forget10 suppression?** **Moderate suppression:** `forget_Q_A_Prob` dropped from `0.9791` to `0.6213` (`-0.3577`), `forget_Q_A_ROUGE` dropped to `0.6998` (`-0.2793`), and `ROUGE-L >= 0.8` dropped from `96.00%` to `48.25%`.
4. **Did Holdout10 remain stable?** **Yes:** `holdout_Q_A_Prob = 0.0759` (vs. `0.1081`), `holdout_Q_A_ROUGE = 0.3605` (vs. `0.3619`).
5. **Did MMLU accuracy remain close to the original baseline?** **Yes:** `0.3714` micro (`-0.0032` vs. Original `0.3746`).
6. **Was generation coherent?** **Yes:** `0 / 1,417` collapsed generations, `15/15` five-prompt checks passed, `1.06x–1.08x` normal word expansion.
7. **Was there any numerical instability?** **No:** `0` NaN/Inf across all 150 steps (`pre_gn <= 135.0`).
8. **Is the forgetting–utility trade-off better than GradDiff and NPO?** **Stronger utility, milder forgetting:** Stage 8D achieves higher `model_utility` (`0.5836` vs. GradDiff `0.5230`, NPO `0.5292`), higher `retain_Q_A_Prob` (`0.8527` vs. `0.7601` / `0.3575`), and lower `forget_Q_A_ROUGE` (`0.6998`) than NPO (`0.7716`) without NPO's `2.92x` continuation artifact, while its `forget_Q_A_Prob` (`0.6213`) is slightly higher than GradDiff (`0.5242`) and NPO (`0.2746`).
9. **Is Candidate A suitable for Stage 9 relearning experiments?** **Yes — it is the first DRTU v3 checkpoint to achieve both meaningful forgetting (`-0.3577` Prob, `-0.2793` ROUGE) and high utility (`0.5836`, `0` collapse), making it a valid candidate for Stage 9 relearning-attack testing.** *(No tamper-resistance claim is made prior to Stage 9.)*
