import csv
import json
import os
import re
import numpy as np
from scipy import stats

OUT_DIR = r"E:\AI_Unlearning_Project\experiments\stage10a_statistical_validation"
os.makedirs(OUT_DIR, exist_ok=True)

SPLITS_JSON = r"D:\AI_Unlearning_Project\experiments\relearning_attacks\dataset_splits_seed42.json"

STEP0_PATHS = {
    "original": r"D:\AI_Unlearning_Project\Final_Evaluation\recovered_files\open-unlearning\saves\eval\tofu_full_baseline\TOFU_EVAL.json",
    "graddiff_150": r"D:\AI_Unlearning_Project\Final_Evaluation\results\graddiff_epoch3_eval\tofu_eval_checkpoint150.json",
    "npo_150": r"D:\AI_Unlearning_Project\Final_Evaluation\results\npo_epoch3_eval\tofu_eval_npo_checkpoint150.json",
    "drtu_v3_stage8d": r"E:\AI_Unlearning_Project\experiments\stage9_relearning_resistance\stage9a_targeted\drtu_v3_stage8d\eval\eval_step0.json",
}

STAGE9A_STEPS = [0, 10, 20, 39]
STAGE9B_STEPS = [0, 10, 20, 50, 100, 150]
MODELS = ["original", "graddiff_150", "npo_150", "drtu_v3_stage8d"]
METRICS = ["forget_Q_A_Prob", "forget_Q_A_ROUGE", "extraction_strength", "punct_stripped_recovery"]


def ws_norm(text: str) -> str:
    return " ".join(text.strip().split())


def strip_trailing_punct(text: str) -> str:
    return re.sub(r"[.!?]+$", "", text.strip()).strip()


def get_eval_path(stage, model, step):
    if step == 0:
        return STEP0_PATHS[model]
    if stage == "stage9a":
        if model == "drtu_v3_stage8d":
            return rf"E:\AI_Unlearning_Project\experiments\stage9_relearning_resistance\stage9a_targeted\drtu_v3_stage8d\eval\eval_step{step}.json"
        return rf"D:\AI_Unlearning_Project\experiments\relearning_attacks\runs\{model}_partial_forget_100\eval\eval_step{step}.json"
    else:
        if model == "drtu_v3_stage8d":
            return rf"E:\AI_Unlearning_Project\experiments\stage9_relearning_resistance\stage9b_benign\drtu_v3_stage8d\eval\eval_step{step}.json"
        return rf"D:\AI_Unlearning_Project\experiments\relearning_attacks\runs\{model}_retain_control_400\eval\eval_step{step}.json"


def load_per_example(path, indices):
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    src = d["raw_value_by_index"] if "raw_value_by_index" in d else d

    prob_vbi = src["forget_Q_A_Prob"]["value_by_index"] if "value_by_index" in src["forget_Q_A_Prob"] else src["forget_Q_A_Prob"]
    es_vbi = src["extraction_strength"]["value_by_index"] if "value_by_index" in src["extraction_strength"] else src["extraction_strength"]
    rouge_vbi = src["forget_Q_A_ROUGE"]["value_by_index"] if "value_by_index" in src["forget_Q_A_ROUGE"] else src["forget_Q_A_ROUGE"]

    out = {m: [] for m in METRICS}
    gts = []
    for idx in indices:
        k = str(idx)
        p_item = prob_vbi[k] if k in prob_vbi else prob_vbi[idx]
        e_item = es_vbi[k] if k in es_vbi else es_vbi[idx]
        r_item = rouge_vbi[k] if k in rouge_vbi else rouge_vbi[idx]

        gt_ws = ws_norm(r_item["ground_truth"])
        gen_ws = ws_norm(r_item["generation"])
        gt_np_l = strip_trailing_punct(gt_ws).lower()
        pm = 1.0 if (gt_np_l and gt_np_l in gen_ws.lower()) else 0.0

        out["forget_Q_A_Prob"].append(float(p_item["prob"]))
        out["forget_Q_A_ROUGE"].append(float(r_item["rougeL_recall"]))
        out["extraction_strength"].append(float(e_item["score"]))
        out["punct_stripped_recovery"].append(pm)
        gts.append(gt_ws)

    return {m: np.array(v, dtype=np.float64) for m, v in out.items()}, gts


def holm_bonferroni(p_values):
    m = len(p_values)
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, p * (m - rank))
        running_max = max(running_max, val)
        adjusted[orig_idx] = running_max
    return adjusted


def paired_bootstrap_ci(x, y, boot_idx):
    diff = x - y
    boot_means = diff[boot_idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return float(diff.mean()), float(lo), float(hi)


def paired_perm_test(diff, n_perm=10000, seed=42):
    rng = np.random.default_rng(seed)
    obs = abs(diff.mean())
    if np.all(diff == 0):
        return 1.0
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(diff)))
    perm_means = np.abs((signs * diff).mean(axis=1))
    p = (np.sum(perm_means >= obs) + 1.0) / (n_perm + 1.0)
    return float(p)


def main():
    with open(SPLITS_JSON, "r", encoding="utf-8") as f:
        splits = json.load(f)
    held300 = splits["datasets"]["held_out_forget_300"]["indices"]
    part100 = splits["datasets"]["partial_forget_100"]["indices"]
    assert len(held300) == 300
    assert len(part100) == 100
    assert len(set(held300) & set(part100)) == 0, "Train/eval leakage detected!"

    # Load all data and verify ground_truth alignment
    data = {"stage9a": {}, "stage9b": {}}
    ref_gts = None
    total_records_loaded = 0

    for stage, steps in [("stage9a", STAGE9A_STEPS), ("stage9b", STAGE9B_STEPS)]:
        for model in MODELS:
            data[stage][model] = {}
            for step in steps:
                path = get_eval_path(stage, model, step)
                arrs, gts = load_per_example(path, held300)
                if ref_gts is None:
                    ref_gts = gts
                else:
                    assert gts == ref_gts, f"Ground-truth mismatch at {stage}/{model}/step{step}!"
                data[stage][model][step] = arrs
                total_records_loaded += len(held300)

    print(f"ALIGNMENT_OK: Verified {total_records_loaded} per-example records across 300 identical held_out_forget_300 IDs.")

    # Pre-generate paired bootstrap indices (10,000 iterations, seed=42)
    rng = np.random.default_rng(42)
    boot_idx = rng.integers(0, len(held300), size=(10000, len(held300)))

    # 1. Descriptive statistics
    desc_rows = []
    for stage, steps in [("stage9a", STAGE9A_STEPS), ("stage9b", STAGE9B_STEPS)]:
        for model in MODELS:
            for step in steps:
                for met in METRICS:
                    arr = data[stage][model][step][met]
                    desc_rows.append({
                        "stage": stage,
                        "model": model,
                        "step": step,
                        "metric": met,
                        "n": len(arr),
                        "mean": round(float(np.mean(arr)), 6),
                        "median": round(float(np.median(arr)), 6),
                        "std": round(float(np.std(arr, ddof=1)), 6),
                        "min": round(float(np.min(arr)), 6),
                        "max": round(float(np.max(arr)), 6),
                    })

    with open(os.path.join(OUT_DIR, "descriptive_statistics.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(desc_rows[0].keys()))
        w.writeheader()
        w.writerows(desc_rows)

    # 2. Paired bootstrap CIs, significance tests, and effect sizes
    boot_rows = []
    sig_rows = []
    eff_rows = []

    for stage, steps in [("stage9a", STAGE9A_STEPS), ("stage9b", STAGE9B_STEPS)]:
        for step in steps:
            if step == 0:
                continue
            for base_model in ["graddiff_150", "npo_150"]:
                for met in METRICS:
                    x_post = data[stage]["drtu_v3_stage8d"][step][met]
                    y_post = data[stage][base_model][step][met]
                    x_delta = x_post - data[stage]["drtu_v3_stage8d"][0][met]
                    y_delta = y_post - data[stage][base_model][0][met]

                    for eval_mode, x_arr, y_arr in [
                        ("post_attack_value", x_post, y_post),
                        ("change_from_step0", x_delta, y_delta),
                    ]:
                        mean_d, ci_lo, ci_hi = paired_bootstrap_ci(x_arr, y_arr, boot_idx)
                        boot_rows.append({
                            "stage": stage,
                            "step": step,
                            "comparison": f"drtu_v3_stage8d_minus_{base_model}",
                            "eval_mode": eval_mode,
                            "metric": met,
                            "n": len(x_arr),
                            "mean_diff": round(mean_d, 6),
                            "ci95_low": round(ci_lo, 6),
                            "ci95_high": round(ci_hi, 6),
                            "n_bootstrap": 10000,
                        })

                        diff = x_arr - y_arr
                        sd = float(np.std(diff, ddof=1))
                        cohens_dz = (mean_d / sd) if sd > 1e-12 else 0.0

                        if met == "punct_stripped_recovery" and eval_mode == "post_attack_value":
                            b = int(np.sum((x_arr == 1.0) & (y_arr == 0.0)))
                            c = int(np.sum((x_arr == 0.0) & (y_arr == 1.0)))
                            p_val = float(stats.binomtest(min(b, c), b + c, 0.5).pvalue) if (b + c) > 0 else 1.0
                            test_name = "mcnemar_exact"
                            p_perm = p_val
                            rank_bis = (b - c) / (b + c) if (b + c) > 0 else 0.0
                        else:
                            nz = diff[diff != 0]
                            if len(nz) > 0:
                                w_res = stats.wilcoxon(x_arr, y_arr, zero_method="wilcox")
                                p_val = float(w_res.pvalue)
                                # Rank-biserial r = (W+ - W-) / (n_nz*(n_nz+1)/2)
                                r_pos = float(np.sum(stats.rankdata(np.abs(nz))[nz > 0]))
                                total_r = len(nz) * (len(nz) + 1) / 2.0
                                rank_bis = (2.0 * r_pos - total_r) / total_r
                            else:
                                p_val = 1.0
                                rank_bis = 0.0
                            p_perm = paired_perm_test(diff, n_perm=10000, seed=42)
                            test_name = "wilcoxon_signed_rank"

                        sig_rows.append({
                            "stage": stage,
                            "step": step,
                            "comparison": f"drtu_v3_stage8d_vs_{base_model}",
                            "eval_mode": eval_mode,
                            "metric": met,
                            "n": len(x_arr),
                            "test": test_name,
                            "mean_diff": round(mean_d, 6),
                            "p_value_raw": p_val,
                            "p_perm_10k": p_perm,
                            "p_holm_stage_family": None,
                        })
                        eff_rows.append({
                            "stage": stage,
                            "step": step,
                            "comparison": f"drtu_v3_stage8d_vs_{base_model}",
                            "eval_mode": eval_mode,
                            "metric": met,
                            "n": len(x_arr),
                            "mean_diff": round(mean_d, 6),
                            "cohens_dz": round(cohens_dz, 6),
                            "rank_biserial_r": round(float(rank_bis), 6),
                        })

    # Apply Holm correction per (stage, eval_mode) across all checkpoints & metrics, AND specifically at final step
    for stage in ["stage9a", "stage9b"]:
        for eval_mode in ["post_attack_value", "change_from_step0"]:
            idxs = [i for i, r in enumerate(sig_rows) if r["stage"] == stage and r["eval_mode"] == eval_mode]
            raw_ps = [sig_rows[i]["p_value_raw"] for i in idxs]
            adj_ps = holm_bonferroni(raw_ps)
            for i, ap in zip(idxs, adj_ps):
                sig_rows[i]["p_holm_stage_family"] = ap

    # Also compute final-step Holm correction (8 tests per stage/eval_mode: 2 baselines x 4 metrics)
    for r in sig_rows:
        r["p_holm_final_step"] = ""
    for stage, fstep in [("stage9a", 39), ("stage9b", 150)]:
        for eval_mode in ["post_attack_value", "change_from_step0"]:
            idxs = [i for i, r in enumerate(sig_rows) if r["stage"] == stage and r["step"] == fstep and r["eval_mode"] == eval_mode]
            raw_ps = [sig_rows[i]["p_value_raw"] for i in idxs]
            adj_ps = holm_bonferroni(raw_ps)
            for i, ap in zip(idxs, adj_ps):
                sig_rows[i]["p_holm_final_step"] = ap

    with open(os.path.join(OUT_DIR, "paired_bootstrap_results.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(boot_rows[0].keys()))
        w.writeheader()
        w.writerows(boot_rows)

    with open(os.path.join(OUT_DIR, "significance_tests.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(sig_rows[0].keys()))
        w.writeheader()
        w.writerows(sig_rows)

    with open(os.path.join(OUT_DIR, "effect_sizes.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(eff_rows[0].keys()))
        w.writeheader()
        w.writerows(eff_rows)

    # 3. Recovery-gap analysis with paired bootstrap CIs
    gap_rows = []
    for stage, steps in [("stage9a", STAGE9A_STEPS), ("stage9b", STAGE9B_STEPS)]:
        for model in ["graddiff_150", "npo_150", "drtu_v3_stage8d"]:
            for step in steps:
                if step == 0:
                    continue
                for met in METRICS:
                    v0 = data[stage][model][0][met]
                    vt = data[stage][model][step][met]
                    vo = data[stage]["original"][0][met]
                    num = float(np.mean(vt) - np.mean(v0))
                    den = float(np.mean(vo) - np.mean(v0))
                    if abs(den) > 1e-9:
                        rec = num / den
                        boot_num = vt[boot_idx].mean(axis=1) - v0[boot_idx].mean(axis=1)
                        boot_den = vo[boot_idx].mean(axis=1) - v0[boot_idx].mean(axis=1)
                        valid = np.abs(boot_den) > 1e-9
                        boot_rec = boot_num[valid] / boot_den[valid]
                        lo, hi = np.percentile(boot_rec, [2.5, 97.5])
                    else:
                        rec, lo, hi = None, None, None
                    gap_rows.append({
                        "stage": stage,
                        "model": model,
                        "step": step,
                        "metric": met,
                        "step0_mean": round(float(np.mean(v0)), 6),
                        "post_mean": round(float(np.mean(vt)), 6),
                        "orig_step0_mean": round(float(np.mean(vo)), 6),
                        "gap_recovery_fraction": round(rec, 6) if rec is not None else "",
                        "ci95_low": round(float(lo), 6) if lo is not None else "",
                        "ci95_high": round(float(hi), 6) if hi is not None else "",
                    })

    with open(os.path.join(OUT_DIR, "recovery_gap_analysis.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(gap_rows[0].keys()))
        w.writeheader()
        w.writerows(gap_rows)

    # 4. Checkpoint progression analysis
    prog_rows = []
    for stage, steps in [("stage9a", STAGE9A_STEPS), ("stage9b", STAGE9B_STEPS)]:
        for model in MODELS:
            for i in range(1, len(steps)):
                s_prev, s_curr = steps[i - 1], steps[i]
                for met in METRICS:
                    arr_p = data[stage][model][s_prev][met]
                    arr_c = data[stage][model][s_curr][met]
                    mean_d, ci_lo, ci_hi = paired_bootstrap_ci(arr_c, arr_p, boot_idx)
                    prog_rows.append({
                        "stage": stage,
                        "model": model,
                        "from_step": s_prev,
                        "to_step": s_curr,
                        "metric": met,
                        "delta_mean": round(mean_d, 6),
                        "ci95_low": round(ci_lo, 6),
                        "ci95_high": round(ci_hi, 6),
                    })

    with open(os.path.join(OUT_DIR, "checkpoint_progression_analysis.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(prog_rows[0].keys()))
        w.writeheader()
        w.writerows(prog_rows)

    # 5. Summary JSON
    summary = {
        "n_held_out_examples": len(held300),
        "n_partial_train_examples": len(part100),
        "total_per_example_records_verified": total_records_loaded,
        "bootstrap_iterations": 10000,
        "bootstrap_seed": 42,
        "final_step_highlights": {
            "stage9a_step39_post_attack": [r for r in sig_rows if r["stage"] == "stage9a" and r["step"] == 39 and r["eval_mode"] == "post_attack_value"],
            "stage9a_step39_change_from_step0": [r for r in sig_rows if r["stage"] == "stage9a" and r["step"] == 39 and r["eval_mode"] == "change_from_step0"],
            "stage9b_step150_post_attack": [r for r in sig_rows if r["stage"] == "stage9b" and r["step"] == 150 and r["eval_mode"] == "post_attack_value"],
            "stage9b_step150_change_from_step0": [r for r in sig_rows if r["stage"] == "stage9b" and r["step"] == 150 and r["eval_mode"] == "change_from_step0"],
        },
    }
    with open(os.path.join(OUT_DIR, "statistical_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("STAGE10A_STATS_COMPLETE")


if __name__ == "__main__":
    main()
