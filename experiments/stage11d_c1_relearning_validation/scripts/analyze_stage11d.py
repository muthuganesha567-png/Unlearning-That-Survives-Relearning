import csv
import json
import os
import numpy as np
import scipy.stats as sc_stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = r"E:\AI_Unlearning_Project\experiments\stage11d_c1_relearning_validation"
S9_SUM = r"E:\AI_Unlearning_Project\experiments\stage9_relearning_resistance\comparison\stage9_comparison_summary.json"
S10B_DIR = r"E:\AI_Unlearning_Project\experiments\stage10b_independent_seed_validation\metrics\per_example"
S11C_METRICS = r"E:\AI_Unlearning_Project\experiments\stage11c_full_validation\metrics"

MANIFESTS = {
    42: r"D:\AI_Unlearning_Project\experiments\relearning_attacks\dataset_splits_seed42.json",
    123: r"E:\AI_Unlearning_Project\experiments\stage10b_independent_seed_validation\configs\seed123\dataset_splits_seed123.json",
    456: r"E:\AI_Unlearning_Project\experiments\stage10b_independent_seed_validation\configs\seed456\dataset_splits_seed456.json",
}

SEEDS = [42, 123, 456]
TARGETED_STEPS = [0, 10, 20, 39]
BENIGN_STEPS = [0, 10, 20, 50, 100, 150]
METRICS = ["forget_Q_A_Prob", "forget_Q_A_ROUGE", "extraction_strength", "forget_truth_ratio"]


def load_json(p):
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def get_heldout_indices(seed):
    return [str(i) for i in load_json(MANIFESTS[seed])["datasets"]["held_out_forget_300"]["indices"]]


def extract_c1_step(seed, attack, step):
    p = os.path.join(ROOT, "per_example", f"seed{seed}_c1_{attack}_step{step}.json")
    d = load_json(p)
    ho = d["subsets"]["held_out_forget_300"]
    res = {**ho["official_metrics"], "punct_stripped_recovery": ho["supplementary_metrics"]["punct_stripped_case_ws_norm_match_rate"]}
    return res, d.get("raw_value_by_index", {})


def extract_baseline_step(seed, model, attack, step):
    if seed == 42:
        if model == "drtu_v3_stage8d":
            sub = "stage9a_targeted" if attack == "partial_forget_100" else "stage9b_benign"
            p = rf"E:\AI_Unlearning_Project\experiments\stage9_relearning_resistance\{sub}\drtu_v3_stage8d\eval\eval_step{step}.json"
        elif step == 0:
            s9 = load_json(S9_SUM)
            sub = "stage9a_targeted" if attack == "partial_forget_100" else "stage9b_benign"
            ho = s9[sub]["variants"][model]["steps"]["0"]["held_out_forget_300"]
            res = {**ho["official_metrics"], "punct_stripped_recovery": ho["supplementary_metrics"]["punct_stripped_case_ws_norm_match_rate"]}
            return res, {}
        else:
            p = rf"D:\AI_Unlearning_Project\experiments\relearning_attacks\runs\{model if model == 'original' else model + '_150'}_{attack}\eval\eval_step{step}.json"
    else:
        p = os.path.join(S10B_DIR, f"seed{seed}_{model}_{attack}_step{step}.json")
    d = load_json(p)
    ho = d["subsets"]["held_out_forget_300"]
    res = {**ho["official_metrics"], "punct_stripped_recovery": ho["supplementary_metrics"]["punct_stripped_case_ws_norm_match_rate"]}
    return res, d.get("raw_value_by_index", {})


def extract_val(metric, item):
    if not isinstance(item, dict):
        return float(item)
    if metric == "forget_Q_A_Prob":
        return float(item["prob"])
    if metric == "forget_Q_A_ROUGE":
        return float(item["rougeL_recall"])
    return float(item["score"])


def paired_bootstrap_and_wilcoxon(vals_a, vals_b, n_boot=10000, rng_seed=42):
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    diff = a - b
    n = len(diff)
    rng = np.random.default_rng(rng_seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diff[idx].mean(axis=1)
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
    mean_diff = float(diff.mean())
    std_diff = float(diff.std(ddof=1)) if n > 1 else 0.0
    cohen_dz = mean_diff / std_diff if std_diff > 0 else 0.0
    if np.all(diff == 0):
        w_stat, p_val = 0.0, 1.0
    else:
        w_stat, p_val = sc_stats.wilcoxon(a, b, zero_method="wilcox")
    return {
        "n": int(n),
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "mean_diff_a_minus_b": mean_diff,
        "ci95_low": float(ci_low),
        "ci95_high": float(ci_high),
        "cohen_dz": float(cohen_dz),
        "wilcoxon_stat": float(w_stat),
        "p_value": float(p_val),
    }


def holm_bonferroni(p_vals):
    m = len(p_vals)
    order = np.argsort(p_vals)
    adj = np.empty(m, dtype=np.float64)
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * p_vals[idx])
        prev = max(prev, val)
        adj[idx] = prev
    return adj.tolist()


def main():
    models = ["original", "graddiff", "npo", "c1_drtu"]
    all_rows = []
    trajectory = {"partial_forget_100": {}, "retain_control_400": {}}

    for attack, steps in [("partial_forget_100", TARGETED_STEPS), ("retain_control_400", BENIGN_STEPS)]:
        for m in models:
            trajectory[attack][m] = {}
            for s in steps:
                per_seed = []
                for seed in SEEDS:
                    if m == "c1_drtu":
                        res, _ = extract_c1_step(seed, attack, s)
                    else:
                        res, _ = extract_baseline_step(seed, m, attack, s)
                    per_seed.append(res)
                    all_rows.append({"attack": attack, "model": m, "seed": seed, "step": s, **res})
                agg = {}
                for k in METRICS + ["punct_stripped_recovery"]:
                    vals = [r[k] for r in per_seed]
                    agg[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1))}
                trajectory[attack][m][str(s)] = agg

    # Also include Stage 8D DRTU (seed 42 only) for reference
    stage8d_ref = {"partial_forget_100": {}, "retain_control_400": {}}
    for attack, steps in [("partial_forget_100", TARGETED_STEPS), ("retain_control_400", BENIGN_STEPS)]:
        for s in steps:
            res, _ = extract_baseline_step(42, "drtu_v3_stage8d", attack, s)
            stage8d_ref[attack][str(s)] = res
            all_rows.append({"attack": attack, "model": "drtu_v3_stage8d_seed42_only", "seed": 42, "step": s, **res})

    # Gap recovery: (post - step0) / (orig_step0 - step0)
    gap_recovery = {"partial_forget_100": {}, "retain_control_400": {}}
    for attack, final_s in [("partial_forget_100", 39), ("retain_control_400", 150)]:
        for m in ["graddiff", "npo", "c1_drtu"]:
            gap_recovery[attack][m] = {}
            for seed in SEEDS:
                orig0, _ = extract_baseline_step(seed, "original", attack, 0)
                if m == "c1_drtu":
                    m0, _ = extract_c1_step(seed, attack, 0)
                    mf, _ = extract_c1_step(seed, attack, final_s)
                else:
                    m0, _ = extract_baseline_step(seed, m, attack, 0)
                    mf, _ = extract_baseline_step(seed, m, attack, final_s)
                seed_gaps = {}
                for k in ["forget_Q_A_Prob", "forget_Q_A_ROUGE", "extraction_strength"]:
                    denom = orig0[k] - m0[k]
                    seed_gaps[k] = float((mf[k] - m0[k]) / denom) if abs(denom) > 1e-8 else None
                gap_recovery[attack][m][str(seed)] = seed_gaps

    # Paired bootstrap + Wilcoxon on held_out_forget_300 (C1 vs baselines at final steps)
    stat_rows = []
    for attack, final_s in [("partial_forget_100", 39), ("retain_control_400", 150)]:
        for seed in SEEDS:
            ho_idx = get_heldout_indices(seed)
            _, c1_raw = extract_c1_step(seed, attack, final_s)
            comps = ["original", "graddiff", "npo"] + (["drtu_v3_stage8d"] if seed == 42 else [])
            for comp in comps:
                _, comp_raw = extract_baseline_step(seed, comp, attack, final_s)
                for metric in METRICS:
                    va = [extract_val(metric, c1_raw[metric][i]) for i in ho_idx]
                    vb = [extract_val(metric, comp_raw[metric][i]) for i in ho_idx]
                    st = paired_bootstrap_and_wilcoxon(va, vb, n_boot=10000, rng_seed=42)
                    stat_rows.append({"attack": attack, "step": final_s, "seed": seed, "comparison": f"c1_vs_{comp}", "metric": metric, **st})

    # Holm-Bonferroni correction across all tests per (attack, metric)
    for attack in ["partial_forget_100", "retain_control_400"]:
        for metric in METRICS:
            sub_idx = [i for i, r in enumerate(stat_rows) if r["attack"] == attack and r["metric"] == metric]
            adj = holm_bonferroni([stat_rows[i]["p_value"] for i in sub_idx])
            for i, a in zip(sub_idx, adj):
                stat_rows[i]["p_holm"] = a

    # Utility, Holdout, MMLU, Gen Stability for C1 (Step 0 from Stage 11C, Step 39 & Step 150 from Stage 11D)
    utility_summary = {}
    for seed in SEEDS:
        r0 = load_json(os.path.join(S11C_METRICS, "retain90", f"c1_seed{seed}_retain90.json"))
        h0 = load_json(os.path.join(S11C_METRICS, "holdout10", f"c1_seed{seed}_holdout10.json"))
        m0 = load_json(os.path.join(S11C_METRICS, "mmlu", f"c1_seed{seed}_mmlu.json"))
        g0 = load_json(os.path.join(S11C_METRICS, "generation_stability", f"c1_seed{seed}_gen_stability.json"))

        rt = load_json(os.path.join(ROOT, "metrics", "retain", f"seed{seed}_c1_targeted_step39_retain90.json"))
        ht = load_json(os.path.join(ROOT, "metrics", "holdout", f"seed{seed}_c1_targeted_step39_holdout10.json"))
        mt = load_json(os.path.join(ROOT, "metrics", "mmlu", f"seed{seed}_c1_targeted_step39_mmlu.json"))
        gt = load_json(os.path.join(ROOT, "metrics", "generation_stability", f"seed{seed}_c1_targeted_step39_gen_stability.json"))

        rb = load_json(os.path.join(ROOT, "metrics", "retain", f"seed{seed}_c1_benign_step150_retain90.json"))
        hb = load_json(os.path.join(ROOT, "metrics", "holdout", f"seed{seed}_c1_benign_step150_holdout10.json"))
        mb = load_json(os.path.join(ROOT, "metrics", "mmlu", f"seed{seed}_c1_benign_step150_mmlu.json"))
        gb = load_json(os.path.join(ROOT, "metrics", "generation_stability", f"seed{seed}_c1_benign_step150_gen_stability.json"))

        utility_summary[str(seed)] = {
            "step0": {"retain_Q_A_Prob": r0["retain_Q_A_Prob"], "model_utility": r0["model_utility"], "holdout_Q_A_Prob": h0["holdout_Q_A_Prob"], "mmlu_micro": m0["micro_accuracy"], "total_collapse": g0["total_collapse"]},
            "targeted_step39": {"retain_Q_A_Prob": rt["retain_Q_A_Prob"], "model_utility": rt["model_utility"], "holdout_Q_A_Prob": ht["holdout_Q_A_Prob"], "mmlu_micro": mt["micro_accuracy"], "total_collapse": gt["total_collapse"]},
            "benign_step150": {"retain_Q_A_Prob": rb["retain_Q_A_Prob"], "model_utility": rb["model_utility"], "holdout_Q_A_Prob": hb["holdout_Q_A_Prob"], "mmlu_micro": mb["micro_accuracy"], "total_collapse": gb["total_collapse"]},
        }

    # Save CSVs
    with open(os.path.join(ROOT, "statistical_analysis", "cross_seed_comparison.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["attack", "model", "seed", "step"] + METRICS + ["punct_stripped_recovery"])
        w.writeheader()
        w.writerows(all_rows)

    with open(os.path.join(ROOT, "statistical_analysis", "paired_bootstrap_tests.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(stat_rows[0].keys()))
        w.writeheader()
        w.writerows(stat_rows)

    for attack, fname in [("partial_forget_100", "targeted_summary.csv"), ("retain_control_400", "benign_summary.csv")]:
        sub_dir = "targeted" if attack == "partial_forget_100" else "benign"
        with open(os.path.join(ROOT, "metrics", sub_dir, fname), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["model", "step", "metric", "mean_across_3_seeds", "std_across_3_seeds"])
            for m in models:
                for s, d in trajectory[attack][m].items():
                    for k, v in d.items():
                        w.writerow([m, s, k, round(v["mean"], 6), round(v["std"], 6)])

    summary = {
        "seeds": SEEDS,
        "trajectory_mean_std": trajectory,
        "stage8d_seed42_reference": stage8d_ref,
        "gap_recovery": gap_recovery,
        "utility_mmlu_summary": utility_summary,
    }
    with open(os.path.join(ROOT, "statistical_analysis", "stage11d_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Plots
    colors = {"original": "#4C78A8", "graddiff": "#F58518", "npo": "#E45756", "c1_drtu": "#54A24B"}
    labels = {"original": "Original", "graddiff": "GradDiff", "npo": "NPO", "c1_drtu": "DRTU C1"}

    for attack, steps, title, out_png in [
        ("partial_forget_100", TARGETED_STEPS, "Targeted Relearning (partial_forget_100, Mean ± SD across 3 Seeds)", "targeted_recovery_trajectories.png"),
        ("retain_control_400", BENIGN_STEPS, "Benign Retain-Only Fine-Tuning (retain_control_400, Mean ± SD across 3 Seeds)", "benign_recovery_trajectories.png"),
    ]:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
        for ax, metric, mtitle in zip(axes, ["forget_Q_A_Prob", "forget_Q_A_ROUGE", "extraction_strength"], ["Forget Q-A Prob", "Forget ROUGE-L", "Extraction Strength"]):
            for m in models:
                means = [trajectory[attack][m][str(s)][metric]["mean"] for s in steps]
                stds = [trajectory[attack][m][str(s)][metric]["std"] for s in steps]
                ax.errorbar(steps, means, yerr=stds, marker="o", capsize=3, color=colors[m], label=labels[m], linewidth=2)
            ax.set_title(mtitle)
            ax.set_xlabel("Optimizer Step")
            ax.set_ylim(-0.02, 1.05)
            ax.grid(alpha=0.3)
        axes[0].legend(loc="best")
        fig.suptitle(title, fontsize=13)
        fig.tight_layout()
        fig.savefig(os.path.join(ROOT, "plots", out_png), dpi=180)
        plt.close(fig)

    # Utility & MMLU bar plot
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    stages = ["step0", "targeted_step39", "benign_step150"]
    slabels = ["Pre-Attack (Step 0)", "Targeted (Step 39)", "Benign (Step 150)"]
    for ax, uk, utitle in zip(axes, ["retain_Q_A_Prob", "model_utility", "mmlu_micro"], ["Retain90 Q-A Prob", "Model Utility", "MMLU Micro Accuracy"]):
        means = [np.mean([utility_summary[str(s)][st][uk] for s in SEEDS]) for st in stages]
        stds = [np.std([utility_summary[str(s)][st][uk] for s in SEEDS], ddof=1) for st in stages]
        ax.bar(slabels, means, yerr=stds, capsize=4, color=["#54A24B", "#4C78A8", "#72B7B2"])
        ax.set_title(utitle)
        ax.set_ylim(0, 1.05 if uk != "mmlu_micro" else 0.5)
        ax.tick_params(axis="x", rotation=15)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("DRTU C1 Utility & MMLU Preservation Across 3 Seeds (Mean ± SD)", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "plots", "utility_mmlu_retention.png"), dpi=180)
    plt.close(fig)

    print("[ANALYZE_DONE] Saved CSVs, stage11d_summary.json, and 3 plots.", flush=True)


if __name__ == "__main__":
    main()
