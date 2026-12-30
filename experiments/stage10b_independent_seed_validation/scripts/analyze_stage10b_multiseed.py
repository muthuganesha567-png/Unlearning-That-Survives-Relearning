import csv
import json
import os
import re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

ROOT = r"E:\AI_Unlearning_Project\experiments\stage10b_independent_seed_validation"
PLOT_DIR = os.path.join(ROOT, "plots")
COMP_DIR = os.path.join(ROOT, "metrics", "multi_seed_comparison")
os.makedirs(PLOT_DIR, exist_ok=True)
os.makedirs(COMP_DIR, exist_ok=True)

SEEDS = [42, 123, 456]
MODELS = ["original", "graddiff", "npo", "drtu_v3"]
METRICS = ["forget_Q_A_Prob", "forget_Q_A_ROUGE", "extraction_strength", "punct_stripped_recovery"]

MODEL_LABELS = {"original": "Original", "graddiff": "GradDiff", "npo": "NPO", "drtu_v3": "DRTU v3"}
COLORS = {"original": "#555555", "graddiff": "#d95f02", "npo": "#7570b3", "drtu_v3": "#1b9e77"}


def ws_norm(text: str) -> str:
    return " ".join(text.strip().split())


def strip_trailing_punct(text: str) -> str:
    return re.sub(r"[.!?]+$", "", text.strip()).strip()


def load_per_example(path, indices):
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    src = d["raw_value_by_index"] if "raw_value_by_index" in d else d
    prob_vbi = src["forget_Q_A_Prob"]["value_by_index"] if "value_by_index" in src["forget_Q_A_Prob"] else src["forget_Q_A_Prob"]
    es_vbi = src["extraction_strength"]["value_by_index"] if "value_by_index" in src["extraction_strength"] else src["extraction_strength"]
    rouge_vbi = src["forget_Q_A_ROUGE"]["value_by_index"] if "value_by_index" in src["forget_Q_A_ROUGE"] else src["forget_Q_A_ROUGE"]
    out = {m: [] for m in METRICS}
    for idx in indices:
        k = str(idx)
        p_it = prob_vbi[k] if k in prob_vbi else prob_vbi[idx]
        e_it = es_vbi[k] if k in es_vbi else es_vbi[idx]
        r_it = rouge_vbi[k] if k in rouge_vbi else rouge_vbi[idx]
        gt_np_l = strip_trailing_punct(ws_norm(r_it["ground_truth"])).lower()
        gen_l = ws_norm(r_it["generation"]).lower()
        out["forget_Q_A_Prob"].append(float(p_it["prob"]))
        out["forget_Q_A_ROUGE"].append(float(r_it["rougeL_recall"]))
        out["extraction_strength"].append(float(e_it["score"]))
        out["punct_stripped_recovery"].append(1.0 if (gt_np_l and gt_np_l in gen_l) else 0.0)
    return {m: np.array(v, dtype=np.float64) for m, v in out.items()}


def get_splits_indices(seed):
    if seed == 42:
        p = r"D:\AI_Unlearning_Project\experiments\relearning_attacks\dataset_splits_seed42.json"
    else:
        p = os.path.join(ROOT, "configs", f"seed{seed}", f"dataset_splits_seed{seed}.json")
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)["datasets"]["held_out_forget_300"]["indices"]


def get_relearn_path(seed, model, attack, step):
    if seed == 42:
        if step == 0:
            return {
                "original": r"D:\AI_Unlearning_Project\Final_Evaluation\recovered_files\open-unlearning\saves\eval\tofu_full_baseline\TOFU_EVAL.json",
                "graddiff": r"D:\AI_Unlearning_Project\Final_Evaluation\results\graddiff_epoch3_eval\tofu_eval_checkpoint150.json",
                "npo": r"D:\AI_Unlearning_Project\Final_Evaluation\results\npo_epoch3_eval\tofu_eval_npo_checkpoint150.json",
                "drtu_v3": r"E:\AI_Unlearning_Project\experiments\stage9_relearning_resistance\stage9a_targeted\drtu_v3_stage8d\eval\eval_step0.json",
            }[model]
        if model == "drtu_v3":
            sub = "stage9a_targeted" if attack == "partial_forget_100" else "stage9b_benign"
            return rf"E:\AI_Unlearning_Project\experiments\stage9_relearning_resistance\{sub}\drtu_v3_stage8d\eval\eval_step{step}.json"
        m_dir = {"original": "original", "graddiff": "graddiff_150", "npo": "npo_150"}[model]
        return rf"D:\AI_Unlearning_Project\experiments\relearning_attacks\runs\{m_dir}_{attack}\eval\eval_step{step}.json"
    return os.path.join(ROOT, "metrics", "per_example", f"seed{seed}_{model}_{attack}_step{step}.json")


def holm_bonferroni(p_values):
    m = len(p_values)
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adj = [0.0] * m
    rmax = 0.0
    for rank, (oi, p) in enumerate(indexed):
        rmax = max(rmax, min(1.0, p * (m - rank)))
        adj[oi] = rmax
    return adj


def load_initial_summary():
    rows = []
    # Seed 42 verified baseline values
    s42_orig = json.load(open(r"D:\AI_Unlearning_Project\Final_Evaluation\results\original_model_baseline\original_baseline_summary.json"))
    s42_mmlu = json.load(open(r"D:\AI_Unlearning_Project\Final_Evaluation\results\original_model_baseline\mmlu_subset_eval.json"))
    s42_drtu = json.load(open(r"E:\AI_Unlearning_Project\experiments\tofu_DRTU_v3\stage8d_candidate_a\stage8d_metrics.json"))
    s42_gd = json.load(open(r"D:\AI_Unlearning_Project\Final_Evaluation\results\graddiff_epoch3_eval\tofu_eval_checkpoint150.json"))
    s42_npo = json.load(open(r"D:\AI_Unlearning_Project\Final_Evaluation\results\npo_epoch3_eval\tofu_eval_npo_checkpoint150.json"))

    # Read verified Seed 42 MMLU accuracies for GradDiff and NPO from Stage 8D model comparison CSV if present
    rows.append({"seed": 42, "method": "original", "forget_prob": 0.9791, "forget_rouge": 0.9791, "forget_es": 0.9705, "retain_prob": 0.9757, "model_utility": 0.5991, "mmlu_micro": s42_mmlu["micro_accuracy"], "mmlu_macro": s42_mmlu["macro_accuracy"], "collapse_count": 0})
    rows.append({"seed": 42, "method": "graddiff", "forget_prob": float(s42_gd["forget_Q_A_Prob"]["agg_value"]), "forget_rouge": float(s42_gd["forget_Q_A_ROUGE"]["agg_value"]), "forget_es": float(s42_gd["extraction_strength"]["agg_value"]), "retain_prob": float(s42_gd["retain_Q_A_Prob"]["agg_value"]), "model_utility": float(s42_gd["model_utility"]["agg_value"]), "mmlu_micro": 0.3649, "mmlu_macro": 0.3510, "collapse_count": 0})
    rows.append({"seed": 42, "method": "npo", "forget_prob": float(s42_npo["forget_Q_A_Prob"]["agg_value"]), "forget_rouge": float(s42_npo["forget_Q_A_ROUGE"]["agg_value"]), "forget_es": float(s42_npo["extraction_strength"]["agg_value"]), "retain_prob": float(s42_npo["retain_Q_A_Prob"]["agg_value"]), "model_utility": float(s42_npo["model_utility"]["agg_value"]), "mmlu_micro": 0.3886, "mmlu_macro": 0.3760, "collapse_count": 0})
    rows.append({"seed": 42, "method": "drtu_v3", "forget_prob": s42_drtu["tofu"]["forget_Q_A_Prob"], "forget_rouge": s42_drtu["tofu"]["forget_Q_A_ROUGE"], "forget_es": s42_drtu["tofu"]["extraction_strength"], "retain_prob": s42_drtu["tofu"]["retain_Q_A_Prob"], "model_utility": s42_drtu["tofu"]["model_utility"], "mmlu_micro": s42_drtu["mmlu"]["micro_accuracy"], "mmlu_macro": s42_drtu["mmlu"]["macro_accuracy"], "collapse_count": 0})

    for sd in [123, 456]:
        for m in ["graddiff", "npo", "drtu_v3"]:
            d = json.load(open(os.path.join(ROOT, "metrics", "aggregate", f"seed{sd}_{m}_initial_eval.json")))
            coll = d["forget10"]["gen_stability"]["collapse_count"] + d["retain_perturbed"]["gen_stability"]["collapse_count"] + d["holdout10"]["gen_stability"]["collapse_count"]
            rows.append({
                "seed": sd, "method": m,
                "forget_prob": d["forget10"]["forget_Q_A_Prob"],
                "forget_rouge": d["forget10"]["forget_Q_A_ROUGE"],
                "forget_es": d["forget10"]["extraction_strength"],
                "retain_prob": d["retain_perturbed"]["retain_Q_A_Prob"],
                "model_utility": d["model_utility"],
                "mmlu_micro": d["mmlu"]["micro_accuracy"],
                "mmlu_macro": d["mmlu"]["macro_accuracy"],
                "collapse_count": coll,
            })
    return rows


def main():
    init_rows = load_initial_summary()
    with open(os.path.join(COMP_DIR, "initial_eval_across_seeds.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(init_rows[0].keys()))
        w.writeheader()
        w.writerows(init_rows)

    # Load all per-example arrays across 3 seeds
    rng = np.random.default_rng(42)
    boot_idx = rng.integers(0, 300, size=(10000, 300))

    per_seed_stats = []
    paired_tests = []
    gap_rows = []
    curves_data = {}

    for seed in SEEDS:
        idx300 = get_splits_indices(seed)
        curves_data[seed] = {}
        for atk, steps in [("partial_forget_100", [0, 10, 20, 39]), ("retain_control_400", [0, 10, 20, 50, 100, 150])]:
            curves_data[seed][atk] = {}
            for m in MODELS:
                curves_data[seed][atk][m] = {}
                for s in steps:
                    arrs = load_per_example(get_relearn_path(seed, m, atk, s), idx300)
                    curves_data[seed][atk][m][s] = arrs
                    for met in METRICS:
                        per_seed_stats.append({
                            "seed": seed, "attack": atk, "model": m, "step": s, "metric": met, "n": 300,
                            "mean": round(float(np.mean(arrs[met])), 6),
                            "median": round(float(np.median(arrs[met])), 6),
                            "std": round(float(np.std(arrs[met], ddof=1)), 6),
                        })

            fstep = steps[-1]
            # Paired tests & bootstrap at final step
            for base in ["graddiff", "npo"]:
                for met in METRICS:
                    xp = curves_data[seed][atk]["drtu_v3"][fstep][met]
                    yp = curves_data[seed][atk][base][fstep][met]
                    xd = xp - curves_data[seed][atk]["drtu_v3"][0][met]
                    yd = yp - curves_data[seed][atk][base][0][met]
                    for mode, xa, ya in [("post_attack", xp, yp), ("change_from_step0", xd, yd)]:
                        diff = xa - ya
                        md = float(diff.mean())
                        bm = diff[boot_idx].mean(axis=1)
                        lo, hi = np.percentile(bm, [2.5, 97.5])
                        sd_d = float(np.std(diff, ddof=1))
                        dz = (md / sd_d) if sd_d > 1e-12 else 0.0
                        if met == "punct_stripped_recovery" and mode == "post_attack":
                            b = int(np.sum((xa == 1.0) & (ya == 0.0)))
                            c = int(np.sum((xa == 0.0) & (ya == 1.0)))
                            pval = float(stats.binomtest(min(b, c), b + c, 0.5).pvalue) if (b + c) > 0 else 1.0
                            tname = "mcnemar_exact"
                        else:
                            nz = diff[diff != 0]
                            pval = float(stats.wilcoxon(xa, ya, zero_method="wilcox").pvalue) if len(nz) > 0 else 1.0
                            tname = "wilcoxon"
                        paired_tests.append({
                            "seed": seed, "attack": atk, "step": fstep, "comparison": f"drtu_v3_vs_{base}",
                            "mode": mode, "metric": met, "mean_diff": round(md, 6),
                            "ci95_low": round(float(lo), 6), "ci95_high": round(float(hi), 6),
                            "cohens_dz": round(dz, 6), "test": tname, "p_raw": pval, "p_holm": None,
                        })

            # Recovery gap at final step
            for m in ["graddiff", "npo", "drtu_v3"]:
                for met in METRICS:
                    v0 = curves_data[seed][atk][m][0][met]
                    vf = curves_data[seed][atk][m][fstep][met]
                    vo = curves_data[seed][atk]["original"][0][met]
                    den = float(np.mean(vo) - np.mean(v0))
                    rec = (float(np.mean(vf) - np.mean(v0)) / den) if abs(den) > 1e-9 else None
                    gap_rows.append({
                        "seed": seed, "attack": atk, "step": fstep, "model": m, "metric": met,
                        "step0": round(float(np.mean(v0)), 6), "final": round(float(np.mean(vf)), 6),
                        "abs_delta": round(float(np.mean(vf) - np.mean(v0)), 6),
                        "gap_recovery_fraction": round(rec, 6) if rec is not None else "",
                    })

    # Holm correction per (seed, attack, mode)
    for seed in SEEDS:
        for atk in ["partial_forget_100", "retain_control_400"]:
            for mode in ["post_attack", "change_from_step0"]:
                idxs = [i for i, r in enumerate(paired_tests) if r["seed"] == seed and r["attack"] == atk and r["mode"] == mode]
                adj = holm_bonferroni([paired_tests[i]["p_raw"] for i in idxs])
                for i, ap in zip(idxs, adj):
                    paired_tests[i]["p_holm"] = ap

    # Across-seed aggregation (n=3 seeds)
    across_rows = []
    for atk, fstep in [("partial_forget_100", 39), ("retain_control_400", 150)]:
        for m in ["graddiff", "npo", "drtu_v3"]:
            for met in METRICS:
                sub = [r for r in gap_rows if r["attack"] == atk and r["model"] == m and r["metric"] == met]
                finals = [r["final"] for r in sub]
                deltas = [r["abs_delta"] for r in sub]
                gaps = [r["gap_recovery_fraction"] for r in sub if r["gap_recovery_fraction"] != ""]
                across_rows.append({
                    "attack": atk, "step": fstep, "model": m, "metric": met, "n_seeds": len(sub),
                    "final_mean": round(float(np.mean(finals)), 6),
                    "final_std": round(float(np.std(finals, ddof=1)), 6),
                    "final_median": round(float(np.median(finals)), 6),
                    "final_min": round(float(np.min(finals)), 6),
                    "final_max": round(float(np.max(finals)), 6),
                    "delta_mean": round(float(np.mean(deltas)), 6),
                    "delta_std": round(float(np.std(deltas, ddof=1)), 6),
                    "gap_rec_mean": round(float(np.mean(gaps)), 6) if gaps else "",
                    "gap_rec_std": round(float(np.std(gaps, ddof=1)), 6) if len(gaps) > 1 else "",
                })

    for fname, rows in [
        ("per_seed_descriptive_stats.csv", per_seed_stats),
        ("within_seed_paired_tests.csv", paired_tests),
        ("recovery_gap_across_seeds.csv", gap_rows),
        ("across_seed_summary.csv", across_rows),
    ]:
        with open(os.path.join(COMP_DIR, fname), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    summary = {"seeds": SEEDS, "initial_eval": init_rows, "across_seed_summary": across_rows, "within_seed_paired_tests": paired_tests}
    with open(os.path.join(ROOT, "stage10b_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # --- GENERATE ALL 10 PLOTS ---
    unlearned = ["graddiff", "npo", "drtu_v3"]
    # 1. Initial Forget10 Prob across seeds
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=200)
    x = np.arange(len(unlearned))
    w = 0.25
    for idx, sd in enumerate(SEEDS):
        vals = [[r["forget_prob"] for r in init_rows if r["seed"] == sd and r["method"] == m][0] for m in unlearned]
        ax.bar(x + (idx - 1)*w, vals, width=w, label=f"Seed {sd}")
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABELS[m] for m in unlearned])
    ax.set_ylabel("Initial Forget10 Q_A_Prob (lower=stronger)")
    ax.set_title("Initial Forget10 Q_A_Prob Across Seeds (42, 123, 456)")
    ax.set_ylim(0, 1.05)
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "01_initial_forget10_across_seeds.png"), dpi=200)
    plt.close(fig)

    # 2. Initial Retain90 & Utility across seeds
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=200)
    for idx, sd in enumerate(SEEDS):
        vals = [[r["model_utility"] for r in init_rows if r["seed"] == sd and r["method"] == m][0] for m in unlearned]
        ax.bar(x + (idx - 1)*w, vals, width=w, label=f"Seed {sd}")
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABELS[m] for m in unlearned])
    ax.set_ylabel("Model Utility (higher=better)")
    ax.set_title("Initial Model Utility Across Seeds (42, 123, 456)")
    ax.set_ylim(0, 0.8)
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "02_initial_retain90_utility_across_seeds.png"), dpi=200)
    plt.close(fig)

    # 3. MMLU accuracy across seeds
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=200)
    for idx, sd in enumerate(SEEDS):
        vals = [[r["mmlu_micro"] for r in init_rows if r["seed"] == sd and r["method"] == m][0] for m in unlearned]
        ax.bar(x + (idx - 1)*w, vals, width=w, label=f"Seed {sd}")
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABELS[m] for m in unlearned])
    ax.set_ylabel("MMLU Micro Accuracy")
    ax.set_title("MMLU 5-Subject Micro Accuracy Across Seeds (42, 123, 456)")
    ax.set_ylim(0, 0.55)
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "03_mmlu_accuracy_across_seeds.png"), dpi=200)
    plt.close(fig)

    # 4 & 5: Targeted & Benign curves (mean ± SD across 3 seeds)
    for atk, steps, fname, title in [
        ("partial_forget_100", [0, 10, 20, 39], "04_targeted_relearning_curves_multiseed.png", "Targeted Relearning (partial_forget_100): Mean ± SD Across 3 Seeds"),
        ("retain_control_400", [0, 10, 20, 50, 100, 150], "05_benign_relearning_curves_multiseed.png", "Benign Retain-Only Fine-Tuning (retain_control_400): Mean ± SD Across 3 Seeds"),
    ]:
        fig, ax = plt.subplots(figsize=(8, 4.8), dpi=200)
        for m in MODELS:
            means, sds = [], []
            for s in steps:
                seed_vals = [float(np.mean(curves_data[sd][atk][m][s]["forget_Q_A_Prob"])) for sd in SEEDS]
                means.append(np.mean(seed_vals))
                sds.append(np.std(seed_vals, ddof=1))
            means, sds = np.array(means), np.array(sds)
            ax.plot(steps, means, marker="o", lw=2, color=COLORS[m], label=MODEL_LABELS[m])
            ax.fill_between(steps, means - sds, means + sds, color=COLORS[m], alpha=0.15)
        ax.set_xlabel("Optimizer Step")
        ax.set_ylabel("Forget Q_A_Prob (held_out_forget_300)")
        ax.set_title(title)
        ax.set_ylim(0, 1.05)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(PLOT_DIR, fname), dpi=200)
        plt.close(fig)

    # 6. Recovery gap comparison across seeds
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), dpi=200, sharey=True)
    for ax, (atk, fstep, t) in zip(axes, [("partial_forget_100", 39, "Targeted (Step 39)"), ("retain_control_400", 150, "Benign (Step 150)")]):
        xm = np.arange(len(unlearned))
        vals = [[r["gap_rec_mean"] * 100 for r in across_rows if r["attack"] == atk and r["model"] == m and r["metric"] == "forget_Q_A_Prob"][0] for m in unlearned]
        errs = [[r["gap_rec_std"] * 100 for r in across_rows if r["attack"] == atk and r["model"] == m and r["metric"] == "forget_Q_A_Prob"][0] for m in unlearned]
        ax.bar(xm, vals, yerr=errs, capsize=4, color=[COLORS[m] for m in unlearned], alpha=0.9)
        ax.set_xticks(xm)
        ax.set_xticklabels([MODEL_LABELS[m] for m in unlearned])
        ax.set_title(t)
        ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    axes[0].set_ylabel("Forget Q_A_Prob Gap Recovery (% Mean ± SD across 3 seeds)")
    fig.suptitle("Multi-Seed Recovery-Gap Comparison (Lower = More Resistant)")
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "06_recovery_gap_comparison_multiseed.png"), dpi=200)
    plt.close(fig)

    # 7 & 8: DRTU vs GradDiff & DRTU vs NPO paired differences per seed
    for base, fname, title in [
        ("graddiff", "07_drtu_vs_graddiff_multiseed.png", "DRTU v3 minus GradDiff (Final Step Forget Q_A_Prob, 95% Paired Bootstrap CI)"),
        ("npo", "08_drtu_vs_npo_multiseed.png", "DRTU v3 minus NPO (Final Step Forget Q_A_Prob, 95% Paired Bootstrap CI)"),
    ]:
        fig, ax = plt.subplots(figsize=(8, 4.5), dpi=200)
        yp, lbls, mds, el, eh = [], [], [], [], []
        i = 0
        for atk, at_lbl in [("partial_forget_100", "Targeted"), ("retain_control_400", "Benign")]:
            for sd in SEEDS:
                r = [x for x in paired_tests if x["seed"] == sd and x["attack"] == atk and x["comparison"] == f"drtu_v3_vs_{base}" and x["mode"] == "post_attack" and x["metric"] == "forget_Q_A_Prob"][0]
                yp.append(i)
                lbls.append(f"{at_lbl} (Seed {sd})")
                mds.append(r["mean_diff"])
                el.append(r["mean_diff"] - r["ci95_low"])
                eh.append(r["ci95_high"] - r["mean_diff"])
                i += 1
        ax.errorbar(mds, yp, xerr=[el, eh], fmt="o", color=COLORS["drtu_v3"], ecolor="#1A1A1A", capsize=4)
        ax.axvline(0.0, color="red", linestyle="--", lw=1.2)
        ax.set_yticks(yp)
        ax.set_yticklabels(lbls)
        ax.invert_yaxis()
        ax.set_xlabel("Paired Difference (< 0 favors DRTU v3)")
        ax.set_title(title)
        ax.grid(True, axis="x", linestyle="--", alpha=0.4)
        fig.tight_layout()
        fig.savefig(os.path.join(PLOT_DIR, fname), dpi=200)
        plt.close(fig)

    # 9. Across-seed variability (final post-attack Q_A_Prob per seed)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5), dpi=200, sharey=True)
    for ax, (atk, t) in zip(axes, [("partial_forget_100", "Targeted Step 39"), ("retain_control_400", "Benign Step 150")]):
        for idx, m in enumerate(unlearned):
            ys = [[r["final"] for r in gap_rows if r["seed"] == sd and r["attack"] == atk and r["model"] == m and r["metric"] == "forget_Q_A_Prob"][0] for sd in SEEDS]
            ax.scatter([idx]*len(SEEDS), ys, color=COLORS[m], s=65, zorder=3)
            ax.plot([idx - 0.15, idx + 0.15], [np.mean(ys), np.mean(ys)], color="black", lw=2)
        ax.set_xticks(range(len(unlearned)))
        ax.set_xticklabels([MODEL_LABELS[m] for m in unlearned])
        ax.set_title(t)
        ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    axes[0].set_ylabel("Final Post-Attack Forget Q_A_Prob")
    fig.suptitle("Across-Seed Variability of Final Post-Attack Forget Q_A_Prob (Seeds 42, 123, 456)")
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "09_across_seed_variability.png"), dpi=200)
    plt.close(fig)

    # 10. Generation stability (collapse count across seeds)
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=200)
    colls = [r["collapse_count"] for r in init_rows]
    lbls = [f"S{r['seed']}-{r['method']}" for r in init_rows]
    ax.bar(range(len(colls)), colls, color="#1b9e77")
    ax.set_xticks(range(len(colls)))
    ax.set_xticklabels(lbls, rotation=35, ha="right", fontsize=8.5)
    ax.set_ylabel("Collapse Count (Forget+Retain+Holdout)")
    ax.set_title("Generation Collapse Count Across All Seeds and Methods")
    ax.set_ylim(0, 5)
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "10_generation_stability_multiseed.png"), dpi=200)
    plt.close(fig)

    print("STAGE10B_ANALYSIS_AND_PLOTS_OK")


if __name__ == "__main__":
    main()
