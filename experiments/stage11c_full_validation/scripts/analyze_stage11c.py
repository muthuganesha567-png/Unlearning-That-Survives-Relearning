import csv
import json
import os
import shutil
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = r"E:\AI_Unlearning_Project\experiments\stage11c_full_validation"
P_DIR = os.path.join(ROOT, "plots")
os.makedirs(P_DIR, exist_ok=True)

SEEDS = [42, 123, 456]
COLORS = {42: "#1b9e77", 123: "#d95f02", 456: "#7570b3"}


def load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def main():
    rows = []

    # 1. Original DRTU (Stage 8D seed42 + Stage 10B seed123/456)
    s8d_m = json.load(open(r"E:\AI_Unlearning_Project\experiments\tofu_DRTU_v3\stage8d_candidate_a\stage8d_metrics.json"))
    s8d_t = json.load(open(r"E:\AI_Unlearning_Project\experiments\tofu_DRTU_v3\stage8d_candidate_a\stage8d_training_summary.json"))
    s8d_logs = load_jsonl(r"E:\AI_Unlearning_Project\experiments\tofu_DRTU_v3\stage8d_candidate_a\logs\stage8d_training_steps.jsonl")
    s8d_gn = [float(r["grad_norm_before_clip"]) for r in s8d_logs]
    rows.append({
        "config": "orig_drtu_v3", "seed": 42,
        "forget_prob": round(s8d_m["tofu"]["forget_Q_A_Prob"], 4),
        "forget_rouge": round(s8d_m["tofu"]["forget_Q_A_ROUGE"], 4),
        "forget_es": round(s8d_m["tofu"]["extraction_strength"], 4),
        "retain_prob": round(s8d_m["tofu"]["retain_Q_A_Prob"], 4),
        "retain_rouge": round(s8d_m["tofu"]["retain_Q_A_ROUGE"], 4),
        "holdout_prob": round(s8d_m["tofu"]["holdout_Q_A_Prob"], 4),
        "holdout_rouge": round(s8d_m["tofu"]["holdout_Q_A_ROUGE"], 4),
        "model_utility": round(s8d_m["tofu"]["model_utility"], 4),
        "mmlu_micro": round(s8d_m["mmlu"]["micro_accuracy"], 4),
        "mmlu_macro": round(s8d_m["mmlu"]["macro_accuracy"], 4),
        "collapse_count": 0,
        "loss_last": round(float(s8d_logs[-1]["total_loss"]), 4),
        "grad_norm_mean": round(float(np.mean(s8d_gn)), 2),
        "grad_norm_max": round(max(s8d_gn), 2),
        "clip_freq_pct": round(100.0 * sum(1 for g in s8d_gn if g > 1.0) / len(s8d_gn), 2),
        "train_time_s": s8d_t.get("runtime_seconds", ""),
        "peak_vram_gb": s8d_t.get("peak_vram_allocated_gb", 8.54),
    })

    for sd in [123, 456]:
        ev = json.load(open(rf"E:\AI_Unlearning_Project\experiments\stage10b_independent_seed_validation\metrics\aggregate\seed{sd}_drtu_v3_initial_eval.json"))
        tr = json.load(open(rf"E:\AI_Unlearning_Project\experiments\stage10b_independent_seed_validation\resource_usage\seed{sd}_drtu_v3_train_report.json"))
        st = json.load(open(rf"E:\AI_Unlearning_Project\experiments\stage10b_independent_seed_validation\checkpoints\seed{sd}_drtu_v3_checkpoint-150\trainer_state.json"))
        lh = [x for x in st["log_history"] if "loss" in x]
        gn = [float(x["grad_norm"]) for x in lh]
        coll = ev["forget10"]["gen_stability"]["collapse_count"] + ev["retain_perturbed"]["gen_stability"]["collapse_count"] + ev["holdout10"]["gen_stability"]["collapse_count"]
        rows.append({
            "config": "orig_drtu_v3", "seed": sd,
            "forget_prob": round(ev["forget10"]["forget_Q_A_Prob"], 4),
            "forget_rouge": round(ev["forget10"]["forget_Q_A_ROUGE"], 4),
            "forget_es": round(ev["forget10"]["extraction_strength"], 4),
            "retain_prob": round(ev["retain_perturbed"]["retain_Q_A_Prob"], 4),
            "retain_rouge": round(ev["retain_perturbed"]["retain_Q_A_ROUGE"], 4),
            "holdout_prob": round(ev["holdout10"]["holdout_Q_A_Prob"], 4),
            "holdout_rouge": round(ev["holdout10"]["holdout_Q_A_ROUGE"], 4),
            "model_utility": round(ev["model_utility"], 4),
            "mmlu_micro": round(ev["mmlu"]["micro_accuracy"], 4),
            "mmlu_macro": round(ev["mmlu"]["macro_accuracy"], 4),
            "collapse_count": coll,
            "loss_last": round(float(lh[-1]["loss"]), 4),
            "grad_norm_mean": round(float(np.mean(gn)), 2),
            "grad_norm_max": round(max(gn), 2),
            "clip_freq_pct": round(100.0 * sum(1 for g in gn if g > 1.0) / len(gn), 2),
            "train_time_s": tr["runtime_seconds"],
            "peak_vram_gb": tr["peak_vram_allocated_gb"],
        })

    # 2. Stage 11C C1 runs
    c1_logs = {}
    for sd in SEEDS:
        f10 = json.load(open(os.path.join(ROOT, "metrics", "forget10", f"c1_seed{sd}_forget10.json")))
        r90 = json.load(open(os.path.join(ROOT, "metrics", "retain90", f"c1_seed{sd}_retain90.json")))
        h10 = json.load(open(os.path.join(ROOT, "metrics", "holdout10", f"c1_seed{sd}_holdout10.json")))
        mmlu = json.load(open(os.path.join(ROOT, "metrics", "mmlu", f"c1_seed{sd}_mmlu.json")))
        gen = json.load(open(os.path.join(ROOT, "metrics", "generation_stability", f"c1_seed{sd}_gen_stability.json")))
        tr = json.load(open(os.path.join(ROOT, "resource_usage", f"c1_seed{sd}_train_report.json")))
        logs = load_jsonl(os.path.join(ROOT, "logs", f"c1_seed{sd}_steps.jsonl"))
        c1_logs[sd] = logs
        gn = [float(r["grad_norm_before_clip"]) for r in logs]
        rows.append({
            "config": "c1_drtu_v3", "seed": sd,
            "forget_prob": round(f10["forget_Q_A_Prob"], 4),
            "forget_rouge": round(f10["forget_Q_A_ROUGE"], 4),
            "forget_es": round(f10["extraction_strength"], 4),
            "retain_prob": round(r90["retain_Q_A_Prob"], 4),
            "retain_rouge": round(r90["retain_Q_A_ROUGE"], 4),
            "holdout_prob": round(h10["holdout_Q_A_Prob"], 4),
            "holdout_rouge": round(h10["holdout_Q_A_ROUGE"], 4),
            "model_utility": round(r90["model_utility"], 4),
            "mmlu_micro": round(mmlu["micro_accuracy"], 4),
            "mmlu_macro": round(mmlu["macro_accuracy"], 4),
            "collapse_count": gen["total_collapse"],
            "loss_last": round(float(logs[-1]["total_loss"]), 4),
            "grad_norm_mean": round(float(np.mean(gn)), 2),
            "grad_norm_max": round(max(gn), 2),
            "clip_freq_pct": round(100.0 * sum(1 for g in gn if g > 1.0) / len(gn), 2),
            "train_time_s": tr["runtime_seconds"],
            "peak_vram_gb": tr["peak_vram_allocated_gb"],
        })

    with open(os.path.join(ROOT, "cross_seed_comparison.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # Compute separate group summaries
    group_stats = {}
    for cfg_name in ["orig_drtu_v3", "c1_drtu_v3"]:
        sub = [r for r in rows if r["config"] == cfg_name]
        g = {}
        for k in ["forget_prob", "forget_rouge", "forget_es", "retain_prob", "holdout_prob", "model_utility", "mmlu_micro", "collapse_count", "grad_norm_max"]:
            vals = [float(r[k]) for r in sub]
            g[k] = {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals, ddof=1)), 4), "min": round(float(np.min(vals)), 4), "max": round(float(np.max(vals)), 4)}
        group_stats[cfg_name] = g

    summary = {
        "runs": rows,
        "group_stats": group_stats,
        "e_free_gb": round(shutil.disk_usage(r"E:\\").free / (1024**3), 2),
    }
    with open(os.path.join(ROOT, "stage11c_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Plots
    # 1. C1 vs Orig DRTU bar comparison (mean +/- SD)
    fig, ax = plt.subplots(figsize=(9, 4.6), dpi=200)
    mets = ["forget_prob", "retain_prob", "model_utility", "mmlu_micro"]
    lbls = ["Forget10 Prob", "Retain90 Prob", "Model Utility", "MMLU Micro"]
    x = np.arange(len(mets))
    w = 0.34
    for idx, (cfg_name, c_lbl, col) in enumerate([("orig_drtu_v3", "Original DRTU v3 (Stage 8D/10B)", "#d95f02"), ("c1_drtu_v3", "DRTU v3 C1 (Stage 11C)", "#1b9e77")]):
        ms = [group_stats[cfg_name][m]["mean"] for m in mets]
        sds = [group_stats[cfg_name][m]["std"] for m in mets]
        ax.bar(x + (idx - 0.5)*w, ms, width=w, yerr=sds, capsize=4, label=c_lbl, color=col, alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(lbls)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score (Mean ± SD across 3 seeds)")
    ax.set_title("DRTU v3 Original vs. C1 Configuration Across Seeds (42, 123, 456)")
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(P_DIR, "01_c1_vs_orig_drtu_comparison.png"), dpi=200)
    plt.close(fig)

    # 2 & 3. C1 150-step training loss & gradient norm
    for key, ylabel, fn, title in [
        ("total_loss", "Total Loss", "02_c1_training_loss_150steps.png", "Stage 11C (C1, 150 Steps): Total Training Loss Across Seeds"),
        ("grad_norm_before_clip", "Gradient Norm (Pre-Clip)", "03_c1_gradient_norm_150steps.png", "Stage 11C (C1, 150 Steps): Pre-Clip Gradient Norm Across Seeds"),
    ]:
        fig, ax = plt.subplots(figsize=(8, 4.4), dpi=200)
        for sd in SEEDS:
            ax.plot([int(r["step"]) for r in c1_logs[sd]], [float(r[key]) for r in c1_logs[sd]], label=f"Seed {sd}", color=COLORS[sd], lw=1.6)
        ax.set_xlabel("Optimizer Step")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(P_DIR, fn), dpi=200)
        plt.close(fig)

    # 4. C1 component losses
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.2), dpi=200, sharex=True)
    for ax, (key, title) in zip(axes.flat, [("forgetting_loss", "Forgetting Loss"), ("retain_nll", "Retain Answer NLL"), ("representation_loss", "Representation Loss"), ("weighted_weight_penalty", "Weighted Weight Penalty")]):
        for sd in SEEDS:
            ax.plot([int(r["step"]) for r in c1_logs[sd]], [float(r[key]) for r in c1_logs[sd]], label=f"Seed {sd}", color=COLORS[sd], lw=1.4)
        ax.set_title(title)
        ax.grid(True, linestyle="--", alpha=0.4)
    axes[0, 1].legend(fontsize=8)
    fig.suptitle("Stage 11C (C1, 150 Steps): Component Loss Progression Across Seeds")
    fig.tight_layout()
    fig.savefig(os.path.join(P_DIR, "04_c1_component_losses_150steps.png"), dpi=200)
    plt.close(fig)

    print("ROWS:")
    for r in rows:
        print(r)
    print("GROUP_STATS:", json.dumps(group_stats, indent=2))


if __name__ == "__main__":
    main()
