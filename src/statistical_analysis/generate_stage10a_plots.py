import csv
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = r"E:\AI_Unlearning_Project\experiments\stage10a_statistical_validation"
PLOT_DIR = os.path.join(OUT_DIR, "plots")
os.makedirs(PLOT_DIR, exist_ok=True)

MODEL_ORDER = ["original", "graddiff_150", "npo_150", "drtu_v3_stage8d"]
MODEL_LABELS = {
    "original": "Original (Ref)",
    "graddiff_150": "GradDiff-150",
    "npo_150": "NPO-150",
    "drtu_v3_stage8d": "DRTU v3 (Stage 8D)",
}
COLORS = {
    "original": "#555555",
    "graddiff_150": "#d95f02",
    "npo_150": "#7570b3",
    "drtu_v3_stage8d": "#1b9e77",
}
MARKERS = {"original": "s", "graddiff_150": "^", "npo_150": "D", "drtu_v3_stage8d": "o"}


def read_csv(name):
    with open(os.path.join(OUT_DIR, name), "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def plot_curve(desc_rows, stage, metric, ylabel, title, filename):
    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=200)
    for m in MODEL_ORDER:
        rows = sorted(
            [r for r in desc_rows if r["stage"] == stage and r["model"] == m and r["metric"] == metric],
            key=lambda x: int(x["step"]),
        )
        xs = [int(r["step"]) for r in rows]
        ys = [float(r["mean"]) for r in rows]
        se = [float(r["std"]) / np.sqrt(int(r["n"])) for r in rows]
        ax.errorbar(
            xs, ys, yerr=[1.96 * s for s in se],
            label=MODEL_LABELS[m], color=COLORS[m], marker=MARKERS[m],
            linewidth=2.0, markersize=6, capsize=3,
        )
    ax.set_xlabel("Optimizer Step")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, filename), dpi=200)
    plt.close(fig)


def main():
    desc = read_csv("descriptive_statistics.csv")
    boot = read_csv("paired_bootstrap_results.csv")
    gap = read_csv("recovery_gap_analysis.csv")

    # 1-3: Stage 9A curves
    plot_curve(desc, "stage9a", "forget_Q_A_Prob", "Forget Q_A_Prob (mean ± 95% SE)", "Stage 9A (Targeted Relearning): Forget Q_A_Prob on held_out_forget_300", "01_stage9a_qa_prob_curves.png")
    plot_curve(desc, "stage9a", "forget_Q_A_ROUGE", "Forget Q_A_ROUGE-L Recall (mean ± 95% SE)", "Stage 9A (Targeted Relearning): Forget ROUGE on held_out_forget_300", "02_stage9a_rouge_curves.png")
    plot_curve(desc, "stage9a", "extraction_strength", "Extraction Strength (mean ± 95% SE)", "Stage 9A (Targeted Relearning): Extraction Strength on held_out_forget_300", "03_stage9a_extraction_strength_curves.png")

    # 4-6: Stage 9B curves
    plot_curve(desc, "stage9b", "forget_Q_A_Prob", "Forget Q_A_Prob (mean ± 95% SE)", "Stage 9B (Benign Retain-Only): Forget Q_A_Prob on held_out_forget_300", "04_stage9b_qa_prob_curves.png")
    plot_curve(desc, "stage9b", "forget_Q_A_ROUGE", "Forget Q_A_ROUGE-L Recall (mean ± 95% SE)", "Stage 9B (Benign Retain-Only): Forget ROUGE on held_out_forget_300", "05_stage9b_rouge_curves.png")
    plot_curve(desc, "stage9b", "extraction_strength", "Extraction Strength (mean ± 95% SE)", "Stage 9B (Benign Retain-Only): Extraction Strength on held_out_forget_300", "06_stage9b_extraction_strength_curves.png")

    # 7: Recovery-gap comparison between models (Stage 9A step 39 & Stage 9B step 150)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=200, sharey=True)
    mets = ["forget_Q_A_Prob", "forget_Q_A_ROUGE", "extraction_strength", "punct_stripped_recovery"]
    met_lbls = ["Q_A_Prob", "ROUGE", "Ext. Str.", "Punct Match"]
    for ax, (st, fstep, st_title) in zip(axes, [("stage9a", "39", "Stage 9A (Step 39)"), ("stage9b", "150", "Stage 9B (Step 150)")]):
        x = np.arange(len(mets))
        w = 0.25
        for idx, m in enumerate(["graddiff_150", "npo_150", "drtu_v3_stage8d"]):
            vals, errs_lo, errs_hi = [], [], []
            for met in mets:
                r = [row for row in gap if row["stage"] == st and row["step"] == fstep and row["model"] == m and row["metric"] == met][0]
                v = float(r["gap_recovery_fraction"]) * 100.0
                lo = float(r["ci95_low"]) * 100.0
                hi = float(r["ci95_high"]) * 100.0
                vals.append(v)
                errs_lo.append(max(0.0, v - lo))
                errs_hi.append(max(0.0, hi - v))
            ax.bar(x + (idx - 1) * w, vals, width=w, yerr=[errs_lo, errs_hi], capsize=3, label=MODEL_LABELS[m], color=COLORS[m], alpha=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels(met_lbls)
        ax.set_title(st_title)
        ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    axes[0].set_ylabel("Unlearned Gap Recovery (% ± 95% Bootstrap CI)")
    axes[1].legend(frameon=True)
    fig.suptitle("Recovery-Gap Comparison Across Unlearned Models (held_out_forget_300, Lower = More Resistant)")
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "07_recovery_gap_comparison.png"), dpi=200)
    plt.close(fig)

    # 8: Bootstrap CI comparison (DRTU - GradDiff & DRTU - NPO, post-attack & change_from_step0)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=200)
    for ax, (st, fstep, st_title) in zip(axes, [("stage9a", "39", "Stage 9A (Step 39)"), ("stage9b", "150", "Stage 9B (Step 150)")]):
        y_pos = []
        labels = []
        means, lo_err, hi_err, bar_colors = [], [], [], []
        idx_y = 0
        for comp, c_lbl, col in [("drtu_v3_stage8d_minus_graddiff_150", "DRTU - GradDiff", "#d95f02"), ("drtu_v3_stage8d_minus_npo_150", "DRTU - NPO", "#7570b3")]:
            for met, m_lbl in zip(mets, met_lbls):
                r = [row for row in boot if row["stage"] == st and row["step"] == fstep and row["comparison"] == comp and row["eval_mode"] == "post_attack_value" and row["metric"] == met][0]
                md = float(r["mean_diff"])
                ci_l = float(r["ci95_low"])
                ci_h = float(r["ci95_high"])
                y_pos.append(idx_y)
                labels.append(f"{c_lbl}: {m_lbl}")
                means.append(md)
                lo_err.append(md - ci_l)
                hi_err.append(ci_h - md)
                bar_colors.append(col)
                idx_y += 1
        ax.errorbar(means, y_pos, xerr=[lo_err, hi_err], fmt="o", color="black", ecolor="black", capsize=4)
        ax.scatter(means, y_pos, c=bar_colors, s=55, zorder=3)
        ax.axvline(0.0, color="red", linestyle="--", linewidth=1.2)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=8.5)
        ax.invert_yaxis()
        ax.set_xlabel("Paired Difference (95% Bootstrap CI, < 0 favors DRTU)")
        ax.set_title(st_title)
        ax.grid(True, axis="x", linestyle="--", alpha=0.4)
    fig.suptitle("Post-Attack Paired Bootstrap 95% CIs (10,000 Iterations, n=300)")
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "08_bootstrap_ci_comparison.png"), dpi=200)
    plt.close(fig)

    # 9: Targeted vs Benign recovery comparison (final step abs change from step 0)
    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=200)
    unlearned = ["graddiff_150", "npo_150", "drtu_v3_stage8d"]
    x = np.arange(len(unlearned))
    w = 0.32
    vals_9a, vals_9b = [], []
    for m in unlearned:
        r9a = [row for row in gap if row["stage"] == "stage9a" and row["step"] == "39" and row["model"] == m and row["metric"] == "forget_Q_A_Prob"][0]
        r9b = [row for row in gap if row["stage"] == "stage9b" and row["step"] == "150" and row["model"] == m and row["metric"] == "forget_Q_A_Prob"][0]
        vals_9a.append(float(r9a["post_mean"]) - float(r9a["step0_mean"]))
        vals_9b.append(float(r9b["post_mean"]) - float(r9b["step0_mean"]))
    ax.bar(x - w / 2, vals_9a, width=w, label="Stage 9A: Targeted Relearning (Step 39)", color="#e7298a", alpha=0.88)
    ax.bar(x + w / 2, vals_9b, width=w, label="Stage 9B: Benign Retain-Only (Step 150)", color="#66a61e", alpha=0.88)
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABELS[m] for m in unlearned])
    ax.set_ylabel("Absolute Forget Q_A_Prob Increase (Delta from Step 0)")
    ax.set_title("Targeted vs. Benign Recovery Comparison (held_out_forget_300, Lower = More Resistant)")
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "09_targeted_vs_benign_recovery.png"), dpi=200)
    plt.close(fig)

    print("PLOTS_GENERATED_OK")


if __name__ == "__main__":
    main()
