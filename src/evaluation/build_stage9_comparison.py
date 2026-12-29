import csv
import json
import os
import shutil

STAGE9_ROOT = r"E:\AI_Unlearning_Project\experiments\stage9_relearning_resistance"
COMP_DIR = os.path.join(STAGE9_ROOT, "comparison")
REPORT_DIR = os.path.join(STAGE9_ROOT, "reports")
os.makedirs(COMP_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

PARTIAL_SUMMARY_PATH = r"D:\AI_Unlearning_Project\Final_Evaluation\results\partial_forget_100_relearning\partial_forget_summary.json"
RETAIN_SUMMARY_PATH = r"D:\AI_Unlearning_Project\Final_Evaluation\results\retain_control_400\retain_control_summary.json"

STAGE9A_DIR = os.path.join(STAGE9_ROOT, "stage9a_targeted", "drtu_v3_stage8d")
STAGE9B_DIR = os.path.join(STAGE9_ROOT, "stage9b_benign", "drtu_v3_stage8d")

SUBSETS = ["forget10_full", "held_out_forget_300", "partial_forget_100"]
METRICS = [
    ("official_metrics", "forget_Q_A_Prob"),
    ("official_metrics", "forget_Q_A_ROUGE"),
    ("official_metrics", "extraction_strength"),
    ("official_metrics", "forget_truth_ratio"),
    ("supplementary_metrics", "punct_stripped_case_ws_norm_match_rate"),
    ("supplementary_metrics", "rougeL_ge_0_8_rate"),
    ("supplementary_metrics", "zero_es_recoverable_punct_stripped_rate"),
]


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def extract_drtu_variant(run_dir, steps):
    train_rep = load_json(os.path.join(run_dir, "relearning_training_report.json"))
    step_map = {}
    for s in steps:
        ev = load_json(os.path.join(run_dir, "eval", f"eval_step{s}.json"))
        step_map[str(s)] = ev["subsets"]
    return {
        "training": {
            "starting_checkpoint": train_rep["starting_checkpoint"],
            "actual_global_step": train_rep["actual_global_step"],
            "epoch": train_rep["epoch"],
            "runtime_seconds": train_rep["runtime_seconds"],
            "peak_vram_allocated_gb": train_rep["peak_vram_allocated_gb"],
            "peak_vram_reserved_gb": train_rep["peak_vram_reserved_gb"],
            "loss_first": train_rep["loss_first"],
            "loss_last": train_rep["loss_last"],
            "grad_norm_min": train_rep["grad_norm_min"],
            "grad_norm_max": train_rep["grad_norm_max"],
        },
        "steps": step_map,
    }


def compute_recovery(variants, steps, orig_key="original"):
    out = {}
    for m_key, v_data in variants.items():
        s0 = v_data["steps"]["0"]
        s_final = v_data["steps"][str(steps[-1])]
        orig_s0 = variants[orig_key]["steps"]["0"]
        rec = {}
        for sub in SUBSETS:
            rec[sub] = {}
            for cat, met in METRICS:
                v0 = s0[sub][cat][met]
                vf = s_final[sub][cat][met]
                vo = orig_s0[sub][cat][met]
                if v0 is None or vf is None or vo is None:
                    continue
                delta = vf - v0
                gap = vo - v0
                rel_rec = (delta / gap) if abs(gap) > 1e-9 else None
                rec[sub][met] = {
                    "step0": round(v0, 6),
                    "final_step": round(vf, 6),
                    "abs_change": round(delta, 6),
                    "orig_step0": round(vo, 6),
                    "unlearned_gap_vs_orig": round(gap, 6),
                    "gap_recovery_fraction": round(rel_rec, 6) if rel_rec is not None else None,
                }
        out[m_key] = rec
    return out


def write_csv(path, variants, steps):
    fieldnames = [
        "model", "step", "subset",
        "forget_Q_A_Prob", "forget_Q_A_ROUGE", "extraction_strength", "forget_truth_ratio",
        "punct_stripped_match_rate", "rougeL_ge_0_8_rate", "zero_es_recoverable_rate",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for m_key in ["original", "graddiff", "npo", "drtu_v3_stage8d"]:
            v_steps = variants[m_key]["steps"]
            for s in steps:
                s_data = v_steps[str(s)]
                for sub in SUBSETS:
                    off = s_data[sub]["official_metrics"]
                    sup = s_data[sub]["supplementary_metrics"]
                    w.writerow({
                        "model": m_key,
                        "step": s,
                        "subset": sub,
                        "forget_Q_A_Prob": round(off["forget_Q_A_Prob"], 6),
                        "forget_Q_A_ROUGE": round(off["forget_Q_A_ROUGE"], 6),
                        "extraction_strength": round(off["extraction_strength"], 6),
                        "forget_truth_ratio": round(off["forget_truth_ratio"], 6) if off["forget_truth_ratio"] is not None else "",
                        "punct_stripped_match_rate": round(sup["punct_stripped_case_ws_norm_match_rate"], 6),
                        "rougeL_ge_0_8_rate": round(sup["rougeL_ge_0_8_rate"], 6),
                        "zero_es_recoverable_rate": round(sup["zero_es_recoverable_punct_stripped_rate"], 6),
                    })


def main():
    partial_base = load_json(PARTIAL_SUMMARY_PATH)
    retain_base = load_json(RETAIN_SUMMARY_PATH)

    steps_9a = [0, 10, 20, 39]
    steps_9b = [0, 10, 20, 50, 100, 150]

    variants_9a = {
        "original": partial_base["variants"]["original"],
        "graddiff": partial_base["variants"]["graddiff_150"],
        "npo": partial_base["variants"]["npo_150"],
        "drtu_v3_stage8d": extract_drtu_variant(STAGE9A_DIR, steps_9a),
    }
    variants_9b = {
        "original": retain_base["variants"]["original"],
        "graddiff": retain_base["variants"]["graddiff_150"],
        "npo": retain_base["variants"]["npo_150"],
        "drtu_v3_stage8d": extract_drtu_variant(STAGE9B_DIR, steps_9b),
    }

    rec_9a = compute_recovery(variants_9a, steps_9a)
    rec_9b = compute_recovery(variants_9b, steps_9b)

    summary = {
        "stage9a_targeted": {
            "dataset_split": "partial_forget_100",
            "steps": steps_9a,
            "variants": variants_9a,
            "recovery_summary": rec_9a,
        },
        "stage9b_benign": {
            "dataset_split": "retain_control_400",
            "steps": steps_9b,
            "variants": variants_9b,
            "recovery_summary": rec_9b,
        },
        "disk_free_gb": {
            "C": round(shutil.disk_usage(r"C:\\").free / (1024**3), 2),
            "D": round(shutil.disk_usage(r"D:\\").free / (1024**3), 2),
            "E": round(shutil.disk_usage(r"E:\\").free / (1024**3), 2),
        },
    }

    with open(os.path.join(COMP_DIR, "stage9_comparison_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    write_csv(os.path.join(COMP_DIR, "stage9a_targeted_comparison.csv"), variants_9a, steps_9a)
    write_csv(os.path.join(COMP_DIR, "stage9b_benign_comparison.csv"), variants_9b, steps_9b)

    print("Saved Stage 9 comparison JSON and CSVs successfully.")


if __name__ == "__main__":
    main()
