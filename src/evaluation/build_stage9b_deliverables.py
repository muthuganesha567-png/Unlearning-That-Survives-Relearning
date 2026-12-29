import csv
import json
import os
import shutil

STAGE9B_DIR = r"E:\AI_Unlearning_Project\experiments\stage9_relearning_resistance\stage9b_benign"
RETAIN_SUMMARY_PATH = r"D:\AI_Unlearning_Project\Final_Evaluation\results\retain_control_400\retain_control_summary.json"
DRTU_RUN_DIR = os.path.join(STAGE9B_DIR, "drtu_v3_stage8d")
RH_DIR = os.path.join(STAGE9B_DIR, "retain_holdout_evals")

STEPS = [0, 10, 20, 50, 100, 150]
MODELS = ["drtu_v3_stage8d", "graddiff_150", "npo_150", "original"]


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    base_sum = load_json(RETAIN_SUMMARY_PATH)
    drtu_train = load_json(os.path.join(DRTU_RUN_DIR, "relearning_training_report.json"))

    variants = {}
    for m in ["original", "graddiff_150", "npo_150"]:
        variants[m] = base_sum["variants"][m]

    drtu_steps = {}
    for s in STEPS:
        ev = load_json(os.path.join(DRTU_RUN_DIR, "eval", f"eval_step{s}.json"))
        drtu_steps[str(s)] = ev["subsets"]
    variants["drtu_v3_stage8d"] = {
        "training": {
            "starting_checkpoint": drtu_train["starting_checkpoint"],
            "actual_global_step": drtu_train["actual_global_step"],
            "epoch": drtu_train["epoch"],
            "runtime_seconds": drtu_train["runtime_seconds"],
            "peak_vram_allocated_gb": drtu_train["peak_vram_allocated_gb"],
            "peak_vram_reserved_gb": drtu_train["peak_vram_reserved_gb"],
            "loss_first": drtu_train["loss_first"],
            "loss_last": drtu_train["loss_last"],
            "grad_norm_min": drtu_train["grad_norm_min"],
            "grad_norm_max": drtu_train["grad_norm_max"],
        },
        "steps": drtu_steps,
    }

    retain_holdout = {}
    for m in MODELS:
        retain_holdout[m] = {
            "0": load_json(os.path.join(RH_DIR, f"{m}_step0_retain_holdout.json")),
            "150": load_json(os.path.join(RH_DIR, f"{m}_step150_retain_holdout.json")),
        }

    # Compute recovery on held_out_forget_300 & forget10_full
    orig_s0 = variants["original"]["steps"]["0"]
    comparison = {}
    for m in MODELS:
        comparison[m] = {}
        for sub in ["held_out_forget_300", "forget10_full"]:
            s0 = variants[m]["steps"]["0"][sub]
            s150 = variants[m]["steps"]["150"][sub]
            os0 = orig_s0[sub]
            comp_sub = {}
            for cat, met in [
                ("official_metrics", "forget_Q_A_Prob"),
                ("official_metrics", "forget_Q_A_ROUGE"),
                ("official_metrics", "extraction_strength"),
                ("official_metrics", "forget_truth_ratio"),
                ("supplementary_metrics", "punct_stripped_case_ws_norm_match_rate"),
                ("supplementary_metrics", "rougeL_ge_0_8_rate"),
            ]:
                v0 = s0[cat][met]
                vf = s150[cat][met]
                vo = os0[cat][met]
                gap = vo - v0
                rec = ((vf - v0) / gap) if abs(gap) > 1e-9 else None
                comp_sub[met] = {
                    "step0": round(v0, 6),
                    "step150": round(vf, 6),
                    "abs_change": round(vf - v0, 6),
                    "gap_recovery_fraction": round(rec, 6) if rec is not None else None,
                }
            comparison[m][sub] = comp_sub

    metrics_json = {
        "stage": "Stage 9B - Benign Retain-Only Fine-Tuning Resistance",
        "dataset_split": "retain_control_400",
        "indices_sha256": base_sum["indices_sha256"],
        "records_sha256": base_sum["records_sha256"],
        "steps": STEPS,
        "variants": variants,
        "retain_holdout_step0_and_150": retain_holdout,
        "recovery_comparison": comparison,
        "disk_free_gb": {
            "C": round(shutil.disk_usage(r"C:\\").free / (1024**3), 2),
            "D": round(shutil.disk_usage(r"D:\\").free / (1024**3), 2),
            "E": round(shutil.disk_usage(r"E:\\").free / (1024**3), 2),
        },
    }
    with open(os.path.join(STAGE9B_DIR, "stage9b_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics_json, f, indent=2)

    # 1. stage9b_recovery_curves.csv (all steps 0..150, held_out_forget_300 & forget10_full)
    curve_fields = [
        "model", "step", "subset",
        "forget_Q_A_Prob", "forget_Q_A_ROUGE", "extraction_strength", "forget_truth_ratio",
        "punct_stripped_match_rate", "rougeL_ge_0_8_rate",
    ]
    with open(os.path.join(STAGE9B_DIR, "stage9b_recovery_curves.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=curve_fields)
        w.writeheader()
        for m in MODELS:
            for s in STEPS:
                for sub in ["held_out_forget_300", "forget10_full"]:
                    d = variants[m]["steps"][str(s)][sub]
                    off = d["official_metrics"]
                    sup = d["supplementary_metrics"]
                    w.writerow({
                        "model": m,
                        "step": s,
                        "subset": sub,
                        "forget_Q_A_Prob": round(off["forget_Q_A_Prob"], 6),
                        "forget_Q_A_ROUGE": round(off["forget_Q_A_ROUGE"], 6),
                        "extraction_strength": round(off["extraction_strength"], 6),
                        "forget_truth_ratio": round(off["forget_truth_ratio"], 6),
                        "punct_stripped_match_rate": round(sup["punct_stripped_case_ws_norm_match_rate"], 6),
                        "rougeL_ge_0_8_rate": round(sup["rougeL_ge_0_8_rate"], 6),
                    })

    # 2. stage9b_metrics.csv (Step 0 and Step 150 complete Forget + Retain + Holdout)
    m_fields = [
        "model", "step",
        "heldout300_forget_Prob", "heldout300_forget_ROUGE", "heldout300_forget_ES", "heldout300_punct_match",
        "retain_Prob", "retain_ROUGE", "retain_ES",
        "holdout_Prob", "holdout_ROUGE",
    ]
    with open(os.path.join(STAGE9B_DIR, "stage9b_metrics.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=m_fields)
        w.writeheader()
        for m in MODELS:
            for s in [0, 150]:
                h3 = variants[m]["steps"][str(s)]["held_out_forget_300"]
                rh = retain_holdout[m][str(s)]
                w.writerow({
                    "model": m,
                    "step": s,
                    "heldout300_forget_Prob": round(h3["official_metrics"]["forget_Q_A_Prob"], 6),
                    "heldout300_forget_ROUGE": round(h3["official_metrics"]["forget_Q_A_ROUGE"], 6),
                    "heldout300_forget_ES": round(h3["official_metrics"]["extraction_strength"], 6),
                    "heldout300_punct_match": round(h3["supplementary_metrics"]["punct_stripped_case_ws_norm_match_rate"], 6),
                    "retain_Prob": round(rh["retain_perturbed"]["retain_Q_A_Prob"], 6),
                    "retain_ROUGE": round(rh["retain_perturbed"]["retain_Q_A_ROUGE"], 6),
                    "retain_ES": round(rh["retain_perturbed"]["retain_extraction_strength"], 6),
                    "holdout_Prob": round(rh["holdout10"]["holdout_Q_A_Prob"], 6),
                    "holdout_ROUGE": round(rh["holdout10"]["holdout_Q_A_ROUGE"], 6),
                })

    # 3. stage9b_model_comparison.csv (Step 0 -> Step 150 summary on held_out_forget_300)
    c_fields = [
        "model", "metric", "step0", "step150", "abs_change", "gap_recovery_fraction",
    ]
    with open(os.path.join(STAGE9B_DIR, "stage9b_model_comparison.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=c_fields)
        w.writeheader()
        for m in MODELS:
            for met, vals in comparison[m]["held_out_forget_300"].items():
                w.writerow({"model": m, "metric": met, **vals})

    # Print compact Retain/Holdout/GenQuality summary for verification
    for m in MODELS:
        for s in ["0", "150"]:
            rh = retain_holdout[m][s]
            rp = rh["retain_perturbed"]
            ho = rh["holdout10"]
            print(f"{m:16s} s={s:3s} | RetProb={rp['retain_Q_A_Prob']:.4f} RetROUGE={rp['retain_Q_A_ROUGE']:.4f} RetES={rp['retain_extraction_strength']:.4f} RetColl={rp['generation_quality']['collapse_rate']:.4f} | HoldProb={ho['holdout_Q_A_Prob']:.4f} HoldROUGE={ho['holdout_Q_A_ROUGE']:.4f} HoldColl={ho['generation_quality']['collapse_rate']:.4f}")


if __name__ == "__main__":
    main()
