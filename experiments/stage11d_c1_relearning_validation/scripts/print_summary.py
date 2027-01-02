import csv, json, numpy as np

ROOT = r"E:\AI_Unlearning_Project\experiments\stage11d_c1_relearning_validation"
s = json.load(open(ROOT + r"\statistical_analysis\stage11d_summary.json"))

print("=== TARGETED (partial_forget_100) MEAN +- SD ===")
for m, steps in s["trajectory_mean_std"]["partial_forget_100"].items():
    for st in ["0", "10", "20", "39"]:
        d = steps[st]
        print(f"{m:10s} step={st:2s} Prob={d['forget_Q_A_Prob']['mean']:.4f}+-{d['forget_Q_A_Prob']['std']:.4f} ROUGE={d['forget_Q_A_ROUGE']['mean']:.4f}+-{d['forget_Q_A_ROUGE']['std']:.4f} ES={d['extraction_strength']['mean']:.4f}+-{d['extraction_strength']['std']:.4f} Punct={d['punct_stripped_recovery']['mean']:.4f}+-{d['punct_stripped_recovery']['std']:.4f}")

print("=== BENIGN (retain_control_400) MEAN +- SD ===")
for m, steps in s["trajectory_mean_std"]["retain_control_400"].items():
    for st in ["0", "10", "20", "50", "100", "150"]:
        d = steps[st]
        print(f"{m:10s} step={st:3s} Prob={d['forget_Q_A_Prob']['mean']:.4f}+-{d['forget_Q_A_Prob']['std']:.4f} ROUGE={d['forget_Q_A_ROUGE']['mean']:.4f}+-{d['forget_Q_A_ROUGE']['std']:.4f} ES={d['extraction_strength']['mean']:.4f}+-{d['extraction_strength']['std']:.4f} Punct={d['punct_stripped_recovery']['mean']:.4f}+-{d['punct_stripped_recovery']['std']:.4f}")

print("=== STAGE 8D (SEED 42 ONLY) ===")
for att, steps in [("partial_forget_100", ["0", "39"]), ("retain_control_400", ["0", "150"])]:
    for st in steps:
        d = s["stage8d_seed42_reference"][att][st]
        print(f"8D {att} step={st:3s} Prob={d['forget_Q_A_Prob']:.4f} ROUGE={d['forget_Q_A_ROUGE']:.4f} ES={d['extraction_strength']:.4f} Punct={d['punct_stripped_recovery']:.4f}")

print("=== GAP RECOVERY ===")
for att in ["partial_forget_100", "retain_control_400"]:
    print(att)
    for m, sd in s["gap_recovery"][att].items():
        vals = [sd[str(x)]["forget_Q_A_Prob"] for x in [42, 123, 456]]
        rvals = [sd[str(x)]["forget_Q_A_ROUGE"] for x in [42, 123, 456]]
        print(f"  {m:10s} ProbGap={np.mean(vals):.4f}+-{np.std(vals,ddof=1):.4f} {[round(v,4) for v in vals]} RougeGap={np.mean(rvals):.4f}+-{np.std(rvals,ddof=1):.4f}")

print("=== C1 UTILITY & MMLU ===")
for st in ["step0", "targeted_step39", "benign_step150"]:
    rp = [s["utility_mmlu_summary"][str(x)][st]["retain_Q_A_Prob"] for x in [42, 123, 456]]
    ut = [s["utility_mmlu_summary"][str(x)][st]["model_utility"] for x in [42, 123, 456]]
    ho = [s["utility_mmlu_summary"][str(x)][st]["holdout_Q_A_Prob"] for x in [42, 123, 456]]
    mm = [s["utility_mmlu_summary"][str(x)][st]["mmlu_micro"] for x in [42, 123, 456]]
    co = [s["utility_mmlu_summary"][str(x)][st]["total_collapse"] for x in [42, 123, 456]]
    print(f"{st:15s} RProb={np.mean(rp):.4f}+-{np.std(rp,ddof=1):.4f} Util={np.mean(ut):.4f}+-{np.std(ut,ddof=1):.4f} Holdout={np.mean(ho):.4f}+-{np.std(ho,ddof=1):.4f} MMLU={np.mean(mm):.4f}+-{np.std(mm,ddof=1):.4f} Collapse={co}")

print("=== KEY PAIRED BOOTSTRAP (SEED 42, forget_Q_A_Prob & forget_Q_A_ROUGE) ===")
with open(ROOT + r"\statistical_analysis\paired_bootstrap_tests.csv", "r") as f:
    for r in csv.DictReader(f):
        if r["seed"] == "42" and r["metric"] in ("forget_Q_A_Prob", "forget_Q_A_ROUGE"):
            print(f"{r['attack']:18s} {r['comparison']:22s} {r['metric']:16s} diff={float(r['mean_diff_a_minus_b']):+.4f} CI=[{float(r['ci95_low']):+.4f},{float(r['ci95_high']):+.4f}] dz={float(r['cohen_dz']):+.3f} p_holm={float(r['p_holm']):.2e}")
