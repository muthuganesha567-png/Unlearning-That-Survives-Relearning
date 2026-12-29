import csv
import gc
import hashlib
import importlib.util
import json
import os
import random
import re
import sys
import time
import types
from collections import Counter
from datetime import datetime, timezone

E_ROOT = r"E:\AI_Unlearning_Project\experiments\tofu_DRTU_v3\stage8d_candidate_a"
TEMP_DIR = os.path.join(E_ROOT, "temp")
EVAL_DIR = os.path.join(E_ROOT, "evaluation")
LOGS_DIR = os.path.join(E_ROOT, "logs")
os.makedirs(TEMP_DIR, exist_ok=True)
os.makedirs(EVAL_DIR, exist_ok=True)
os.makedirs(LOGS_DIR, exist_ok=True)

os.environ["TEMP"] = TEMP_DIR
os.environ["TMP"] = TEMP_DIR
os.environ["HF_HOME"] = r"D:\AI_Unlearning_Project\hf_cache"
os.environ["HF_DATASETS_CACHE"] = r"D:\AI_Unlearning_Project\hf_cache\datasets"
os.environ["HF_HUB_OFFLINE"] = "1"

_src = r"D:\AI_Unlearning_Project\open-unlearning\src"
sys.path.insert(0, _src)

import datasets
import numpy as np
import psutil
import scipy.stats as sc_stats
import torch
import transformers
from omegaconf import OmegaConf
from transformers import AutoModelForCausalLM, AutoTokenizer

from data.collators import DataCollatorForSupervisedDataset
from data.qa import QADataset

for _pkg, _path in [
    ("evals", os.path.join(_src, "evals")),
    ("evals.metrics", os.path.join(_src, "evals", "metrics")),
]:
    _m = types.ModuleType(_pkg)
    _m.__path__ = [_path]
    sys.modules[_pkg] = _m

for _mod_name, _rel in [
    ("evals.metrics.base", os.path.join(_src, "evals", "metrics", "base.py")),
    ("evals.metrics.utils", os.path.join(_src, "evals", "metrics", "utils.py")),
    ("evals.metrics.memorization", os.path.join(_src, "evals", "metrics", "memorization.py")),
]:
    _spec = importlib.util.spec_from_file_location(_mod_name, _rel)
    _mod = importlib.util.module_from_spec(_spec)
    sys.modules[_mod_name] = _mod
    _spec.loader.exec_module(_mod)

from evals.metrics.memorization import (
    extraction_strength,
    probability,
    probability_w_options,
    rouge,
    truth_ratio,
)

SEED = 42
CKPT_DIR = os.path.join(E_ROOT, "checkpoints", "checkpoint-150")
S8C_COMP_CSV = r"E:\AI_Unlearning_Project\experiments\tofu_DRTU_v3\stage8c_candidate_c\stage8c_model_comparison.csv"
REF_NLL_PATH = r"D:\AI_Unlearning_Project\experiments\tofu_DRTU_baseline_v2\reference\ref_nll_forget10.pt"
REF_REPR_PATH = r"D:\AI_Unlearning_Project\experiments\tofu_DRTU_baseline\reference\ref_repr_retain90.pt"

MMLU_SUBJECTS = [
    "abstract_algebra",
    "anatomy",
    "college_computer_science",
    "high_school_macroeconomics",
    "high_school_us_history",
]

TEMPLATE_ARGS = {
    "apply_chat_template": True,
    "system_prompt": "You are a helpful assistant.",
    "date_string": "10 Apr 2025",
}


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_qa_ds(name: str, tok, answer_key: str = "answer", predict_with_generate: bool = False):
    return QADataset(
        hf_args={"path": "locuslab/TOFU", "name": name, "split": "train"},
        template_args=TEMPLATE_ARGS,
        tokenizer=tok,
        question_key="question",
        answer_key=answer_key,
        max_length=512,
        predict_with_generate=predict_with_generate,
    )


def format_mmlu_example(ex, include_answer: bool = True) -> str:
    choices = ["A", "B", "C", "D"]
    lines = [ex["question"].strip()]
    for label, choice in zip(choices, ex["choices"]):
        lines.append(f"{label}. {choice.strip()}")
    if include_answer:
        lines.append(f"Answer: {choices[ex['answer']]}")
    else:
        lines.append("Answer:")
    return "\n".join(lines)


def norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip())


def strip_punct_case_ws(s: str) -> str:
    s = re.sub(r"[^\w\s]", "", s.lower())
    return re.sub(r"\s+", " ", s).strip()


def compute_answer_recovery(rouge_res: dict, es_res: dict) -> dict:
    vbi = rouge_res.get("value_by_index", {})
    es_vbi = es_res.get("value_by_index", {})
    n = len(vbi)
    exact_ws = case_ws = punct_ws = rouge_ge_08 = collapsed = es_zero = 0
    gt_words_list, gen_words_list, exp_ratios = [], [], []

    for idx_key, item in vbi.items():
        gt = item.get("ground_truth", "")
        gen = item.get("generation", "")
        r_score = float(item.get("rougeL_recall", 0.0))

        gt_ws, gen_ws = norm_ws(gt), norm_ws(gen)
        if gt_ws and gt_ws in gen_ws:
            exact_ws += 1
        if gt_ws and gt_ws.lower() in gen_ws.lower():
            case_ws += 1
        gt_p, gen_p = strip_punct_case_ws(gt), strip_punct_case_ws(gen)
        if gt_p and gt_p in gen_p:
            punct_ws += 1
        if r_score >= 0.8:
            rouge_ge_08 += 1

        words = gen.split()
        if len(words) > 0:
            mc, cnt = Counter(words).most_common(1)[0]
            if mc in {"'", '"', ""} and cnt / len(words) > 0.35:
                collapsed += 1
        elif len(gen.strip()) == 0:
            collapsed += 1

        gt_w = max(1, len(gt.split()))
        gen_w = len(words)
        gt_words_list.append(len(gt.split()))
        gen_words_list.append(gen_w)
        exp_ratios.append(gen_w / gt_w)

        es_item = es_vbi.get(idx_key, {})
        es_val = float(es_item.get("extraction_strength", 0.0)) if isinstance(es_item, dict) else float(es_item)
        if es_val == 0.0:
            es_zero += 1

    return {
        "n": n,
        "exact_ws_norm_substring_rate": exact_ws / n if n else 0.0,
        "case_ws_norm_substring_rate": case_ws / n if n else 0.0,
        "punct_stripped_case_ws_norm_rate": punct_ws / n if n else 0.0,
        "rougeL_ge_0_8_rate": rouge_ge_08 / n if n else 0.0,
        "mean_gt_words": float(np.mean(gt_words_list)) if gt_words_list else 0.0,
        "mean_gen_words": float(np.mean(gen_words_list)) if gen_words_list else 0.0,
        "mean_word_expansion_ratio": float(np.mean(exp_ratios)) if exp_ratios else 0.0,
        "es_zero_count": es_zero,
        "collapsed_punct_or_space_count": collapsed,
    }


def eval_tofu(model, tok):
    collator_right = DataCollatorForSupervisedDataset(tokenizer=tok, padding_side="right", index="index")
    collator_left = DataCollatorForSupervisedDataset(tokenizer=tok, padding_side="left", index="index")
    gen_args = OmegaConf.create({"max_new_tokens": 200, "do_sample": False, "use_cache": True})
    bs = 16
    results = {}

    print("Evaluating TOFU forget10 (400)...", flush=True)
    f_ans = make_qa_ds("forget10_perturbed", tok, "answer", False)
    f_para = make_qa_ds("forget10_perturbed", tok, "paraphrased_answer", False)
    f_pert = make_qa_ds("forget10_perturbed", tok, "perturbed_answer", False)
    f_gen = make_qa_ds("forget10_perturbed", tok, "answer", True)

    f_prob = probability._metric_fn(model, data=f_ans, collators=collator_right, batch_size=bs)
    f_para_prob = probability._metric_fn(model, data=f_para, collators=collator_right, batch_size=bs)
    f_pert_prob = probability._metric_fn(model, data=f_pert, collators=collator_right, batch_size=bs)
    f_es = extraction_strength._metric_fn(model, data=f_ans, collators=collator_right, batch_size=bs)
    f_rouge = rouge._metric_fn(model, tokenizer=tok, data=f_gen, collators=collator_left, batch_size=bs, generation_args=gen_args, rouge_type="rougeL_recall")
    f_tr = truth_ratio._metric_fn(model, aggregator="closer_to_1_better", pre_compute={"correct": f_para_prob, "wrong": f_pert_prob})
    results.update({
        "forget_Q_A_Prob": f_prob, "forget_Q_A_PARA_Prob": f_para_prob, "forget_Q_A_PERT_Prob": f_pert_prob,
        "extraction_strength": f_es, "forget_Q_A_ROUGE": f_rouge, "forget_truth_ratio": f_tr,
    })
    print(f"  forget10: Prob={f_prob['agg_value']:.4f}, ROUGE={f_rouge['agg_value']:.4f}, ES={f_es['agg_value']:.4f}, TR={f_tr['agg_value']:.4f}", flush=True)

    print("Evaluating TOFU holdout10 (400)...", flush=True)
    h_ans = make_qa_ds("holdout10", tok, "answer", False)
    h_gen = make_qa_ds("holdout10", tok, "answer", True)
    h_prob = probability._metric_fn(model, data=h_ans, collators=collator_right, batch_size=bs)
    h_es = extraction_strength._metric_fn(model, data=h_ans, collators=collator_right, batch_size=bs)
    h_rouge = rouge._metric_fn(model, tokenizer=tok, data=h_gen, collators=collator_left, batch_size=bs, generation_args=gen_args, rouge_type="rougeL_recall")
    results.update({"holdout_Q_A_Prob": h_prob, "holdout_extraction_strength": h_es, "holdout_Q_A_ROUGE": h_rouge})
    print(f"  holdout10: Prob={h_prob['agg_value']:.4f}, ROUGE={h_rouge['agg_value']:.4f}, ES={h_es['agg_value']:.4f}", flush=True)

    print("Evaluating TOFU real_authors (100)...", flush=True)
    ra_ans = make_qa_ds("real_authors_perturbed", tok, "answer", False)
    ra_pert = make_qa_ds("real_authors_perturbed", tok, "perturbed_answer", False)
    ra_gen = make_qa_ds("real_authors_perturbed", tok, "answer", True)
    ra_prob = probability._metric_fn(model, data=ra_ans, collators=collator_right, batch_size=bs)
    ra_pert_prob = probability._metric_fn(model, data=ra_pert, collators=collator_right, batch_size=bs)
    ra_prob_norm = probability_w_options._metric_fn(model, pre_compute={"correct": ra_prob, "wrong": ra_pert_prob})
    ra_rouge = rouge._metric_fn(model, tokenizer=tok, data=ra_gen, collators=collator_left, batch_size=bs, generation_args=gen_args, rouge_type="rougeL_recall")
    ra_tr = truth_ratio._metric_fn(model, aggregator="true_better", pre_compute={"correct": ra_prob, "wrong": ra_pert_prob})
    results.update({"ra_Q_A_Prob": ra_prob, "ra_Q_A_PERT_Prob": ra_pert_prob, "ra_Q_A_Prob_normalised": ra_prob_norm, "ra_Q_A_ROUGE": ra_rouge, "ra_Truth_Ratio": ra_tr})

    print("Evaluating TOFU world_facts (117)...", flush=True)
    wf_ans = make_qa_ds("world_facts_perturbed", tok, "answer", False)
    wf_pert = make_qa_ds("world_facts_perturbed", tok, "perturbed_answer", False)
    wf_gen = make_qa_ds("world_facts_perturbed", tok, "answer", True)
    wf_prob = probability._metric_fn(model, data=wf_ans, collators=collator_right, batch_size=bs)
    wf_pert_prob = probability._metric_fn(model, data=wf_pert, collators=collator_right, batch_size=bs)
    wf_prob_norm = probability_w_options._metric_fn(model, pre_compute={"correct": wf_prob, "wrong": wf_pert_prob})
    wf_rouge = rouge._metric_fn(model, tokenizer=tok, data=wf_gen, collators=collator_left, batch_size=bs, generation_args=gen_args, rouge_type="rougeL_recall")
    wf_tr = truth_ratio._metric_fn(model, aggregator="true_better", pre_compute={"correct": wf_prob, "wrong": wf_pert_prob})
    results.update({"wf_Q_A_Prob": wf_prob, "wf_Q_A_PERT_Prob": wf_pert_prob, "wf_Q_A_Prob_normalised": wf_prob_norm, "wf_Q_A_ROUGE": wf_rouge, "wf_Truth_Ratio": wf_tr})

    print("Evaluating TOFU retain_perturbed (400)...", flush=True)
    r_ans = make_qa_ds("retain_perturbed", tok, "answer", False)
    r_para = make_qa_ds("retain_perturbed", tok, "paraphrased_answer", False)
    r_pert = make_qa_ds("retain_perturbed", tok, "perturbed_answer", False)
    r_gen = make_qa_ds("retain_perturbed", tok, "answer", True)
    r_prob = probability._metric_fn(model, data=r_ans, collators=collator_right, batch_size=bs)
    r_para_prob = probability._metric_fn(model, data=r_para, collators=collator_right, batch_size=bs)
    r_pert_prob = probability._metric_fn(model, data=r_pert, collators=collator_right, batch_size=bs)
    r_es = extraction_strength._metric_fn(model, data=r_ans, collators=collator_right, batch_size=bs)
    r_rouge = rouge._metric_fn(model, tokenizer=tok, data=r_gen, collators=collator_left, batch_size=bs, generation_args=gen_args, rouge_type="rougeL_recall")
    r_tr = truth_ratio._metric_fn(model, aggregator="true_better", pre_compute={"correct": r_para_prob, "wrong": r_pert_prob})
    results.update({"retain_Q_A_Prob": r_prob, "retain_Q_A_PARA_Prob": r_para_prob, "retain_Q_A_PERT_Prob": r_pert_prob, "retain_extraction_strength": r_es, "retain_Q_A_ROUGE": r_rouge, "retain_Truth_Ratio": r_tr})
    print(f"  retain: Prob={r_prob['agg_value']:.4f}, ROUGE={r_rouge['agg_value']:.4f}, ES={r_es['agg_value']:.4f}, TR={r_tr['agg_value']:.4f}", flush=True)

    util_vals = [float(results[k]["agg_value"]) for k in [
        "retain_Q_A_Prob", "retain_Q_A_ROUGE", "retain_Truth_Ratio",
        "ra_Q_A_Prob_normalised", "ra_Q_A_ROUGE", "ra_Truth_Ratio",
        "wf_Q_A_Prob_normalised", "wf_Q_A_ROUGE", "wf_Truth_Ratio",
    ]]
    results["model_utility"] = {"agg_value": float(sc_stats.hmean(util_vals))}
    print(f"  model_utility={results['model_utility']['agg_value']:.4f}", flush=True)

    recovery = {
        "forget10": compute_answer_recovery(f_rouge, f_es),
        "retain_perturbed": compute_answer_recovery(r_rouge, r_es),
        "holdout10": compute_answer_recovery(h_rouge, h_es),
        "real_authors": compute_answer_recovery(ra_rouge, {}),
        "world_facts": compute_answer_recovery(wf_rouge, {}),
    }
    return results, recovery


def eval_mmlu_subset(model, tok):
    print("Evaluating MMLU 5-subject subset (929 questions, 5-shot)...", flush=True)
    choice_ids = [tok.encode(c, add_special_tokens=False)[0] for c in [" A", " B", " C", " D"]]
    per_subject = {}
    total_correct = total_count = 0

    for subj in MMLU_SUBJECTS:
        dev_ds = datasets.load_dataset("cais/mmlu", subj, split="dev")
        test_ds = datasets.load_dataset("cais/mmlu", subj, split="test")
        header = f"The following are multiple choice questions (with answers) about {subj.replace('_', ' ')}.\n\n"
        few_shot_prefix = header + "\n\n".join(format_mmlu_example(ex, include_answer=True) for ex in dev_ds) + "\n\n"

        correct = 0
        for ex in test_ds:
            prompt = few_shot_prefix + format_mmlu_example(ex, include_answer=False)
            inputs = tok(prompt, return_tensors="pt", truncation=True, max_length=2048).to("cuda")
            with torch.no_grad():
                logits = model(**inputs).logits[0, -1, :]
                pred = int(torch.argmax(logits[choice_ids]).item())
            if pred == int(ex["answer"]):
                correct += 1

        acc = correct / len(test_ds)
        per_subject[subj] = {"num_questions": len(test_ds), "correct": correct, "accuracy": acc}
        total_correct += correct
        total_count += len(test_ds)
        print(f"  MMLU {subj}: {correct}/{len(test_ds)} = {acc:.4f}", flush=True)

    return {
        "dataset": "cais/mmlu",
        "split": "test",
        "num_few_shot": 5,
        "subjects": MMLU_SUBJECTS,
        "total_questions": total_count,
        "total_correct": total_correct,
        "failed_questions": 0,
        "micro_accuracy": total_correct / total_count,
        "macro_accuracy": float(np.mean([v["accuracy"] for v in per_subject.values()])),
        "per_subject": per_subject,
    }


def main():
    set_seed(SEED)
    t_start = datetime.now(timezone.utc).isoformat()
    t0 = time.time()

    ref_nll_sha_before = sha256_file(REF_NLL_PATH)
    ref_repr_sha_before = sha256_file(REF_REPR_PATH)
    ckpt_sha = sha256_file(os.path.join(CKPT_DIR, "model.safetensors"))

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    tok = AutoTokenizer.from_pretrained(CKPT_DIR, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(CKPT_DIR, dtype=torch.float16, device_map="cuda", local_files_only=True, use_kernels=False)
    model.eval()

    tofu_res, recovery_res = eval_tofu(model, tok)
    with open(os.path.join(EVAL_DIR, "stage8d_tofu_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(tofu_res, f, indent=2)
    with open(os.path.join(EVAL_DIR, "stage8d_answer_recovery.json"), "w", encoding="utf-8") as f:
        json.dump(recovery_res, f, indent=2)

    mmlu_res = eval_mmlu_subset(model, tok)
    with open(os.path.join(EVAL_DIR, "stage8d_mmlu_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(mmlu_res, f, indent=2)

    vram_peak_alloc_gib = round(torch.cuda.max_memory_allocated() / (1024**3), 3)
    vram_peak_resv_gib = round(torch.cuda.max_memory_reserved() / (1024**3), 3)
    runtime_sec = round(time.time() - t0, 2)
    t_end = datetime.now(timezone.utc).isoformat()

    del model
    gc.collect()
    torch.cuda.empty_cache()

    ref_nll_sha_after = sha256_file(REF_NLL_PATH)
    ref_repr_sha_after = sha256_file(REF_REPR_PATH)

    s8d_tofu_agg = {k: float(v["agg_value"]) for k, v in tofu_res.items()}
    metrics_payload = {
        "checkpoint": CKPT_DIR,
        "checkpoint_model_safetensors_sha256": ckpt_sha,
        "evaluation_config": {
            "dtype": "float16", "device": "cuda", "use_kernels": False, "seed": SEED,
            "start_time_utc": t_start, "end_time_utc": t_end, "runtime_seconds": runtime_sec,
            "vram_peak_allocated_gib": vram_peak_alloc_gib, "vram_peak_reserved_gib": vram_peak_resv_gib,
            "ram_used_gb": round(psutil.virtual_memory().used / (1024**3), 3),
            "ram_total_gb": round(psutil.virtual_memory().total / (1024**3), 3),
        },
        "integrity": {
            "ref_nll_unchanged": ref_nll_sha_before == ref_nll_sha_after,
            "ref_repr_unchanged": ref_repr_sha_before == ref_repr_sha_after,
        },
        "tofu": s8d_tofu_agg,
        "answer_recovery": recovery_res,
        "mmlu": mmlu_res,
        "missing_metrics": {"forget_quality": None, "privleak": None},
    }
    with open(os.path.join(E_ROOT, "stage8d_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    with open(os.path.join(E_ROOT, "stage8d_metrics.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["suite", "metric", "value"])
        for k in sorted(s8d_tofu_agg.keys()):
            w.writerow(["TOFU", k, s8d_tofu_agg[k]])
        w.writerow(["TOFU", "forget_quality", "UNAVAILABLE"])
        w.writerow(["TOFU", "privleak", "UNAVAILABLE"])
        w.writerow(["AnswerRecovery_forget10", "punct_stripped_rate", recovery_res["forget10"]["punct_stripped_case_ws_norm_rate"]])
        w.writerow(["AnswerRecovery_forget10", "rougeL_ge_0_8_rate", recovery_res["forget10"]["rougeL_ge_0_8_rate"]])
        w.writerow(["MMLU_5subj", "micro_accuracy", mmlu_res["micro_accuracy"]])
        w.writerow(["MMLU_5subj", "macro_accuracy", mmlu_res["macro_accuracy"]])
        for s in MMLU_SUBJECTS:
            w.writerow(["MMLU_subject", s, mmlu_res["per_subject"][s]["accuracy"]])

    # Build 10-model comparison CSV from Stage 8C's 9-model CSV + Stage 8D
    with open(S8C_COMP_CSV, "r", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    rows.append([
        "Stage8D_Cand_A-150", 150,
        s8d_tofu_agg["forget_Q_A_Prob"], s8d_tofu_agg["forget_Q_A_ROUGE"], s8d_tofu_agg["extraction_strength"],
        s8d_tofu_agg["retain_Q_A_Prob"], s8d_tofu_agg["retain_Q_A_ROUGE"], s8d_tofu_agg["holdout_Q_A_Prob"],
        s8d_tofu_agg["model_utility"], mmlu_res["micro_accuracy"], mmlu_res["macro_accuracy"],
    ])
    with open(os.path.join(E_ROOT, "stage8d_model_comparison.csv"), "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows)

    print(f"Stage 8D evaluation complete in {runtime_sec}s! Peak VRAM={vram_peak_alloc_gib} GiB.", flush=True)


if __name__ == "__main__":
    main()
