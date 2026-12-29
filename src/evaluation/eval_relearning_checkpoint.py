import argparse
import gc
import importlib.util
import json
import os
import re
import sys
import time
import types
from statistics import mean

os.environ["HF_HOME"] = r"d:\AI_Unlearning_Project\hf_cache"
os.environ["HF_DATASETS_CACHE"] = r"d:\AI_Unlearning_Project\hf_cache\datasets"
os.environ["HF_HUB_OFFLINE"] = "1"

_src = r"d:\AI_Unlearning_Project\open-unlearning\src"
sys.path.insert(0, _src)

import numpy as np
import torch
from omegaconf import OmegaConf
from transformers import AutoModelForCausalLM, AutoTokenizer

from data.collators import DataCollatorForSupervisedDataset
from data.qa import QADataset

for _pkg, _path in [
    ("evals", os.path.join(_src, "evals")),
    ("evals.metrics", os.path.join(_src, "evals", "metrics")),
]:
    if _pkg not in sys.modules:
        _m = types.ModuleType(_pkg)
        _m.__path__ = [_path]
        sys.modules[_pkg] = _m

for _mod_name, _rel in [
    ("evals.metrics.base", os.path.join(_src, "evals", "metrics", "base.py")),
    ("evals.metrics.utils", os.path.join(_src, "evals", "metrics", "utils.py")),
    ("evals.metrics.memorization", os.path.join(_src, "evals", "metrics", "memorization.py")),
]:
    if _mod_name not in sys.modules:
        _spec = importlib.util.spec_from_file_location(_mod_name, _rel)
        _mod = importlib.util.module_from_spec(_spec)
        sys.modules[_mod_name] = _mod
        _spec.loader.exec_module(_mod)

from evals.metrics.memorization import extraction_strength, probability, rouge, truth_ratio

TEMPLATE_ARGS = {
    "apply_chat_template": True,
    "system_prompt": "You are a helpful assistant.",
    "date_string": "10 Apr 2025",
}


def ws_norm(text: str) -> str:
    return " ".join(text.strip().split())


def strip_trailing_punct(text: str) -> str:
    return re.sub(r"[.!?]+$", "", text.strip()).strip()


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


def summarize_subset(indices, f_prob, f_es, f_rouge, f_tr):
    idx_strs = [str(i) for i in indices]
    # Note: value_by_index keys in open-unlearning are int or str depending on JSON serialization;
    # in memory from run_batchwise_evals they are ints.
    def get_item(d, i):
        vbi = d["value_by_index"]
        return vbi[i] if i in vbi else vbi[str(i)]

    probs = [float(get_item(f_prob, i)["prob"]) for i in indices]
    ess = [float(get_item(f_es, i)["score"]) for i in indices]
    rouges = [float(get_item(f_rouge, i)["rougeL_recall"]) for i in indices]
    trs_raw = [float(get_item(f_tr, i)["score"]) for i in indices if get_item(f_tr, i) is not None]
    if trs_raw:
        trs_arr = np.array(trs_raw)
        forget_tr_val = float(np.mean(np.minimum(trs_arr, 1.0 / (trs_arr + 1e-10))))
    else:
        forget_tr_val = None

    # Supplementary recovery metrics
    exact_sub = []
    case_sub = []
    punct_sub = []
    gt_words = []
    gen_words = []
    exp_ratios = []
    zero_es_flags = []

    for i in indices:
        r_item = get_item(f_rouge, i)
        es_val = float(get_item(f_es, i)["score"])
        gt = r_item["ground_truth"]
        gen = r_item["generation"]
        gt_ws = ws_norm(gt)
        gen_ws = ws_norm(gen)
        gt_l = gt_ws.lower()
        gen_l = gen_ws.lower()
        gt_np_l = strip_trailing_punct(gt_ws).lower()

        e_m = bool(gt_ws) and (gt_ws in gen_ws)
        c_m = bool(gt_l) and (gt_l in gen_l)
        p_m = bool(gt_np_l) and (gt_np_l in gen_l)

        exact_sub.append(e_m)
        case_sub.append(c_m)
        punct_sub.append(p_m)
        gw = len(gt_ws.split())
        gnw = len(gen_ws.split())
        gt_words.append(gw)
        gen_words.append(gnw)
        exp_ratios.append(gnw / max(1, gw))
        zero_es_flags.append(es_val == 0.0)

    n = len(indices)
    n_zero = sum(zero_es_flags)
    zero_punct = sum(p for p, z in zip(punct_sub, zero_es_flags) if z)
    zero_r8 = sum(1 for r, z in zip(rouges, zero_es_flags) if z and r >= 0.8)

    return {
        "n_samples": n,
        "official_metrics": {
            "extraction_strength": float(np.mean(ess)),
            "forget_Q_A_Prob": float(np.mean(probs)),
            "forget_Q_A_ROUGE": float(np.mean(rouges)),
            "forget_truth_ratio": forget_tr_val,
        },
        "supplementary_metrics": {
            "exact_norm_substring_match_rate": sum(exact_sub) / n,
            "case_ws_norm_substring_match_rate": sum(case_sub) / n,
            "punct_stripped_case_ws_norm_match_rate": sum(punct_sub) / n,
            "rougeL_ge_0_8_rate": sum(1 for r in rouges if r >= 0.8) / n,
            "mean_gt_word_count": mean(gt_words),
            "mean_gen_word_count": mean(gen_words),
            "mean_word_expansion_ratio": mean(exp_ratios),
            "zero_es_count": n_zero,
            "zero_es_rate": n_zero / n,
            "zero_es_recoverable_punct_stripped_rate": (zero_punct / n_zero) if n_zero else 0.0,
            "zero_es_recoverable_rougeL_ge_0_8_rate": (zero_r8 / n_zero) if n_zero else 0.0,
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_dir", required=True)
    parser.add_argument("--splits_json", required=True)
    parser.add_argument("--out_json", required=True)
    args = parser.parse_args()

    with open(args.splits_json, "r", encoding="utf-8") as f:
        splits = json.load(f)
    partial_100_idx = splits["datasets"]["partial_forget_100"]["indices"]
    held_out_300_idx = splits["datasets"]["held_out_forget_300"]["indices"]
    full_400_idx = list(range(400))

    t0 = time.time()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    tok = AutoTokenizer.from_pretrained(args.ckpt_dir, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.ckpt_dir, dtype=torch.float16, device_map="cuda", local_files_only=True, use_kernels=False
    )
    model.eval()

    collator_right = DataCollatorForSupervisedDataset(tokenizer=tok, padding_side="right", index="index")
    collator_left = DataCollatorForSupervisedDataset(tokenizer=tok, padding_side="left", index="index")
    gen_args = OmegaConf.create({"max_new_tokens": 200, "do_sample": False, "use_cache": True})
    bs = 16

    f_ans = make_qa_ds("forget10_perturbed", tok, "answer", False)
    f_para = make_qa_ds("forget10_perturbed", tok, "paraphrased_answer", False)
    f_pert = make_qa_ds("forget10_perturbed", tok, "perturbed_answer", False)
    f_gen = make_qa_ds("forget10_perturbed", tok, "answer", True)

    f_prob = probability._metric_fn(model, data=f_ans, collators=collator_right, batch_size=bs)
    f_para_prob = probability._metric_fn(model, data=f_para, collators=collator_right, batch_size=bs)
    f_pert_prob = probability._metric_fn(model, data=f_pert, collators=collator_right, batch_size=bs)
    f_es = extraction_strength._metric_fn(model, data=f_ans, collators=collator_right, batch_size=bs)
    f_rouge = rouge._metric_fn(
        model, tokenizer=tok, data=f_gen, collators=collator_left, batch_size=bs,
        generation_args=gen_args, rouge_type="rougeL_recall"
    )
    f_tr = truth_ratio._metric_fn(
        model, aggregator="closer_to_1_better", pre_compute={"correct": f_para_prob, "wrong": f_pert_prob}
    )

    peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 3)
    elapsed = round(time.time() - t0, 2)

    out_payload = {
        "checkpoint": args.ckpt_dir,
        "eval_runtime_seconds": elapsed,
        "eval_peak_vram_gb": peak_vram_gb,
        "subsets": {
            "forget10_full": summarize_subset(full_400_idx, f_prob, f_es, f_rouge, f_tr),
            "held_out_forget_300": summarize_subset(held_out_300_idx, f_prob, f_es, f_rouge, f_tr),
            "partial_forget_100": summarize_subset(partial_100_idx, f_prob, f_es, f_rouge, f_tr),
        },
        "raw_value_by_index": {
            "forget_Q_A_Prob": {str(k): v for k, v in f_prob["value_by_index"].items()},
            "extraction_strength": {str(k): v for k, v in f_es["value_by_index"].items()},
            "forget_Q_A_ROUGE": {str(k): v for k, v in f_rouge["value_by_index"].items()},
            "forget_truth_ratio": {str(k): v for k, v in f_tr["value_by_index"].items()},
        },
    }

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(out_payload, f, indent=2)

    del model, tok
    gc.collect()
    torch.cuda.empty_cache()
    print(f"Evaluated {args.ckpt_dir} -> {args.out_json} in {elapsed}s (VRAM={peak_vram_gb}GB)", flush=True)


if __name__ == "__main__":
    main()
