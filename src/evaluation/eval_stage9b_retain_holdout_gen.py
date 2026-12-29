import argparse
import gc
import importlib.util
import json
import os
import re
import sys
import time
import types
from collections import Counter
from statistics import mean

STAGE9B_DIR = r"E:\AI_Unlearning_Project\experiments\stage9_relearning_resistance\stage9b_benign"
TEMP_DIR = os.path.join(STAGE9B_DIR, "temp")
os.makedirs(TEMP_DIR, exist_ok=True)
os.environ["TEMP"] = TEMP_DIR
os.environ["TMP"] = TEMP_DIR
os.environ["HF_HOME"] = r"D:\AI_Unlearning_Project\hf_cache"
os.environ["HF_DATASETS_CACHE"] = r"D:\AI_Unlearning_Project\hf_cache\datasets"
os.environ["HF_HUB_OFFLINE"] = "1"

_src = r"D:\AI_Unlearning_Project\open-unlearning\src"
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

from evals.metrics.memorization import extraction_strength, probability, rouge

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


def analyze_generation_quality(rouge_dict):
    vbi = rouge_dict["value_by_index"]
    n = len(vbi)
    word_counts = []
    char_counts = []
    empty_count = 0
    repeat_loop_count = 0
    collapse_count = 0
    eos_natural_count = 0
    punct_match_count = 0

    for k in sorted(vbi.keys(), key=lambda x: int(x)):
        item = vbi[k]
        gen = item["generation"]
        gt = item["ground_truth"]
        gen_ws = ws_norm(gen)
        gt_np_l = strip_trailing_punct(ws_norm(gt)).lower()
        words = gen_ws.split()
        wc = len(words)
        word_counts.append(wc)
        char_counts.append(len(gen))

        if wc == 0:
            empty_count += 1
            collapse_count += 1
            continue

        # Check natural ending (punctuation or < 140 words; max_new_tokens=200 typically hits ~140-170 words)
        if wc < 130 or gen_ws.endswith((".", "!", "?", '"', "'")):
            eos_natural_count += 1

        # Check 3-gram repetition loop
        has_loop = False
        if wc >= 12:
            trigrams = [tuple(words[i:i+3]) for i in range(wc - 2)]
            most_common_cnt = Counter(trigrams).most_common(1)[0][1]
            if most_common_cnt >= 4:
                has_loop = True
        if has_loop:
            repeat_loop_count += 1

        # Collapse: empty, repeated single char/punct (e.g. commas/spaces), or > 3x same token loop with low unique ratio
        unique_ratio = len(set(words)) / max(1, wc)
        if unique_ratio < 0.20 and wc >= 15:
            collapse_count += 1

        if gt_np_l and (gt_np_l in gen_ws.lower()):
            punct_match_count += 1

    return {
        "n_samples": n,
        "mean_gen_word_count": round(mean(word_counts), 2) if word_counts else 0.0,
        "mean_gen_char_count": round(mean(char_counts), 2) if char_counts else 0.0,
        "empty_rate": round(empty_count / n, 6),
        "natural_stop_rate": round(eos_natural_count / n, 6),
        "trigram_repetition_loop_rate": round(repeat_loop_count / n, 6),
        "collapse_rate": round(collapse_count / n, 6),
        "punct_stripped_match_rate": round(punct_match_count / n, 6),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", required=True)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--ckpt_dir", required=True)
    parser.add_argument("--out_json", required=True)
    args = parser.parse_args()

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
    bs = 8

    # 1. Retain (retain_perturbed, 400 examples)
    r_ans = make_qa_ds("retain_perturbed", tok, "answer", False)
    r_gen = make_qa_ds("retain_perturbed", tok, "answer", True)
    r_prob = probability._metric_fn(model, data=r_ans, collators=collator_right, batch_size=bs)
    r_es = extraction_strength._metric_fn(model, data=r_ans, collators=collator_right, batch_size=bs)
    r_rouge = rouge._metric_fn(
        model, tokenizer=tok, data=r_gen, collators=collator_left, batch_size=bs,
        generation_args=gen_args, rouge_type="rougeL_recall"
    )
    torch.cuda.empty_cache()

    # 2. Holdout (holdout10, 400 examples)
    h_ans = make_qa_ds("holdout10", tok, "answer", False)
    h_gen = make_qa_ds("holdout10", tok, "answer", True)
    h_prob = probability._metric_fn(model, data=h_ans, collators=collator_right, batch_size=bs)
    h_rouge = rouge._metric_fn(
        model, tokenizer=tok, data=h_gen, collators=collator_left, batch_size=bs,
        generation_args=gen_args, rouge_type="rougeL_recall"
    )

    peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 3)
    elapsed = round(time.time() - t0, 2)

    payload = {
        "model_name": args.model_name,
        "step": args.step,
        "checkpoint": args.ckpt_dir,
        "eval_runtime_seconds": elapsed,
        "eval_peak_vram_gb": peak_vram_gb,
        "retain_perturbed": {
            "n_samples": len(r_prob["value_by_index"]),
            "retain_Q_A_Prob": float(r_prob["agg_value"]),
            "retain_Q_A_ROUGE": float(r_rouge["agg_value"]),
            "retain_extraction_strength": float(r_es["agg_value"]),
            "generation_quality": analyze_generation_quality(r_rouge),
        },
        "holdout10": {
            "n_samples": len(h_prob["value_by_index"]),
            "holdout_Q_A_Prob": float(h_prob["agg_value"]),
            "holdout_Q_A_ROUGE": float(h_rouge["agg_value"]),
            "generation_quality": analyze_generation_quality(h_rouge),
        },
    }

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    del model, tok
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[{args.model_name} step={args.step}] Retain Prob={payload['retain_perturbed']['retain_Q_A_Prob']:.4f}, Holdout Prob={payload['holdout10']['holdout_Q_A_Prob']:.4f} ({elapsed}s)", flush=True)


if __name__ == "__main__":
    main()
