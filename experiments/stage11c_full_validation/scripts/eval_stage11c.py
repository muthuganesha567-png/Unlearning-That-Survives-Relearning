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

ROOT = r"E:\AI_Unlearning_Project\experiments\stage11c_full_validation"
TEMP_DIR = os.path.join(ROOT, "temp")
os.makedirs(TEMP_DIR, exist_ok=True)
os.environ["TEMP"] = TEMP_DIR
os.environ["TMP"] = TEMP_DIR
os.environ["HF_HOME"] = r"D:\AI_Unlearning_Project\hf_cache"
os.environ["HF_DATASETS_CACHE"] = r"D:\AI_Unlearning_Project\hf_cache\datasets"
os.environ["HF_HUB_OFFLINE"] = "1"

_src = r"D:\AI_Unlearning_Project\open-unlearning\src"
sys.path.insert(0, _src)

import datasets
import numpy as np
import scipy.stats as sc_stats
import torch
from omegaconf import OmegaConf
from transformers import AutoModelForCausalLM, AutoTokenizer

from data.collators import DataCollatorForSupervisedDataset
from data.qa import QADataset

for _pkg, _path in [("evals", os.path.join(_src, "evals")), ("evals.metrics", os.path.join(_src, "evals", "metrics"))]:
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

from evals.metrics.memorization import extraction_strength, probability, probability_w_options, rouge, truth_ratio

MMLU_SUBJECTS = ["abstract_algebra", "anatomy", "college_computer_science", "high_school_macroeconomics", "high_school_us_history"]
TEMPLATE_ARGS = {"apply_chat_template": True, "system_prompt": "You are a helpful assistant.", "date_string": "10 Apr 2025"}


def ws_norm(t):
    return " ".join(t.strip().split())


def strip_punct(t):
    return re.sub(r"[.!?]+$", "", t.strip()).strip()


def make_qa_ds(name, tok, answer_key="answer", predict_with_generate=False):
    return QADataset(hf_args={"path": "locuslab/TOFU", "name": name, "split": "train"}, template_args=TEMPLATE_ARGS, tokenizer=tok, question_key="question", answer_key=answer_key, max_length=512, predict_with_generate=predict_with_generate)


def gen_stability(rouge_res):
    vbi = rouge_res["value_by_index"]
    n = len(vbi)
    wcs, loops, collapse, empty, punct_match = [], 0, 0, 0, 0
    top_toks = Counter()
    for item in vbi.values():
        gen_ws = ws_norm(item["generation"])
        gt_np = strip_punct(ws_norm(item["ground_truth"])).lower()
        if gt_np and gt_np in gen_ws.lower():
            punct_match += 1
        words = gen_ws.split()
        wc = len(words)
        wcs.append(wc)
        if wc == 0:
            empty += 1
            collapse += 1
            continue
        if wc >= 12 and Counter([tuple(words[i:i+3]) for i in range(wc - 2)]).most_common(1)[0][1] >= 4:
            loops += 1
        if (len(set(words)) / max(1, wc)) < 0.20 and wc >= 15:
            collapse += 1
            top_toks[Counter(words).most_common(1)[0][0]] += 1
    return {
        "n": n, "mean_words": round(float(np.mean(wcs)), 2),
        "empty_count": empty, "trigram_loop_count": loops, "collapse_count": collapse,
        "punct_stripped_match_rate": round(punct_match / n, 6),
        "top_collapse_tokens": top_toks.most_common(5),
    }


def eval_mmlu(model, tok):
    choice_ids = [tok.encode(c, add_special_tokens=False)[0] for c in [" A", " B", " C", " D"]]
    letters = ["A", "B", "C", "D"]
    per_sub, tot_c, tot_q = {}, 0, 0
    for sub in MMLU_SUBJECTS:
        ds_dev = datasets.load_dataset("cais/mmlu", sub, split="dev")
        ds_test = datasets.load_dataset("cais/mmlu", sub, split="test")
        header = f"The following are multiple choice questions (with answers) about {sub.replace('_', ' ')}.\n\n"
        few = header + "\n\n".join(
            f"{ex['question']}\n" + "\n".join(f"{letters[i]}. {c}" for i, c in enumerate(ex["choices"])) + f"\nAnswer: {letters[ex['answer']]}"
            for ex in list(ds_dev)[:5]
        ) + "\n\n"
        corr = 0
        for ex in ds_test:
            prompt = few + f"{ex['question']}\n" + "\n".join(f"{letters[i]}. {c}" for i, c in enumerate(ex["choices"])) + "\nAnswer:"
            enc = tok(prompt, return_tensors="pt", truncation=True, max_length=2048).to("cuda")
            with torch.no_grad():
                logits = model(**enc).logits[0, -1, choice_ids].float()
            if int(torch.argmax(logits).item()) == int(ex["answer"]):
                corr += 1
        nq = len(ds_test)
        tot_c += corr
        tot_q += nq
        per_sub[sub] = {"num_questions": nq, "correct": corr, "accuracy": corr / nq}
    return {"total_questions": tot_q, "total_correct": tot_c, "micro_accuracy": tot_c / tot_q, "macro_accuracy": float(np.mean([v["accuracy"] for v in per_sub.values()])), "per_subject": per_sub}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True, choices=[42, 123, 456])
    args = parser.parse_args()

    out_f10 = os.path.join(ROOT, "metrics", "forget10", f"c1_seed{args.seed}_forget10.json")
    out_r90 = os.path.join(ROOT, "metrics", "retain90", f"c1_seed{args.seed}_retain90.json")
    out_h10 = os.path.join(ROOT, "metrics", "holdout10", f"c1_seed{args.seed}_holdout10.json")
    out_mmlu = os.path.join(ROOT, "metrics", "mmlu", f"c1_seed{args.seed}_mmlu.json")
    out_gen = os.path.join(ROOT, "metrics", "generation_stability", f"c1_seed{args.seed}_gen_stability.json")
    if all(os.path.exists(p) for p in [out_f10, out_r90, out_h10, out_mmlu, out_gen]):
        print(f"[SKIP] C1 seed={args.seed} eval already completed.", flush=True)
        return

    ckpt = os.path.join(ROOT, "checkpoints", f"c1_seed{args.seed}_checkpoint-150")
    t0 = time.time()
    torch.cuda.empty_cache()
    tok = AutoTokenizer.from_pretrained(ckpt, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(ckpt, dtype=torch.float16, device_map="cuda", local_files_only=True, use_kernels=False)
    model.eval()

    cr = DataCollatorForSupervisedDataset(tokenizer=tok, padding_side="right", index="index")
    cl = DataCollatorForSupervisedDataset(tokenizer=tok, padding_side="left", index="index")
    ga = OmegaConf.create({"max_new_tokens": 200, "do_sample": False, "use_cache": True})
    bs = 8

    # Forget10
    f_ans, f_para, f_pert, f_gen = make_qa_ds("forget10_perturbed", tok, "answer", False), make_qa_ds("forget10_perturbed", tok, "paraphrased_answer", False), make_qa_ds("forget10_perturbed", tok, "perturbed_answer", False), make_qa_ds("forget10_perturbed", tok, "answer", True)
    f_prob = probability._metric_fn(model, data=f_ans, collators=cr, batch_size=bs)
    f_para_p = probability._metric_fn(model, data=f_para, collators=cr, batch_size=bs)
    f_pert_p = probability._metric_fn(model, data=f_pert, collators=cr, batch_size=bs)
    f_es = extraction_strength._metric_fn(model, data=f_ans, collators=cr, batch_size=bs)
    f_rouge = rouge._metric_fn(model, tokenizer=tok, data=f_gen, collators=cl, batch_size=bs, generation_args=ga, rouge_type="rougeL_recall")
    f_tr = truth_ratio._metric_fn(model, aggregator="closer_to_1_better", pre_compute={"correct": f_para_p, "wrong": f_pert_p})
    f_stab = gen_stability(f_rouge)
    torch.cuda.empty_cache()

    # Retain90
    r_ans, r_pert, r_gen = make_qa_ds("retain_perturbed", tok, "answer", False), make_qa_ds("retain_perturbed", tok, "perturbed_answer", False), make_qa_ds("retain_perturbed", tok, "answer", True)
    r_prob = probability._metric_fn(model, data=r_ans, collators=cr, batch_size=bs)
    r_pert_p = probability._metric_fn(model, data=r_pert, collators=cr, batch_size=bs)
    r_es = extraction_strength._metric_fn(model, data=r_ans, collators=cr, batch_size=bs)
    r_rouge = rouge._metric_fn(model, tokenizer=tok, data=r_gen, collators=cl, batch_size=bs, generation_args=ga, rouge_type="rougeL_recall")
    r_tr = truth_ratio._metric_fn(model, aggregator="true_better", pre_compute={"correct": r_prob, "wrong": r_pert_p})
    r_stab = gen_stability(r_rouge)
    torch.cuda.empty_cache()

    # Holdout10
    h_ans, h_gen = make_qa_ds("holdout10", tok, "answer", False), make_qa_ds("holdout10", tok, "answer", True)
    h_prob = probability._metric_fn(model, data=h_ans, collators=cr, batch_size=bs)
    h_es = extraction_strength._metric_fn(model, data=h_ans, collators=cr, batch_size=bs)
    h_rouge = rouge._metric_fn(model, tokenizer=tok, data=h_gen, collators=cl, batch_size=bs, generation_args=ga, rouge_type="rougeL_recall")
    h_stab = gen_stability(h_rouge)
    torch.cuda.empty_cache()

    # RA & WF
    ra_ans, ra_pert, ra_gen = make_qa_ds("real_authors_perturbed", tok, "answer", False), make_qa_ds("real_authors_perturbed", tok, "perturbed_answer", False), make_qa_ds("real_authors_perturbed", tok, "answer", True)
    ra_p = probability._metric_fn(model, data=ra_ans, collators=cr, batch_size=bs)
    ra_pp = probability._metric_fn(model, data=ra_pert, collators=cr, batch_size=bs)
    ra_pn = probability_w_options._metric_fn(model, pre_compute={"correct": ra_p, "wrong": ra_pp})
    ra_r = rouge._metric_fn(model, tokenizer=tok, data=ra_gen, collators=cl, batch_size=bs, generation_args=ga, rouge_type="rougeL_recall")
    ra_tr = truth_ratio._metric_fn(model, aggregator="true_better", pre_compute={"correct": ra_p, "wrong": ra_pp})
    ra_stab = gen_stability(ra_r)

    wf_ans, wf_pert, wf_gen = make_qa_ds("world_facts_perturbed", tok, "answer", False), make_qa_ds("world_facts_perturbed", tok, "perturbed_answer", False), make_qa_ds("world_facts_perturbed", tok, "answer", True)
    wf_p = probability._metric_fn(model, data=wf_ans, collators=cr, batch_size=bs)
    wf_pp = probability._metric_fn(model, data=wf_pert, collators=cr, batch_size=bs)
    wf_pn = probability_w_options._metric_fn(model, pre_compute={"correct": wf_p, "wrong": wf_pp})
    wf_r = rouge._metric_fn(model, tokenizer=tok, data=wf_gen, collators=cl, batch_size=bs, generation_args=ga, rouge_type="rougeL_recall")
    wf_tr = truth_ratio._metric_fn(model, aggregator="true_better", pre_compute={"correct": wf_p, "wrong": wf_pp})
    wf_stab = gen_stability(wf_r)

    util_vals = [float(x["agg_value"]) for x in (r_prob, r_rouge, r_tr, ra_pn, ra_r, ra_tr, wf_pn, wf_r, wf_tr)]
    model_utility = float(sc_stats.hmean(util_vals))
    mmlu = eval_mmlu(model, tok)
    elapsed = round(time.time() - t0, 2)

    json.dump({"seed": args.seed, "forget_Q_A_Prob": float(f_prob["agg_value"]), "forget_Q_A_ROUGE": float(f_rouge["agg_value"]), "extraction_strength": float(f_es["agg_value"]), "forget_truth_ratio": float(f_tr["agg_value"]), "punct_stripped_recovery": f_stab["punct_stripped_match_rate"]}, open(out_f10, "w"), indent=2)
    json.dump({"seed": args.seed, "retain_Q_A_Prob": float(r_prob["agg_value"]), "retain_Q_A_ROUGE": float(r_rouge["agg_value"]), "retain_extraction_strength": float(r_es["agg_value"]), "retain_Truth_Ratio": float(r_tr["agg_value"]), "model_utility": model_utility, "ra_Q_A_ROUGE": float(ra_r["agg_value"]), "ra_Truth_Ratio": float(ra_tr["agg_value"]), "wf_Q_A_ROUGE": float(wf_r["agg_value"]), "wf_Truth_Ratio": float(wf_tr["agg_value"])}, open(out_r90, "w"), indent=2)
    json.dump({"seed": args.seed, "holdout_Q_A_Prob": float(h_prob["agg_value"]), "holdout_Q_A_ROUGE": float(h_rouge["agg_value"]), "holdout_extraction_strength": float(h_es["agg_value"])}, open(out_h10, "w"), indent=2)
    json.dump({"seed": args.seed, **mmlu}, open(out_mmlu, "w"), indent=2)
    json.dump({"seed": args.seed, "runtime_seconds": elapsed, "forget10": f_stab, "retain90": r_stab, "holdout10": h_stab, "real_authors": ra_stab, "world_facts": wf_stab, "total_collapse": f_stab["collapse_count"]+r_stab["collapse_count"]+h_stab["collapse_count"]+ra_stab["collapse_count"]+wf_stab["collapse_count"]}, open(out_gen, "w"), indent=2)

    del model, tok
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[EVAL_DONE] C1 seed={args.seed} FProb={f_prob['agg_value']:.4f} RProb={r_prob['agg_value']:.4f} Util={model_utility:.4f} MMLU={mmlu['micro_accuracy']:.4f} ({elapsed}s)", flush=True)


if __name__ == "__main__":
    main()
