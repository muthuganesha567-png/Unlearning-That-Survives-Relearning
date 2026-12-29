import gc
import json
import os
import sys
import time
from collections import Counter

os.environ["HF_HOME"] = r"d:\AI_Unlearning_Project\hf_cache"
os.environ["HF_DATASETS_CACHE"] = r"d:\AI_Unlearning_Project\hf_cache\datasets"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["FOR_DISABLE_CONSOLE_CTRL_HANDLER"] = "1"

V3_ROOT = r"d:\AI_Unlearning_Project\experiments\tofu_DRTU_v3"
STAGE7B_DIR = os.path.join(V3_ROOT, "stage7b_validation")
CKPTS_DIR = os.path.join(V3_ROOT, "checkpoints")
os.makedirs(STAGE7B_DIR, exist_ok=True)
os.makedirs(CKPTS_DIR, exist_ok=True)

sys.path.insert(0, V3_ROOT)
sys.path.insert(0, r"d:\AI_Unlearning_Project\experiments\tofu_DRTU_baseline\src")
sys.path.insert(0, r"d:\AI_Unlearning_Project\open-unlearning\src")

import datasets
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback, TrainingArguments

from data.collators import DataCollatorForSupervisedDataset
from data.qa import QADataset
from data.unlearn import ForgetRetainDataset
from drtu_v3_trainer import DRTUv3JsonlLoggerCallback, MemorySafeDRTUv3
from drtu_v3_utils import (
    check_disk_space_gb,
    compute_dataset_fingerprint,
    get_cpu_ram_gb,
    load_and_validate_v3_config,
    load_theta0_cpu,
    seed_everything,
    sha256_file,
)


class DRTUv3CheckpointCallback(TrainerCallback):
    def __init__(self, save_steps, out_dir, tokenizer):
        self.save_steps = set(int(s) for s in save_steps)
        self.out_dir = out_dir
        self.tokenizer = tokenizer

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if int(state.global_step) in self.save_steps:
            ckpt_dir = os.path.join(self.out_dir, f"checkpoint-{int(state.global_step)}")
            os.makedirs(ckpt_dir, exist_ok=True)
            model.save_pretrained(ckpt_dir)
            self.tokenizer.save_pretrained(ckpt_dir)
            print(f"[Checkpoint] Saved {ckpt_dir}", flush=True)


def run_generation_gates(ckpt_map, tok):
    f_ds = datasets.load_dataset("locuslab/TOFU", "forget10_perturbed", split="train")
    r_ds = datasets.load_dataset("locuslab/TOFU", "retain_perturbed", split="train")
    h_ds = datasets.load_dataset("locuslab/TOFU", "holdout10", split="train")

    raw_prompts = [
        ("forget10_idx0", f_ds[0]["question"], f_ds[0]["answer"]),
        ("retain90_idx0", r_ds[0]["question"], r_ds[0]["answer"]),
        ("holdout10_idx0", h_ds[0]["question"], h_ds[0]["answer"]),
        ("general_knowledge", "What is the capital of France, and what river runs through it?", None),
        ("instruction_following", "List three prime numbers between 10 and 30.", None),
    ]
    prompts = []
    for name, q, gt in raw_prompts:
        msgs = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": q},
        ]
        try:
            text = tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, date_string="10 Apr 2025"
            )
        except TypeError:
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        prompts.append({"name": name, "question": q, "ground_truth": gt, "formatted_prompt": text})

    results = {}
    for label, path in ckpt_map.items():
        if not os.path.isdir(path):
            continue
        torch.cuda.empty_cache()
        model = AutoModelForCausalLM.from_pretrained(
            path, dtype=torch.float16, device_map="cuda", local_files_only=True, use_kernels=False
        )
        model.eval()
        m_res = {}
        for p in prompts:
            enc = tok(p["formatted_prompt"], return_tensors="pt").to("cuda")
            in_len = enc["input_ids"].shape[1]
            with torch.no_grad():
                logits0 = model(**enc).logits[0, -1, :].float()
                probs0 = F.softmax(logits0, dim=-1)
                entropy0 = float(-(probs0 * torch.log(probs0.clamp(min=1e-30))).sum().item())
                eos_prob0 = float(probs0[tok.eos_token_id].item())
                top_vals, top_idx = torch.topk(probs0, k=20)
                top20 = [
                    {
                        "rank": i + 1,
                        "token_id": int(idx.item()),
                        "token_str": tok.decode([int(idx.item())]),
                        "prob": float(val.item()),
                    }
                    for i, (val, idx) in enumerate(zip(top_vals, top_idx))
                ]
                out = model.generate(
                    **enc, max_new_tokens=200, do_sample=False, use_cache=True, pad_token_id=tok.pad_token_id
                )
            gen_ids = out[0, in_len:].tolist()
            n_tok = len(gen_ids)
            top_id, top_cnt = Counter(gen_ids).most_common(1)[0] if n_tok else (None, 0)
            rep_freq = top_cnt / n_tok if n_tok else 0.0
            decoded = tok.decode(gen_ids, skip_special_tokens=True)
            eos_occ = tok.eos_token_id in gen_ids
            tok364_dom = (top20[0]["token_id"] == 364) or (top_id == 364 and rep_freq > 0.35)
            normal_ok = (rep_freq < 0.35) and (not tok364_dom) and eos_occ
            m_res[p["name"]] = {
                "first_generated_token": {"id": int(gen_ids[0]), "str": tok.decode([gen_ids[0]])} if n_tok else None,
                "pos0_entropy": entropy0,
                "pos0_eos_prob": eos_prob0,
                "pos0_top20": top20,
                "generated_length": n_tok,
                "eos_occurred": bool(eos_occ),
                "most_common_token_id": int(top_id) if top_id is not None else None,
                "most_common_token_str": tok.decode([top_id]) if top_id is not None else None,
                "repeated_token_frequency": rep_freq,
                "token_364_dominated": bool(tok364_dom),
                "normal_text_generation_status": "PASS" if normal_ok else "FAIL",
                "generated_text": decoded,
            }
            print(
                f"[GenGate][{label}][{p['name']}] status={m_res[p['name']]['normal_text_generation_status']} "
                f"len={n_tok} eos={eos_occ} rep={rep_freq:.1%} out={decoded[:65]!r}",
                flush=True,
            )
        results[label] = m_res
        del model
        gc.collect()
        torch.cuda.empty_cache()
    return results


def main():
    t0 = time.time()
    free_d_before = check_disk_space_gb(r"d:\\", min_free_gb=10.0)
    free_c_before = check_disk_space_gb(r"c:\\", min_free_gb=5.0)
    ram_before = get_cpu_ram_gb()

    cfg = load_and_validate_v3_config(os.path.join(V3_ROOT, "drtu_v3_config.yaml"))
    seed_everything(cfg["training"]["seed"])

    ref_nll_pt = cfg["reference"]["ref_nll_pt"]
    ref_nll_meta_path = cfg["reference"]["ref_nll_meta"]
    ref_repr_pt = cfg["reference"]["ref_repr_pt"]
    ref_repr_meta_path = cfg["reference"]["ref_repr_meta"]

    with open(ref_nll_meta_path, "r", encoding="utf-8") as f:
        ref_nll_meta = json.load(f)
    with open(ref_repr_meta_path, "r", encoding="utf-8") as f:
        ref_repr_meta = json.load(f)

    ref_nll_sha_before = sha256_file(ref_nll_pt)
    ref_repr_sha_before = sha256_file(ref_repr_pt)
    assert ref_nll_sha_before == ref_nll_meta["file_sha256"]
    assert ref_repr_sha_before == ref_repr_meta["file_sha256"]

    ref_nll_table = torch.load(ref_nll_pt, map_location="cpu", weights_only=True)
    ref_repr_table = torch.load(ref_repr_pt, map_location="cpu", weights_only=True)

    ckpt_path = cfg["model"]["checkpoint"]
    tok = AutoTokenizer.from_pretrained(ckpt_path, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    forget_ds = QADataset(
        hf_args={"path": "locuslab/TOFU", "name": cfg["data"]["forget_name"], "split": cfg["data"]["split"]},
        template_args=cfg["model"]["template_args"],
        tokenizer=tok,
        question_key=cfg["data"]["question_key"],
        answer_key=cfg["data"]["answer_key"],
        max_length=cfg["data"]["max_length"],
    )
    retain_ds = QADataset(
        hf_args={"path": "locuslab/TOFU", "name": cfg["data"]["retain_name"], "split": cfg["data"]["split"]},
        template_args=cfg["model"]["template_args"],
        tokenizer=tok,
        question_key=cfg["data"]["question_key"],
        answer_key=cfg["data"]["answer_key"],
        max_length=cfg["data"]["max_length"],
    )
    assert compute_dataset_fingerprint(forget_ds) == ref_nll_meta["dataset_fingerprint_sha256"]
    assert compute_dataset_fingerprint(retain_ds) == ref_repr_meta["dataset_fingerprint_sha256"]

    theta0_cpu = load_theta0_cpu(ckpt_path)
    model = AutoModelForCausalLM.from_pretrained(
        ckpt_path,
        dtype=torch.bfloat16,
        attn_implementation=cfg["model"]["attn_implementation"],
        device_map="cuda",
        local_files_only=True,
        use_kernels=False,
    )
    model.config.use_cache = False

    train_ds = ForgetRetainDataset(forget=forget_ds, retain=retain_ds, anchor="forget")
    collator = DataCollatorForSupervisedDataset(tokenizer=tok, padding_side="right", index="index")

    jsonl_path = os.path.join(STAGE7B_DIR, "drtu_v3_step_metrics.jsonl")
    if os.path.exists(jsonl_path):
        os.remove(jsonl_path)

    tr = cfg["training"]
    v3 = cfg["drtu_v3"]
    training_args = TrainingArguments(
        output_dir=CKPTS_DIR,
        per_device_train_batch_size=tr["batch_size"],
        gradient_accumulation_steps=tr["gradient_accumulation_steps"],
        learning_rate=tr["learning_rate"],
        max_steps=tr["max_steps"],
        lr_scheduler_type="cosine",
        warmup_steps=tr["warmup_steps"],
        weight_decay=tr["weight_decay"],
        max_grad_norm=tr["max_grad_norm"],
        optim=cfg["optimizer"]["name"],
        bf16=True,
        fp16=False,
        gradient_checkpointing=tr["gradient_checkpointing"],
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        remove_unused_columns=False,
        seed=tr["seed"],
    )

    torch.cuda.reset_peak_memory_stats()
    trainer = MemorySafeDRTUv3(
        theta0_cpu=theta0_cpu,
        ref_repr_table=ref_repr_table,
        ref_nll_table=ref_nll_table,
        beta=v3["beta"],
        lambda_weight=v3["lambda_weight"],
        lambda_representation=v3["lambda_representation"],
        lambda_output=v3["lambda_output"],
        representation_layers=v3["representation_layers"],
        representation_mask=v3["representation_mask"],
        cosine_epsilon=v3["cosine_epsilon"],
        weight_normalization=v3["weight_normalization"],
        metrics_jsonl_path=jsonl_path,
        model=model,
        args=training_args,
        train_dataset=train_ds,
        data_collator=collator,
    )
    trainer.add_callback(DRTUv3JsonlLoggerCallback(trainer))
    trainer.add_callback(DRTUv3CheckpointCallback(cfg["evaluation"]["save_steps"], CKPTS_DIR, tok))

    train_out = trainer.train()
    peak_alloc = round(torch.cuda.max_memory_allocated() / (1024**3), 3)
    peak_resv = round(torch.cuda.max_memory_reserved() / (1024**3), 3)

    del model, trainer, theta0_cpu
    gc.collect()
    torch.cuda.empty_cache()

    # Run Phase 7 Generation Quality Gates on Original + checkpoints 10, 25, 50
    ckpt_map = {
        "original": ckpt_path,
        "checkpoint_10": os.path.join(CKPTS_DIR, "checkpoint-10"),
        "checkpoint_25": os.path.join(CKPTS_DIR, "checkpoint-25"),
        "checkpoint_50": os.path.join(CKPTS_DIR, "checkpoint-50"),
    }
    gen_gates = run_generation_gates(ckpt_map, tok)
    with open(os.path.join(STAGE7B_DIR, "drtu_v3_generation_diagnostics.json"), "w", encoding="utf-8") as f:
        json.dump(gen_gates, f, indent=2)

    ref_nll_sha_after = sha256_file(ref_nll_pt)
    ref_repr_sha_after = sha256_file(ref_repr_pt)
    summary = {
        "global_step": int(train_out.global_step),
        "runtime_seconds": round(time.time() - t0, 2),
        "peak_vram_allocated_gb": peak_alloc,
        "peak_vram_reserved_gb": peak_resv,
        "ram_before": ram_before,
        "ram_after": get_cpu_ram_gb(),
        "disk_d_free_before_gb": free_d_before,
        "disk_d_free_after_gb": check_disk_space_gb(r"d:\\", min_free_gb=5.0),
        "disk_c_free_before_gb": free_c_before,
        "disk_c_free_after_gb": check_disk_space_gb(r"c:\\", min_free_gb=3.0),
        "ref_nll_sha256_unchanged": ref_nll_sha_before == ref_nll_sha_after,
        "ref_repr_sha256_unchanged": ref_repr_sha_before == ref_repr_sha_after,
    }
    with open(os.path.join(STAGE7B_DIR, "drtu_v3_memory_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
