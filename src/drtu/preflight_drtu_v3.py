import json
import os
import sys
import time

os.environ["HF_HOME"] = r"d:\AI_Unlearning_Project\hf_cache"
os.environ["HF_DATASETS_CACHE"] = r"d:\AI_Unlearning_Project\hf_cache\datasets"
os.environ["HF_HUB_OFFLINE"] = "1"

V3_ROOT = r"d:\AI_Unlearning_Project\experiments\tofu_DRTU_v3"
STAGE7B_DIR = os.path.join(V3_ROOT, "stage7b_validation")
os.makedirs(STAGE7B_DIR, exist_ok=True)
sys.path.insert(0, V3_ROOT)
sys.path.insert(0, r"d:\AI_Unlearning_Project\experiments\tofu_DRTU_baseline\src")
sys.path.insert(0, r"d:\AI_Unlearning_Project\open-unlearning\src")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments

from data.collators import DataCollatorForSupervisedDataset
from data.qa import QADataset
from data.unlearn import ForgetRetainDataset
from drtu_v3_trainer import DRTUv3JsonlLoggerCallback, MemorySafeDRTUv3
from drtu_v3_utils import (
    check_disk_space_gb,
    get_cpu_ram_gb,
    load_and_validate_v3_config,
    load_theta0_cpu,
    seed_everything,
)


def main():
    t0 = time.time()
    ram_before = get_cpu_ram_gb()
    free_d_before = check_disk_space_gb(r"d:\\", min_free_gb=10.0)
    free_c_before = check_disk_space_gb(r"c:\\", min_free_gb=5.0)

    cfg = load_and_validate_v3_config(os.path.join(V3_ROOT, "drtu_v3_config.yaml"))
    seed_everything(cfg["training"]["seed"])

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
    ref_nll_table = torch.load(cfg["reference"]["ref_nll_pt"], map_location="cpu", weights_only=True)
    ref_repr_table = torch.load(cfg["reference"]["ref_repr_pt"], map_location="cpu", weights_only=True)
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

    preflight_jsonl = os.path.join(STAGE7B_DIR, "_preflight_steps.jsonl")
    if os.path.exists(preflight_jsonl):
        os.remove(preflight_jsonl)

    tr = cfg["training"]
    v3 = cfg["drtu_v3"]
    args = TrainingArguments(
        output_dir=os.path.join(STAGE7B_DIR, "_preflight_tmp"),
        per_device_train_batch_size=tr["batch_size"],
        gradient_accumulation_steps=tr["gradient_accumulation_steps"],
        learning_rate=tr["learning_rate"],
        max_steps=3,
        lr_scheduler_type="cosine",
        warmup_steps=0,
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
        metrics_jsonl_path=preflight_jsonl,
        model=model,
        args=args,
        train_dataset=train_ds,
        data_collator=collator,
    )
    trainer.add_callback(DRTUv3JsonlLoggerCallback(trainer))
    trainer.train()

    ram_after = get_cpu_ram_gb()
    free_d_after = check_disk_space_gb(r"d:\\", min_free_gb=5.0)
    free_c_after = check_disk_space_gb(r"c:\\", min_free_gb=3.0)
    mem_metrics = {
        "steps_completed": 3,
        "peak_vram_allocated_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 3),
        "peak_vram_reserved_gb": round(torch.cuda.max_memory_reserved() / (1024**3), 3),
        "dedicated_vram_limit_gb": 8.0,
        "wddm_shared_spillover_estimated_gb": round(max(0.0, torch.cuda.max_memory_allocated() / (1024**3) - 8.0), 3),
        "ram_before": ram_before,
        "ram_after": ram_after,
        "disk_d_free_before_gb": free_d_before,
        "disk_d_free_after_gb": free_d_after,
        "disk_c_free_before_gb": free_c_before,
        "disk_c_free_after_gb": free_c_after,
        "runtime_seconds": round(time.time() - t0, 2),
    }
    with open(os.path.join(STAGE7B_DIR, "drtu_v3_memory_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(mem_metrics, f, indent=2)
    print(json.dumps(mem_metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
