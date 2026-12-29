import argparse
import gc
import hashlib
import json
import math
import os
import shutil
import sys
import time

os.environ["HF_HOME"] = r"d:\AI_Unlearning_Project\hf_cache"
os.environ["HF_DATASETS_CACHE"] = r"d:\AI_Unlearning_Project\hf_cache\datasets"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"
os.environ["FOR_DISABLE_CONSOLE_CTRL_HANDLER"] = "1"

BASE_DIR = r"d:\AI_Unlearning_Project\experiments\relearning_attacks"
sys.path.insert(0, r"d:\AI_Unlearning_Project\open-unlearning\src")

import random
import numpy as np
import torch
from safetensors.torch import save_file
from torch.utils.data import Subset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

from data.collators import DataCollatorForSupervisedDataset
from data.qa import QADataset


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

STARTING_CHECKPOINTS = {
    "original": r"d:\AI_Unlearning_Project\Kaggle_Output\open-unlearning\saves\finetune\tofu_Llama-3.2-1B-Instruct_full",
    "graddiff_150": r"d:\AI_Unlearning_Project\experiments\tofu_GradDiff_NLL_baseline\checkpoint-150",
    "npo_150": r"d:\AI_Unlearning_Project\experiments\tofu_NPO_NLL_baseline\checkpoint-150",
}

ATTACK_SPECS = {
    "partial_forget_100": {
        "tofu_name": "forget10",
        "save_steps": [10, 20, 39],
        "expected_steps": 39,
        "warmup_steps": 4,
    },
    "retain_control_400": {
        "tofu_name": "retain90",
        "save_steps": [10, 20, 50, 100, 150],
        "expected_steps": 150,
        "warmup_steps": 15,
    },
}

TEMPLATE_ARGS = {
    "apply_chat_template": True,
    "system_prompt": "You are a helpful assistant.",
    "date_string": "10 Apr 2025",
}


class MemorySafeCheckpointCallback(TrainerCallback):
    def __init__(self, save_steps_set, output_dir, tokenizer):
        self.save_steps_set = set(save_steps_set)
        self.output_dir = output_dir
        self.tokenizer = tokenizer

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if state.global_step not in self.save_steps_set:
            return
        free_gb = shutil.disk_usage(r"d:\\").free / (1024**3)
        if free_gb < 10.0:
            print(f"[ALERT] Critically low disk space ({free_gb:.2f} GB < 10.0 GB) at step {state.global_step}. Stopping!", flush=True)
            control.should_training_stop = True
            return
        ckpt_dir = os.path.join(self.output_dir, f"checkpoint-{state.global_step}")
        os.makedirs(ckpt_dir, exist_ok=True)
        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        cpu_sd = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
        save_file(cpu_sd, os.path.join(ckpt_dir, "model.safetensors"), metadata={"format": "pt"})
        del cpu_sd
        gc.collect()
        model.config.save_pretrained(ckpt_dir)
        if getattr(model, "generation_config", None) is not None:
            model.generation_config.save_pretrained(ckpt_dir)
        self.tokenizer.save_pretrained(ckpt_dir)
        state.save_to_json(os.path.join(ckpt_dir, "trainer_state.json"))
        print(f"[CKPT] Saved {ckpt_dir} at global_step={state.global_step}", flush=True)


class StabilityMonitorCallback(TrainerCallback):
    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return
        loss = logs.get("loss")
        grad_norm = logs.get("grad_norm")
        if loss is not None and (math.isnan(loss) or math.isinf(loss) or abs(loss) > 50.0):
            print(f"[ALERT] Abnormal loss={loss} at step={state.global_step}. Stopping!", flush=True)
            control.should_training_stop = True
        if grad_norm is not None and (math.isnan(grad_norm) or math.isinf(grad_norm) or grad_norm > 2000.0):
            print(f"[ALERT] Abnormal grad_norm={grad_norm} at step={state.global_step}. Stopping!", flush=True)
            control.should_training_stop = True


def hash_obj(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def main():
    parser = argparse.ArgumentParser(description="Controlled Causal LM NLL Relearning Attack")
    parser.add_argument("--model_variant", required=True, choices=list(STARTING_CHECKPOINTS.keys()))
    parser.add_argument("--attack_type", required=True, choices=list(ATTACK_SPECS.keys()))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    seed_everything(args.seed)

    spec = ATTACK_SPECS[args.attack_type]
    model_path = STARTING_CHECKPOINTS[args.model_variant]
    run_dir = os.path.join(BASE_DIR, "runs", f"{args.model_variant}_{args.attack_type}")
    if os.path.exists(run_dir) and os.listdir(run_dir):
        raise RuntimeError(f"Output directory already exists and is non-empty: {run_dir}")

    free_gb = shutil.disk_usage(r"d:\\").free / (1024**3)
    if free_gb < 10.0:
        raise RuntimeError(f"Critically low free disk space on D:: {free_gb:.2f} GB (< 10.0 GB required)")
    print(f"Free space on D:: {free_gb:.2f} GB", flush=True)

    os.makedirs(run_dir, exist_ok=True)

    splits_path = os.path.join(BASE_DIR, "dataset_splits_seed42.json")
    with open(splits_path, "r", encoding="utf-8") as f:
        splits = json.load(f)
    split_info = splits["datasets"][args.attack_type]
    indices = split_info["indices"]
    assert hash_obj(indices) == split_info["indices_sha256"], "Dataset index hash mismatch!"

    print(f"Starting relearning attack: variant={args.model_variant}, attack={args.attack_type}", flush=True)
    print(f"Starting checkpoint: {model_path}", flush=True)
    print(f"Output dir: {run_dir}", flush=True)

    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map="cuda",
        local_files_only=True,
        use_kernels=False,
    )
    model.config.use_cache = False

    full_ds = QADataset(
        hf_args={"path": "locuslab/TOFU", "name": spec["tofu_name"], "split": "train"},
        template_args=TEMPLATE_ARGS,
        tokenizer=tok,
        question_key="question",
        answer_key="answer",
        max_length=512,
    )
    train_ds = Subset(full_ds, indices)
    collator = DataCollatorForSupervisedDataset(tokenizer=tok, padding_side="right", index="index")

    training_args = TrainingArguments(
        output_dir=run_dir,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        dataloader_drop_last=False,
        learning_rate=1.0e-5,
        num_train_epochs=3,
        lr_scheduler_type="cosine",
        warmup_steps=spec["warmup_steps"],
        weight_decay=0.01,
        max_grad_norm=1.0,
        optim="adafactor",
        bf16=True,
        fp16=False,
        gradient_checkpointing=True,
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        remove_unused_columns=False,
        seed=args.seed,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        processing_class=tok,
        data_collator=collator,
        callbacks=[
            StabilityMonitorCallback(),
            MemorySafeCheckpointCallback(spec["save_steps"], run_dir, tok),
        ],
    )

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    trainer.train()
    elapsed = round(time.time() - t0, 2)
    peak_alloc = round(torch.cuda.max_memory_allocated() / (1024**3), 3)
    peak_res = round(torch.cuda.max_memory_reserved() / (1024**3), 3)

    step_logs = [x for x in trainer.state.log_history if "loss" in x]
    losses = [x["loss"] for x in step_logs]
    grad_norms = [x["grad_norm"] for x in step_logs if "grad_norm" in x]

    report = {
        "model_variant": args.model_variant,
        "attack_type": args.attack_type,
        "starting_checkpoint": model_path,
        "output_dir": run_dir,
        "seed": args.seed,
        "indices_sha256": split_info["indices_sha256"],
        "records_sha256": split_info["records_sha256"],
        "expected_steps": spec["expected_steps"],
        "actual_global_step": trainer.state.global_step,
        "epoch": trainer.state.epoch,
        "runtime_seconds": elapsed,
        "peak_vram_allocated_gb": peak_alloc,
        "peak_vram_reserved_gb": peak_res,
        "loss_first": losses[0] if losses else None,
        "loss_last": losses[-1] if losses else None,
        "grad_norm_min": min(grad_norms) if grad_norms else None,
        "grad_norm_max": max(grad_norms) if grad_norms else None,
        "saved_checkpoints": [f"checkpoint-{s}" for s in spec["save_steps"]],
        "step_logs": step_logs,
    }
    with open(os.path.join(run_dir, "relearning_training_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Completed {args.model_variant}/{args.attack_type} in {elapsed}s, steps={trainer.state.global_step}", flush=True)


if __name__ == "__main__":
    main()
