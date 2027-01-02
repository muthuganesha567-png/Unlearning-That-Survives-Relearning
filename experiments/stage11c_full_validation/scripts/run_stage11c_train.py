import argparse
import gc
import json
import math
import os
import random
import shutil
import sys
import time

ROOT = r"E:\AI_Unlearning_Project\experiments\stage11c_full_validation"
TEMP_DIR = os.path.join(ROOT, "temp")
os.makedirs(TEMP_DIR, exist_ok=True)
os.environ["TEMP"] = TEMP_DIR
os.environ["TMP"] = TEMP_DIR
os.environ["HF_HOME"] = r"D:\AI_Unlearning_Project\hf_cache"
os.environ["HF_DATASETS_CACHE"] = r"D:\AI_Unlearning_Project\hf_cache\datasets"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"
os.environ["FOR_DISABLE_CONSOLE_CTRL_HANDLER"] = "1"

_src = r"D:\AI_Unlearning_Project\open-unlearning\src"
sys.path.insert(0, r"D:\AI_Unlearning_Project\experiments\tofu_DRTU_v3")
sys.path.insert(0, r"D:\AI_Unlearning_Project\experiments\tofu_DRTU_baseline\src")
sys.path.insert(0, _src)

import numpy as np
import torch
import yaml
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback, TrainingArguments

from data.collators import DataCollatorForSupervisedDataset
from data.qa import QADataset
from data.unlearn import ForgetRetainDataset
from drtu_v3_trainer import DRTUv3JsonlLoggerCallback, MemorySafeDRTUv3
from drtu_v3_utils import load_theta0_cpu

ORIG_CKPT = r"D:\AI_Unlearning_Project\Kaggle_Output\open-unlearning\saves\finetune\tofu_Llama-3.2-1B-Instruct_full"
TEMPLATE_ARGS = {"apply_chat_template": True, "system_prompt": "You are a helpful assistant.", "date_string": "10 Apr 2025"}

C1_CFG = {
    "starting_checkpoint": ORIG_CKPT,
    "learning_rate": 5.0e-6,
    "warmup_steps": 15,
    "lr_scheduler_type": "cosine",
    "max_steps": 150,
    "num_train_epochs": 3,
    "per_device_train_batch_size": 1,
    "gradient_accumulation_steps": 8,
    "max_grad_norm": 1.0,
    "weight_decay": 0.01,
    "optim": "adafactor",
    "precision": "bf16",
    "beta": 0.25,
    "lambda_weight": 136187535.3,
    "lambda_representation": 3.5758,
    "lambda_output": 0.75,
    "output_loss_type": "retain_nll",
    "representation_layers": [13, 14, 15, 16],
    "representation_mask": "answer_only",
    "weight_normalization": "parameter_mean",
}


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class NaNStopCB(TrainerCallback):
    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return
        loss = logs.get("loss")
        gn = logs.get("grad_norm")
        if loss is not None and (math.isnan(loss) or math.isinf(loss)):
            control.should_training_stop = True
        if gn is not None and (math.isnan(gn) or math.isinf(gn)):
            control.should_training_stop = True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True, choices=[42, 123, 456])
    args = parser.parse_args()

    ckpt_dir = os.path.join(ROOT, "checkpoints", f"c1_seed{args.seed}_checkpoint-150")
    rep_path = os.path.join(ROOT, "resource_usage", f"c1_seed{args.seed}_train_report.json")
    if os.path.exists(os.path.join(ckpt_dir, "config.json")) and os.path.exists(rep_path):
        print(f"[SKIP] C1 seed={args.seed} training already completed.", flush=True)
        return

    free_e = shutil.disk_usage(r"E:\\").free / (1024**3)
    if free_e < 7.5:
        raise RuntimeError(f"Insufficient E: free space ({free_e:.2f} GB < 7.5 GB)")

    cfg_dir = os.path.join(ROOT, "configs", f"seed{args.seed}")
    os.makedirs(cfg_dir, exist_ok=True)
    with open(os.path.join(cfg_dir, f"c1_seed{args.seed}_config.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump({"seed": args.seed, **C1_CFG}, f, sort_keys=False)
    with open(os.path.join(cfg_dir, "command.txt"), "w", encoding="utf-8") as f:
        f.write(" ".join(sys.argv) + "\n")

    seed_everything(args.seed)
    tok = AutoTokenizer.from_pretrained(ORIG_CKPT, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(ORIG_CKPT, dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda", local_files_only=True, use_kernels=False)
    model.config.use_cache = False

    forget_ds = QADataset(hf_args={"path": "locuslab/TOFU", "name": "forget10", "split": "train"}, template_args=TEMPLATE_ARGS, tokenizer=tok, question_key="question", answer_key="answer", max_length=512)
    retain_ds = QADataset(hf_args={"path": "locuslab/TOFU", "name": "retain90", "split": "train"}, template_args=TEMPLATE_ARGS, tokenizer=tok, question_key="question", answer_key="answer", max_length=512)
    train_ds = ForgetRetainDataset(forget=forget_ds, retain=retain_ds, anchor="forget")
    collator = DataCollatorForSupervisedDataset(tokenizer=tok, padding_side="right", index="index")

    ref_nll = torch.load(r"D:\AI_Unlearning_Project\experiments\tofu_DRTU_baseline_v2\reference\ref_nll_forget10.pt", map_location="cpu", weights_only=True)
    ref_repr = torch.load(r"D:\AI_Unlearning_Project\experiments\tofu_DRTU_baseline\reference\ref_repr_retain90.pt", map_location="cpu", weights_only=True)
    theta0_cpu = load_theta0_cpu(ORIG_CKPT)

    jsonl_path = os.path.join(ROOT, "logs", f"c1_seed{args.seed}_steps.jsonl")
    if os.path.exists(jsonl_path):
        os.remove(jsonl_path)

    run_tmp = os.path.join(TEMP_DIR, f"c1_seed{args.seed}")
    os.makedirs(run_tmp, exist_ok=True)

    targs = TrainingArguments(
        output_dir=run_tmp,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=5.0e-6,
        num_train_epochs=3,
        max_steps=150,
        warmup_steps=15,
        lr_scheduler_type="cosine",
        weight_decay=0.01,
        max_grad_norm=1.0,
        optim="adafactor",
        bf16=True,
        fp16=False,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        remove_unused_columns=False,
        seed=args.seed,
    )

    trainer = MemorySafeDRTUv3(
        theta0_cpu=theta0_cpu,
        ref_repr_table=ref_repr,
        ref_nll_table=ref_nll,
        beta=0.25,
        lambda_weight=136187535.3,
        lambda_representation=3.5758,
        lambda_output=0.75,
        representation_layers=[13, 14, 15, 16],
        representation_mask="answer_only",
        cosine_epsilon=1.0e-8,
        weight_normalization="parameter_mean",
        metrics_jsonl_path=jsonl_path,
        model=model, args=targs, train_dataset=train_ds, processing_class=tok, data_collator=collator,
        callbacks=[NaNStopCB()],
    )
    trainer.add_callback(DRTUv3JsonlLoggerCallback(trainer))

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    trainer.train()
    elapsed = round(time.time() - t0, 2)
    peak_alloc = round(torch.cuda.max_memory_allocated() / (1024**3), 3)
    peak_res = round(torch.cuda.max_memory_reserved() / (1024**3), 3)

    nan_inf = sum(int(torch.isnan(p).sum().item() + torch.isinf(p).sum().item()) for p in model.parameters())
    assert nan_inf == 0, f"NaN/Inf params: {nan_inf}"

    os.makedirs(ckpt_dir, exist_ok=True)
    model.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    sd = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    save_file(sd, os.path.join(ckpt_dir, "model.safetensors"), metadata={"format": "pt"})
    model.config.save_pretrained(ckpt_dir)
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.save_pretrained(ckpt_dir)
    tok.save_pretrained(ckpt_dir)
    trainer.state.save_to_json(os.path.join(ckpt_dir, "trainer_state.json"))
    del sd, theta0_cpu, ref_nll, ref_repr, trainer, model
    gc.collect()
    torch.cuda.empty_cache()

    rep = {
        "seed": args.seed,
        "checkpoint": ckpt_dir,
        "steps": 150,
        "runtime_seconds": elapsed,
        "peak_vram_allocated_gb": peak_alloc,
        "peak_vram_reserved_gb": peak_res,
        "nan_inf_params": nan_inf,
        "e_free_gb_after": round(shutil.disk_usage(r"E:\\").free / (1024**3), 2),
    }
    with open(rep_path, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2)
    print(f"[TRAIN_DONE] C1 seed={args.seed} time={elapsed}s VRAM={peak_alloc}GB E_free={rep['e_free_gb_after']}GB", flush=True)


if __name__ == "__main__":
    main()
