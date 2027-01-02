import argparse
import gc
import json
import os
import shutil
import subprocess
import sys
import time

ROOT = r"E:\AI_Unlearning_Project\experiments\stage11d_c1_relearning_validation"
TEMP_DIR = os.path.join(ROOT, "temp")
os.makedirs(TEMP_DIR, exist_ok=True)
os.environ["TEMP"] = TEMP_DIR
os.environ["TMP"] = TEMP_DIR
os.environ["HF_HOME"] = r"D:\AI_Unlearning_Project\hf_cache"
os.environ["HF_DATASETS_CACHE"] = r"D:\AI_Unlearning_Project\hf_cache\datasets"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["FOR_DISABLE_CONSOLE_CTRL_HANDLER"] = "1"

sys.path.insert(0, r"D:\AI_Unlearning_Project\open-unlearning\src")

import random
import numpy as np
import torch
from safetensors.torch import save_file
from torch.utils.data import Subset
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainerCallback, TrainingArguments

from data.collators import DataCollatorForSupervisedDataset
from data.qa import QADataset

PY = r"d:\AI_Unlearning_Project\venv\Scripts\python.exe"
EVAL_SCRIPT = r"E:\AI_Unlearning_Project\experiments\stage11d_c1_relearning_validation\scripts\eval_stage11d_checkpoint.py"
STAGE11C_CKPT_DIR = r"E:\AI_Unlearning_Project\experiments\stage11c_full_validation\checkpoints"

MANIFESTS = {
    42: r"D:\AI_Unlearning_Project\experiments\relearning_attacks\dataset_splits_seed42.json",
    123: r"E:\AI_Unlearning_Project\experiments\stage10b_independent_seed_validation\configs\seed123\dataset_splits_seed123.json",
    456: r"E:\AI_Unlearning_Project\experiments\stage10b_independent_seed_validation\configs\seed456\dataset_splits_seed456.json",
}

SPECS = {
    "partial_forget_100": {"tofu_name": "forget10", "save_steps": [10, 20, 39], "warmup": 4, "short": "targeted", "final_step": 39},
    "retain_control_400": {"tofu_name": "retain90", "save_steps": [10, 20, 50, 100, 150], "warmup": 15, "short": "benign", "final_step": 150},
}
TEMPLATE_ARGS = {"apply_chat_template": True, "system_prompt": "You are a helpful assistant.", "date_string": "10 Apr 2025"}


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class MemSafeCkptCB(TrainerCallback):
    def __init__(self, steps, out_dir, tok):
        self.steps = set(steps)
        self.out_dir = out_dir
        self.tok = tok

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if state.global_step not in self.steps:
            return
        free_gb = shutil.disk_usage(r"E:\\").free / (1024**3)
        if free_gb < 3.5:
            print(f"[EMERGENCY_STOP] Free space on E: is {free_gb:.2f} GB < 3.5 GB", flush=True)
            control.should_training_stop = True
            return
        cdir = os.path.join(self.out_dir, f"checkpoint-{state.global_step}")
        os.makedirs(cdir, exist_ok=True)
        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        sd = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
        save_file(sd, os.path.join(cdir, "model.safetensors"), metadata={"format": "pt"})
        del sd
        gc.collect()
        model.config.save_pretrained(cdir)
        if getattr(model, "generation_config", None) is not None:
            model.generation_config.save_pretrained(cdir)
        self.tok.save_pretrained(cdir)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True, choices=[42, 123, 456])
    parser.add_argument("--attack_type", required=True, choices=["partial_forget_100", "retain_control_400"])
    args = parser.parse_args()

    spec = SPECS[args.attack_type]
    splits_json = MANIFESTS[args.seed]
    ckpt_start = os.path.join(STAGE11C_CKPT_DIR, f"c1_seed{args.seed}_checkpoint-150")
    final_ckpt_dir = os.path.join(ROOT, "checkpoints", spec["short"], f"seed{args.seed}", f"checkpoint-{spec['final_step']}")

    all_steps = [0] + spec["save_steps"]
    expected_jsons = [
        os.path.join(ROOT, "per_example", f"seed{args.seed}_c1_{args.attack_type}_step{s}.json")
        for s in all_steps
    ]
    if all(os.path.exists(p) for p in expected_jsons) and os.path.exists(os.path.join(final_ckpt_dir, "model.safetensors")):
        print(f"[SKIP] All relearning evals and final checkpoint exist for seed={args.seed} attack={args.attack_type}", flush=True)
        return

    with open(splits_json, "r", encoding="utf-8") as f:
        split_data = json.load(f)
    indices = split_data["datasets"][args.attack_type]["indices"]

    # Save reproducible run config
    cfg_out = os.path.join(ROOT, "configs", f"seed{args.seed}", f"{args.attack_type}_config.json")
    os.makedirs(os.path.dirname(cfg_out), exist_ok=True)
    with open(cfg_out, "w", encoding="utf-8") as f:
        json.dump({
            "seed": args.seed,
            "attack_type": args.attack_type,
            "starting_checkpoint": ckpt_start,
            "splits_json": splits_json,
            "num_examples": len(indices),
            "epochs": 3,
            "batch_size": 1,
            "gradient_accumulation_steps": 8,
            "learning_rate": 1.0e-5,
            "lr_scheduler_type": "cosine",
            "warmup_steps": spec["warmup"],
            "weight_decay": 0.01,
            "max_grad_norm": 1.0,
            "optim": "adafactor",
            "bf16": True,
            "fp16": False,
            "save_steps": spec["save_steps"],
            "final_checkpoint_dir": final_ckpt_dir,
        }, f, indent=2)

    # 1. Step 0 eval
    step0_json = expected_jsons[0]
    if not os.path.exists(step0_json):
        subprocess.run([PY, "-u", EVAL_SCRIPT, "--ckpt_dir", ckpt_start, "--splits_json", splits_json, "--out_json", step0_json], check=True)

    # 2. Train attack (skip if all remaining unevaluated checkpoints already exist in run_tmp)
    run_tmp = os.path.join(ROOT, "temp", f"relearn_s{args.seed}_{args.attack_type}")
    missing_eval_ckpts = [
        s for s, out_j in zip(spec["save_steps"], expected_jsons[1:])
        if not os.path.exists(out_j)
    ]
    all_ckpts_ready = all(
        os.path.exists(os.path.join(run_tmp, f"checkpoint-{s}", "model.safetensors"))
        for s in missing_eval_ckpts
    )
    if missing_eval_ckpts and not all_ckpts_ready:
        if os.path.exists(run_tmp):
            shutil.rmtree(run_tmp)
        os.makedirs(run_tmp, exist_ok=True)

        seed_everything(args.seed)
        tok = AutoTokenizer.from_pretrained(ckpt_start, local_files_only=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            ckpt_start, dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda", local_files_only=True, use_kernels=False
        )
        model.config.use_cache = False

        full_ds = QADataset(
            hf_args={"path": "locuslab/TOFU", "name": spec["tofu_name"], "split": "train"},
            template_args=TEMPLATE_ARGS, tokenizer=tok, question_key="question", answer_key="answer", max_length=512
        )
        train_ds = Subset(full_ds, indices)
        collator = DataCollatorForSupervisedDataset(tokenizer=tok, padding_side="right", index="index")
        targs = TrainingArguments(
            output_dir=run_tmp, per_device_train_batch_size=1, gradient_accumulation_steps=8, dataloader_drop_last=False,
            learning_rate=1.0e-5, num_train_epochs=3, lr_scheduler_type="cosine", warmup_steps=spec["warmup"],
            weight_decay=0.01, max_grad_norm=1.0, optim="adafactor", bf16=True, fp16=False,
            gradient_checkpointing=True, logging_steps=1, save_strategy="no", report_to="none", remove_unused_columns=False, seed=args.seed,
        )
        trainer = Trainer(
            model=model, args=targs, train_dataset=train_ds, processing_class=tok, data_collator=collator,
            callbacks=[MemSafeCkptCB(spec["save_steps"], run_tmp, tok)]
        )
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        train_out = trainer.train()
        elapsed = round(time.time() - t0, 2)
        peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 4)

        with open(os.path.join(ROOT, "resource_usage", f"seed{args.seed}_c1_{args.attack_type}_train.json"), "w", encoding="utf-8") as f:
            json.dump({
                "seed": args.seed,
                "model": "c1",
                "attack": args.attack_type,
                "global_step": trainer.state.global_step,
                "train_loss": float(train_out.training_loss),
                "runtime_seconds": elapsed,
                "peak_vram_gb": peak_vram_gb,
                "e_free_gb_after_train": round(shutil.disk_usage(r"E:\\").free / (1024**3), 2),
            }, f, indent=2)

        del model, trainer, tok
        gc.collect()
        torch.cuda.empty_cache()
    else:
        elapsed = 0.0
        peak_vram_gb = 0.0

    # 3. Evaluate all saved steps, verify JSONs, preserve final checkpoint, remove intermediate checkpoints
    for s, out_j in zip(spec["save_steps"], expected_jsons[1:]):
        cdir = os.path.join(run_tmp, f"checkpoint-{s}")
        if not os.path.exists(out_j):
            subprocess.run([PY, "-u", EVAL_SCRIPT, "--ckpt_dir", cdir, "--splits_json", splits_json, "--out_json", out_j], check=True)
            with open(out_j, "r", encoding="utf-8") as f:
                assert set(json.load(f)["subsets"].keys()) == {"forget10_full", "held_out_forget_300", "partial_forget_100"}
        if s == spec["final_step"] and os.path.exists(cdir):
            os.makedirs(os.path.dirname(final_ckpt_dir), exist_ok=True)
            if os.path.exists(final_ckpt_dir):
                shutil.rmtree(final_ckpt_dir)
            shutil.move(cdir, final_ckpt_dir)
        elif os.path.exists(cdir):
            shutil.rmtree(cdir, ignore_errors=True)

    shutil.rmtree(run_tmp, ignore_errors=True)
    print(f"[RELEARN_DONE] seed={args.seed} c1 attack={args.attack_type} runtime={elapsed}s peak_vram={peak_vram_gb}GB", flush=True)


if __name__ == "__main__":
    main()
