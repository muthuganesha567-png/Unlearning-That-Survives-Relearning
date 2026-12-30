import argparse
import gc
import importlib.util
import json
import math
import os
import shutil
import sys
import time
import types

ROOT = r"E:\AI_Unlearning_Project\experiments\stage10b_independent_seed_validation"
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
sys.path.insert(0, r"D:\AI_Unlearning_Project\experiments\tofu_NPO_NLL_baseline")
sys.path.insert(0, _src)

import random
import numpy as np
import torch
import yaml
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback, TrainingArguments

from data.collators import DataCollatorForSupervisedDataset
from data.qa import QADataset
from data.unlearn import ForgetRetainDataset

for _pkg, _path in [
    ("trainer", os.path.join(_src, "trainer")),
    ("trainer.unlearn", os.path.join(_src, "trainer", "unlearn")),
]:
    if _pkg not in sys.modules:
        _m = types.ModuleType(_pkg)
        _m.__path__ = [_path]
        sys.modules[_pkg] = _m

for _mod_name, _rel in [
    ("trainer.utils", os.path.join(_src, "trainer", "utils.py")),
    ("trainer.base", os.path.join(_src, "trainer", "base.py")),
    ("trainer.unlearn.base", os.path.join(_src, "trainer", "unlearn", "base.py")),
    ("trainer.unlearn.grad_diff", os.path.join(_src, "trainer", "unlearn", "grad_diff.py")),
]:
    if _mod_name not in sys.modules:
        _spec = importlib.util.spec_from_file_location(_mod_name, _rel)
        _mod = importlib.util.module_from_spec(_spec)
        sys.modules[_mod_name] = _mod
        _spec.loader.exec_module(_mod)

from trainer.unlearn.grad_diff import GradDiff
from npo_trainer import MemorySafeNPO
from drtu_v3_trainer import MemorySafeDRTUv3
from drtu_v3_utils import load_theta0_cpu

TEMPLATE_ARGS = {
    "apply_chat_template": True,
    "system_prompt": "You are a helpful assistant.",
    "date_string": "10 Apr 2025",
}


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class MemorySafeGradDiff(GradDiff):
    def training_step(self, model, inputs, num_items_in_batch=None):
        model.train()
        if hasattr(self.optimizer, "train") and callable(self.optimizer.train):
            self.optimizer.train()
        inputs = self._prepare_inputs(inputs)
        scale = float(self.args.gradient_accumulation_steps)
        f_in = {k: inputs["forget"][k] for k in ("input_ids", "attention_mask", "labels")}
        with self.compute_loss_context_manager():
            f_out = model(**f_in)
            f_loss = self.gamma * (-f_out.loss) / scale
        f_val = float(f_loss.detach().item())
        self.accelerator.backward(f_loss)
        del f_out, f_loss, f_in
        r_in = {k: inputs["retain"][k] for k in ("input_ids", "attention_mask", "labels")}
        with self.compute_loss_context_manager():
            r_loss = self.alpha * self.compute_retain_loss(model=model, retain_inputs=r_in) / scale
        r_val = float(r_loss.detach().item())
        self.accelerator.backward(r_loss)
        del r_loss, r_in
        if self.accelerator.sync_gradients:
            torch.cuda.empty_cache()
        return torch.tensor(f_val + r_val, device=self.args.device)


class StabilityMonitorCallback(TrainerCallback):
    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return
        loss = logs.get("loss")
        gn = logs.get("grad_norm")
        if loss is not None and (math.isnan(loss) or math.isinf(loss) or abs(loss) > 50.0):
            print(f"[ALERT] Abnormal loss={loss} at step={state.global_step}", flush=True)
            control.should_training_stop = True
        if gn is not None and (math.isnan(gn) or math.isinf(gn) or gn > 2000.0):
            print(f"[ALERT] Abnormal grad_norm={gn} at step={state.global_step}", flush=True)
            control.should_training_stop = True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True, choices=[123, 456])
    parser.add_argument("--method", required=True, choices=["graddiff", "npo", "drtu_v3"])
    args = parser.parse_args()

    free_e = shutil.disk_usage(r"E:\\").free / (1024**3)
    if free_e < 15.0:
        raise RuntimeError(f"Insufficient E: free space: {free_e:.2f} GB < 15.0 GB")

    ckpt_out = os.path.join(ROOT, "checkpoints", f"seed{args.seed}_{args.method}_checkpoint-150")
    if os.path.exists(ckpt_out) and os.path.exists(os.path.join(ckpt_out, "config.json")):
        print(f"[SKIP] Already exists: {ckpt_out}", flush=True)
        return

    with open(os.path.join(ROOT, "configs", f"seed{args.seed}", f"stage10b_seed{args.seed}_config.yaml"), "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed_everything(args.seed)
    model_path = cfg["starting_checkpoint"]
    u_cfg = cfg["unlearning"]
    m_cfg = cfg["methods"][args.method]

    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.bfloat16, attn_implementation="sdpa",
        device_map="cuda", local_files_only=True, use_kernels=False,
    )
    model.config.use_cache = False

    forget_ds = QADataset(hf_args={"path": "locuslab/TOFU", "name": "forget10", "split": "train"}, template_args=TEMPLATE_ARGS, tokenizer=tok, question_key="question", answer_key="answer", max_length=512)
    retain_ds = QADataset(hf_args={"path": "locuslab/TOFU", "name": "retain90", "split": "train"}, template_args=TEMPLATE_ARGS, tokenizer=tok, question_key="question", answer_key="answer", max_length=512)
    train_ds = ForgetRetainDataset(forget=forget_ds, retain=retain_ds, anchor="forget")
    collator = DataCollatorForSupervisedDataset(tokenizer=tok, padding_side="right", index="index")

    run_tmp = os.path.join(ROOT, "temp", f"seed{args.seed}_{args.method}")
    os.makedirs(run_tmp, exist_ok=True)
    targs = TrainingArguments(
        output_dir=run_tmp,
        per_device_train_batch_size=u_cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=u_cfg["gradient_accumulation_steps"],
        learning_rate=u_cfg["learning_rate"],
        num_train_epochs=u_cfg["epochs"],
        warmup_steps=u_cfg["warmup_steps"],
        lr_scheduler_type=u_cfg["lr_scheduler_type"],
        weight_decay=u_cfg["weight_decay"],
        max_grad_norm=u_cfg["max_grad_norm"],
        optim=u_cfg["optim"],
        bf16=True,
        fp16=False,
        gradient_checkpointing=True,
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        remove_unused_columns=False,
        seed=args.seed,
    )

    if args.method == "graddiff":
        trainer = MemorySafeGradDiff(
            gamma=m_cfg["gamma"], alpha=m_cfg["alpha"], retain_loss_type=m_cfg["retain_loss_type"],
            model=model, args=targs, train_dataset=train_ds, processing_class=tok, data_collator=collator,
            callbacks=[StabilityMonitorCallback()],
        )
    elif args.method == "npo":
        ref_nll = torch.load(r"D:\AI_Unlearning_Project\experiments\tofu_NPO_NLL_baseline\ref_nll_forget10.pt", map_location="cpu", weights_only=True)
        trainer = MemorySafeNPO(
            beta=m_cfg["beta"], ref_nll_table=ref_nll, gamma=m_cfg["gamma"], alpha=m_cfg["alpha"], retain_loss_type=m_cfg["retain_loss_type"],
            model=model, args=targs, train_dataset=train_ds, processing_class=tok, data_collator=collator,
            callbacks=[StabilityMonitorCallback()],
        )
    else:
        ref_nll = torch.load(r"D:\AI_Unlearning_Project\experiments\tofu_DRTU_baseline_v2\reference\ref_nll_forget10.pt", map_location="cpu", weights_only=True)
        ref_repr = torch.load(r"D:\AI_Unlearning_Project\experiments\tofu_DRTU_baseline\reference\ref_repr_retain90.pt", map_location="cpu", weights_only=True)
        theta0_cpu = load_theta0_cpu(model_path)
        jsonl_path = os.path.join(ROOT, "logs", f"seed{args.seed}_drtu_v3_steps.jsonl")
        trainer = MemorySafeDRTUv3(
            theta0_cpu=theta0_cpu,
            ref_repr_table=ref_repr,
            ref_nll_table=ref_nll,
            beta=m_cfg["beta"],
            lambda_weight=m_cfg["lambda_weight"],
            lambda_representation=m_cfg["lambda_representation"],
            lambda_output=m_cfg["lambda_output"],
            representation_layers=m_cfg["representation_layers"],
            representation_mask="answer_only",
            cosine_epsilon=1.0e-8,
            weight_normalization="parameter_mean",
            metrics_jsonl_path=jsonl_path,
            model=model, args=targs, train_dataset=train_ds, processing_class=tok, data_collator=collator,
            callbacks=[StabilityMonitorCallback()],
        )

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    trainer.train()
    elapsed = round(time.time() - t0, 2)
    peak_alloc = round(torch.cuda.max_memory_allocated() / (1024**3), 3)
    peak_res = round(torch.cuda.max_memory_reserved() / (1024**3), 3)

    nan_inf = sum(int(torch.isnan(p).sum().item() + torch.isinf(p).sum().item()) for p in model.parameters())
    assert nan_inf == 0, f"Detected {nan_inf} NaN/Inf parameters!"

    os.makedirs(ckpt_out, exist_ok=True)
    model.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    cpu_sd = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    save_file(cpu_sd, os.path.join(ckpt_out, "model.safetensors"), metadata={"format": "pt"})
    del cpu_sd
    gc.collect()
    model.config.save_pretrained(ckpt_out)
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.save_pretrained(ckpt_out)
    tok.save_pretrained(ckpt_out)
    trainer.state.save_to_json(os.path.join(ckpt_out, "trainer_state.json"))

    step_logs = [x for x in trainer.state.log_history if "loss" in x]
    losses = [x["loss"] for x in step_logs]
    grad_norms = [x["grad_norm"] for x in step_logs if "grad_norm" in x]
    report = {
        "seed": args.seed,
        "method": args.method,
        "starting_checkpoint": model_path,
        "output_checkpoint": ckpt_out,
        "global_step": trainer.state.global_step,
        "epoch": trainer.state.epoch,
        "runtime_seconds": elapsed,
        "peak_vram_allocated_gb": peak_alloc,
        "peak_vram_reserved_gb": peak_res,
        "nan_inf_params": nan_inf,
        "loss_first": losses[0] if losses else None,
        "loss_last": losses[-1] if losses else None,
        "grad_norm_min": min(grad_norms) if grad_norms else None,
        "grad_norm_max": max(grad_norms) if grad_norms else None,
    }
    with open(os.path.join(ROOT, "resource_usage", f"seed{args.seed}_{args.method}_train_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"[DONE] seed={args.seed} method={args.method} steps={trainer.state.global_step} time={elapsed}s VRAM={peak_alloc}GB", flush=True)


if __name__ == "__main__":
    main()
