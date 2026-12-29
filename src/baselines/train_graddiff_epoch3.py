import gc
import importlib.util
import json
import math
import os
import sys
import time
import types

os.environ["HF_HOME"] = r"d:\AI_Unlearning_Project\hf_cache"
os.environ["HF_DATASETS_CACHE"] = r"d:\AI_Unlearning_Project\hf_cache\datasets"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

_src = r"d:\AI_Unlearning_Project\open-unlearning\src"
sys.path.insert(0, _src)

import torch
import yaml
from safetensors import safe_open
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainerCallback,
    TrainingArguments,
)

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
    _spec = importlib.util.spec_from_file_location(_mod_name, _rel)
    _mod = importlib.util.module_from_spec(_spec)
    sys.modules[_mod_name] = _mod
    _spec.loader.exec_module(_mod)

from trainer.utils import seed_everything
from trainer.unlearn.grad_diff import GradDiff


class MemorySafeGradDiff(GradDiff):
    """GradDiff with sequential forget/retain backward to halve peak VRAM on 8GB GPUs."""

    def training_step(self, model, inputs, num_items_in_batch=None):
        model.train()
        if hasattr(self.optimizer, "train") and callable(self.optimizer.train):
            self.optimizer.train()

        inputs = self._prepare_inputs(inputs)
        scale = float(self.args.gradient_accumulation_steps)

        forget_inputs = {
            "input_ids": inputs["forget"]["input_ids"],
            "attention_mask": inputs["forget"]["attention_mask"],
            "labels": inputs["forget"]["labels"],
        }
        with self.compute_loss_context_manager():
            f_out = model(**forget_inputs)
            f_loss = self.gamma * (-f_out.loss) / scale
        f_val = float(f_loss.detach().item())
        self.accelerator.backward(f_loss)
        del f_out, f_loss, forget_inputs

        retain_inputs = {
            "input_ids": inputs["retain"]["input_ids"],
            "attention_mask": inputs["retain"]["attention_mask"],
            "labels": inputs["retain"]["labels"],
        }
        with self.compute_loss_context_manager():
            r_loss = self.alpha * self.compute_retain_loss(model=model, retain_inputs=retain_inputs) / scale
        r_val = float(r_loss.detach().item())
        self.accelerator.backward(r_loss)
        del r_loss, retain_inputs
        if self.accelerator.sync_gradients:
            torch.cuda.empty_cache()

        return torch.tensor(f_val + r_val, device=self.args.device)


class StabilityMonitorCallback(TrainerCallback):
    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return
        loss = logs.get("loss")
        grad_norm = logs.get("grad_norm")
        if loss is not None and (math.isnan(loss) or math.isinf(loss) or abs(loss) > 50.0):
            print(f"[ALERT] Abnormal loss={loss} at step={state.global_step}. Stopping!", flush=True)
            control.should_training_stop = True
        if grad_norm is not None and (math.isnan(grad_norm) or math.isinf(grad_norm) or grad_norm > 200.0):
            print(f"[ALERT] Abnormal grad_norm={grad_norm} at step={state.global_step}. Stopping!", flush=True)
            control.should_training_stop = True


def main():
    cfg_path = r"d:\AI_Unlearning_Project\experiments\tofu_GradDiff_NLL_baseline\graddiff_config.yaml"
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed_everything(cfg["trainer"]["args"]["seed"])

    # Exclusively load Epoch 2 checkpoint-100 weights
    model_path = r"d:\AI_Unlearning_Project\experiments\tofu_GradDiff_NLL_baseline\checkpoint-100"
    sf_path = os.path.join(model_path, "model.safetensors")
    assert os.path.exists(sf_path), f"Missing checkpoint-100: {sf_path}"
    with safe_open(sf_path, framework="pt", device="cpu") as sf:
        assert len(list(sf.keys())) == 146, "Unexpected tensor count in checkpoint-100"

    print(f"Starting Epoch 3 from checkpoint-100: {model_path}", flush=True)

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

    tmpl = cfg["model"]["template_args"]
    forget_ds = QADataset(
        hf_args=cfg["data"]["forget"]["TOFU_QA_forget"]["args"]["hf_args"],
        template_args=tmpl,
        tokenizer=tok,
        question_key="question",
        answer_key="answer",
        max_length=512,
    )
    retain_ds = QADataset(
        hf_args=cfg["data"]["retain"]["TOFU_QA_retain"]["args"]["hf_args"],
        template_args=tmpl,
        tokenizer=tok,
        question_key="question",
        answer_key="answer",
        max_length=512,
    )
    train_ds = ForgetRetainDataset(forget=forget_ds, retain=retain_ds, anchor="forget")
    collator = DataCollatorForSupervisedDataset(tokenizer=tok, padding_side="right")

    targs_dict = dict(cfg["trainer"]["args"])
    targs_dict["report_to"] = "none"
    targs_dict["save_strategy"] = "no"
    training_args = TrainingArguments(**targs_dict)
    m_args = cfg["trainer"]["method_args"]

    trainer = MemorySafeGradDiff(
        gamma=m_args["gamma"],
        alpha=m_args["alpha"],
        retain_loss_type=m_args["retain_loss_type"],
        model=model,
        args=training_args,
        train_dataset=train_ds,
        processing_class=tok,
        data_collator=collator,
        callbacks=[StabilityMonitorCallback()],
    )

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    trainer.train()
    elapsed = round(time.time() - t0, 2)
    peak_vram_gib = round(torch.cuda.max_memory_allocated() / (1024**3), 3)

    step_logs = [x for x in trainer.state.log_history if "loss" in x]
    losses = [x["loss"] for x in step_logs]
    grad_norms = [x["grad_norm"] for x in step_logs if "grad_norm" in x]

    report = {
        "stage": "epoch_3",
        "starting_checkpoint": model_path,
        "output_dir": targs_dict["output_dir"],
        "optimizer_scheduler_state": "fresh_adafactor_and_50_step_scheduler",
        "global_step_stage": trainer.state.global_step,
        "cumulative_steps": 100 + trainer.state.global_step,
        "epoch_stage": trainer.state.epoch,
        "runtime_seconds": elapsed,
        "peak_vram_gib": peak_vram_gib,
        "loss_min": min(losses) if losses else None,
        "loss_max": max(losses) if losses else None,
        "loss_final": losses[-1] if losses else None,
        "grad_norm_min": min(grad_norms) if grad_norms else None,
        "grad_norm_max": max(grad_norms) if grad_norms else None,
        "grad_norm_final": grad_norms[-1] if grad_norms else None,
        "log_history": trainer.state.log_history,
    }

    report_path = os.path.join(targs_dict["output_dir"], "epoch3_training_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(
        f"Epoch 3 complete: steps={trainer.state.global_step} (cumulative={100 + trainer.state.global_step}), "
        f"time={elapsed}s, peak_vram={peak_vram_gib} GiB, final_loss={report['loss_final']}, max_grad_norm={report['grad_norm_max']}",
        flush=True,
    )

    model.zero_grad(set_to_none=True)
    trainer.optimizer = None
    trainer.lr_scheduler = None
    del trainer
    gc.collect()
    torch.cuda.empty_cache()

    ckpt_dir = os.path.join(targs_dict["output_dir"], "checkpoint-150")
    os.makedirs(ckpt_dir, exist_ok=True)
    model.cpu()
    gc.collect()
    torch.cuda.empty_cache()
    model.save_pretrained(ckpt_dir, safe_serialization=True)
    tok.save_pretrained(ckpt_dir)
    print(f"Saved Epoch 3 checkpoint to {ckpt_dir}", flush=True)


if __name__ == "__main__":
    main()
