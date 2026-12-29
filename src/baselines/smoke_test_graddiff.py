import gc
import importlib.util
import json
import os
import shutil
import sys
import time
import types

os.environ["HF_HOME"] = r"d:\AI_Unlearning_Project\hf_cache"
os.environ["HF_DATASETS_CACHE"] = r"d:\AI_Unlearning_Project\hf_cache\datasets"
os.environ["HF_HUB_OFFLINE"] = "1"

_src = r"d:\AI_Unlearning_Project\open-unlearning\src"
sys.path.insert(0, _src)

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments

from data.collators import DataCollatorForSupervisedDataset
from data.qa import QADataset
from data.unlearn import ForgetRetainDataset

# Load trainer modules cleanly without triggering trainer/__init__.py (which imports rmu -> deepspeed)
for _pkg, _path in [("trainer", os.path.join(_src, "trainer")), ("trainer.unlearn", os.path.join(_src, "trainer", "unlearn"))]:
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


def main():
    cfg_path = r"d:\AI_Unlearning_Project\experiments\tofu_GradDiff_NLL_baseline\graddiff_config.yaml"
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed_everything(cfg["trainer"]["args"]["seed"])

    model_path = cfg["model"]["model_args"]["pretrained_model_name_or_path"]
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

    param_dtypes = sorted({str(p.dtype) for p in model.parameters()})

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

    smoke_dir = r"d:\AI_Unlearning_Project\experiments\tofu_GradDiff_NLL_baseline\_smoke_test_tmp"
    os.makedirs(smoke_dir, exist_ok=True)

    targs_dict = dict(cfg["trainer"]["args"])
    targs_dict["output_dir"] = smoke_dir
    targs_dict["max_steps"] = 1
    targs_dict["save_strategy"] = "no"
    targs_dict["logging_steps"] = 1
    targs_dict["report_to"] = "none"
    targs_dict.pop("warmup_ratio", None)
    targs_dict["warmup_steps"] = 0

    training_args = TrainingArguments(**targs_dict)
    m_args = cfg["trainer"]["method_args"]

    trainer = GradDiff(
        gamma=m_args["gamma"],
        alpha=m_args["alpha"],
        retain_loss_type=m_args["retain_loss_type"],
        model=model,
        args=training_args,
        train_dataset=train_ds,
        processing_class=tok,
        data_collator=collator,
    )

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    train_result = trainer.train()
    elapsed = round(time.time() - t0, 2)
    peak_vram_gib = round(torch.cuda.max_memory_allocated() / (1024**3), 3)

    eff_batch = targs_dict["per_device_train_batch_size"] * targs_dict["gradient_accumulation_steps"]
    steps_per_epoch = len(train_ds) // eff_batch

    report = {
        "trainer_verification": {
            "class": type(trainer).__name__,
            "gamma": trainer.gamma,
            "alpha": trainer.alpha,
            "retain_loss_type": trainer.retain_loss_type,
            "ref_model_is_none": trainer.ref_model is None,
        },
        "precision_verification": {
            "param_dtypes": param_dtypes,
            "bf16_arg": training_args.bf16,
            "fp16_arg": training_args.fp16,
            "gradient_checkpointing": training_args.gradient_checkpointing,
            "optim": str(training_args.optim),
            "max_grad_norm": training_args.max_grad_norm,
        },
        "dataset_and_steps": {
            "forget10_len": len(forget_ds),
            "retain90_len": len(retain_ds),
            "effective_train_dataset_len": len(train_ds),
            "effective_batch_size": eff_batch,
            "optimizer_steps_per_epoch": steps_per_epoch,
        },
        "smoke_test_1_step": {
            "global_step": trainer.state.global_step,
            "log_history": trainer.state.log_history,
            "peak_vram_gib": peak_vram_gib,
            "elapsed_seconds": elapsed,
        },
    }

    out_path = r"d:\AI_Unlearning_Project\experiments\tofu_GradDiff_NLL_baseline\smoke_test_report.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(json.dumps(report, indent=2))

    del trainer, model
    gc.collect()
    torch.cuda.empty_cache()
    shutil.rmtree(smoke_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
