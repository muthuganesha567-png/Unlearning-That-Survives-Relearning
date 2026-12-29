import gc
import json
import os
import sys
import time

os.environ["HF_HOME"] = r"d:\AI_Unlearning_Project\hf_cache"
os.environ["HF_DATASETS_CACHE"] = r"d:\AI_Unlearning_Project\hf_cache\datasets"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"
os.environ["FOR_DISABLE_CONSOLE_CTRL_HANDLER"] = "1"

OUT_DIR = r"d:\AI_Unlearning_Project\experiments\tofu_NPO_NLL_baseline"
sys.path.insert(0, OUT_DIR)
sys.path.insert(0, r"d:\AI_Unlearning_Project\open-unlearning\src")

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments

from data.collators import DataCollatorForSupervisedDataset
from data.qa import QADataset
from data.unlearn import ForgetRetainDataset
from npo_trainer import (
    MemorySafeCheckpointCallback,
    MemorySafeNPO,
    StabilityMonitorCallback,
    seed_everything,
)


def main():
    cfg_path = os.path.join(OUT_DIR, "npo_config.yaml")
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed_everything(cfg["trainer"]["args"]["seed"])

    ref_cache_path = os.path.join(OUT_DIR, "ref_nll_forget10.pt")
    assert os.path.exists(ref_cache_path), f"Missing ref NLL cache: {ref_cache_path}"
    ref_nll_table = torch.load(ref_cache_path, map_location="cpu", weights_only=True)

    model_path = cfg["model"]["model_args"]["pretrained_model_name_or_path"]
    print(f"Starting continuous 150-step NPO from {model_path}", flush=True)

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
    collator = DataCollatorForSupervisedDataset(tokenizer=tok, padding_side="right", index="index")

    targs_dict = dict(cfg["trainer"]["args"])
    save_steps_list = targs_dict.pop("save_steps_list", [50, 100, 150])
    targs_dict["report_to"] = "none"
    training_args = TrainingArguments(**targs_dict)
    m_args = cfg["trainer"]["method_args"]

    trainer = MemorySafeNPO(
        beta=m_args["beta"],
        ref_nll_table=ref_nll_table,
        gamma=m_args["gamma"],
        alpha=m_args["alpha"],
        retain_loss_type=m_args["retain_loss_type"],
        model=model,
        args=training_args,
        train_dataset=train_ds,
        processing_class=tok,
        data_collator=collator,
        callbacks=[
            StabilityMonitorCallback(),
            MemorySafeCheckpointCallback(save_steps_list, OUT_DIR, tok),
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
        "starting_checkpoint": model_path,
        "output_dir": OUT_DIR,
        "method_args": m_args,
        "global_step": trainer.state.global_step,
        "epoch": trainer.state.epoch,
        "runtime_seconds": elapsed,
        "peak_allocated_gib": peak_alloc,
        "peak_reserved_gib": peak_res,
        "loss_start": losses[0] if losses else None,
        "loss_min": min(losses) if losses else None,
        "loss_max": max(losses) if losses else None,
        "loss_final": losses[-1] if losses else None,
        "grad_norm_min": min(grad_norms) if grad_norms else None,
        "grad_norm_max": max(grad_norms) if grad_norms else None,
        "grad_norm_final": grad_norms[-1] if grad_norms else None,
        "log_history": trainer.state.log_history,
    }

    with open(os.path.join(OUT_DIR, "npo_training_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(
        f"NPO training complete: steps={trainer.state.global_step}, time={elapsed}s, "
        f"peak_alloc={peak_alloc} GiB, peak_res={peak_res} GiB, final_loss={report['loss_final']}",
        flush=True,
    )

    del trainer, model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
