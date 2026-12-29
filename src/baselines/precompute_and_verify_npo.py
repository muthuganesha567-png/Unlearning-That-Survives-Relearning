import gc
import json
import os
import shutil
import sys
import time

os.environ["HF_HOME"] = r"d:\AI_Unlearning_Project\hf_cache"
os.environ["HF_DATASETS_CACHE"] = r"d:\AI_Unlearning_Project\hf_cache\datasets"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

sys.path.insert(0, r"d:\AI_Unlearning_Project\experiments\tofu_NPO_NLL_baseline")
sys.path.insert(0, r"d:\AI_Unlearning_Project\open-unlearning\src")

import torch
import yaml
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments

from data.collators import DataCollatorForSupervisedDataset
from data.qa import QADataset
from data.unlearn import ForgetRetainDataset
from npo_trainer import MemorySafeNPO, StabilityMonitorCallback, seed_everything
from trainer.utils import compute_batch_nll, compute_dpo_loss


def main():
    out_dir = r"d:\AI_Unlearning_Project\experiments\tofu_NPO_NLL_baseline"
    cfg_path = os.path.join(out_dir, "npo_config.yaml")
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed_everything(cfg["trainer"]["args"]["seed"])

    model_path = cfg["model"]["model_args"]["pretrained_model_name_or_path"]
    assert os.path.exists(os.path.join(model_path, "model.safetensors.index.json")), "Original model missing!"

    # Check no existing checkpoints in output dir
    existing_ckpts = [d for d in os.listdir(out_dir) if d.startswith("checkpoint-")]
    assert len(existing_ckpts) == 0, f"Existing checkpoints found: {existing_ckpts}"

    # Check BF16 support on RTX 4060
    assert torch.cuda.is_available(), "CUDA not available!"
    assert torch.cuda.is_bf16_supported(), "BF16 not supported on this GPU!"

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

    collator = DataCollatorForSupervisedDataset(tokenizer=tok, padding_side="right", index="index")

    # Phase 1: Precompute 400 frozen reference sequence NLLs (batch_size=1, bfloat16 to match training)
    print("Precomputing 400 frozen reference sequence NLLs...", flush=True)
    model.eval()
    ref_nll_table = torch.zeros(len(forget_ds), dtype=torch.bfloat16)
    dl = DataLoader(forget_ds, batch_size=1, shuffle=False, collate_fn=collator)
    with torch.no_grad():
        for batch in dl:
            idx = batch["index"]
            clean = {
                "input_ids": batch["input_ids"].to("cuda"),
                "attention_mask": batch["attention_mask"].to("cuda"),
                "labels": batch["labels"].to("cuda"),
            }
            nll, _ = compute_batch_nll(model, clean)
            ref_nll_table[idx] = nll.detach().to(torch.bfloat16).cpu()
            del clean, nll

    ref_cache_path = os.path.join(out_dir, "ref_nll_forget10.pt")
    torch.save(ref_nll_table, ref_cache_path)
    print(f"Saved {len(ref_nll_table)} reference NLLs to {ref_cache_path}. Mean={ref_nll_table.float().mean():.4f}", flush=True)

    # Phase 1: Numerical equivalence test on a 1-example batch (matching training batch_size=1)
    print("Running numerical equivalence test vs official compute_dpo_loss...", flush=True)
    test_batch = next(iter(DataLoader(forget_ds, batch_size=1, shuffle=False, collate_fn=collator)))
    test_clean = {
        "input_ids": test_batch["input_ids"].to("cuda"),
        "attention_mask": test_batch["attention_mask"].to("cuda"),
        "labels": test_batch["labels"].to("cuda"),
    }
    beta = cfg["trainer"]["method_args"]["beta"]
    with torch.no_grad():
        official_loss, _ = compute_dpo_loss(model=model, ref_model=model, win_inputs=None, lose_inputs=test_clean, beta=beta)
        idx = test_batch["index"]
        lose_ref = ref_nll_table[idx].to("cuda")
        lose_cur, _ = compute_batch_nll(model, test_clean)
        cached_loss = -2.0 / beta * torch.nn.functional.logsigmoid(beta * (lose_cur - lose_ref)).mean()

    abs_err = float((official_loss - cached_loss).abs().item())
    rel_err = float(abs_err / (abs(float(official_loss.item())) + 1e-12))
    print(f"Equivalence check (same model): official={official_loss.item():.6f}, cached={cached_loss.item():.6f}, abs_err={abs_err:.2e}, rel_err={rel_err:.2e}", flush=True)
    assert abs_err < 1e-4, f"Equivalence test failed: abs_err={abs_err}"

    # Phase 2: 1-step preflight test
    print("Running 1-step preflight test...", flush=True)
    train_ds = ForgetRetainDataset(forget=forget_ds, retain=retain_ds, anchor="forget")
    smoke_dir = os.path.join(out_dir, "_preflight_tmp")
    os.makedirs(smoke_dir, exist_ok=True)

    targs_dict = dict(cfg["trainer"]["args"])
    targs_dict.pop("save_steps_list", None)
    targs_dict["output_dir"] = smoke_dir
    targs_dict["max_steps"] = 1
    targs_dict["warmup_steps"] = 0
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
        callbacks=[StabilityMonitorCallback()],
    )

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    trainer.train()
    elapsed = round(time.time() - t0, 2)
    peak_alloc = round(torch.cuda.max_memory_allocated() / (1024**3), 3)
    peak_res = round(torch.cuda.max_memory_reserved() / (1024**3), 3)

    step_log = trainer.state.log_history[0]
    assert not (torch.isnan(torch.tensor(step_log["loss"])) or torch.isinf(torch.tensor(step_log["loss"]))), "NaN/Inf in preflight loss!"

    preflight_report = {
        "original_checkpoint": model_path,
        "gpu_name": torch.cuda.get_device_name(0),
        "bf16_supported": torch.cuda.is_bf16_supported(),
        "datasets": {"forget10": len(forget_ds), "retain90": len(retain_ds), "effective_pairs": len(train_ds)},
        "ref_nll_cache": {"path": ref_cache_path, "count": len(ref_nll_table), "mean": float(ref_nll_table.float().mean()), "min": float(ref_nll_table.float().min()), "max": float(ref_nll_table.float().max())},
        "equivalence_test": {"official_loss": float(official_loss.item()), "cached_loss": float(cached_loss.item()), "max_abs_err": abs_err, "max_rel_err": rel_err},
        "preflight_1_step": {
            "loss": step_log["loss"],
            "grad_norm": step_log["grad_norm"],
            "peak_allocated_gib": peak_alloc,
            "peak_reserved_gib": peak_res,
            "runtime_seconds": elapsed,
        },
    }

    with open(os.path.join(out_dir, "preflight_report.json"), "w", encoding="utf-8") as f:
        json.dump(preflight_report, f, indent=2)
    print(json.dumps(preflight_report, indent=2), flush=True)

    del trainer, model
    gc.collect()
    torch.cuda.empty_cache()
    shutil.rmtree(smoke_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
