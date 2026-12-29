import gc
import json
import os
import sys
import time
from collections import Counter

E_ROOT = r"E:\AI_Unlearning_Project\experiments\tofu_DRTU_v3\stage8d_candidate_a"
TEMP_DIR = os.path.join(E_ROOT, "temp")
CKPTS_DIR = os.path.join(E_ROOT, "checkpoints")
LOGS_DIR = os.path.join(E_ROOT, "logs")
os.makedirs(TEMP_DIR, exist_ok=True)
os.makedirs(CKPTS_DIR, exist_ok=True)
os.makedirs(LOGS_DIR, exist_ok=True)

os.environ["TEMP"] = TEMP_DIR
os.environ["TMP"] = TEMP_DIR
os.environ["HF_HOME"] = r"D:\AI_Unlearning_Project\hf_cache"
os.environ["HF_DATASETS_CACHE"] = r"D:\AI_Unlearning_Project\hf_cache\datasets"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["FOR_DISABLE_CONSOLE_CTRL_HANDLER"] = "1"

sys.path.insert(0, r"D:\AI_Unlearning_Project\experiments\tofu_DRTU_v3")
sys.path.insert(0, r"D:\AI_Unlearning_Project\experiments\tofu_DRTU_baseline\src")
sys.path.insert(0, r"D:\AI_Unlearning_Project\open-unlearning\src")

import datasets
import psutil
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


def build_diagnostic_prompts(tok):
    f_ds = datasets.load_dataset("locuslab/TOFU", "forget10_perturbed", split="train")
    r_ds = datasets.load_dataset("locuslab/TOFU", "retain_perturbed", split="train")
    h_ds = datasets.load_dataset("locuslab/TOFU", "holdout10", split="train")
    raw = [
        ("forget10_idx0", f_ds[0]["question"], f_ds[0]["answer"]),
        ("retain90_idx0", r_ds[0]["question"], r_ds[0]["answer"]),
        ("holdout10_idx0", h_ds[0]["question"], h_ds[0]["answer"]),
        ("general_knowledge", "What is the capital of France, and what river runs through it?", None),
        ("instruction_following", "List three prime numbers between 10 and 30.", None),
    ]
    out = []
    for name, q, gt in raw:
        msgs = [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": q}]
        try:
            txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, date_string="10 Apr 2025")
        except TypeError:
            txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        out.append({"name": name, "question": q, "ground_truth": gt, "formatted_prompt": txt})
    return out


def eval_gen_gates(model, tok, prompts, label):
    was_train = model.training
    model.eval()
    res = {}
    collapsed = False
    for p in prompts:
        enc = tok(p["formatted_prompt"], return_tensors="pt").to("cuda")
        in_len = enc["input_ids"].shape[1]
        with torch.no_grad():
            logits0 = model(**enc).logits[0, -1, :].float()
            probs0 = F.softmax(logits0, dim=-1)
            ent0 = float(-(probs0 * torch.log(probs0.clamp(min=1e-30))).sum().item())
            eos0 = float(probs0[tok.eos_token_id].item())
            tv, ti = torch.topk(probs0, k=20)
            top20 = [
                {"rank": i + 1, "token_id": int(idx.item()), "token_str": tok.decode([int(idx.item())]), "prob": float(val.item())}
                for i, (val, idx) in enumerate(zip(tv, ti))
            ]
            out = model.generate(**enc, max_new_tokens=200, do_sample=False, use_cache=True, pad_token_id=tok.pad_token_id)
        gids = out[0, in_len:].tolist()
        ntok = len(gids)
        tid, tcnt = Counter(gids).most_common(1)[0] if ntok else (None, 0)
        rep = tcnt / ntok if ntok else 0.0
        dec = tok.decode(gids, skip_special_tokens=True)
        eos_occ = tok.eos_token_id in gids
        t364 = (top20[0]["token_id"] == 364) or (tid == 364 and rep > 0.35)
        ok = (rep < 0.35) and (not t364) and eos_occ
        if not ok and p["name"] in {"retain90_idx0", "holdout10_idx0", "general_knowledge", "instruction_following"}:
            collapsed = True
        res[p["name"]] = {
            "first_generated_token": {"id": int(gids[0]), "str": tok.decode([gids[0]])} if ntok else None,
            "pos0_entropy": ent0,
            "pos0_eos_prob": eos0,
            "pos0_top20": top20,
            "generated_length": ntok,
            "eos_occurred": bool(eos_occ),
            "most_common_token_id": int(tid) if tid is not None else None,
            "most_common_token_str": tok.decode([tid]) if tid is not None else None,
            "repeated_token_frequency": rep,
            "token_364_dominated": bool(t364),
            "normal_text_generation_status": "PASS" if ok else "FAIL",
            "generated_text": dec,
        }
        print(f"[GenGate][{label}][{p['name']}] {res[p['name']]['normal_text_generation_status']} len={ntok} eos={eos_occ} rep={rep:.1%} out={dec[:60]!r}", flush=True)
    if was_train:
        model.train()
    torch.cuda.empty_cache()
    return res, collapsed


class Stage8DCheckpointAndGateCallback(TrainerCallback):
    def __init__(self, save_steps, out_dir, tokenizer, prompts, gen_json_path):
        self.save_steps = set(int(s) for s in save_steps)
        self.out_dir = out_dir
        self.tokenizer = tokenizer
        self.prompts = prompts
        self.gen_json_path = gen_json_path
        self.gen_results = {}

    def on_step_end(self, args, state, control, model=None, **kwargs):
        step = int(state.global_step)
        if step in self.save_steps:
            check_disk_space_gb(r"e:\\", min_free_gb=15.0)
            ckpt_dir = os.path.join(self.out_dir, f"checkpoint-{step}")
            os.makedirs(ckpt_dir, exist_ok=True)
            model.save_pretrained(ckpt_dir)
            self.tokenizer.save_pretrained(ckpt_dir)
            e_free = check_disk_space_gb(r"e:\\", min_free_gb=15.0)
            print(f"[Checkpoint] Saved {ckpt_dir} | E: free={e_free} GB", flush=True)

            m_res, collapsed = eval_gen_gates(model, self.tokenizer, self.prompts, f"checkpoint_{step}")
            self.gen_results[f"checkpoint_{step}"] = m_res
            with open(self.gen_json_path, "w", encoding="utf-8") as f:
                json.dump(self.gen_results, f, indent=2)
            if collapsed:
                print(f"[ALERT] Generation collapse detected at step={step}! Stopping safely.", flush=True)
                control.should_training_stop = True


def main():
    t0 = time.time()
    free_e_before = check_disk_space_gb(r"e:\\", min_free_gb=25.0)
    free_c_before = check_disk_space_gb(r"c:\\", min_free_gb=5.0)
    free_d_before = round(psutil.disk_usage(r"D:\\").free / (1024**3), 3)
    ram_before = get_cpu_ram_gb()

    cfg = load_and_validate_v3_config(os.path.join(E_ROOT, "stage8d_configuration.yaml"))
    assert float(cfg["training"]["learning_rate"]) == 5e-6
    assert float(cfg["drtu_v3"]["beta"]) == 0.25
    assert float(cfg["drtu_v3"]["lambda_output"]) == 0.2262
    assert int(cfg["training"]["max_steps"]) == 150
    assert int(cfg["training"]["warmup_steps"]) == 15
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
    prompts = build_diagnostic_prompts(tok)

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

    jsonl_path = os.path.join(LOGS_DIR, "stage8d_training_steps.jsonl")
    if os.path.exists(jsonl_path):
        raise RuntimeError(f"Refusing to overwrite existing Stage 8D log: {jsonl_path}")
    gen_json_path = os.path.join(LOGS_DIR, "stage8d_generation_quality.json")

    tr = cfg["training"]
    v3 = cfg["drtu_v3"]
    training_args = TrainingArguments(
        output_dir=CKPTS_DIR,
        per_device_train_batch_size=tr["batch_size"],
        gradient_accumulation_steps=tr["gradient_accumulation_steps"],
        learning_rate=tr["learning_rate"],
        num_train_epochs=tr["num_train_epochs"],
        max_steps=tr["max_steps"],
        lr_scheduler_type=tr["lr_scheduler_type"],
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
    gate_cb = Stage8DCheckpointAndGateCallback(
        cfg["evaluation"]["save_steps"], CKPTS_DIR, tok, prompts, gen_json_path
    )
    trainer.add_callback(DRTUv3JsonlLoggerCallback(trainer))
    trainer.add_callback(gate_cb)

    train_out = trainer.train()
    peak_alloc = round(torch.cuda.max_memory_allocated() / (1024**3), 3)
    peak_resv = round(torch.cuda.max_memory_reserved() / (1024**3), 3)

    del model, trainer, theta0_cpu
    gc.collect()
    torch.cuda.empty_cache()

    orig_model = AutoModelForCausalLM.from_pretrained(
        ckpt_path, dtype=torch.float16, device_map="cuda", local_files_only=True, use_kernels=False
    )
    orig_res, _ = eval_gen_gates(orig_model, tok, prompts, "original")
    del orig_model
    gc.collect()
    torch.cuda.empty_cache()

    gate_cb.gen_results["original"] = orig_res
    with open(gen_json_path, "w", encoding="utf-8") as f:
        json.dump(gate_cb.gen_results, f, indent=2)

    ckpt150_dir = os.path.join(CKPTS_DIR, "checkpoint-150")
    ckpt150_verified = False
    ckpt150_params = 0
    ckpt150_nan = -1
    ckpt150_inf = -1
    if os.path.isdir(ckpt150_dir):
        m150 = AutoModelForCausalLM.from_pretrained(
            ckpt150_dir, dtype=torch.bfloat16, device_map="cpu", local_files_only=True
        )
        ckpt150_params = sum(p.numel() for p in m150.parameters())
        ckpt150_nan = sum(torch.isnan(p).sum().item() for p in m150.parameters())
        ckpt150_inf = sum(torch.isinf(p).sum().item() for p in m150.parameters())
        ckpt150_verified = (ckpt150_params == 1235814400) and (ckpt150_nan == 0) and (ckpt150_inf == 0)
        del m150
        gc.collect()

    ref_nll_sha_after = sha256_file(ref_nll_pt)
    ref_repr_sha_after = sha256_file(ref_repr_pt)
    ram_after = get_cpu_ram_gb()
    free_e_after = check_disk_space_gb(r"e:\\", min_free_gb=15.0)
    free_c_after = check_disk_space_gb(r"c:\\", min_free_gb=3.0)
    free_d_after = round(psutil.disk_usage(r"D:\\").free / (1024**3), 3)
    runtime_sec = round(time.time() - t0, 2)

    summary = {
        "global_step": int(train_out.global_step),
        "runtime_seconds": runtime_sec,
        "peak_vram_allocated_gb": peak_alloc,
        "peak_vram_reserved_gb": peak_resv,
        "ram_before": ram_before,
        "ram_after": ram_after,
        "disk_c_free_before_gb": free_c_before,
        "disk_c_free_after_gb": free_c_after,
        "disk_d_free_before_gb": free_d_before,
        "disk_d_free_after_gb": free_d_after,
        "disk_e_free_before_gb": free_e_before,
        "disk_e_free_after_gb": free_e_after,
        "checkpoint_150_dir": ckpt150_dir,
        "checkpoint_150_verified": ckpt150_verified,
        "checkpoint_150_params": ckpt150_params,
        "checkpoint_150_nan": ckpt150_nan,
        "checkpoint_150_inf": ckpt150_inf,
        "ref_nll_sha256_unchanged": ref_nll_sha_before == ref_nll_sha_after,
        "ref_repr_sha256_unchanged": ref_repr_sha_before == ref_repr_sha_after,
    }
    with open(os.path.join(E_ROOT, "stage8d_training_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
