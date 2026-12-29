import gc
import json
import math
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

from safetensors import safe_open
from safetensors.torch import save_file
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import Adafactor, AutoModelForCausalLM, AutoTokenizer

from data.collators import DataCollatorForSupervisedDataset
from data.qa import QADataset
from data.unlearn import ForgetRetainDataset
from drtu_v3_utils import (
    compute_npo_token_mean_loss,
    compute_retain_nll_loss,
    compute_token_mean_nll_per_sample,
    get_cpu_ram_gb,
    load_and_validate_v3_config,
    load_theta0_cpu,
    masked_mean_pool_layers,
    seed_everything,
)


def main():
    t0 = time.time()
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
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    train_ds = ForgetRetainDataset(forget=forget_ds, retain=retain_ds, anchor="forget")
    collator = DataCollatorForSupervisedDataset(tokenizer=tok, padding_side="right", index="index")
    loader = DataLoader(train_ds, batch_size=1, shuffle=False, collate_fn=collator)
    it = iter(loader)

    lr = float(cfg["training"]["learning_rate"])
    beta = float(cfg["drtu_v3"]["beta"])
    grad_accum = int(cfg["training"]["gradient_accumulation_steps"])
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    opt = Adafactor(model.parameters(), lr=lr, relative_step=False, scale_parameter=False, warmup_init=False)
    torch.cuda.reset_peak_memory_stats()

    step_records = []
    # Run 4 nonzero-LR warmup updates first, then on step 5 measure exact unit component gradients
    for step in range(1, 6):
        batches = [next(it) for _ in range(grad_accum)]
        model.train()

        if step < 5:
            opt.zero_grad()
            f_vals, o_vals, r_vals = [], [], []
            for b in batches:
                f_idx = b["forget"]["index"].long().cpu()
                n_ref = ref_nll_table[f_idx].to(device="cuda", dtype=torch.float32)
                f_out = model(
                    input_ids=b["forget"]["input_ids"].cuda(),
                    attention_mask=b["forget"]["attention_mask"].cuda(),
                    use_cache=False,
                )
                n_cur = compute_token_mean_nll_per_sample(f_out.logits, b["forget"]["labels"].cuda())
                lf = compute_npo_token_mean_loss(n_cur, n_ref, beta)
                f_vals.append(float(lf.item()))
                (lf / grad_accum).backward()
                del f_out, n_cur, n_ref, lf
                torch.cuda.empty_cache()

                r_idx = b["retain"]["index"].long().cpu()
                r_lbl = b["retain"]["labels"].cuda()
                r_mask = (r_lbl != -100).long()
                h_ref = ref_repr_table[r_idx].to(device="cuda", dtype=torch.float32)
                r_out = model(
                    input_ids=b["retain"]["input_ids"].cuda(),
                    attention_mask=b["retain"]["attention_mask"].cuda(),
                    output_hidden_states=True,
                    use_cache=False,
                )
                lo = compute_retain_nll_loss(r_out.logits, r_lbl)
                h_th = masked_mean_pool_layers(r_out.hidden_states, r_mask, [13, 14, 15, 16])
                lr_ = (1.0 - F.cosine_similarity(h_th, h_ref, dim=-1, eps=1e-8)).mean()
                o_vals.append(float(lo.item()))
                r_vals.append(float(lr_.item()))
                ((lo + 0.37 * lr_) / grad_accum).backward()
                del r_out, lo, h_th, lr_, h_ref, r_mask, r_lbl
                torch.cuda.empty_cache()

            pre_gn = math.sqrt(sum(float(p.grad.detach().float().norm().item()) ** 2 for p in model.parameters() if p.grad is not None))
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad()
            step_records.append({
                "step": step,
                "mean_L_f": sum(f_vals) / grad_accum,
                "mean_L_o": sum(o_vals) / grad_accum,
                "mean_L_r": sum(r_vals) / grad_accum,
                "pre_clip_grad_norm": pre_gn,
            })
            print(f"[Calib step {step}/5] L_f={step_records[-1]['mean_L_f']:.4f}, L_o={step_records[-1]['mean_L_o']:.4f}, L_r={step_records[-1]['mean_L_r']:.5f}, pre_gn={pre_gn:.3f}", flush=True)
        else:
            # Step 5: Free optimizer before measuring unit component gradients
            del opt
            gc.collect()
            torch.cuda.empty_cache()

            import shutil
            gf_tmp_dir = os.path.join(STAGE7B_DIR, "_tmp_calib")
            shutil.rmtree(gf_tmp_dir, ignore_errors=True)
            os.makedirs(gf_tmp_dir, exist_ok=True)
            gf_path = os.path.join(gf_tmp_dir, "gf.safetensors")
            go_path = os.path.join(gf_tmp_dir, "go.safetensors")
            gr_path = os.path.join(gf_tmp_dir, "gr.safetensors")
            theta5_path = os.path.join(gf_tmp_dir, "theta5.safetensors")

            # 1) g_f
            model.zero_grad(set_to_none=True)
            f_vals = []
            for b in batches:
                f_idx = b["forget"]["index"].long().cpu()
                n_ref = ref_nll_table[f_idx].to(device="cuda", dtype=torch.float32)
                f_out = model(
                    input_ids=b["forget"]["input_ids"].cuda(),
                    attention_mask=b["forget"]["attention_mask"].cuda(),
                    use_cache=False,
                )
                n_cur = compute_token_mean_nll_per_sample(f_out.logits, b["forget"]["labels"].cuda())
                lf = compute_npo_token_mean_loss(n_cur, n_ref, beta)
                f_vals.append(float(lf.item()))
                (lf / grad_accum).backward()
                del f_out, n_cur, n_ref, lf
                torch.cuda.empty_cache()

            gf_cpu = {n: p.grad.detach().cpu().contiguous() for n, p in model.named_parameters() if p.grad is not None}
            gf_norm = math.sqrt(sum(float(v.float().norm().item()) ** 2 for v in gf_cpu.values()))
            save_file(gf_cpu, gf_path)
            del gf_cpu
            gc.collect()
            print(f"[Calib step 5a] g_f_norm={gf_norm:.4f}", flush=True)

            # 2) g_o (unit Retain NLL)
            model.zero_grad(set_to_none=True)
            o_vals = []
            for b in batches:
                r_lbl = b["retain"]["labels"].cuda()
                r_out = model(
                    input_ids=b["retain"]["input_ids"].cuda(),
                    attention_mask=b["retain"]["attention_mask"].cuda(),
                    use_cache=False,
                )
                lo = compute_retain_nll_loss(r_out.logits, r_lbl)
                o_vals.append(float(lo.item()))
                (lo / grad_accum).backward()
                del r_out, lo, r_lbl
                torch.cuda.empty_cache()

            go_cpu = {n: p.grad.detach().cpu().contiguous() for n, p in model.named_parameters() if p.grad is not None}
            go_norm = math.sqrt(sum(float(v.float().norm().item()) ** 2 for v in go_cpu.values()))
            save_file(go_cpu, go_path)
            del go_cpu
            gc.collect()
            print(f"[Calib step 5b] g_o_unit_norm={go_norm:.4f}", flush=True)

            # 3) g_r (unit Representation cosine)
            model.zero_grad(set_to_none=True)
            r_vals = []
            for b in batches:
                r_idx = b["retain"]["index"].long().cpu()
                r_lbl = b["retain"]["labels"].cuda()
                r_mask = (r_lbl != -100).long()
                h_ref = ref_repr_table[r_idx].to(device="cuda", dtype=torch.float32)
                r_out = model.model(
                    input_ids=b["retain"]["input_ids"].cuda(),
                    attention_mask=b["retain"]["attention_mask"].cuda(),
                    output_hidden_states=True,
                    use_cache=False,
                )
                h_th = masked_mean_pool_layers(r_out.hidden_states, r_mask, [13, 14, 15, 16])
                lr_ = (1.0 - F.cosine_similarity(h_th, h_ref, dim=-1, eps=1e-8)).mean()
                r_vals.append(float(lr_.item()))
                (lr_ / grad_accum).backward()
                del r_out, h_th, lr_, h_ref, r_mask, r_lbl
                torch.cuda.empty_cache()

            gr_cpu = {n: p.grad.detach().cpu().contiguous() for n, p in model.named_parameters() if p.grad is not None}
            gr_norm = math.sqrt(sum(float(v.float().norm().item()) ** 2 for v in gr_cpu.values()))
            save_file(gr_cpu, gr_path)
            del gr_cpu
            model.zero_grad(set_to_none=True)
            print(f"[Calib step 5c] g_r_unit_norm={gr_norm:.4f}", flush=True)

            theta5_cpu = {n: p.detach().cpu().contiguous() for n, p in model.named_parameters() if p.requires_grad}
            save_file(theta5_cpu, theta5_path)
            del theta5_cpu, model
            gc.collect()
            torch.cuda.empty_cache()

            dot_fo = 0.0
            dot_fr = 0.0
            dot_ro = 0.0
            dot_fw = 0.0
            dot_ow = 0.0
            gw_sq = 0.0

            with safe_open(gf_path, framework="pt", device="cpu") as f_gf, \
                 safe_open(go_path, framework="pt", device="cpu") as f_go, \
                 safe_open(gr_path, framework="pt", device="cpu") as f_gr, \
                 safe_open(theta5_path, framework="pt", device="cpu") as f_t5:
                keys = list(f_t5.keys())
                gf_keys = set(f_gf.keys())
                go_keys = set(f_go.keys())
                gr_keys = set(f_gr.keys())
                for n, sl in theta0_cpu.iter_shard_slices(keys):
                    diff = (f_t5.get_tensor(n).float() - sl[:].float()) / float(num_params)
                    gw_sq += float(diff.norm().item()) ** 2
                    gf_t = f_gf.get_tensor(n).float() if n in gf_keys else None
                    go_t = f_go.get_tensor(n).float() if n in go_keys else None
                    gr_t = f_gr.get_tensor(n).float() if n in gr_keys else None
                    if gf_t is not None and go_t is not None:
                        dot_fo += float((gf_t * go_t).sum().item())
                    if gf_t is not None and gr_t is not None:
                        dot_fr += float((gf_t * gr_t).sum().item())
                    if go_t is not None and gr_t is not None:
                        dot_ro += float((go_t * gr_t).sum().item())
                    if gf_t is not None:
                        dot_fw += float((gf_t * diff).sum().item())
                    if go_t is not None:
                        dot_ow += float((go_t * diff).sum().item())

            shutil.rmtree(gf_tmp_dir, ignore_errors=True)
            gw_norm = math.sqrt(gw_sq)

            cos_fo = dot_fo / (gf_norm * go_norm + 1e-30)
            cos_fr = dot_fr / (gf_norm * gr_norm + 1e-30)
            cos_ro = dot_ro / (gr_norm * go_norm + 1e-30)
            cos_fw = dot_fw / (gf_norm * gw_norm + 1e-30)
            cos_ow = dot_ow / (go_norm * gw_norm + 1e-30)

            step_records.append({
                "step": 5,
                "mean_L_f": sum(f_vals) / grad_accum,
                "mean_L_o": sum(o_vals) / grad_accum,
                "mean_L_r": sum(r_vals) / grad_accum,
                "g_f_norm": gf_norm,
                "g_o_unit_norm": go_norm,
                "g_r_unit_norm": gr_norm,
                "g_w_unit_norm": gw_norm,
                "cos_f_o": cos_fo,
                "cos_f_r": cos_fr,
                "cos_r_o": cos_ro,
                "cos_f_w": cos_fw,
                "cos_o_w": cos_ow,
            })
            gc.collect()

    # Calibrate recommended lambdas from step 5 measurements
    s5 = step_records[-1]
    rec_lambda_o = round(0.50 * s5["g_f_norm"] / max(s5["g_o_unit_norm"], 1e-12), 4)
    rec_lambda_r = round(0.10 * s5["g_f_norm"] / max(s5["g_r_unit_norm"], 1e-12), 4)
    rec_lambda_w = round(0.05 * s5["g_f_norm"] / max(s5["g_w_unit_norm"], 1e-30), 1)

    metrics = {
        "calibration_config": {"lr": lr, "beta": beta, "grad_accum": grad_accum, "seed": cfg["training"]["seed"]},
        "step_records": step_records,
        "recommended_hyperparameters": {
            "learning_rate": lr,
            "beta": beta,
            "lambda_output": rec_lambda_o,
            "lambda_output_basis": "50% of step-5 g_f norm",
            "lambda_representation": rec_lambda_r,
            "lambda_representation_basis": "10% of step-5 g_f norm",
            "lambda_weight": rec_lambda_w,
            "lambda_weight_basis": "5% of step-5 g_f norm",
        },
        "resources": {
            "peak_vram_alloc_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 3),
            "peak_vram_reserved_gb": round(torch.cuda.max_memory_reserved() / (1024**3), 3),
            "ram": get_cpu_ram_gb(),
            "runtime_seconds": round(time.time() - t0, 2),
        },
    }
    out_p = os.path.join(STAGE7B_DIR, "drtu_v3_calibration_metrics.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
