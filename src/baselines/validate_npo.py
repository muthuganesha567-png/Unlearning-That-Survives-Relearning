import gc
import json
import os

os.environ["HF_HOME"] = r"d:\AI_Unlearning_Project\hf_cache"
os.environ["HF_DATASETS_CACHE"] = r"d:\AI_Unlearning_Project\hf_cache\datasets"
os.environ["HF_HUB_OFFLINE"] = "1"

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

OUT_DIR = r"d:\AI_Unlearning_Project\experiments\tofu_NPO_NLL_baseline"
ORIG_DIAG_PATH = r"d:\AI_Unlearning_Project\GA_Collapse_Diagnostics\logit_and_generation_comparison.json"


def main():
    with open(ORIG_DIAG_PATH, "r", encoding="utf-8") as f:
        orig_diag = json.load(f)
    prompts = orig_diag["prompts"]
    orig_models = orig_diag["models"]["original_finetuned"]

    val_summary = {}
    for step in [50, 100, 150]:
        ckpt_dir = os.path.join(OUT_DIR, f"checkpoint-{step}")
        assert os.path.exists(os.path.join(ckpt_dir, "model.safetensors")), f"Missing {ckpt_dir}"
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        tok = AutoTokenizer.from_pretrained(ckpt_dir, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            ckpt_dir, dtype=torch.float16, device_map="cuda", local_files_only=True, use_kernels=False
        )
        model.eval()
        vram_load = round(torch.cuda.memory_allocated() / (1024**3), 3)

        step_res = {"checkpoint_dir": ckpt_dir, "vram_after_load_gib": vram_load, "prompts": {}}
        for p in prompts:
            pid = p["id"]
            inputs = tok(p["text"], return_tensors="pt").to("cuda")
            with torch.no_grad():
                logits = model(**inputs).logits[0, -1, :].float()
                has_nan = bool(torch.isnan(logits).any().item())
                has_inf = bool(torch.isinf(logits).any().item())
                probs = torch.softmax(logits, dim=-1)
                log_probs = torch.log_softmax(logits, dim=-1)
                entropy = float(-(probs * log_probs).sum().item())
                top_probs, top_ids = torch.topk(probs, 5)
                gen_ids = model.generate(**inputs, max_new_tokens=50, do_sample=False, pad_token_id=tok.eos_token_id)
                gen_text = tok.decode(gen_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=False)

            step_res["prompts"][pid] = {
                "logit_min": float(logits.min().item()),
                "logit_max": float(logits.max().item()),
                "has_nan": has_nan,
                "has_inf": has_inf,
                "entropy_nats": entropy,
                "max_prob": float(top_probs[0].item()),
                "top1_token": repr(tok.decode([top_ids[0].item()])),
                "npo_greedy": gen_text,
                "original_greedy": orig_models[pid]["greedy_output"],
            }
        step_res["vram_peak_gib"] = round(torch.cuda.max_memory_allocated() / (1024**3), 3)
        val_summary[f"checkpoint-{step}"] = step_res

        del model, tok
        gc.collect()
        torch.cuda.empty_cache()

    out_path = os.path.join(OUT_DIR, "npo_validation.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(val_summary, f, indent=2, ensure_ascii=False)
    print(f"Saved validation to {out_path}", flush=True)


if __name__ == "__main__":
    main()
