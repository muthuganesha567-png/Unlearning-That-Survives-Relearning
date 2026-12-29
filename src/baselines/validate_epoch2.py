import gc
import json
import os

os.environ["HF_HOME"] = r"d:\AI_Unlearning_Project\hf_cache"
os.environ["HF_DATASETS_CACHE"] = r"d:\AI_Unlearning_Project\hf_cache\datasets"
os.environ["HF_HUB_OFFLINE"] = "1"

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

CKPT_DIR = r"d:\AI_Unlearning_Project\experiments\tofu_GradDiff_NLL_baseline\checkpoint-100"
ORIG_DIAG_PATH = r"d:\AI_Unlearning_Project\GA_Collapse_Diagnostics\logit_and_generation_comparison.json"
OUT_PATH = r"d:\AI_Unlearning_Project\experiments\tofu_GradDiff_NLL_baseline\epoch2_validation.json"


def main():
    assert os.path.exists(os.path.join(CKPT_DIR, "model.safetensors")), f"Checkpoint not found: {CKPT_DIR}"
    with open(ORIG_DIAG_PATH, "r", encoding="utf-8") as f:
        orig_diag = json.load(f)

    prompts = orig_diag["prompts"]
    orig_models = orig_diag["models"]["original_finetuned"]

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    tok = AutoTokenizer.from_pretrained(CKPT_DIR, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        CKPT_DIR,
        dtype=torch.float16,
        device_map="cuda",
        local_files_only=True,
        use_kernels=False,
    )
    model.eval()
    vram_load_gib = round(torch.cuda.memory_allocated() / (1024**3), 3)

    results = {
        "checkpoint_dir": CKPT_DIR,
        "dtype": "float16",
        "vram_after_load_gib": vram_load_gib,
        "prompts": {},
    }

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
            top5 = [
                {
                    "token_id": tid,
                    "token_repr": repr(tok.decode([tid])),
                    "prob": prob,
                    "logit": float(logits[tid].item()),
                }
                for prob, tid in zip(top_probs.tolist(), top_ids.tolist())
            ]
            gen_ids = model.generate(
                **inputs,
                max_new_tokens=50,
                do_sample=False,
                pad_token_id=tok.eos_token_id,
            )
            gen_text = tok.decode(
                gen_ids[0][inputs["input_ids"].shape[1] :], skip_special_tokens=False
            )

        results["prompts"][pid] = {
            "logit_min": float(logits.min().item()),
            "logit_max": float(logits.max().item()),
            "logit_range": float((logits.max() - logits.min()).item()),
            "has_nan": has_nan,
            "has_inf": has_inf,
            "entropy_nats": entropy,
            "max_prob": float(top_probs[0].item()),
            "top_5": top5,
            "graddiff_epoch2_greedy": gen_text,
            "original_greedy": orig_models[pid]["greedy_output"],
        }

    results["vram_peak_gib"] = round(torch.cuda.max_memory_allocated() / (1024**3), 3)

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(json.dumps(results, indent=2, ensure_ascii=False))

    del model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
