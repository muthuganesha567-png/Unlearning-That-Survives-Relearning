import hashlib
import json
import os
import random
import sys
import yaml

os.environ["HF_HOME"] = r"D:\AI_Unlearning_Project\hf_cache"
os.environ["HF_DATASETS_CACHE"] = r"D:\AI_Unlearning_Project\hf_cache\datasets"
os.environ["HF_HUB_OFFLINE"] = "1"

from datasets import load_dataset

ROOT = r"E:\AI_Unlearning_Project\experiments\stage10b_independent_seed_validation"
for sub in [
    "configs/seed123",
    "configs/seed456",
    "logs",
    "checkpoints",
    "metrics/per_example",
    "metrics/aggregate",
    "metrics/multi_seed_comparison",
    "plots",
    "scripts",
    "reports",
    "resource_usage",
    "temp",
]:
    os.makedirs(os.path.join(ROOT, sub), exist_ok=True)


def hash_obj(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def build_splits_for_seed(seed: int, forget_ds, retain_ds):
    rng = random.Random(seed)
    all_f = list(range(len(forget_ds)))
    partial_idx = sorted(rng.sample(all_f, 100))
    heldout_idx = sorted(set(all_f) - set(partial_idx))
    assert len(partial_idx) == 100 and len(heldout_idx) == 300
    assert len(set(partial_idx) & set(heldout_idx)) == 0

    all_r = list(range(len(retain_ds)))
    retain_ctrl_idx = sorted(rng.sample(all_r, 400))
    assert len(retain_ctrl_idx) == 400

    def get_records(ds, indices):
        return [{"idx": i, "question": ds[i]["question"], "answer": ds[i]["answer"]} for i in indices]

    payload = {
        "seed": seed,
        "datasets": {
            "partial_forget_100": {
                "source": "locuslab/TOFU:forget10:train",
                "total_source_size": len(forget_ds),
                "subset_size": 100,
                "indices": partial_idx,
                "indices_sha256": hash_obj(partial_idx),
                "records_sha256": hash_obj(get_records(forget_ds, partial_idx)),
            },
            "held_out_forget_300": {
                "source": "locuslab/TOFU:forget10:train",
                "total_source_size": len(forget_ds),
                "subset_size": 300,
                "indices": heldout_idx,
                "indices_sha256": hash_obj(heldout_idx),
                "records_sha256": hash_obj(get_records(forget_ds, heldout_idx)),
            },
            "retain_control_400": {
                "source": "locuslab/TOFU:retain90:train",
                "total_source_size": len(retain_ds),
                "subset_size": 400,
                "indices": retain_ctrl_idx,
                "indices_sha256": hash_obj(retain_ctrl_idx),
                "records_sha256": hash_obj(get_records(retain_ds, retain_ctrl_idx)),
            },
        },
    }
    out_path = os.path.join(ROOT, "configs", f"seed{seed}", f"dataset_splits_seed{seed}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return payload


def write_seed_configs(seed: int):
    cfg_dir = os.path.join(ROOT, "configs", f"seed{seed}")
    common = {
        "seed": seed,
        "starting_checkpoint": r"D:\AI_Unlearning_Project\Kaggle_Output\open-unlearning\saves\finetune\tofu_Llama-3.2-1B-Instruct_full",
        "unlearning": {
            "epochs": 3,
            "max_steps": 150,
            "warmup_steps": 15,
            "learning_rate": 5.0e-6,
            "lr_scheduler_type": "cosine",
            "per_device_train_batch_size": 1,
            "gradient_accumulation_steps": 8,
            "weight_decay": 0.01,
            "max_grad_norm": 1.0,
            "optim": "adafactor",
            "bf16": True,
            "max_length": 512,
        },
        "methods": {
            "graddiff": {"gamma": 1.0, "alpha": 1.0, "retain_loss_type": "NLL"},
            "npo": {"beta": 0.1, "gamma": 1.0, "alpha": 1.0, "retain_loss_type": "NLL"},
            "drtu_v3": {
                "beta": 0.25,
                "lambda_weight": 136187535.3,
                "lambda_representation": 3.5758,
                "lambda_output": 0.2262,
                "representation_layers": [13, 14, 15, 16],
            },
        },
        "relearning": {
            "learning_rate": 1.0e-5,
            "epochs": 3,
            "lr_scheduler_type": "cosine",
            "per_device_train_batch_size": 1,
            "gradient_accumulation_steps": 8,
            "weight_decay": 0.01,
            "max_grad_norm": 1.0,
            "optim": "adafactor",
            "bf16": True,
            "targeted_steps": 39,
            "targeted_warmup": 4,
            "benign_steps": 150,
            "benign_warmup": 15,
        },
    }
    with open(os.path.join(cfg_dir, f"stage10b_seed{seed}_config.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(common, f, sort_keys=False)


def main():
    forget_ds = load_dataset("locuslab/TOFU", "forget10", split="train")
    retain_ds = load_dataset("locuslab/TOFU", "retain90", split="train")
    s123 = build_splits_for_seed(123, forget_ds, retain_ds)
    s456 = build_splits_for_seed(456, forget_ds, retain_ds)
    write_seed_configs(123)
    write_seed_configs(456)

    manifest = {
        "protocol": "Protocol A: Independent unlearning & attack seeds (123, 456) initialized from the verified seed-42 full fine-tuned tofu_Llama-3.2-1B-Instruct_full checkpoint",
        "reference_seed": 42,
        "additional_seeds": [123, 456],
        "seed123_hashes": {k: v["indices_sha256"] for k, v in s123["datasets"].items()},
        "seed456_hashes": {k: v["indices_sha256"] for k, v in s456["datasets"].items()},
    }
    with open(os.path.join(ROOT, "reproducibility_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print("STAGE10B_SPLITS_AND_CONFIGS_OK")


if __name__ == "__main__":
    main()
