import os
import sys

# Reuse verified read-only utilities from DRTU v1 without modifying them
_V1_SRC = r"d:\AI_Unlearning_Project\experiments\tofu_DRTU_baseline\src"
if _V1_SRC not in sys.path:
    sys.path.insert(0, _V1_SRC)

import torch
import torch.nn.functional as F
import yaml

from drtu_utils import (
    Theta0MmapReader,
    check_disk_space_gb,
    compute_dataset_fingerprint,
    get_cpu_ram_gb,
    load_theta0_cpu,
    masked_mean_pool_layers,
    seed_everything,
    sha256_file,
)


def load_and_validate_v3_config(cfg_path: str) -> dict:
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    assert os.path.isdir(cfg["model"]["checkpoint"]), "Model checkpoint not found!"
    assert cfg["training"]["precision"] == "bf16"
    assert int(cfg["training"]["batch_size"]) == 1
    assert int(cfg["training"]["gradient_accumulation_steps"]) >= 1
    assert cfg["optimizer"]["name"].lower() == "adafactor"

    v3 = cfg["drtu_v3"]
    assert v3["forget_loss_type"] == "npo_token_mean"
    assert v3["output_loss_type"] == "retain_nll"
    assert float(v3["beta"]) > 0.0
    assert float(v3["lambda_weight"]) >= 0.0
    assert float(v3["lambda_representation"]) >= 0.0
    assert float(v3["lambda_output"]) >= 0.0
    assert v3["representation_mask"] in {"attention", "answer_only"}
    assert v3["weight_normalization"] in {"parameter_mean", "raw_sum"}
    assert len(v3["representation_layers"]) == 4
    return cfg


def compute_token_mean_nll_per_sample(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Compute per-sample token-mean NLL over non-ignored (-100) answer tokens."""
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    loss_fn = torch.nn.CrossEntropyLoss(ignore_index=-100, reduction="none")
    token_losses = loss_fn(shift_logits.float().transpose(-1, -2), shift_labels)
    valid_counts = (shift_labels != -100).sum(dim=-1).clamp(min=1).float()
    return token_losses.sum(dim=-1) / valid_counts


def compute_npo_token_mean_loss(n: torch.Tensor, n_ref: torch.Tensor, beta: float) -> torch.Tensor:
    """Reference-relative NPO forgetting objective: -(2/beta) * logsigmoid(beta * (n - n_ref))."""
    return (-2.0 / float(beta)) * F.logsigmoid(float(beta) * (n - n_ref)).mean()


def compute_retain_nll_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Token-mean NLL over valid supervised retain answer tokens (labels != -100)."""
    return compute_token_mean_nll_per_sample(logits, labels).mean()
