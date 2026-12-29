import json
import math
import os
import sys

import torch
import torch.nn.functional as F
from transformers import Trainer, TrainerCallback

V3_ROOT = r"d:\AI_Unlearning_Project\experiments\tofu_DRTU_v3"
if V3_ROOT not in sys.path:
    sys.path.insert(0, V3_ROOT)

from drtu_v3_utils import (
    compute_npo_token_mean_loss,
    compute_retain_nll_loss,
    compute_token_mean_nll_per_sample,
    get_cpu_ram_gb,
    masked_mean_pool_layers,
)


def _compute_total_grad_norm(model) -> float:
    sq = 0.0
    with torch.no_grad():
        for p in model.parameters():
            if p.grad is not None:
                sq += float(torch.linalg.vector_norm(p.grad.detach(), dtype=torch.float32).item()) ** 2
    return math.sqrt(sq)


class MemorySafeDRTUv3(Trainer):
    """DRTU v3 trainer:
    L_v3 = L_f + lambda_w * L_w + lambda_r * L_r + lambda_o * L_retain
    Uses sequential Pass 1 (forget NPO) and Pass 2 (joint retain NLL + layers 13..16 repr cosine),
    plus CPU-streamed parameter-mean L2 regularization at the optimizer boundary.
    """

    def __init__(
        self,
        theta0_cpu,
        ref_repr_table: torch.Tensor,
        ref_nll_table: torch.Tensor,
        beta: float = 0.25,
        lambda_weight: float = 844350000.0,
        lambda_representation: float = 0.37,
        lambda_output: float = 1.0,
        representation_layers=(13, 14, 15, 16),
        representation_mask: str = "answer_only",
        cosine_epsilon: float = 1.0e-8,
        weight_normalization: str = "parameter_mean",
        metrics_jsonl_path: str = None,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.theta0_cpu = theta0_cpu
        self.ref_repr_table = ref_repr_table
        self.ref_nll_table = ref_nll_table
        self.beta = float(beta)
        self.lambda_weight = float(lambda_weight)
        self.lambda_representation = float(lambda_representation)
        self.lambda_output = float(lambda_output)
        self.representation_layers = list(representation_layers)
        self.representation_mask = representation_mask
        self.cosine_epsilon = float(cosine_epsilon)
        self.weight_normalization = weight_normalization
        self.metrics_jsonl_path = metrics_jsonl_path or os.path.join(
            V3_ROOT, "stage7b_validation", "drtu_v3_step_metrics.jsonl"
        )

        self._micro_step = 0
        self._accum_f_loss = 0.0
        self._accum_f_nll = 0.0
        self._accum_ref_nll = 0.0
        self._accum_r_loss = 0.0
        self._accum_o_loss = 0.0
        self.latest_metrics = {}
        self._last_post_clip_grad_norm = None

        self.num_trainable_params = sum(
            p.numel() for p in self.model.parameters() if p.requires_grad
        )
        assert self.num_trainable_params > 0, "No trainable parameters found!"

    def _get_model_device(self, model: torch.nn.Module) -> torch.device:
        dev = getattr(model, "device", None)
        if isinstance(dev, torch.device):
            return dev
        for p in model.parameters():
            return p.device
        for b in model.buffers():
            return b.device
        return getattr(self.args, "device", torch.device("cpu"))

    def _get_repr_mask(self, retain_inputs: dict) -> torch.Tensor:
        if self.representation_mask == "attention":
            return retain_inputs["attention_mask"]
        elif self.representation_mask == "answer_only":
            return (retain_inputs["labels"] != -100).long()
        raise ValueError(f"Unsupported representation_mask: {self.representation_mask}")

    def _apply_and_measure_weight_reg(self, apply_grad: bool) -> dict:
        raw_l2_sq = 0.0
        w_scale = (
            self.lambda_weight / float(self.num_trainable_params)
            if self.weight_normalization == "parameter_mean"
            else self.lambda_weight
        )
        param_map = {name: p for name, p in self.model.named_parameters() if p.requires_grad}
        chunk_rows = 8192
        with torch.no_grad():
            for name, sl in self.theta0_cpu.iter_shard_slices(param_map.keys()):
                p = param_map[name]
                if p.ndim >= 2 and p.shape[0] > chunk_rows:
                    for r0 in range(0, p.shape[0], chunk_rows):
                        r1 = min(r0 + chunk_rows, p.shape[0])
                        t0_chunk = sl[r0:r1].to(dtype=p.dtype).to(device=p.device, dtype=torch.float32)
                        diff = p.data[r0:r1].float() - t0_chunk
                        raw_l2_sq += float(torch.linalg.vector_norm(diff).item()) ** 2
                        if apply_grad and self.lambda_weight > 0.0:
                            reg_grad = (w_scale * diff).to(dtype=p.dtype)
                            if p.grad is None:
                                p.grad = torch.zeros_like(p.data)
                            p.grad[r0:r1].add_(reg_grad)
                            del reg_grad
                        del t0_chunk, diff
                else:
                    t0_gpu = sl[:].to(dtype=p.dtype).to(device=p.device, dtype=torch.float32)
                    diff = p.data.float() - t0_gpu
                    raw_l2_sq += float(torch.linalg.vector_norm(diff).item()) ** 2
                    if apply_grad and self.lambda_weight > 0.0:
                        reg_grad = (w_scale * diff).to(dtype=p.dtype)
                        if p.grad is None:
                            p.grad = reg_grad
                        else:
                            p.grad.add_(reg_grad)
                        del reg_grad
                    del t0_gpu, diff

        norm_penalty = (
            0.5 * raw_l2_sq / float(self.num_trainable_params)
            if self.weight_normalization == "parameter_mean"
            else 0.5 * raw_l2_sq
        )
        w_grad_norm = w_scale * math.sqrt(raw_l2_sq) if self.lambda_weight > 0.0 else 0.0
        return {
            "raw_l2_sq": raw_l2_sq,
            "weight_penalty": norm_penalty,
            "weighted_weight_penalty": self.lambda_weight * norm_penalty,
            "weight_grad_norm": w_grad_norm,
            "param_rms_drift": math.sqrt(raw_l2_sq / float(self.num_trainable_params)),
        }

    def optimizer_step(self, *args, **kwargs):
        self._last_post_clip_grad_norm = _compute_total_grad_norm(self.model)
        return super().optimizer_step(*args, **kwargs)

    def training_step(self, model, inputs, num_items_in_batch=None):
        model.train()
        if hasattr(self.optimizer, "train") and callable(self.optimizer.train):
            self.optimizer.train()

        inputs = self._prepare_inputs(inputs)
        scale = float(self.args.gradient_accumulation_steps)
        model_device = self._get_model_device(model)

        # --- Pass 1: Smooth Reference-Relative Token-Mean NPO Forgetting (Forget10) ---
        f_idx = inputs["forget"]["index"].long().to("cpu")
        forget_inputs = {
            "input_ids": inputs["forget"]["input_ids"],
            "attention_mask": inputs["forget"]["attention_mask"],
            "labels": inputs["forget"]["labels"],
        }
        n_ref = self.ref_nll_table[f_idx].to(device=model_device, dtype=torch.float32)

        with self.compute_loss_context_manager():
            f_out = model(
                input_ids=forget_inputs["input_ids"],
                attention_mask=forget_inputs["attention_mask"],
                use_cache=False,
            )
            n_cur = compute_token_mean_nll_per_sample(f_out.logits, forget_inputs["labels"])
            f_loss_raw = compute_npo_token_mean_loss(n_cur, n_ref, self.beta)
            f_loss_scaled = f_loss_raw / scale
            f_val = float(f_loss_raw.detach().item())
            n_val = float(n_cur.detach().mean().item())
            n_ref_val = float(n_ref.detach().mean().item())
            del f_out, n_cur, n_ref, forget_inputs, f_idx

        if not math.isfinite(f_val):
            raise RuntimeError(f"Non-finite forgetting loss detected: {f_val}")

        del f_loss_raw
        self.accelerator.backward(f_loss_scaled)
        del f_loss_scaled
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # --- Pass 2: Joint Retain NLL (L_retain) + Retain Representation Preservation (L_r) ---
        r_in = inputs["retain"]
        r_idx = r_in["index"].long().to("cpu")
        r_mask = self._get_repr_mask(r_in)
        h_ref = self.ref_repr_table[r_idx].to(device=model_device, dtype=torch.float32)

        need_r_grad = self.lambda_representation > 0.0
        need_o_grad = self.lambda_output > 0.0

        if need_r_grad or need_o_grad:
            with self.compute_loss_context_manager():
                r_out = model(
                    input_ids=r_in["input_ids"],
                    attention_mask=r_in["attention_mask"],
                    output_hidden_states=True,
                    use_cache=False,
                )
                o_loss_raw = compute_retain_nll_loss(r_out.logits, r_in["labels"])
                h_theta = masked_mean_pool_layers(
                    r_out.hidden_states, r_mask, self.representation_layers
                )
                cos = F.cosine_similarity(h_theta, h_ref, dim=-1, eps=self.cosine_epsilon)
                r_loss_raw = (1.0 - cos).mean()

                o_val = float(o_loss_raw.detach().item())
                r_val = float(r_loss_raw.detach().item())

                pass2_raw = (
                    (self.lambda_output * o_loss_raw if need_o_grad else 0.0)
                    + (self.lambda_representation * r_loss_raw if need_r_grad else 0.0)
                )
                pass2_scaled = pass2_raw / scale
                del r_out, h_theta, cos, o_loss_raw, r_loss_raw, pass2_raw

            if not (math.isfinite(o_val) and math.isfinite(r_val)):
                raise RuntimeError(f"Non-finite Pass-2 loss detected: o={o_val}, r={r_val}")

            self.accelerator.backward(pass2_scaled)
            del pass2_scaled
        else:
            with torch.no_grad():
                r_out = model(
                    input_ids=r_in["input_ids"],
                    attention_mask=r_in["attention_mask"],
                    output_hidden_states=True,
                    use_cache=False,
                )
                o_val = float(compute_retain_nll_loss(r_out.logits, r_in["labels"]).item())
                h_theta = masked_mean_pool_layers(
                    r_out.hidden_states, r_mask, self.representation_layers
                )
                cos = F.cosine_similarity(h_theta, h_ref, dim=-1, eps=self.cosine_epsilon)
                r_val = float((1.0 - cos).mean().item())
                del r_out, h_theta, cos

        del h_ref, r_mask, r_idx, r_in
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        self._micro_step += 1
        self._accum_f_loss += f_val / scale
        self._accum_f_nll += n_val / scale
        self._accum_ref_nll += n_ref_val / scale
        self._accum_r_loss += r_val / scale
        self._accum_o_loss += o_val / scale

        # --- Optimizer Boundary: Apply L_weight once per optimizer update ---
        if self._micro_step % self.args.gradient_accumulation_steps == 0:
            w_stats = self._apply_and_measure_weight_reg(apply_grad=True)
            weighted_r = self.lambda_representation * self._accum_r_loss
            weighted_o = self.lambda_output * self._accum_o_loss
            total_loss = (
                self._accum_f_loss
                + w_stats["weighted_weight_penalty"]
                + weighted_r
                + weighted_o
            )
            gpu_alloc = round(torch.cuda.memory_allocated() / (1024**3), 3) if torch.cuda.is_available() else 0.0
            gpu_res = round(torch.cuda.memory_reserved() / (1024**3), 3) if torch.cuda.is_available() else 0.0
            gpu_peak = round(torch.cuda.max_memory_allocated() / (1024**3), 3) if torch.cuda.is_available() else 0.0
            ram = get_cpu_ram_gb()
            self.latest_metrics = {
                "total_loss": total_loss,
                "forgetting_loss": self._accum_f_loss,
                "forget_nll": self._accum_f_nll,
                "reference_nll": self._accum_ref_nll,
                "weight_penalty": w_stats["weight_penalty"],
                "weighted_weight_penalty": w_stats["weighted_weight_penalty"],
                "weight_grad_norm": w_stats["weight_grad_norm"],
                "representation_loss": self._accum_r_loss,
                "weighted_representation_loss": weighted_r,
                "retain_nll": self._accum_o_loss,
                "weighted_retain_nll": weighted_o,
                "param_rms_drift": w_stats["param_rms_drift"],
                "gpu_memory_alloc_gb": gpu_alloc,
                "gpu_memory_reserved_gb": gpu_res,
                "gpu_memory_peak_gb": gpu_peak,
                "system_ram_used_gb": ram["system_used_gb"],
            }
            self._accum_f_loss = 0.0
            self._accum_f_nll = 0.0
            self._accum_ref_nll = 0.0
            self._accum_r_loss = 0.0
            self._accum_o_loss = 0.0

        return torch.tensor(
            (f_val + self.lambda_representation * r_val + self.lambda_output * o_val) / scale,
            device=self.args.device,
        )


class DRTUv3JsonlLoggerCallback(TrainerCallback):
    """Immediately writes and flushes every optimizer step's full component metrics
    to drtu_v3_step_metrics.jsonl and enforces safety stopping gates.
    """

    def __init__(self, trainer_ref: MemorySafeDRTUv3):
        self.trainer_ref = trainer_ref
        os.makedirs(os.path.dirname(self.trainer_ref.metrics_jsonl_path), exist_ok=True)

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        self.trainer_ref._last_post_clip_grad_norm = _compute_total_grad_norm(self.trainer_ref.model)

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs or "loss" not in logs:
            return
        pre_gn = logs.get("grad_norm")
        if not math.isfinite(float(logs["loss"])) or (
            pre_gn is not None and (not math.isfinite(float(pre_gn)) or float(pre_gn) > 2000.0)
        ):
            print(f"[ALERT] Abnormal loss/grad_norm at step={state.global_step}. Stopping!", flush=True)
            control.should_training_stop = True

        m = self.trainer_ref.latest_metrics
        record = {
            "step": int(state.global_step),
            "epoch": logs.get("epoch"),
            "learning_rate": logs.get("learning_rate"),
            "total_loss": m.get("total_loss"),
            "forgetting_loss": m.get("forgetting_loss"),
            "forget_nll": m.get("forget_nll"),
            "reference_nll": m.get("reference_nll"),
            "weight_penalty": m.get("weight_penalty"),
            "weighted_weight_penalty": m.get("weighted_weight_penalty"),
            "weight_grad_norm": m.get("weight_grad_norm"),
            "representation_loss": m.get("representation_loss"),
            "weighted_representation_loss": m.get("weighted_representation_loss"),
            "retain_nll": m.get("retain_nll"),
            "weighted_retain_nll": m.get("weighted_retain_nll"),
            "grad_norm_before_clip": pre_gn,
            "grad_norm_after_clip": self.trainer_ref._last_post_clip_grad_norm,
            "gpu_memory_alloc_gb": m.get("gpu_memory_alloc_gb"),
            "gpu_memory_reserved_gb": m.get("gpu_memory_reserved_gb"),
            "gpu_memory_peak_gb": m.get("gpu_memory_peak_gb"),
            "system_ram_used_gb": m.get("system_ram_used_gb"),
        }
        with open(self.trainer_ref.metrics_jsonl_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
            f.flush()
