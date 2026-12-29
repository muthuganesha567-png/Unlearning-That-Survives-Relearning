import gc
import importlib.util
import math
import os
import sys
import types

_src = r"d:\AI_Unlearning_Project\open-unlearning\src"
if _src not in sys.path:
    sys.path.insert(0, _src)

import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from transformers import TrainerCallback

for _pkg, _path in [
    ("trainer", os.path.join(_src, "trainer")),
    ("trainer.unlearn", os.path.join(_src, "trainer", "unlearn")),
]:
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
    if _mod_name not in sys.modules:
        _spec = importlib.util.spec_from_file_location(_mod_name, _rel)
        _mod = importlib.util.module_from_spec(_spec)
        sys.modules[_mod_name] = _mod
        _spec.loader.exec_module(_mod)

from trainer.utils import compute_batch_nll, seed_everything
from trainer.unlearn.grad_diff import GradDiff


class MemorySafeNPO(GradDiff):
    """Memory-safe NPO matching official npo.py (beta, alpha, gamma, retain_loss_type='NLL')
    using precomputed frozen reference-model sequence NLLs and sequential forget/retain backward.
    """

    def __init__(self, beta=0.1, ref_nll_table=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.beta = beta
        self.ref_nll_table = ref_nll_table  # 1D tensor of shape [len(forget10)] on CPU/device
        self._micro_step = 0
        if self.retain_loss_type != "NLL":
            raise ValueError("MemorySafeNPO supports retain_loss_type='NLL' without a live ref_model.")
        if self.ref_nll_table is None:
            raise ValueError("ref_nll_table must be provided to MemorySafeNPO.")

    def compute_npo_forget_loss(self, model, forget_inputs):
        idx = forget_inputs["index"].to("cpu")
        lose_ref_loss = self.ref_nll_table[idx].to(model.device)
        clean_inputs = {
            "input_ids": forget_inputs["input_ids"],
            "attention_mask": forget_inputs["attention_mask"],
            "labels": forget_inputs["labels"],
        }
        lose_loss, outputs = compute_batch_nll(model, clean_inputs)
        lose_log_ratio = -(lose_loss - lose_ref_loss)
        # Official compute_dpo_loss(win_inputs=None, lose_inputs=forget_inputs, beta=beta)
        forget_loss = -2.0 / self.beta * F.logsigmoid(self.beta * (-lose_log_ratio)).mean()
        return forget_loss, outputs

    def training_step(self, model, inputs, num_items_in_batch=None):
        model.train()
        if hasattr(self.optimizer, "train") and callable(self.optimizer.train):
            self.optimizer.train()

        inputs = self._prepare_inputs(inputs)
        scale = float(self.args.gradient_accumulation_steps)

        # 1. Forget forward + backward
        with self.compute_loss_context_manager():
            f_loss_raw, f_out = self.compute_npo_forget_loss(model, inputs["forget"])
            f_loss = self.gamma * f_loss_raw / scale
        f_val = float(f_loss.detach().item())
        self.accelerator.backward(f_loss)
        del f_out, f_loss, f_loss_raw

        # 2. Retain forward + backward
        retain_inputs = {
            "input_ids": inputs["retain"]["input_ids"],
            "attention_mask": inputs["retain"]["attention_mask"],
            "labels": inputs["retain"]["labels"],
        }
        with self.compute_loss_context_manager():
            r_loss = self.alpha * self.compute_retain_loss(model=model, retain_inputs=retain_inputs) / scale
        r_val = float(r_loss.detach().item())
        self.accelerator.backward(r_loss)
        del r_loss, retain_inputs

        self._micro_step += 1
        if self._micro_step % self.args.gradient_accumulation_steps == 0:
            torch.cuda.empty_cache()

        return torch.tensor(f_val + r_val, device=self.args.device)


class MemorySafeCheckpointCallback(TrainerCallback):
    """Saves model.safetensors, config, tokenizer, and trainer_state at specified steps
    without disturbing optimizer/scheduler state or exhausting Windows paging file.
    """

    def __init__(self, save_steps_set, output_dir, tokenizer):
        self.save_steps_set = set(save_steps_set)
        self.output_dir = output_dir
        self.tokenizer = tokenizer

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if state.global_step not in self.save_steps_set:
            return
        ckpt_dir = os.path.join(self.output_dir, f"checkpoint-{state.global_step}")
        os.makedirs(ckpt_dir, exist_ok=True)
        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        cpu_sd = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
        save_file(cpu_sd, os.path.join(ckpt_dir, "model.safetensors"), metadata={"format": "pt"})
        del cpu_sd
        gc.collect()
        model.config.save_pretrained(ckpt_dir)
        if getattr(model, "generation_config", None) is not None:
            model.generation_config.save_pretrained(ckpt_dir)
        self.tokenizer.save_pretrained(ckpt_dir)
        state.save_to_json(os.path.join(ckpt_dir, "trainer_state.json"))
        print(f"[CKPT] Saved {ckpt_dir} at global_step={state.global_step}", flush=True)


class StabilityMonitorCallback(TrainerCallback):
    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return
        loss = logs.get("loss")
        grad_norm = logs.get("grad_norm")
        if loss is not None and (math.isnan(loss) or math.isinf(loss) or abs(loss) > 50.0):
            print(f"[ALERT] Abnormal loss={loss} at step={state.global_step}. Stopping!", flush=True)
            control.should_training_stop = True
        if grad_norm is not None and (math.isnan(grad_norm) or math.isinf(grad_norm) or grad_norm > 2000.0):
            print(f"[ALERT] Abnormal grad_norm={grad_norm} at step={state.global_step}. Stopping!", flush=True)
            control.should_training_stop = True
