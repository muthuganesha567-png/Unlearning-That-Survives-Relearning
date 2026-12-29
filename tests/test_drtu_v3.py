import json
import math
import os
import sys
import tempfile
from collections import Counter

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import TrainingArguments

V3_ROOT = r"d:\AI_Unlearning_Project\experiments\tofu_DRTU_v3"
STAGE7B_DIR = os.path.join(V3_ROOT, "stage7b_validation")
os.makedirs(STAGE7B_DIR, exist_ok=True)
sys.path.insert(0, V3_ROOT)

from drtu_v3_trainer import DRTUv3JsonlLoggerCallback, MemorySafeDRTUv3
from drtu_v3_utils import (
    compute_npo_token_mean_loss,
    compute_retain_nll_loss,
    compute_token_mean_nll_per_sample,
)


class TinyCausalLM(nn.Module):
    """Minimal synthetic causal LM without a .device attribute to test device handling & training."""

    def __init__(self, vocab_size=32, hidden_size=32, num_layers=16):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.layers = nn.ModuleList([nn.Linear(hidden_size, hidden_size) for _ in range(num_layers)])
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def forward(self, input_ids, attention_mask=None, output_hidden_states=False, use_cache=False):
        h = self.embed_tokens(input_ids)
        hs = [h]
        for layer in self.layers:
            h = h + torch.tanh(layer(h)) * 0.2
            hs.append(h)
        logits = self.lm_head(h)

        class Out:
            pass

        o = Out()
        o.logits = logits
        if output_hidden_states:
            o.hidden_states = tuple(hs)
        return o

    def generate_greedy(self, prompt_ids, max_new_tokens=10):
        cur = prompt_ids.clone()
        for _ in range(max_new_tokens):
            logits = self.forward(cur).logits[:, -1, :]
            nxt = torch.argmax(logits, dim=-1, keepdim=True)
            cur = torch.cat([cur, nxt], dim=1)
        return cur


class FakeTheta0Cpu:
    def __init__(self, model):
        self.state = {n: p.detach().float().cpu().clone() for n, p in model.named_parameters()}

    def iter_shard_slices(self, names):
        for n in names:
            yield n, self.state[n]


class PairedDictDataset(torch.utils.data.Dataset):
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def identity_collator(features):
    return {
        "forget": {
            "index": torch.tensor([f["forget"]["index"] for f in features], dtype=torch.long),
            "input_ids": torch.stack([f["forget"]["input_ids"] for f in features]),
            "attention_mask": torch.stack([f["forget"]["attention_mask"] for f in features]),
            "labels": torch.stack([f["forget"]["labels"] for f in features]),
        },
        "retain": {
            "index": torch.tensor([f["retain"]["index"] for f in features], dtype=torch.long),
            "input_ids": torch.stack([f["retain"]["input_ids"] for f in features]),
            "attention_mask": torch.stack([f["retain"]["attention_mask"] for f in features]),
            "labels": torch.stack([f["retain"]["labels"] for f in features]),
        },
    }


def run_unit_tests():
    torch.manual_seed(42)
    results = {}

    # 1. Retain NLL analytical gradient: dL/dz = (P - onehot(y)) / |M_r| on valid tokens, 0 on -100
    logits = torch.randn(1, 6, 16, dtype=torch.float64, requires_grad=True)
    labels = torch.tensor([[-100, -100, 3, 7, 11, -100]], dtype=torch.long)
    loss_r = compute_retain_nll_loss(logits, labels)
    loss_r.backward()

    # Valid shifted positions: shift_labels = [-100, 3, 7, 11, -100] -> indices 1, 2, 3 in logits[0]
    probs = F.softmax(logits.detach()[0], dim=-1)
    expected_grad = torch.zeros_like(logits)
    valid_cnt = 3.0
    for pos, tgt in [(1, 3), (2, 7), (3, 11)]:
        oh = F.one_hot(torch.tensor(tgt), num_classes=16).double()
        expected_grad[0, pos] = (probs[pos] - oh) / valid_cnt

    max_grad_err = float((logits.grad - expected_grad).abs().max().item())
    ignored_grad_norm = float(logits.grad[0, [0, 4, 5]].abs().max().item())
    results["retain_nll_analytical_grad"] = {
        "max_abs_err": max_grad_err,
        "ignored_token_max_grad": ignored_grad_norm,
        "passed": max_grad_err < 1e-6 and ignored_grad_norm == 0.0,
    }

    # 2. Retain NLL direction: increasing target logit decreases retain NLL
    logits2 = torch.zeros(1, 4, 16, dtype=torch.float32)
    labels2 = torch.tensor([[-100, 2, 5, 8]])
    l_before = float(compute_retain_nll_loss(logits2, labels2).item())
    logits2[0, 0, 2] += 3.0
    logits2[0, 1, 5] += 3.0
    logits2[0, 2, 8] += 3.0
    l_after = float(compute_retain_nll_loss(logits2, labels2).item())
    results["retain_nll_direction"] = {
        "loss_before": l_before,
        "loss_after_higher_target_prob": l_after,
        "passed": l_after < l_before,
    }

    # 3. Forgetting loss direction: dL_f / dn < 0
    n = torch.tensor([1.0], requires_grad=True)
    n_ref = torch.tensor([0.5])
    lf = compute_npo_token_mean_loss(n, n_ref, beta=0.25)
    lf.backward()
    results["forgetting_loss_direction"] = {
        "dLf_dn": float(n.grad.item()),
        "passed": float(n.grad.item()) < 0.0 and math.isfinite(float(lf.item())),
    }

    # 4. Weight regularization gradient & accumulation scaling & clipping & device handling
    m = TinyCausalLM(vocab_size=16, hidden_size=16, num_layers=16)
    theta0 = FakeTheta0Cpu(m)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(0.01)

    ref_nll = torch.zeros(4, dtype=torch.float32)
    ref_repr = torch.randn(4, 4, 16, dtype=torch.float32)
    items = []
    for i in range(4):
        items.append({
            "forget": {
                "index": i,
                "input_ids": torch.randint(0, 16, (8,)),
                "attention_mask": torch.ones(8, dtype=torch.long),
                "labels": torch.tensor([-100, -100, 1, 2, 3, 4, 5, 6], dtype=torch.long),
            },
            "retain": {
                "index": i,
                "input_ids": torch.randint(0, 16, (8,)),
                "attention_mask": torch.ones(8, dtype=torch.long),
                "labels": torch.tensor([-100, -100, 2, 4, 6, 8, 10, 12], dtype=torch.long),
            },
        })
    ds = PairedDictDataset(items)
    with tempfile.TemporaryDirectory() as tmpdir:
        args = TrainingArguments(
            output_dir=tmpdir,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=2,
            learning_rate=1e-3,
            max_steps=2,
            logging_steps=1,
            save_strategy="no",
            report_to="none",
            remove_unused_columns=False,
            use_cpu=True,
        )
        jsonl_p = os.path.join(tmpdir, "steps.jsonl")
        trainer = MemorySafeDRTUv3(
            theta0_cpu=theta0,
            ref_repr_table=ref_repr,
            ref_nll_table=ref_nll,
            beta=0.25,
            lambda_weight=1000.0,
            lambda_representation=0.37,
            lambda_output=1.0,
            metrics_jsonl_path=jsonl_p,
            model=m,
            args=args,
            train_dataset=ds,
            data_collator=identity_collator,
            callbacks=[],
        )
        # Test device lookup on TinyCausalLM (which has no .device attribute)
        dev = trainer._get_model_device(m)
        # Test weight reg gradient calculation
        w_stats = trainer._apply_and_measure_weight_reg(apply_grad=True)
        expected_w_norm = (1000.0 / float(trainer.num_trainable_params)) * math.sqrt(w_stats["raw_l2_sq"])
        w_err = abs(w_stats["weight_grad_norm"] - expected_w_norm)
        results["weight_reg_and_device_lookup"] = {
            "device_found": str(dev),
            "weight_grad_norm_err": w_err,
            "passed": str(dev) == "cpu" and w_err < 1e-10,
        }

        # Reference immutability check before/after training
        ref_nll_before = ref_nll.clone()
        ref_repr_before = ref_repr.clone()
        cb = DRTUv3JsonlLoggerCallback(trainer)
        trainer.add_callback(cb)
        m.zero_grad()
        trainer.train()

        with open(jsonl_p, "r", encoding="utf-8") as f:
            step_lines = [json.loads(line) for line in f if line.strip()]

        results["reference_immutability_and_accum"] = {
            "ref_nll_unchanged": bool(torch.equal(ref_nll, ref_nll_before)),
            "ref_repr_unchanged": bool(torch.equal(ref_repr, ref_repr_before)),
            "steps_logged": len(step_lines),
            "all_finite": all(
                math.isfinite(r["total_loss"]) and math.isfinite(r["retain_nll"])
                for r in step_lines
            ),
            "passed": (
                torch.equal(ref_nll, ref_nll_before)
                and torch.equal(ref_repr, ref_repr_before)
                and len(step_lines) == 2
            ),
        }

    return results


def run_synthetic_validation():
    torch.manual_seed(42)
    vocab_size = 24
    # Pretrain a TinyCausalLM on distinct forget & retain sequences so it generates normally before unlearning
    base_model = TinyCausalLM(vocab_size=vocab_size, hidden_size=32, num_layers=16)
    opt = torch.optim.AdamW(base_model.parameters(), lr=5e-3)

    forget_seq = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=torch.long)
    retain_seq = torch.tensor([[1, 9, 10, 11, 12, 13, 14, 15]], dtype=torch.long)
    for _ in range(120):
        opt.zero_grad()
        lf = compute_retain_nll_loss(base_model(forget_seq).logits, forget_seq)
        lr_ = compute_retain_nll_loss(base_model(retain_seq).logits, retain_seq)
        (lf + lr_).backward()
        opt.step()

    with torch.no_grad():
        pre_forget_gen = base_model.generate_greedy(forget_seq[:, :2], max_new_tokens=6)[0, 2:].tolist()
        pre_retain_gen = base_model.generate_greedy(retain_seq[:, :2], max_new_tokens=6)[0, 2:].tolist()
        ref_nll = torch.tensor([float(compute_token_mean_nll_per_sample(base_model(forget_seq).logits, forget_seq).item())])
        out_r0 = base_model(retain_seq, output_hidden_states=True)
        r_mask0 = torch.tensor([[0, 0, 1, 1, 1, 1, 1, 1]], dtype=torch.long)
        from drtu_v3_utils import masked_mean_pool_layers
        ref_repr = masked_mean_pool_layers(out_r0.hidden_states, r_mask0, [13, 14, 15, 16]).detach()

    # Run 15 steps of DRTU v3 (lambda_output=1.0) vs Forget-Only (lambda_output=0.0)
    def run_variant(lambda_o):
        m = TinyCausalLM(vocab_size=vocab_size, hidden_size=32, num_layers=16)
        m.load_state_dict(base_model.state_dict())
        theta0 = FakeTheta0Cpu(m)
        items = [{
            "forget": {
                "index": 0,
                "input_ids": forget_seq[0],
                "attention_mask": torch.ones_like(forget_seq[0]),
                "labels": torch.tensor([-100, -100, 3, 4, 5, 6, 7, 8], dtype=torch.long),
            },
            "retain": {
                "index": 0,
                "input_ids": retain_seq[0],
                "attention_mask": torch.ones_like(retain_seq[0]),
                "labels": torch.tensor([-100, -100, 10, 11, 12, 13, 14, 15], dtype=torch.long),
            },
        } for _ in range(16)]
        ds = PairedDictDataset(items)
        with tempfile.TemporaryDirectory() as tmpdir:
            args = TrainingArguments(
                output_dir=tmpdir,
                per_device_train_batch_size=1,
                gradient_accumulation_steps=1,
                learning_rate=3e-3,
                max_steps=15,
                max_grad_norm=1.0,
                logging_steps=1,
                save_strategy="no",
                report_to="none",
                remove_unused_columns=False,
                use_cpu=True,
            )
            jsonl_p = os.path.join(tmpdir, "syn.jsonl")
            trainer = MemorySafeDRTUv3(
                theta0_cpu=theta0,
                ref_repr_table=ref_repr,
                ref_nll_table=ref_nll,
                beta=0.25,
                lambda_weight=100.0,
                lambda_representation=0.37,
                lambda_output=lambda_o,
                metrics_jsonl_path=jsonl_p,
                model=m,
                args=args,
                train_dataset=ds,
                data_collator=identity_collator,
            )
            trainer.add_callback(DRTUv3JsonlLoggerCallback(trainer))
            trainer.train()

            # Save & reload check
            ckpt_p = os.path.join(tmpdir, "ckpt.pt")
            torch.save(m.state_dict(), ckpt_p)
            m2 = TinyCausalLM(vocab_size=vocab_size, hidden_size=32, num_layers=16)
            m2.load_state_dict(torch.load(ckpt_p, weights_only=True))

            with torch.no_grad():
                f_gen = m2.generate_greedy(forget_seq[:, :2], max_new_tokens=6)[0, 2:].tolist()
                r_gen = m2.generate_greedy(retain_seq[:, :2], max_new_tokens=6)[0, 2:].tolist()
                f_nll_end = float(compute_retain_nll_loss(m2(forget_seq).logits, forget_seq).item())
                r_nll_end = float(compute_retain_nll_loss(m2(retain_seq).logits, retain_seq).item())
                nan_cnt = sum(torch.isnan(p).sum().item() for p in m2.parameters())
                inf_cnt = sum(torch.isinf(p).sum().item() for p in m2.parameters())

            top_r_cnt = Counter(r_gen).most_common(1)[0][1]
            return {
                "forget_gen_after": f_gen,
                "retain_gen_after": r_gen,
                "retain_exact_match": r_gen == pre_retain_gen,
                "retain_single_token_collapse": top_r_cnt >= 5,
                "forget_nll_end": f_nll_end,
                "retain_nll_end": r_nll_end,
                "nan_cnt": int(nan_cnt),
                "inf_cnt": int(inf_cnt),
            }

    v3_res = run_variant(lambda_o=1.0)
    v2_res = run_variant(lambda_o=0.0)
    return {
        "pre_forget_gen": pre_forget_gen,
        "pre_retain_gen": pre_retain_gen,
        "drtu_v3_lambda_o_1": v3_res,
        "forget_plus_v2_regs_lambda_o_0": v2_res,
        "passed": (
            v3_res["retain_exact_match"]
            and not v3_res["retain_single_token_collapse"]
            and v3_res["forget_nll_end"] > float(ref_nll.item())
            and v3_res["nan_cnt"] == 0
            and v3_res["inf_cnt"] == 0
        ),
    }


def main():
    unit = run_unit_tests()
    syn = run_synthetic_validation()
    all_passed = all(v["passed"] for v in unit.values()) and syn["passed"]
    out = {"unit_tests": unit, "synthetic_validation": syn, "all_passed": all_passed}
    out_path = os.path.join(STAGE7B_DIR, "drtu_v3_test_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))
    assert all_passed, "One or more DRTU v3 tests failed!"


if __name__ == "__main__":
    main()
