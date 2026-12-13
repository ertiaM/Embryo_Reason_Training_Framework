"""Audit real SFT logits, backward scaling and distributed logs in an isolated run.

Launch with torchrun and the four-GPU teaching-forcing smoke YAML. This script
only replaces the Trainer inside this process; normal training is unaffected.
"""

import json
import os
from pathlib import Path

import torch
import torch.distributed as dist

from llamafactory.train.sft import workflow
from llamafactory.train.sft.trainer import CustomSeq2SeqTrainer
from llamafactory.train.tuner import run_exp


class AuditedTrainer(CustomSeq2SeqTrainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.audit_pending = []
        self.audit_steps = []
        assert self.finetuning_args.teaching_forcing
        assert not self.model_accepts_loss_kwargs and self.compute_loss_func is None

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        loss, outputs = super().compute_loss(model, inputs, return_outputs=True, num_items_in_batch=num_items_in_batch)
        logits = outputs.logits
        labels = inputs["labels"]
        assert labels.shape[0] == 1, "This audit uses one example per rank/microbatch."
        accumulation = self.current_gradient_accumulation_steps
        weight = self.finetuning_args.answer_weight
        positions = labels[0].ne(-100).nonzero().flatten()
        ids = labels[0, positions]
        assert torch.equal(inputs["input_ids"][0, positions], ids), "Inputs are not ground-truth teacher forcing."
        assert positions[0].item() > 1
        assert torch.equal(positions[1:] - positions[:-1], torch.ones_like(positions[1:])), "Noncontiguous target."
        target_text = self.processing_class.decode(ids.tolist(), skip_special_tokens=False)
        assert target_text.startswith("<think>")
        assert target_text.count("</think>") == 1 and target_text.count("</answer>") == 1
        closing_id = self.processing_class.encode("</think>", add_special_tokens=False)[0]
        boundary = ids.tolist().index(closing_id) + 1
        think_count, answer_count = boundary, len(ids) - boundary
        assert think_count > 1 and answer_count > 0

        # Independent reference: gather the causal predictor of each target and
        # evaluate logsumexp(z) - z[target], without CE, production masks or scatter.
        with torch.no_grad():
            nll_parts = []
            for offset in range(0, len(ids), 64):
                targets = ids[offset : offset + 64]
                z = logits[0, positions[offset : offset + 64] - 1].float()
                nll = torch.logsumexp(z, dim=-1) - z.gather(-1, targets[:, None]).squeeze(-1)
                nll_parts.append(nll.double())
            nll = torch.cat(nll_parts)
            think_ce = nll[:boundary].mean().item()
            answer_ce = nll[boundary:].mean().item()
            reference = think_ce + weight * answer_ce
            actual = loss.item()
            assert abs(actual - reference) < 3e-5, (actual, reference)

            # Analytic dL/dlogit at both sides of </think>, and at sequence ends.
            selected = sorted({0, boundary - 1, boundary, len(ids) - 1})
            grad_positions, grad_vocab, grad_reference = [], [], []
            for index in selected:
                prediction_position = positions[index].item() - 1
                target = ids[index].item()
                probs = logits[0, prediction_position].float().softmax(-1)
                competitor = probs.argmax().item()
                if competitor == target:
                    competitor = (target + 1) % probs.numel()
                coefficient = (1 / think_count if index < boundary else weight / answer_count) / accumulation
                for token in [target, competitor]:
                    grad_positions.append(prediction_position)
                    grad_vocab.append(token)
                    grad_reference.append(coefficient * (probs[token].item() - int(token == target)))
            # A prompt-only predictor and the final unused logit must have zero gradient.
            grad_positions.extend([positions[0].item() - 2, logits.shape[1] - 1])
            grad_vocab.extend([closing_id, closing_id])
            grad_reference.extend([0.0, 0.0])
            expected_grad = torch.tensor(grad_reference, device=logits.device, dtype=logits.dtype).float()

        record = {
            "rank": dist.get_rank(),
            "step": self.state.global_step + 1,
            "thinking_tokens": think_count,
            "answer_tokens": answer_count,
            "thinking_ce": think_ce,
            "answer_ce": answer_ce,
            "reference_loss": reference,
            "actual_loss": actual,
            "loss_abs_error": abs(actual - reference),
            "expected_backward_scale": 1 / accumulation,
        }

        def check_loss_scale(gradient):
            actual_scale = gradient.item()
            assert abs(actual_scale - 1 / accumulation) < 1e-6, actual_scale
            record["actual_backward_scale"] = actual_scale
            return gradient

        def check_logit_gradient(gradient):
            actual_grad = gradient[0, grad_positions, grad_vocab].float()
            # BF16 gradient rounding is expected; a missing/double GAS division
            # would differ by a factor of two and fail this tolerance.
            torch.testing.assert_close(actual_grad, expected_grad, rtol=0.015, atol=1e-6)
            record["max_sampled_gradient_abs_error"] = (actual_grad - expected_grad).abs().max().item()
            record["gradient_checked"] = True
            return gradient

        loss.register_hook(check_loss_scale)
        logits.register_hook(check_logit_gradient)
        self.audit_pending.append(record)
        return (loss, outputs) if return_outputs else loss

    def log(self, logs, start_time=None):
        if "loss" in logs:
            gathered = [None] * dist.get_world_size()
            dist.all_gather_object(gathered, self.audit_pending)
            records = [record for rank_records in gathered for record in rank_records]
            assert len(records) == dist.get_world_size() * self.current_gradient_accumulation_steps
            assert all(record.get("gradient_checked") for record in records)
            assert all("actual_backward_scale" in record for record in records)
            think_mean = sum(record["thinking_ce"] for record in records) / len(records)
            answer_mean = sum(record["answer_ce"] for record in records) / len(records)
            expected = think_mean + self.finetuning_args.answer_weight * answer_mean
            assert abs(logs["loss"] - expected) < 3e-5, (logs["loss"], expected)
            result = {
                "step": self.state.global_step,
                "thinking_ce": think_mean,
                "answer_ce": answer_mean,
                "answer_weight": self.finetuning_args.answer_weight,
                "reference_global_loss": expected,
                "trainer_logged_loss": logs["loss"],
                "logged_loss_abs_error": abs(logs["loss"] - expected),
                "samples": records,
            }
            previous_path = os.environ.get("AUDIT_PREVIOUS_STATE")
            if previous_path:
                previous = json.loads(Path(previous_path).read_text())
                previous_log = next(x for x in previous["log_history"] if x.get("step") == self.state.global_step)
                result["previous_run_loss"] = previous_log["loss"]
                result["previous_run_abs_difference"] = abs(previous_log["loss"] - logs["loss"])
            self.audit_steps.append(result)
            self.audit_pending.clear()
            if self.is_world_process_zero():
                output = Path(self.args.output_dir)
                output.mkdir(parents=True, exist_ok=True)
                (output / "loss_audit.json").write_text(json.dumps(self.audit_steps, indent=2) + "\n")
                print(
                    "LOSS_AUDIT_STEP_PASSED",
                    json.dumps({k: v for k, v in result.items() if k != "samples"}),
                    flush=True,
                )
        return super().log(logs, start_time)

    def save_model(self, *args, **kwargs):
        # This audit verifies losses; avoid writing another full 4B checkpoint.
        assert len(self.audit_steps) == 3 and not self.audit_pending
        if self.is_world_process_zero():
            print("LOSS_AUDIT_ALL_PASSED: 3 steps, 24 examples, 4 ranks, GAS=2", flush=True)


if __name__ == "__main__":
    workflow.CustomSeq2SeqTrainer = AuditedTrainer
    run_exp()
