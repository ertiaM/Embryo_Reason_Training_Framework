"""CPU-only tests; no checkpoint downloads or video decoding required."""

import copy
import tempfile
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast, Seq2SeqTrainer

from llamafactory.hparams import FinetuningArguments, TrainingArguments
from llamafactory.train.sft.teaching_forcing import teaching_forcing_loss
from llamafactory.train.sft.trainer import CustomSeq2SeqTrainer


class TeachingForcingTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(1)
        self.labels = torch.tensor([[-100, -100, 3, 4, 5, 6, 7, 8], [-100, 3, 5, 6, 7, 8, -100, -100]])
        self.logits = torch.randn(2, 8, 10, requires_grad=True)

    def test_loss_and_gradient_match_separate_span_ce(self):
        for weight in [0.0, 0.5, 1.0, 3.0, 100.0]:
            with self.subTest(answer_weight=weight):
                actual = teaching_forcing_loss(self.logits, self.labels, 5, [7, 8], answer_weight=weight)
                reference = (
                    F.cross_entropy(self.logits[0, 1:4], self.labels[0, 2:5])
                    + weight * F.cross_entropy(self.logits[0, 4:7], self.labels[0, 5:8])
                    + F.cross_entropy(self.logits[1, 0:2], self.labels[1, 1:3])
                    + weight * F.cross_entropy(self.logits[1, 2:5], self.labels[1, 3:6])
                ) / 2
                torch.testing.assert_close(actual, reference)
                gradient = torch.autograd.grad(actual, self.logits, retain_graph=True)[0]
                torch.testing.assert_close(gradient, torch.autograd.grad(reference, self.logits)[0])
                assert gradient[0, 0].abs().sum().item() == 0
                assert gradient[1, 5:].abs().sum().item() == 0
                if weight == 0:
                    assert gradient[0, 4:7].abs().sum().item() == 0
                    assert gradient[0, 1:4].abs().sum().item() > 0

    def test_equal_example_weight_for_different_lengths(self):
        batch = teaching_forcing_loss(self.logits, self.labels, 5, [7, 8])
        separate = [teaching_forcing_loss(x[None], y[None], 5, [7, 8]) for x, y in zip(self.logits, self.labels)]
        torch.testing.assert_close(batch, torch.stack(separate).mean())

    def test_left_padding_and_prompt_markers_are_ignored(self):
        padded_logits = F.pad(self.logits, (0, 0, 3, 0))
        padded_labels = F.pad(self.labels, (3, 0), value=-100)
        torch.testing.assert_close(
            teaching_forcing_loss(padded_logits, padded_labels, 5, [7, 8]),
            teaching_forcing_loss(self.logits, self.labels, 5, [7, 8]),
        )

    def test_rejects_missing_duplicate_or_truncated_spans(self):
        for row in [[-100, 3, 4, 6, 7, 8], [-100, 3, 5, 5, 7, 8], [-100, 3, 5], [-100, 3, 5, 6, 7]]:
            with self.subTest(row=row), self.assertRaises(ValueError):
                teaching_forcing_loss(torch.zeros(1, len(row), 10), torch.tensor([row]), 5, [7, 8])

    def test_opt_in_and_conflicting_arguments(self):
        assert not FinetuningArguments().teaching_forcing
        assert FinetuningArguments(answer_weight=100).answer_weight == 100
        assert FinetuningArguments(teaching_forcing=True, answer_weight=100).answer_weight == 100
        for kwargs in [
            {"stage": "pt"},
            {"answer_weight": -1.0},
            {"answer_weight": float("nan")},
            {"answer_weight": float("inf")},
            {"use_dft_loss": True},
            {"use_eaft_loss": True},
            {"use_asft_loss": True},
        ]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                FinetuningArguments(teaching_forcing=True, **kwargs)

    def make_trainer(self, output_dir, enabled=True, batch_size=1, accumulation=1, answer_weight=1.0):
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=Tokenizer(
                WordLevel({"<pad>": 0, "<unk>": 1, "</think>": 5, "</answer>": 8}, unk_token="<unk>")
            ),
            pad_token="<pad>",
            unk_token="<unk>",
        )
        model = LlamaForCausalLM(
            LlamaConfig(
                vocab_size=10,
                hidden_size=16,
                intermediate_size=24,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=2,
                attention_dropout=0.0,
            )
        )
        args = TrainingArguments(
            output_dir=output_dir,
            use_cpu=True,
            report_to="none",
            disable_tqdm=True,
            per_device_train_batch_size=batch_size,
            gradient_accumulation_steps=accumulation,
            max_steps=1,
            save_strategy="no",
            learning_rate=0.1,
            optim="sgd",
            lr_scheduler_type="constant",
            max_grad_norm=0.0,
        )
        return CustomSeq2SeqTrainer(
            model=model,
            args=args,
            tokenizer=tokenizer,
            processor=None,
            finetuning_args=FinetuningArguments(
                teaching_forcing=enabled,
                answer_weight=answer_weight,
                disable_shuffling=True,
            ),
        )

    def batch(self):
        ids = self.labels.masked_fill(self.labels == -100, 0)
        # A prompt occurrence must not affect the supervised thinking boundary.
        ids[0, 0] = 5
        return {"input_ids": ids, "labels": self.labels.clone(), "attention_mask": ids.ne(0).long()}

    def test_trainer_preserves_gt_inputs_and_return_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            trainer = self.make_trainer(directory, answer_weight=3.0)
            inputs = self.batch()
            original = {key: value.clone() for key, value in inputs.items()}
            with patch.object(trainer.model, "forward", wraps=trainer.model.forward) as forward:
                loss, outputs = trainer.compute_loss(
                    trainer.model, inputs, return_outputs=True, num_items_in_batch=9999
                )
            assert forward.call_count == 1
            assert "labels" not in forward.call_args.kwargs
            torch.testing.assert_close(forward.call_args.kwargs["input_ids"], original["input_ids"])
            for key in inputs:
                torch.testing.assert_close(inputs[key], original[key])
            torch.testing.assert_close(
                loss, teaching_forcing_loss(outputs.logits, inputs["labels"], 5, [8], answer_weight=3.0)
            )
            assert not trainer.model_accepts_loss_kwargs
            assert trainer.compute_loss_func is None
            loss.backward()
            assert trainer.model.model.embed_tokens.weight.grad.abs().sum().item() > 0

    def test_disabled_uses_existing_loss_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            for weight in [1.0, 100.0]:
                trainer = self.make_trainer(directory, enabled=False, answer_weight=weight)
                inputs = self.batch()
                expected = Seq2SeqTrainer.compute_loss(trainer, trainer.model, copy.deepcopy(inputs))
                actual = trainer.compute_loss(trainer.model, copy.deepcopy(inputs))
                torch.testing.assert_close(actual, expected)

    def test_gradient_accumulation_matches_full_batch_update(self):
        with tempfile.TemporaryDirectory() as directory:
            full = self.make_trainer(directory, batch_size=2, answer_weight=3.0)
            accumulated = self.make_trainer(directory, accumulation=2, answer_weight=3.0)
            accumulated.model.load_state_dict(full.model.state_dict())
            batch = self.batch()
            dataset = [{key: value[i] for key, value in batch.items()} for i in range(2)]
            for trainer in [full, accumulated]:
                trainer.train_dataset = dataset
                trainer.train()
            for name, parameter in full.model.named_parameters():
                torch.testing.assert_close(
                    parameter, dict(accumulated.model.named_parameters())[name], atol=1e-6, rtol=1e-5
                )


if __name__ == "__main__":
    unittest.main()
