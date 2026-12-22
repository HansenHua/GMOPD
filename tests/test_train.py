"""End-to-end smoke test with randomly initialized local Hugging Face checkpoints."""

import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from multi_opd.cli import main
from multi_opd.lora import Adapters


@unittest.skipUnless(importlib.util.find_spec("transformers"), "requires huggingface extra")
class TrainingTests(unittest.TestCase):
    def test_local_two_domain_training_and_export(self):
        from transformers import LlamaConfig, LlamaForCausalLM

        self.run_training(LlamaConfig, LlamaForCausalLM)

    def test_qwen3(self):
        import transformers

        if not hasattr(transformers, "Qwen3Config"):
            self.skipTest("Qwen3 requires Transformers >= 4.51")
        self.run_training(transformers.Qwen3Config, transformers.Qwen3ForCausalLM)

    def test_qwen3_moe(self):
        import transformers

        if not hasattr(transformers, "Qwen3MoeConfig"):
            self.skipTest("Qwen3 MoE requires Transformers >= 4.51")
        self.run_training(transformers.Qwen3MoeConfig, transformers.Qwen3MoeForCausalLM, moe=True)

    def run_training(self, config_class, model_class, moe=False):
        from safetensors.torch import load_file
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import PreTrainedTokenizerFast

        vocab = {"<pad>": 0, "<eos>": 1, "<unk>": 2, "a": 3, "b": 4, "c": 5}
        raw = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
        raw.pre_tokenizer = Whitespace()
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=raw, pad_token="<pad>", eos_token="<eos>", unk_token="<unk>"
        )
        tokenizer.chat_template = "{{ messages[0]['content'] }}{% if enable_thinking %} c{% endif %}"
        config = config_class(
            vocab_size=len(vocab),
            hidden_size=8,
            intermediate_size=12,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=4,
            num_hidden_layers=1,
            max_position_embeddings=32,
            bos_token_id=None,
            eos_token_id=1,
            pad_token_id=0,
            **({"num_experts": 3, "moe_intermediate_size": 12, "num_experts_per_tok": 2} if moe else {}),
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            torch.manual_seed(5)
            model = model_class(config)
            for name in ("base", "math", "code"):
                if name != "base":
                    with torch.no_grad():
                        model.lm_head.weight.normal_(std=0.2)
                model.save_pretrained(path / name)
                tokenizer.save_pretrained(path / name)
            data = path / "train.jsonl"
            data.write_text("".join(json.dumps({"prompt": x}) + "\n" for x in ("a", "a b", "b", "c")))
            domains = path / "domains.json"
            domains.write_text(
                json.dumps(
                    [{"name": d, "teacher": str(path / d), "data": str(data)} for d in ("math", "code")]
                )
            )
            out = path / "run"
            force_cpu = patch("torch.cuda.is_available", return_value=False)
            with contextlib.redirect_stdout(io.StringIO()), force_cpu:
                main(
                    [
                        "train",
                        "--student",
                        str(path / "base"),
                        "--domains",
                        str(domains),
                        "--output",
                        str(out),
                        "--steps",
                        "2",
                        "--rank",
                        "2",
                        "--micro-batch",
                        "2",
                        "--inner-prompts",
                        "2",
                        "--meta-prompts",
                        "2",
                        "--max-new-tokens",
                        "3",
                        "--lora-lr",
                        "0.01",
                    ]
                )
            logs = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
            self.assertEqual(len(logs), 2)
            self.assertEqual(set(logs[0]["domains"]), {"math", "code"})
            self.assertIn("adapted_kl", logs[-1])
            projections = 13 if moe else 7
            self.assertEqual(logs[0]["domains"]["math"]["inner_parameters"], projections * 2)
            trained = model_class.from_pretrained(out / "student").eval()
            original = model_class.from_pretrained(path / "base").eval()
            tokens = torch.tensor([[3, 4, 5]])
            with torch.no_grad():
                self.assertFalse(torch.equal(trained(tokens).logits, original(tokens).logits))
                Adapters(original, rank=2)
                weights = load_file(str(out / "adapter.safetensors"))
                self.assertEqual(len(weights), projections * 3)
                original.load_state_dict(weights, strict=False)
                torch.testing.assert_close(
                    trained(tokens).logits, original(tokens).logits, atol=1e-5, rtol=1e-4
                )
