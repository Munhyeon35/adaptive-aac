"""Small real-model integration check; no model download or GPU required."""

from io import StringIO
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


@unittest.skipUnless(os.environ.get("AAC_TEST_TORCH") == "1", "Set AAC_TEST_TORCH=1 with requirements-torch.txt installed")
class TorchIntegrationTests(unittest.TestCase):
    def test_qwen_cpu_training_saved_adapter_reload_and_worker(self):
        cache = tempfile.TemporaryDirectory()
        self.addCleanup(cache.cleanup)
        environment = patch.dict(os.environ, {"HF_HOME": cache.name, "HF_HUB_OFFLINE": "1"})
        environment.start()
        self.addCleanup(environment.stop)
        import torch
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import WhitespaceSplit
        from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM
        from aac.local_model import LocalModelProvider
        from aac.torch_model import PrefixCache, load_model, generate_text, rank_continuations
        from scripts.train_transformers import train_adapter

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base, adapter = root / "base", root / "adapter"
            tokens = {word: i for i, word in enumerate(("<unk>", "<eos>", "<pad>", "user", "assistant", "hello", "world"))}
            backend = Tokenizer(WordLevel(tokens, unk_token="<unk>"))
            backend.pre_tokenizer = WhitespaceSplit()
            tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>", eos_token="<eos>", pad_token="<pad>")
            tokenizer.chat_template = "{% for message in messages %}{{ message['role'] }} {{ message['content'] }} {% endfor %}{% if add_generation_prompt %}assistant {% else %}<eos>{% endif %}"
            tokenizer.save_pretrained(base)
            torch.manual_seed(42)
            config = Qwen2Config(vocab_size=len(tokens), hidden_size=16, intermediate_size=32,
                                 num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2,
                                 max_position_embeddings=128, bos_token_id=1, eos_token_id=1, pad_token_id=2)
            Qwen2ForCausalLM(config).save_pretrained(base, safe_serialization=True)
            original = (base / "model.safetensors").read_bytes()
            model, tokenizer = load_model(base, device="cpu")
            row = {"messages": [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "world"}]}
            log = StringIO()
            train_adapter(model, tokenizer, [row], [row], adapter, 2, "none", log)
            self.assertIn("validation loss=", log.getvalue())
            self.assertGreater((adapter / "adapter_model.safetensors").stat().st_size, 0)
            self.assertEqual(original, (base / "model.safetensors").read_bytes())
            restored, tokenizer = load_model(base, adapter, device="cpu")
            # Serving folds the adapter into the base weights: no PEFT wrapper, but changed weights.
            self.assertFalse(any("lora_" in name for name, _ in restored.named_modules()))
            plain, _ = load_model(base, device="cpu")
            self.assertTrue(any(not torch.equal(a, b) for a, b in zip(restored.state_dict().values(),
                                                                        plain.state_dict().values())))
            self.assertIsInstance(generate_text(restored, tokenizer, "user hello assistant", max_tokens=4), str)
            # Ranking matches scoring each full continuation on its own, with and without the prefix cache.
            prompt, continuations = "user hello assistant", ["world", "hello world", "world hello hello"]
            def direct(text):
                ids = tokenizer(prompt + " " + text, return_tensors="pt", add_special_tokens=False)["input_ids"]
                start = len(tokenizer(prompt, add_special_tokens=False)["input_ids"])
                with torch.inference_mode():
                    logp = torch.log_softmax(restored(input_ids=ids).logits[0].float(), -1)
                return sum(logp[j - 1, ids[0, j]].item() for j in range(start, ids.shape[1]))
            expected = [direct(c) for c in continuations]
            for cache in (None, PrefixCache()):
                scores = rank_continuations(restored, tokenizer, prompt, continuations, prefix_cache=cache, prefix="user")
                for score, value in zip(scores, expected):
                    self.assertAlmostEqual(score, value, places=3)
            self.assertEqual(rank_continuations(restored, tokenizer, prompt, continuations, top=1).count(None), 2)
            provider = LocalModelProvider(base, adapter, backend="transformers", device="cpu", timeout=60)
            try:
                self.assertIsInstance(provider._generate(row["messages"][:-1]), str)
                scores = provider._rank(row["messages"][:-1], ["world", "hello world"], "")
                self.assertEqual(len(scores), 2)
                self.assertTrue(all(isinstance(s, float) for s in scores))
            finally:
                provider.close()


if __name__ == "__main__":
    unittest.main()
