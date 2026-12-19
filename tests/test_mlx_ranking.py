"""Offline MLX scoring against an independent, uncached Qwen forward pass."""

from importlib.util import find_spec
import unittest

from aac.runtime import ranking_inputs


class RankingProtocolTests(unittest.TestCase):
    def test_reject_invalid_worker_inputs(self):
        for payload in ({"rank": []}, {"rank": ["x"] * 257}, {"rank": [1]},
                        {"rank": ["x"], "terminator": ""}, {"rank": ["x"], "answer_prefix": 1}):
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                ranking_inputs(payload)


@unittest.skipUnless(find_spec("mlx_lm"), "Requires requirements-local.txt on Apple Silicon")
class MLXRankingTests(unittest.TestCase):
    def test_batched_scores_match_individual_sequences(self):
        import mlx.core as mx
        from mlx_lm.models.qwen2 import Model, ModelArgs
        from aac.mlx_ranking import rank_continuations

        class Tokenizer:
            def encode(self, text, add_special_tokens=False):
                return {"prompt": [1, 2, 3], "go": [4], "go_home": [4, 5],
                        "eat": [6], "long": [1] * 33, "": []}[text]

            def get_vocab(self):
                return {'"': 7, '",': 8, '"]}': 9, 'go': 4}

        mx.random.seed(42)
        model = Model(ModelArgs(model_type="qwen2", hidden_size=32, num_hidden_layers=2,
                                intermediate_size=64, num_attention_heads=2, num_key_value_heads=1,
                                rms_norm_eps=1e-6, vocab_size=16))
        model.eval()
        tokenizer = Tokenizer()
        choices = ["go", "go_home", "eat"]
        for end in (None, '"'):
            actual = rank_continuations(model, tokenizer, "prompt", choices, terminator=end)
            for name, score in zip(choices, actual):
                ids = tokenizer.encode(name)
                logits = model(mx.array([tokenizer.encode("prompt") + ids]))[0, 2:]
                logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
                expected = sum(logp[j, token].item() for j, token in enumerate(ids))
                if end:
                    expected += mx.logsumexp(logp[-1, 7:10]).item()
                self.assertAlmostEqual(score, expected, delta=0.001)
        scores = rank_continuations(model, tokenizer, "prompt", choices, top=1)
        self.assertEqual(scores.count(None), 2)
        for bad in ([], [""], ["long"]):
            with self.assertRaises(ValueError):
                rank_continuations(model, tokenizer, "prompt", bad)
