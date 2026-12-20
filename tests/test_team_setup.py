import hashlib
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch, Mock

import setup_team
from aac.context_rank import evidence
from aac.prediction import recommend
from aac.local_model import LocalMLXProvider, local_messages
from scripts.train_local import measure


class TeamTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "config.json").write_text("{}")
        self.model = LocalMLXProvider(self.root)
        self.addCleanup(self.model.close)

    def test_context_can_overcome_repeated_irrelevant_model_choice(self):
        def rank(messages, pool, opening, end):
            return [0 if i == "bathroom" else -100 for i in pool]
        with patch.object(self.model, "_rank", side_effect=rank):
            for selected, expected in (("drink", "water"), ("eat", "rice"), ("hurt", "head")):
                result = recommend([selected], provider=self.model)
                ids = [card["id"] for card in result["symbols"]]
                self.assertEqual(result["source"], "local_llm")
                self.assertIn(expected, ids)
                self.assertNotIn("bathroom", ids)
            history = [{"symbols": ["drink", "tea"]}] * 8
            result = recommend(["drink"], history=history, provider=self.model)
            self.assertEqual(result["symbols"][0]["id"], "tea")

    def test_earlier_intent_and_situation(self):
        def score(seq, item, situation="any"):
            return evidence(seq, [item], situation, {})[item]
        self.assertGreater(score(["cold", "want"], "blanket"), score(["want"], "blanket"))
        self.assertGreater(score(["drink"], "milk", "meal"), score(["drink"], "milk"))

    def test_measure_ranking_uses_full_ids_without_fallback(self):
        class Tokenizer:
            def apply_chat_template(self, *args, **kwargs):
                return "prompt"
        row = {"messages": local_messages(["eat"], [], ["mulberry:pork_chop"], "any", version=2) +
                           [{"role": "assistant", "content": '{"ids":["pork_chop"]}'}]}
        for scores, expected in (([-3.0], 1), ([None], 0)):
            result = measure(None, Tokenizer(), [row], None, None, rank=lambda *a, **kw: scores)
            self.assertEqual(result["hit_at_6"], expected)
            self.assertEqual(result["valid_output_rate"], expected)

    def test_download_checks_digest_before_cache(self):
        data = b"test archive"
        url = "https://example.org/team.zip"
        checksum = hashlib.sha256(data).hexdigest()
        with patch.object(setup_team, "ROOT", self.root), patch.object(setup_team, "urlopen") as request:
            with self.assertRaises(ValueError):
                setup_team.archive_for(url, None)
            request.assert_not_called()
            for payload in (b"damaged", data):
                response = BytesIO(payload)
                response.geturl = lambda: url
                request.return_value = response
                if payload != data:
                    with self.assertRaises(ValueError):
                        setup_team.archive_for(url, checksum)
                else:
                    self.assertEqual(setup_team.archive_for(url, checksum).read_bytes(), data)
            self.assertEqual(setup_team.archive_for(url, checksum).read_bytes(), data)
            self.assertEqual(request.call_count, 2)

    def test_learned_options_respect_strict_category_and_exclusions(self):
        def rank(messages, pool, opening, end):
            return [-1] * len(pool)
        with patch.object(self.model, "_rank", side_effect=rank):
            result = recommend(["go_home"], category="go_home", soft_category=True, provider=self.model)
            self.assertIn("mulberry:now", [s["id"] for s in result["symbols"]])
            result = recommend(["go_home"], category="go_home", provider=self.model)
            self.assertTrue(all("go_home" in s["categories"] for s in result["symbols"]))
            result = recommend(["go_home"], excluded=["mulberry:now"], provider=self.model)
            self.assertNotIn("mulberry:now", [s["id"] for s in result["symbols"]])

    def test_failed_worker_verification_preserves_active_model(self):
        from types import SimpleNamespace
        var = self.root / "var"
        var.mkdir()
        active = var / "active-model.json"
        active.write_text("original")

        def stage(flags, run_id):
            candidate = var / "local-runs" / run_id / "model.json"
            candidate.parent.mkdir(parents=True)
            candidate.write_text("{}")
            return 0

        args = SimpleNamespace(adapter=None, rebuild=False)
        with patch.object(setup_team, "ROOT", self.root), patch.object(setup_team, "recipe", return_value={}), \
                patch.object(setup_team.setup_local, "main", side_effect=stage), \
                patch.object(setup_team.subprocess, "run", return_value=Mock(returncode=0)), \
                patch.object(setup_team, "verify", side_effect=RuntimeError("worker failed")):
            with self.assertRaisesRegex(RuntimeError, "worker failed"):
                setup_team.setup(args)
        self.assertEqual(active.read_text(), "original")
        self.assertFalse((var / "team-setup.json").exists())

    def test_shared_adapter_rejects_repeated_board_before_activation(self):
        from scripts.shared_adapter import validate_installed
        provider = Mock(supports_sentence=False)
        response = {"source": "local_llm", "symbols": [{"id": str(i)} for i in range(6)]}
        config = {"backend": "transformers", "model_path": "base", "adapter_path": "adapter"}
        with patch("scripts.verify_team.LocalModelProvider", return_value=provider), \
                patch("scripts.verify_team.recommend", return_value=response) as recommend_board:
            with self.assertRaises(RuntimeError):
                validate_installed(config)
        self.assertEqual(recommend_board.call_count, 2)
        provider.close.assert_called_once()

    def test_verified_cache_skips_training_but_rechecks_worker(self):
        from types import SimpleNamespace
        import json
        var = self.root / "var"
        var.mkdir()
        active = var / "active-model.json"
        active.write_text("{}")
        cache = {"recipe": {}, "active": setup_team.digest(active)}
        (var / "team-setup.json").write_text(json.dumps(cache))
        args = SimpleNamespace(adapter=None, rebuild=False)
        python = Path(setup_team.sys.executable)
        with patch.object(setup_team, "ROOT", self.root), patch.object(setup_team, "recipe", return_value={}), \
                patch.object(setup_team, "environment_python", return_value=python), \
                patch.object(setup_team.setup_local, "main") as train, patch.object(setup_team, "verify") as verify:
            setup_team.setup(args)
        train.assert_not_called()
        verify.assert_called_once_with(python, active)
