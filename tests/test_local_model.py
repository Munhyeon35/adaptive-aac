from io import BytesIO
import json
import queue
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from aac.local_model import (LOCAL_INSTRUCTIONS, RANK_ANSWER_PREFIX, LocalModelProvider, RECOMMEND_PROMPT_VERSION, LocalMLXProvider, configured_local_provider,
                              from_prompt_id, local_messages, output_token_budget, parse_ids, parse_sentence,
                              prompt_id, recommend_prompt_version, sentence_enabled, sentence_messages)
from aac.prediction import recommend
from aac.sentences import generate_sentence
from aac.service import AacService
from aac.storage import Store
from aac.config import ROOT
from aac.sentences import validate_sentence
from aac.vocabulary import BY_ID, validate_ids
from scripts.local_dataset import merge_test_into_train, prepare_splits, prompt_key
from scripts.synthetic_data import development_records, synthetic_records
from scripts.train_local import adapter_tasks, measure, measure_sentences


class LocalModelTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)
        (self.path / "config.json").write_text("{}")
        self.provider = LocalModelProvider(self.path, backend="transformers")  # v1 still parses generated JSON
        self.addCleanup(self.provider.close)

    def test_valid_output_parsing_and_model_source(self):
        with patch.object(self.provider, "_generate", return_value='{"ids":["bread","rice"]}'):
            result = recommend(["eat"], provider=self.provider)
        self.assertEqual(result["source"], "local_llm")
        self.assertEqual(result["symbols"][0]["id"], "bread")
        self.assertEqual(parse_ids('```json\n{"ids":["bread"]}\n```', ["bread"]), ["bread"])

    def test_invalid_generation_uses_fallback(self):
        for response in ('{"ids":["alien"]}', '{"ids":["bread","bread"]}', 'null', 'not json', '{"ids":[]}'):
            with self.subTest(response=response), patch.object(self.provider, "_generate", return_value=response):
                self.assertEqual(recommend(["eat"], provider=self.provider)["source"], "fallback")

    def test_unselected_vocabulary_is_enforced(self):
        with patch.object(self.provider, "_generate", return_value='{"ids":["eat"]}'):
            self.assertEqual(recommend(["eat"], provider=self.provider)["source"], "fallback")

    def test_local_inference_does_not_require_cloud_opt_in(self):
        store = Store(self.path / "test.sqlite3")
        profile = store.create_profile("나")
        app = AacService(store, local_provider=self.provider)
        with patch.object(self.provider, "_generate", return_value='{"ids":["bread"]}'):
            result = app.recommend(profile["id"], ["eat"])
        self.assertEqual(result["source"], "local_llm")
        bootstrap = app.bootstrap()
        self.assertFalse(bootstrap["cloud_available"])
        self.assertTrue(bootstrap["local_model_available"])

    def test_sentence_stays_deterministic_with_prediction_only_model(self):
        with patch.object(self.provider, "sentence", side_effect=AssertionError("Do not use an untrained task")):
            sentence = generate_sentence(["eat", "bread", "not"], self.provider)
        self.assertEqual(sentence["sentence"], "먹고 싶어요. 빵. 싫어요 / 안 할래요.")
        self.assertEqual(sentence["source"], "local")

    def test_sentence_trained_model_writes_validated_sentences(self):
        provider = LocalMLXProvider(self.path, sentence=True)
        self.addCleanup(provider.close)
        with patch.object(provider, "_generate", return_value='{"sentence":"빵을 먹고 싶지 않아요."}') as generate:
            result = generate_sentence(["eat", "bread", "not"], provider, "meal")
        self.assertEqual((result["sentence"], result["source"]), ("빵을 먹고 싶지 않아요.", "local_llm"))
        messages = generate.call_args.args[0]
        self.assertEqual(messages, sentence_messages(["eat", "bread", "not"], "meal"))
        self.assertEqual(json.loads(messages[1]["content"])["selected"], ["먹고 싶어요", "빵", "싫어요 / 안 할래요"])
        for response in ('{"sentence":"피자 주세요."}', '{"ids":["bread"]}', "not json", '{"sentence":3}'):
            with self.subTest(response=response), patch.object(provider, "_generate", return_value=response):
                self.assertEqual(generate_sentence(["eat", "bread"], provider)["source"], "fallback")
        self.assertEqual(parse_sentence('```json\n{"sentence":"네."}\n```'), "네.")

    def test_separate_writer_retries_dropped_modifier_with_unchanged_context(self):
        (self.path / "adapters.safetensors").touch()
        provider = LocalMLXProvider(self.path, sentence=True, sentence_adapter_path=self.path)
        self.addCleanup(provider.close)
        selected = ["drink", "water", "more"]
        with patch.object(provider._writer, "_generate", side_effect=[
                '{"sentence":"물을 마시고 싶어요."}', '{"sentence":"물을 더 마시고 싶어요."}']) as run:
            result = generate_sentence(selected, provider, "meal")
        self.assertEqual(result["source"], "local_llm")
        self.assertEqual(result["sentence"], "물을 더 마시고 싶어요.")
        self.assertEqual(run.call_args_list[0].args[0], sentence_messages(selected, "meal"))
        self.assertEqual(run.call_args_list[1].args[0], sentence_messages(["water", "more", "drink"], "meal"))
        self.assertEqual(selected, ["drink", "water", "more"])
        with patch.object(provider._writer, "_generate", return_value='{"sentence":"물을 마시고 싶어요."}') as run:
            self.assertEqual(generate_sentence(selected, provider)["source"], "fallback")
            self.assertEqual(run.call_count, 2)

    def test_request_direction_and_unsupported_details(self):
        for symbols, draft in [(["help"], "도와주고 싶어요."), (["stop"], "그만 먹을래요."),
                               (["drink", "water"], "물 물 마시고 싶어요.")]:
            with self.assertRaises(ValueError):
                validate_sentence(draft, symbols)

    def test_manifest_tasks_enable_local_sentences(self):
        with patch.dict("os.environ", {"AAC_LOCAL_SENTENCE": ""}):
            self.assertFalse(sentence_enabled({}))  # Existing manifests are prediction-only.
            self.assertFalse(sentence_enabled({"tasks": ["recommend"]}))
            self.assertFalse(sentence_enabled({"tasks": "sentence"}))
            self.assertTrue(sentence_enabled({"tasks": ["recommend", "sentence"]}))
        with patch.dict("os.environ", {"AAC_LOCAL_SENTENCE": "1"}):
            self.assertTrue(sentence_enabled({}))
        with patch.dict("os.environ", {"AAC_LOCAL_SENTENCE": "0"}):
            self.assertFalse(sentence_enabled({"tasks": ["sentence"]}))

    def test_worker_timeout_kills_process_and_falls_back(self):
        class Process:
            stdin, stdout = BytesIO(), BytesIO()
            killed = False

            def poll(self):
                return None

            def kill(self):
                self.killed = True

            def wait(self):
                return 0

        process = Process()
        self.provider._process = process
        self.provider._responses = queue.Queue()
        self.provider.timeout = 0.01
        self.assertEqual(recommend(["eat"], provider=self.provider)["source"], "fallback")
        self.assertTrue(process.killed)
        self.assertIsNone(self.provider._process)

    def test_identical_requests_reuse_the_greedy_output_and_errors_are_not_cached(self):
        messages = [{"role": "user", "content": "a"}]
        with patch.object(self.provider, "_request", return_value='{"ids":["bread"]}') as request:
            self.assertEqual(self.provider._generate(messages, 96), '{"ids":["bread"]}')
            self.assertEqual(self.provider._generate(messages, 96), '{"ids":["bread"]}')
            self.assertEqual(request.call_count, 1)
            self.provider._generate([{"role": "user", "content": "b"}], 96)
            self.provider._generate(messages, 64)
            self.assertEqual(request.call_count, 3)
        with patch.object(self.provider, "_request", side_effect=TimeoutError("busy")) as request:
            for _ in range(2):
                with self.assertRaises(TimeoutError):
                    self.provider._generate([{"role": "user", "content": "c"}], 96)
            self.assertEqual(request.call_count, 2)

    def test_sentence_waits_for_a_running_recommendation_but_recommend_does_not(self):
        import threading
        self.provider._lock.acquire()
        threading.Timer(1.5, self.provider._lock.release).start()
        messages = [{"role": "user", "content": "busy"}]
        with self.assertRaises(TimeoutError):
            self.provider._request(messages, 96)  # recommend: 1 s, then the board fallback
        with patch.object(self.provider, "_start"), \
                patch("aac.local_model.SENTENCE_LOCK_WAIT", 5):
            self.provider._process = type("P", (), {"stdin": BytesIO(), "stdout": BytesIO(), "poll": lambda self: 0,
                                                    "wait": lambda self: 0})()
            self.provider._responses = queue.Queue()
            self.provider._responses.put(b'{"text": "{\\"sentence\\":\\"ok\\"}"}\n')
            self.assertEqual(self.provider._request(messages, 64, 5), '{"sentence":"ok"}')

    def test_response_cache_is_bounded(self):
        with patch("aac.local_model.RESPONSE_CACHE_SIZE", 2), \
                patch.object(self.provider, "_request", return_value="x") as request:
            for content in ("a", "b", "c", "a"):
                self.provider._generate([{"role": "user", "content": content}], 96)
            self.assertEqual(len(self.provider._cache), 2)
            self.assertEqual(request.call_count, 4)  # "a" was evicted by "c"

    def test_missing_weights_cannot_be_configured(self):
        with self.assertRaises(ValueError):
            LocalMLXProvider(self.path / "missing")
        with self.assertRaises(ValueError):
            LocalMLXProvider(self.path, self.path / "missing-adapter")
        with patch.dict("os.environ", {"AAC_LOCAL_MODEL": "off"}):
            self.assertIsNone(configured_local_provider())

    def test_mlx_ranks_full_or_short_ids_and_returns_vocabulary_ids(self):
        for version, alias in ((1, "mulberry:pork_chop"), (2, "pork_chop")):
            provider = LocalMLXProvider(self.path, recommend_prompt=version)
            self.addCleanup(provider.close)
            with self.subTest(version=version), patch.object(provider, "_request", return_value=[-2, -1]) as call:
                self.assertEqual(provider.recommend(["eat"], [], ["bread", "mulberry:pork_chop"], "meal", 1),
                                 ["mulberry:pork_chop"])
                payload = call.call_args.args[3]
                self.assertEqual(payload["rank"], ["bread", alias])
                self.assertEqual(payload["terminator"], '"')
                self.assertEqual(payload["answer_prefix"], RANK_ANSWER_PREFIX)

    def test_mlx_refresh_stays_in_pool_and_falls_back_on_worker_error(self):
        provider = LocalMLXProvider(self.path)
        self.addCleanup(provider.close)
        def tied_scores(messages, choices, prefix, end):
            return [-1.0] * len(choices)
        with patch.object(provider, "_rank", side_effect=tied_scores):
            seen = {"drink"}
            for _ in range(3):
                result = recommend(["drink"], excluded=seen - {"drink"}, provider=provider)
                ids = {s["id"] for s in result["symbols"]}
                self.assertEqual(result["source"], "local_llm")
                self.assertEqual(len(ids), 6)
                self.assertFalse(seen & ids)
                seen.update(ids)
        with patch.object(provider, "_rank", side_effect=TimeoutError):
            self.assertEqual(recommend(["drink"], provider=provider)["source"], "fallback")

    def test_transformers_v2_ranks_candidates_instead_of_generating(self):
        provider = LocalModelProvider(self.path, backend="transformers", recommend_prompt=2)
        self.addCleanup(provider.close)
        self.assertTrue(provider.ranks_candidates)
        self.assertFalse(LocalModelProvider(self.path, backend="transformers").ranks_candidates)
        candidates = ["rice", "bread", "mulberry:pork_chop", "more"]
        with patch.object(provider, "_request", return_value=[-2.0, -0.5, None, -1.0]) as request:
            self.assertEqual(provider.recommend(["eat"], [], candidates, "meal", 6), ["bread", "more", "rice"])
            self.assertEqual(provider.recommend(["eat"], [], candidates, "meal", 6), ["bread", "more", "rice"])
        payload = request.call_args.args[3]
        self.assertEqual(payload["rank"], ["rice", "bread", "pork_chop", "more"])
        self.assertEqual(payload["terminator"], '"')
        self.assertEqual(payload["answer_prefix"], RANK_ANSWER_PREFIX)
        self.assertEqual(request.call_count, 1)  # the same screen is answered from the cache
        with patch.object(provider, "_request", return_value=[None] * 4):
            with self.assertRaises(ValueError):
                provider.recommend(["eat"], [], candidates, "any", 6)

    def test_ranking_reply_is_validated(self):
        provider = LocalModelProvider(self.path, backend="transformers", recommend_prompt=2)
        self.addCleanup(provider.close)
        process = type("P", (), {"poll": lambda s: None, "stdin": BytesIO()})()
        for reply in (b'{"scores": [true, null]}\n', b'{"scores": [NaN, 0]}\n',
                      b'{"scores": [1.0]}\n', b'{"scores": ["x", null]}\n', b'{"text": "{}"}\n'):
            provider._process, provider._responses = process, queue.Queue()
            provider._responses.put(reply)
            with patch.object(provider, "_start"), patch.object(provider, "close"):
                with self.assertRaises(ValueError):
                    provider._request([], 0, 1, {"messages": [], "rank": ["a\"", "b\""], "answer_prefix": ""})
            provider._retry_at = 0
        provider._process = None

    def test_manual_adapter_uses_its_run_prompt_version(self):
        run = self.path / "run"
        (run / "adapter").mkdir(parents=True)
        env = {"AAC_LOCAL_MODEL": str(self.path), "AAC_LOCAL_ADAPTER": str(run / "adapter")}
        with patch.dict("os.environ", env), patch("aac.local_model.LocalModelProvider") as provider:
            configured_local_provider()
            self.assertEqual(provider.call_args.kwargs["recommend_prompt"], 1)
            (run / "model.json").write_text(json.dumps({"recommend_prompt": 2}), encoding="utf-8")
            configured_local_provider()
            self.assertEqual(provider.call_args.kwargs["recommend_prompt"], 2)

    def test_local_prompt_has_no_profile_name_or_free_text(self):
        messages = local_messages(["eat"], [{"symbols": ["eat", "rice"], "sentence": "PRIVATE", "name": "PRIVATE"}], ["bread"], "meal")
        self.assertNotIn("PRIVATE", json.dumps(messages))

    def test_prompt_limit_matches_request_and_trained_text_is_stable(self):
        self.assertIn("Choose 1 to 6 unique IDs", LOCAL_INSTRUCTIONS)
        self.assertEqual(local_messages([], [], ["eat"], "any")[0]["content"], LOCAL_INSTRUCTIONS)
        self.assertIn("Choose 1 to 16 unique IDs", local_messages([], [], ["eat"], "any", 16)[0]["content"])
        self.assertEqual(output_token_budget(6), 96)
        self.assertGreater(output_token_budget(16), 96)
        self.assertLessEqual(output_token_budget(1000), 256)


    def test_compact_prompt_maps_short_ids_back_and_old_format_is_unchanged(self):
        candidates = ["help", "mulberry:pork_chop", "mulberry:hungry", "hungry"]
        old = json.loads(local_messages(["eat"], [], candidates, "meal")[1]["content"])
        self.assertEqual(old["allowed"]["mulberry:pork_chop"], BY_ID["mulberry:pork_chop"]["label"])
        compact = json.loads(local_messages(["eat", "mulberry:pork_chop"], [{"symbols": ["mulberry:parents"]}],
                                            candidates, "meal", version=2)[1]["content"])
        # Short names only where they cannot collide with a core ID.
        self.assertEqual(compact["allowed"], sorted(["help", "pork_chop", "mulberry:hungry", "hungry"]))
        self.assertEqual(compact["selected"], ["eat", "pork_chop"])
        self.assertEqual(compact["history"], [["parents"]])
        self.assertNotIn(BY_ID["mulberry:pork_chop"]["label"], json.dumps(compact, ensure_ascii=False))
        self.assertEqual(parse_ids('{"ids":["pork_chop","mulberry:hungry"]}', candidates),
                         ["mulberry:pork_chop", "mulberry:hungry"])
        self.assertEqual(parse_ids('{"ids":["pork_chop"]}', compact["allowed"]), ["mulberry:pork_chop"])
        for bad in ('{"ids":["apple_pie"]}', '{"ids":["pork_chop","mulberry:pork_chop"]}', '{"ids":[1]}'):
            with self.assertRaises(ValueError):
                parse_ids(bad, candidates)
        with self.assertRaises(ValueError):
            local_messages([], [], ["eat"], "any", version=3)
        self.assertTrue(all(from_prompt_id(prompt_id(i)) == i for i in BY_ID))

    def test_manifest_records_the_trained_prompt_format(self):
        self.assertEqual(recommend_prompt_version({}), 1)  # Every adapter before format 2.
        self.assertEqual(recommend_prompt_version({"recommend_prompt": 2}), 2)
        with self.assertRaises(ValueError):
            recommend_prompt_version({"recommend_prompt": 9})
        with self.assertRaises(ValueError):
            LocalMLXProvider(self.path, recommend_prompt=3)


class TrainingDataTests(unittest.TestCase):
    def test_final_fit_adds_test_to_train_and_keeps_valid_out(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.json"
            source.write_text(json.dumps(synthetic_records()))
            prepare_splits(source, root / "data")
            read = lambda name: (root / f"data/{name}.jsonl").read_text(encoding="utf-8").splitlines()
            train, valid, test = read("train"), read("valid"), read("test")
            manifest = merge_test_into_train(root / "data")
            self.assertEqual(read("train"), train + test)
            self.assertEqual(read("valid"), valid)
            self.assertEqual(manifest["example_counts"]["train"], len(train) + len(test))
            self.assertIn("in-sample", manifest["final_fit"])
            self.assertFalse(set(read("valid")) & set(read("train")))

    def test_split_is_reproducible_valid_and_has_no_shared_prompts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.json"
            source.write_text(json.dumps(synthetic_records()))
            one = prepare_splits(source, root / "one")
            two = prepare_splits(source, root / "two")
            self.assertEqual(one["sha256"], two["sha256"])
            seen = set()
            for split in ("train", "valid", "test"):
                rows = [json.loads(line) for line in (root / f"one/{split}.jsonl").read_text(encoding="utf-8").splitlines()]
                self.assertGreater(len(rows), 0)
                for row in rows:
                    key = prompt_key(row)
                    self.assertNotIn(key, seen)
                    seen.add(key)
                    payload = json.loads(row["messages"][1]["content"])
                    ids = parse_ids(row["messages"][-1]["content"], payload["allowed"])
                    self.assertFalse(set(ids) & {from_prompt_id(i) for i in payload["selected"]})
                    self.assertLess(len(row["messages"][1]["content"]), 4000)
            self.assertEqual(one["recommend_prompt"], RECOMMEND_PROMPT_VERSION)

    def test_no_fake_evaluation_gain_from_rule_fallback(self):
        class Tokenizer:
            def apply_chat_template(self, *_args, **_kwargs):
                return "prompt"
        row = {"messages": local_messages(["eat"], [], ["bread"], "any") +
                           [{"role": "assistant", "content": '{"ids":["bread"]}'}]}
        result = measure(None, Tokenizer(), [row], lambda *_args, **_kwargs: "invalid", None)
        self.assertEqual(result["hit_at_6"], 0)
        self.assertEqual(result["valid_output_rate"], 0)

    def test_sentence_splits_are_synthetic_balanced_and_disjoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.json"
            source.write_text(json.dumps(synthetic_records()))
            sentences = ROOT / "data/sentences.synthetic.json"
            one = prepare_splits(source, root / "one", sentences_path=sentences)
            two = prepare_splits(source, root / "two", sentences_path=sentences)
            self.assertEqual(one["sha256"], two["sha256"])
            self.assertEqual(one["tasks"], ["recommend", "sentence"])
            counts = one["sentence_counts"]
            handwritten = sum(c["handwritten"] for c in counts.values())
            self.assertEqual(sorted(k for c in counts.values() for k in c), ["handwritten"] * 3)
            families, seen = {}, set()
            for split in ("train", "valid", "test"):
                rows = [json.loads(line) for line in (root / f"one/{split}.jsonl").read_text(encoding="utf-8").splitlines()]
                self.assertTrue(any(r.get("task") == "sentence" for r in rows), split)
                self.assertTrue(any(r.get("task", "recommend") == "recommend" for r in rows), split)
                for row in rows:
                    self.assertNotIn(prompt_key(row), seen)
                    seen.add(prompt_key(row))
                    if row.get("task") != "sentence":
                        continue
                    self.assertEqual(row["messages"][:-1], sentence_messages(row["symbols"], json.loads(
                        row["messages"][1]["content"])["context"]))
                    target = json.loads(row["messages"][-1]["content"])["sentence"]
                    self.assertEqual(validate_sentence(target, row["symbols"]), target)
                    family = tuple(sorted(json.loads(row["messages"][1]["content"])["selected"]))
                    self.assertEqual(families.setdefault(family, split), split)  # No reordering leaks.
            # Recommendation-only splits are unchanged when no sentence file is given.
            plain = prepare_splits(source, root / "plain")
            self.assertEqual(plain["tasks"], ["recommend"])
            self.assertEqual(plain["sha256"], prepare_splits(source, root / "plain2")["sha256"])

    def test_development_records_are_varied_synthetic_sequences(self):
        records = development_records()["records"]
        self.assertTrue(all(validate_ids(r["symbols"], allow_empty=False) for r in records))
        # Person first is followed by requests and actions, not only by other people.
        after_parents = {r["symbols"][1] for r in records if r["symbols"][0] == "mulberry:parents" and len(r["symbols"]) > 1}
        self.assertTrue({"help", "want", "eat", "play"} <= after_parents)
        handwritten = {tuple(r["symbols"]) for name in ("recommend", "sentences")
                       for r in json.loads((ROOT / f"data/{name}.synthetic.json").read_text(encoding="utf-8"))["records"]}
        templated = [r["symbols"] for r in records if tuple(r["symbols"]) not in handwritten]
        # Template more/not endings stay on core items only, so they no longer dominate the answers.
        self.assertFalse(any(len(t) == 3 and t[1].startswith("mulberry:") and t[2] in ("more", "not") for t in templated))
        with tempfile.TemporaryDirectory() as directory:
            unlabeled = Path(directory) / "personal.json"
            unlabeled.write_text(json.dumps({"kind": "user-export", "records": [{"symbols": ["eat"]}]}))
            with self.assertRaises(ValueError):
                development_records(recommend_path=unlabeled)

    def test_sentence_targets_must_be_labeled_synthetic(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, personal = root / "source.json", root / "personal.json"
            source.write_text(json.dumps(synthetic_records()))
            personal.write_text(json.dumps({"kind": "user-confirmed-aac-interactions",
                                            "records": [{"symbols": ["eat"], "sentence": "먹고 싶어요."}]}))
            with self.assertRaises(ValueError):
                prepare_splits(source, root / "out", sentences_path=personal)

    def test_sentence_metrics_use_the_serving_validator_and_gate_tasks(self):
        class Tokenizer:
            def apply_chat_template(self, *_args, **_kwargs):
                return "prompt"
        row = {"task": "sentence", "symbols": ["eat", "bread"],
               "messages": sentence_messages(["eat", "bread"]) +
                           [{"role": "assistant", "content": '{"sentence": "빵을 먹고 싶어요."}'}]}
        outputs = {'{"sentence":"빵을 먹고 싶어요."}': (1, 1, 1), '{"sentence":"빵 먹고 싶어요."}': (1, 1, 0),
                   '{"sentence":"피자 주세요."}': (1, 0, 0), "not json": (0, 0, 0)}
        for output, expected in outputs.items():
            with self.subTest(output=output):
                result = measure_sentences(None, Tokenizer(), [row], lambda *_a, **_k: output, None)
                self.assertEqual((result["valid_output_rate"], result["grounded_rate"], result["exact_match_rate"]),
                                 expected)
        self.assertIsNone(measure_sentences(None, Tokenizer(), [], None, None))
        self.assertEqual(adapter_tasks({"grounded_rate": 0.1}, {"grounded_rate": 0.8}), ["recommend", "sentence"])
        self.assertEqual(adapter_tasks({"grounded_rate": 0.1}, {"grounded_rate": 0.5}), ["recommend"])
        self.assertEqual(adapter_tasks({"grounded_rate": 0.9}, {"grounded_rate": 0.8}), ["recommend"])
        self.assertEqual(adapter_tasks(None, None), ["recommend"])


if __name__ == "__main__":
    unittest.main()
