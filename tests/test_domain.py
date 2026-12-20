from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import tempfile
import unittest

from aac.llm import OpenAIProvider
from aac.prediction import model_candidates, recommend, score_symbols, usage_profile
from aac.sentences import generate_sentence, sentence_options, validate_sentence
from aac.storage import Store
from aac.vocabulary import BY_ID, CATEGORY_IDS, VOCABULARY, validate_ids
from scripts.evaluate import evaluate
from scripts.prepare_training import examples


class FakeProvider:
    def __init__(self, result=None, error=None):
        self.result, self.error = result, error

    def recommend(self, *_args):
        if self.error:
            raise self.error
        return self.result

    def sentence(self, *_args):
        return self.result


class PredictionTests(unittest.TestCase):
    def test_context_does_not_hide_starting_actions(self):
        for context in ("any", "meal", "home", "school"):
            self.assertIn("eat", [s["id"] for s in recommend([], context=context)["symbols"]])

    def test_fallback_has_no_semantic_rules_and_keeps_board_order(self):
        # Without history or a model, the fallback is the fixed board order for every selection
        # and context: no hand-written tag or context boosts decide what is shown.
        board = [s["id"] for s in VOCABULARY]
        for selected in ([], ["eat"], ["hurt", "head"]):
            for context in ("any", "meal"):
                shown = [s["id"] for s in recommend(selected, context=context)["symbols"]]
                self.assertEqual(shown, [i for i in board if i not in selected][:len(shown)])
        self.assertEqual(set(score_symbols(["eat"]).values()), {0.0})

    def test_sparse_boards_keep_priority_and_ask_model_for_every_new_card(self):
        class Ranking:
            source = "local_llm"

            def recommend(self, selected, history, candidates, context, limit):
                calls.append(list(candidates))
                return candidates[::-1][:limit]

        for category in CATEGORY_IDS:
            excluded = set()
            for page in range(16):
                calls = []
                priority = model_candidates([], category=category, excluded=excluded)
                result = recommend([], category=category, excluded=excluded, provider=Ranking())
                ids = [card["id"] for card in result["symbols"]]
                with self.subTest(category=category, page=page):
                    self.assertEqual(result["source"], "local_llm")
                    self.assertTrue(0 < len(ids) <= 6)
                    self.assertEqual(len(ids), len({BY_ID[i]["label"] for i in ids}))
                    self.assertTrue(all(len(pool) <= 80 for pool in calls))
                    self.assertTrue(all(category in BY_ID[i]["categories"] and i not in excluded
                                        for pool in calls for i in pool))
                    expected = []
                    for pool in calls:
                        expected.extend(pool[::-1][:6 - len(expected)])
                    self.assertEqual(ids, expected)
                    if priority:
                        self.assertEqual(calls[0], priority)
                    if len(priority) >= 6:
                        self.assertEqual(len(calls), 1)
                excluded.update(ids)
                if not result["remaining"]:
                    break

    def test_last_page_only_returns_unseen_symbols(self):
        remaining = ["mulberry:acorn", "mulberry:above"]
        result = recommend([], category="other", excluded=set(BY_ID) - set(remaining),
                           provider=FakeProvider(remaining))
        self.assertEqual(result["source"], "llm")
        self.assertEqual([s["id"] for s in result["symbols"]], remaining)
        self.assertEqual(result["remaining"], 0)

    def test_refresh_excludes_previous_choices_without_changing_context(self):
        selected = ["eat"]
        first = [s["id"] for s in recommend(selected)["symbols"]]
        second = [s["id"] for s in recommend(selected, excluded=first)["symbols"]]
        self.assertFalse(set(first) & set(second))
        self.assertEqual(selected, ["eat"])

    def test_history_personalizes_next_choice(self):
        history = [{"symbols": ["eat", "egg"]}] * 10
        self.assertEqual(recommend(["eat"], history)["symbols"][0]["id"], "egg")

    def test_all_recommendations_restricted_unique_and_unselected(self):
        for selected in ([], ["go"], ["eat", "bread"], ["hurt", "head"]):
            symbols = [s["id"] for s in recommend(selected)["symbols"]]
            self.assertEqual(len(symbols), len(set(symbols)))
            self.assertFalse(set(symbols) & set(selected))
            self.assertTrue(set(symbols) <= BY_ID.keys())

    def test_invalid_model_results_fall_back(self):
        for output in (["alien"], ["bread", "bread"], [], ["eat"], "bread", [None], list(BY_ID)[:10]):
            with self.subTest(output=output):
                result = recommend(["eat"], provider=FakeProvider(output))
                self.assertEqual(result["source"], "fallback")
                self.assertEqual(result["symbols"], recommend(["eat"])["symbols"])

    def test_model_timeout_and_malformed_result_fall_back(self):
        for error in (TimeoutError(), OSError(), ValueError(), KeyError()):
            self.assertEqual(recommend(["drink"], provider=FakeProvider(error=error))["source"], "fallback")

    def test_valid_model_order_is_honored_and_filled(self):
        result = recommend(["eat"], provider=FakeProvider(["egg", "soup"]))
        self.assertEqual(result["source"], "llm")
        self.assertEqual([s["id"] for s in result["symbols"]][:2], ["egg", "soup"])
        self.assertEqual(len(result["symbols"]), 6)

    def test_personal_transition_reaches_first_screen(self):
        top = lambda history: [s["id"] for s in recommend(["eat"], history)["symbols"]]
        self.assertNotIn("mulberry:acorn", top([]))
        self.assertEqual(top([{"symbols": ["eat", "mulberry:acorn"]}])[0], "mulberry:acorn")
        self.assertEqual(top([{"symbols": ["eat", "egg"]}] * 2 + [{"symbols": ["eat", "soup"]}])[:2], ["egg", "soup"])

    def test_frequent_symbol_does_not_flood_unrelated_screen(self):
        history = [{"symbols": ["eat", "rice"]}] * 100
        drinks = [s["id"] for s in recommend(["drink"], history)["symbols"]]
        self.assertNotIn("rice", drinks[:4])
        self.assertEqual(recommend(["eat"], history)["symbols"][0]["id"], "rice")

    def test_recent_use_outweighs_old_use(self):
        recent = datetime.now(timezone.utc).isoformat()
        old = (datetime.now(timezone.utc) - timedelta(days=180)).isoformat()
        history = ([{"symbols": ["eat", "egg"], "created_at": recent}] * 3
                   + [{"symbols": ["eat", "soup"], "created_at": old}] * 6)
        ranked = [s["id"] for s in recommend(["eat"], history)["symbols"]]
        self.assertLess(ranked.index("egg"), ranked.index("soup") if "soup" in ranked else 99)

    def test_first_screen_learns_starting_symbol_and_full_prefix(self):
        starts = [s["id"] for s in recommend([], [{"symbols": ["thanks"]}] * 5, limit=16)["symbols"]]
        self.assertIn("thanks", starts[:3])
        history = [{"symbols": ["want", "toy", "play"]}] * 3
        self.assertEqual(recommend(["want", "toy"], history)["symbols"][0]["id"], "play")

    def test_usage_profile_is_the_db_contract(self):
        history = [{"symbols": ["eat", "bread", "more"], "created_at": "not-a-date"}]
        usage = usage_profile(history)
        self.assertEqual(usage["starts"], {"eat": 1.0})
        self.assertEqual(usage["transitions"]["bread"], {"more": 1.0})
        self.assertEqual(usage["continuations"][("eat", "bread")], {"more": 1.0})
        # A store-supplied aggregate gives the same ranking as raw history, and keys may be omitted.
        self.assertEqual(recommend(["eat"], history)["symbols"], recommend(["eat"], usage=usage)["symbols"])
        self.assertEqual(recommend(["eat"], usage={})["symbols"], recommend(["eat"])["symbols"])

    def test_model_candidates_skip_unlinked_mulberry_symbols_until_confirmed(self):
        self.assertFalse([i for i in model_candidates([]) if i.startswith("mulberry:")])
        # After "eat", tag links (retrieval only) bring Mulberry foods to the model.
        foods = [i for i in model_candidates(["eat"]) if i.startswith("mulberry:")]
        self.assertTrue(foods)
        self.assertTrue(all(BY_ID[i]["category"] == "food" or "food" in BY_ID[i]["tags"] for i in foods[:10]))
        for selected in ([], ["eat"], ["thanks"]):
            pool = model_candidates(selected)
            self.assertLessEqual(len(pool), 80)
            self.assertFalse(set(pool) & set(selected))
        # Confirmed history reaches the model even when ~130 foods outscore it after "eat".
        history = [{"symbols": ["eat", "mulberry:acorn"]}]
        self.assertIn("mulberry:acorn", model_candidates(["eat"], history))
        self.assertIn("mulberry:acorn", model_candidates(["eat"], usage=usage_profile(history)))
        self.assertIn("mulberry:acorn", model_candidates([], [{"symbols": ["mulberry:acorn"]}]))

    def test_model_candidates_keep_core_board_and_seat_order(self):
        # ~1,800 tagged Mulberry symbols must not crowd out core words such as "not" or "help".
        core = [s["id"] for s in VOCABULARY if not s["id"].startswith("mulberry:")]
        for selected in (["want"], ["eat"], ["eat", "rice"], ["hurt"]):
            pool = model_candidates(selected)
            self.assertLessEqual(len(pool), 80)
            self.assertEqual([i for i in core if i not in selected and i not in pool], [], selected)
            first_mulberry = next((n for n, i in enumerate(pool) if i.startswith("mulberry:")), len(pool))
            self.assertFalse([i for i in pool[first_mulberry:] if not i.startswith("mulberry:")])
        history = [{"symbols": ["eat", "mulberry:acorn"]}]
        self.assertEqual(model_candidates(["eat"], history)[0], "mulberry:acorn")
        self.assertIn("not", model_candidates(["want"]))
        self.assertIn("mulberry:acorn", model_candidates(["eat"], required=["mulberry:acorn"]))
        self.assertNotIn("bread", model_candidates(["eat"], excluded=["bread"]))

    def test_model_proposals_outside_sent_candidates_fall_back(self):
        class Recorder(FakeProvider):
            def recommend(self, selected, history, candidates, context, limit):
                self.candidates = candidates
                return ["mulberry:A"]
        provider = Recorder()
        result = recommend(["eat"], provider=provider)
        self.assertNotIn("mulberry:A", provider.candidates)
        self.assertEqual(result["source"], "fallback")

    def test_category_remains_accessible(self):
        result = recommend(["eat"], category="go_out")
        self.assertTrue(result["symbols"])
        self.assertTrue(all("go_out" in s["categories"] for s in result["symbols"]))

    def test_every_board_category_filters_by_intent_category(self):
        # The board sends the 16 intent categories; filtering on the semantic field left most empty.
        for category in CATEGORY_IDS:
            for selected in ([], ["want"]):
                result = recommend(selected, category=category)
                self.assertTrue(result["symbols"], (category, selected))
                self.assertTrue(all(category in s["categories"] for s in result["symbols"]), category)
                pool = model_candidates(selected, category=category)
                self.assertTrue(pool, (category, selected))
                self.assertTrue(all(category in BY_ID[i]["categories"] for i in pool), category)

    def test_soft_category_lets_the_model_look_past_an_intent_tile(self):
        # "엄마·아빠" tile -> "부모": the model may answer "도와주세요"; family members fill the rest.
        selected = ["mulberry:parents"]
        strict = model_candidates(selected, category="caregiver")
        self.assertTrue(all("caregiver" in BY_ID[i]["categories"] for i in strict))
        soft = model_candidates(selected, category="caregiver", soft_category=True)
        core = [s["id"] for s in VOCABULARY if not s["id"].startswith("mulberry:")]
        self.assertTrue(set(core) <= set(soft))
        self.assertIn("mulberry:aunt_maternal", soft)
        self.assertLessEqual(len(soft), 80)
        # A category holding hundreds of symbols still leaves every core word in the pool.
        self.assertTrue(set(core) - {"want"} <= set(model_candidates(["want"], category="want", soft_category=True)))
        # Nothing selected yet: a soft category is still the category.
        self.assertEqual(model_candidates([], category="caregiver", soft_category=True),
                         model_candidates([], category="caregiver"))
        result = recommend(selected, category="caregiver", soft_category=True, provider=FakeProvider(["help"]))
        ids = [s["id"] for s in result["symbols"]]
        self.assertEqual(ids[0], "help")
        # The seats after a one-word answer follow the model pool (core words), not the family list.
        allowed = model_candidates(selected, category="caregiver", soft_category=True)
        self.assertEqual(ids[1:], [i for i in allowed if i != "help"][:5])
        self.assertFalse(any(i.startswith("mulberry:") for i in ids))
        # Without a model the board still follows the category.
        self.assertTrue(all("caregiver" in BY_ID[s["id"]]["categories"]
                            for s in recommend(selected, category="caregiver", soft_category=True)["symbols"]))
        # A category chosen by the user stays strict, so an outside answer is rejected.
        self.assertEqual(recommend(selected, category="caregiver", provider=FakeProvider(["help"]))["source"], "fallback")

    def test_one_screen_never_shows_the_same_label_twice(self):
        # "의사" is four Mulberry pictures; one seat is enough, the rest stay on the full board.
        for kwargs in ({"category": "caregiver"}, {"category": "caregiver", "soft_category": True}, {}):
            for provider in (None, FakeProvider(["mulberry:doctor_1a", "mulberry:doctor_1b"])):
                labels = [s["label"] for s in recommend(["mulberry:parents"], provider=provider, limit=16, **kwargs)["symbols"]]
                self.assertEqual(len(labels), len(set(labels)))
        pool = model_candidates(["mulberry:parents"], category="caregiver", soft_category=True)
        self.assertEqual(len(pool), len({BY_ID[i]["label"] for i in pool}))

    def test_validation_rejects_duplicates_unknown_and_non_strings(self):
        for ids in (["eat", "eat"], ["unknown"], [[]], None, "eat"):
            with self.assertRaises(ValueError):
                validate_ids(ids)


class SentenceTests(unittest.TestCase):
    def test_fallback_keeps_every_label_verbatim_in_order(self):
        # No grammar is guessed without a model: the draft is the labels, for the user to edit.
        self.assertEqual(generate_sentence(["eat", "bread"]),
                         {"sentence": "먹고 싶어요. 빵.", "alternatives": ["먹고 싶어요. 빵."], "source": "local"})
        self.assertEqual(sentence_options(["eat", "bread", "not"]), ["먹고 싶어요. 빵. 싫어요 / 안 할래요."])
        self.assertEqual(sentence_options(["drink", "water", "more"]), ["마시고 싶어요. 물. 더."])
        with self.assertRaises(ValueError):
            sentence_options([])

    def test_model_cannot_invent_a_sentence(self):
        result = generate_sentence(["eat", "bread"], FakeProvider("저는 피자를 먹고 싶어요."))
        self.assertEqual(result["source"], "fallback")
        self.assertEqual(result["sentence"], "먹고 싶어요. 빵.")

    def test_grounded_model_sentences_are_accepted(self):
        cases = [(["eat", "bread"], "빵을 먹고 싶어요."),
                 (["mulberry:parents", "help"], "부모님, 도와주세요."),
                 (["go_home", "tired"], "피곤해서 집에 가고 싶어요."),
                 (["want", "water", "not"], "물은 원하지 않아요."),
                 (["play", "mulberry:ball"], "공을 가지고 놀고 싶어요."),
                 (["mulberry:swim_,_to", "want"], "수영하고 싶어요. 수영복 주세요."),
                 (["mulberry:dry_face_,_to", "help"], "얼굴 닦는 것 좀 도와주세요."),
                 (["hot", "hurt"], "아파요. 더워요."),
                 (["go_out", "play"], "밖에 나가고 싶어요. 놀고 싶어요."),
                 # A doubled request: "…고 싶어요" already asks, so "주세요" may go.
                 (["play", "toy", "want"], "장난감 가지고 놀고 싶어요."),
                 (["want", "water", "drink"], "물 마시고 싶어요."),
                 (["go_home", "want"], "집에 가고 싶어요.")]
        for selected, text in cases:
            with self.subTest(selected=selected):
                self.assertEqual(validate_sentence(" " + text + " ", selected), text)
                result = generate_sentence(selected, FakeProvider(text))
                self.assertEqual((result["sentence"], result["source"]), (text, "llm"))
                self.assertEqual(result["alternatives"][0], text)

    def test_ungrounded_model_sentences_are_rejected(self):
        cases = [(["eat", "rice"], "해요, 오늘은 먹고 싶어!"),                 # drops 밥
                 (["eat", "rice"], "저는 밥을 먹고 싶哦."),                     # foreign character
                 (["eat", "bread"], "빵을 먹고 싶지 않아요."),                  # adds negation
                 (["want", "water", "not"], "물을 주세요."),                    # drops negation
                 (["go_home", "tired"], "피곤해요. 집이 좋아요."),               # drops going
                 (["mulberry:parents", "help"], "부모님, 도와드릴게요."),        # asks -> offers help
                 (["want", "water", "not"], "물을 주세요, 아니면요?"),            # "아니면" is not a refusal
                 (["play", "mulberry:ball"], "공이 있어요."),                     # drops playing
                 (["rest", "bed"], "침대가 있어요."),                             # drops resting
                 (["play", "mulberry:ball"],
                  "이분은 오늘 날씨가 좋을 것 같아 놔두고, 공원에서 즐기고 싶어 합니다."),  # invents, too long
                 (["play"], "랑 놀고 싶어요."),                                  # dangling particle
                 (["thirsty", "drink", "water"],
                  "목말라요. 마시고 싶어요. 물을 마시고 싶어요."),                 # repeats a clause
                 (["want", "water"], "물 마시고 싶어요."),                     # no wish tile: 주세요 must stay
                 (["want", "snack", "eat"], "과자 먹었어요."),                    # the wish itself is gone
                 (["not", "want", "juice"], "주스는 싫어요."),                    # no wish tile to imply 주세요
                 (["play", "toy", "want"], "놀고 싶어요."),                       # still drops 장난감
                 (["eat"], None), (["eat"], "")]
        for selected, text in cases:
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    validate_sentence(text, selected)
                result = generate_sentence(selected, FakeProvider(text))
                self.assertEqual(result["source"], "fallback")
                self.assertEqual(result["sentence"], sentence_options(selected)[0])

    def test_fallback_sentences_always_pass_validation(self):
        # The validator must not be stricter than the fallback it protects: labels such as
        # "연못" or "닿지 않는 컵" contain negation markers, and long labels need room.
        import random
        rng = random.Random(7)
        ids = [s["id"] for s in VOCABULARY]
        core = [i for i in ids if not i.startswith("mulberry:")]
        for n in range(2000):
            selected = rng.sample(core if n % 2 else ids, rng.randint(1, 4))
            with self.subTest(selected=selected):
                validate_sentence(sentence_options(selected)[0], selected)
        validate_sentence("연못에 가고 싶어요.", ["mulberry:pond", "go"])
        with self.assertRaises(ValueError):
            validate_sentence("연못에 못 가요.", ["mulberry:pond", "go"])

    def test_providers_are_tried_in_order_then_fallback(self):
        class Named(FakeProvider):
            def __init__(self, source, result=None, error=None, supports_sentence=True):
                super().__init__(result, error)
                self.source, self.supports_sentence, self.calls = source, supports_sentence, 0

            def sentence(self, *args):
                self.calls += 1
                if self.error:
                    raise self.error
                return self.result
        cloud = Named("llm", error=TimeoutError())
        local = Named("local_llm", "빵을 먹고 싶어요.")
        self.assertEqual(generate_sentence(["eat", "bread"], [cloud, local])["source"], "local_llm")
        broken = Named("local_llm", "피자 주세요.")
        self.assertEqual(generate_sentence(["eat", "bread"], [None, broken])["source"], "fallback")
        untrained = Named("local_llm", "빵을 먹고 싶어요.", supports_sentence=False)
        result = generate_sentence(["eat", "bread"], [None, untrained])
        self.assertEqual((result["source"], untrained.calls), ("local", 0))


class ProviderTests(unittest.TestCase):
    def test_request_contract_and_output_parsing(self):
        observed = []

        def transport(request, timeout):
            observed.append((json.loads(request.data), timeout))
            from io import BytesIO
            return BytesIO(json.dumps({"status": "completed", "output": [{"type": "message", "content": [
                {"type": "output_text", "text": '{"ids":["bread"]}'}]}]}).encode())

        provider = OpenAIProvider("test-key", "test-model", transport)
        self.assertEqual(provider.recommend(["eat"], [], ["bread", "rice"], "meal", 6), ["bread"])
        request, timeout = observed[0]
        self.assertFalse(request["store"])
        self.assertEqual(timeout, 8)
        schema = request["text"]["format"]["schema"]
        self.assertEqual(schema["properties"]["ids"]["items"]["enum"], ["bread", "rice"])

    def test_sentence_request_sends_only_labels_and_context(self):
        observed = []

        def transport(request, timeout):
            observed.append(json.loads(request.data))
            from io import BytesIO
            return BytesIO(json.dumps({"status": "completed", "output": [{"type": "message", "content": [
                {"type": "output_text", "text": '{"sentence":"빵 먹고 싶어요."}'}]}]}).encode())

        provider = OpenAIProvider("test-key", "test-model", transport)
        result = generate_sentence(["eat", "bread"], provider, "meal")
        self.assertEqual((result["sentence"], result["source"]), ("빵 먹고 싶어요.", "llm"))
        payload = json.loads(observed[0]["input"])
        self.assertEqual(payload, {"selected": ["먹고 싶어요", "빵"], "context": "meal"})
        self.assertFalse(observed[0]["store"])

    def test_refusal_or_incomplete_response_falls_back(self):
        from io import BytesIO
        for payload in ({"status": "incomplete"}, {"status": "completed", "output": []},
                        None, [], {"status": "completed", "output": None},
                        {"status": "completed", "output": [{"type": "message", "content": [None]}]}):
            provider = OpenAIProvider("test", "test", lambda *_args, **_kw: BytesIO(json.dumps(payload).encode()))
            self.assertEqual(recommend(["eat"], provider=provider)["source"], "fallback")


class StorageTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = Store(Path(self.tmp.name) / "aac.sqlite3")
        self.a = self.store.create_profile("가")
        self.b = self.store.create_profile("나")

    def test_profile_isolation_persistence_idempotency_and_deletion(self):
        for _ in range(2):
            self.store.confirm(self.a["id"], "id-one", ["eat", "bread"], "빵을 먹고 싶어요.", "adaptive", "meal", 2, 1000)
        reopened = Store(self.store.path)
        self.assertEqual(len(reopened.history(self.a["id"])), 1)
        self.assertEqual(reopened.history(self.b["id"]), [])
        self.assertEqual(reopened.stats(self.a["id"])[0]["average_selections"], 2)
        self.store.clear_history(self.b["id"])
        self.assertEqual(len(self.store.history(self.a["id"])), 1)
        self.store.clear_history(self.a["id"])
        self.assertEqual(self.store.stats(self.a["id"]), [])


class EvaluationTests(unittest.TestCase):
    def test_simulation_costs_include_fallback(self):
        result = evaluate([{"name": "감사", "symbols": ["thanks"]}])
        self.assertEqual(result["results"][0]["adaptive_actions"], result["results"][0]["static_actions"] + 1)
        self.assertLess(result["simulated_reduction_percent"], 0)

    def test_training_has_only_valid_labels_and_excludes_private_text(self):
        rows = list(examples([{"symbols": ["eat", "bread"], "sentence": "private", "name": "private", "context": "meal"}]))
        self.assertEqual(len(rows), 2)
        self.assertNotIn("private", json.dumps(rows))
        self.assertEqual(json.loads(rows[1]["messages"][-1]["content"]), {"ids": ["bread"]})
        allowed = json.loads(rows[1]["messages"][1]["content"])["allowed_vocabulary"]
        self.assertLessEqual(len(allowed), 81)
        reviewed = list(examples([{"symbols": ["eat", "mulberry:acorn"], "context": "any"}]))
        self.assertIn("mulberry:acorn", [i["id"] for i in json.loads(reviewed[1]["messages"][1]["content"])["allowed_vocabulary"]])


if __name__ == "__main__":
    unittest.main()
