from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sqlite3
import tempfile
import unittest
import uuid

from fastapi.testclient import TestClient

from aac.api import create_app
from aac.insights import mypage_stats
from aac.service import AacService
from aac.storage import Store

# 2026-11-28 10:00 in Korea.
NOW = datetime(2026, 11, 28, 1, 0, tzinfo=timezone.utc)


def message(symbols, created_at, elapsed_ms=1000):
    return {"symbols": symbols, "created_at": created_at.isoformat(), "elapsed_ms": elapsed_ms}


class InsightTests(unittest.TestCase):
    def test_days_follow_korean_time_not_utc(self):
        # 16:00 UTC on the 27th is already 01:00 on the 28th in Korea.
        stats = mypage_stats([message(["eat"], datetime(2026, 11, 27, 16, 0, tzinfo=timezone.utc))], "week", NOW)
        self.assertEqual(stats["activity"][-1], {"key": "2026-11-28", "label": "11/28", "messages": 1, "symbols": 1})
        self.assertEqual(stats["summary"]["first_used"], "2026-11-28")

    def test_period_buckets(self):
        lengths = {period: len(mypage_stats([], period, NOW)["activity"]) for period in ("week", "month", "year", "all")}
        self.assertEqual(lengths, {"week": 7, "month": 30, "year": 1, "all": 1})
        # Months start at the first use instead of showing empty months.
        recent = mypage_stats([message(["eat"], NOW - timedelta(days=70))], "year", NOW)["activity"]
        self.assertEqual([row["label"] for row in recent], ["9월", "10월", "11월"])
        old = [message(["eat"], NOW - timedelta(days=400))]
        year = mypage_stats(old, "year", NOW)["activity"]
        self.assertEqual((year[0]["key"], year[0]["label"], year[-1]["key"]), ("2025-12", "25년 12월", "2026-11"))
        everything = mypage_stats(old, "all", NOW)["activity"]
        self.assertEqual((everything[0]["key"], everything[-1]["key"]), ("2025-10", "2026-11"))
        self.assertEqual(everything[0]["messages"], 1)

    def test_summary_and_streak(self):
        messages = [message(["eat", "bread"], NOW - timedelta(days=days), 2000) for days in (0, 1, 2, 4)]
        summary = mypage_stats(messages, "week", NOW)["summary"]
        self.assertEqual(summary, {"messages": 4, "symbols": 8, "active_days": 4, "streak_days": 3,
                                   "first_used": "2026-11-24", "average_seconds": 2.0})
        # No message today yet: yesterday's streak is still alive.
        self.assertEqual(mypage_stats(messages[1:], "week", NOW)["summary"]["streak_days"], 2)
        self.assertEqual(mypage_stats([], "week", NOW)["summary"]["average_seconds"], None)

    def test_ranking_pairs_and_period_filter(self):
        messages = [message(["eat", "bread"], NOW - timedelta(days=1)),
                    message(["eat", "rice", "more"], NOW),
                    message(["drink", "water"], NOW - timedelta(days=20))]
        week = mypage_stats(messages, "week", NOW)
        self.assertEqual([(row["id"], row["count"]) for row in week["ranking"]],
                         [("eat", 2), ("more", 1), ("rice", 1), ("bread", 1)])
        self.assertEqual(week["ranking"][0]["last_used"], "2026-11-28")
        self.assertEqual(week["pairs"][0], {"from": "eat", "to": "bread", "count": 1})
        self.assertNotIn("water", [row["id"] for row in week["ranking"]])
        self.assertEqual(week["period_summary"], {"messages": 2, "symbols": 5})
        month = mypage_stats(messages, "month", NOW)
        self.assertIn("water", [row["id"] for row in month["ranking"]])

    def test_unknown_period_is_rejected(self):
        with self.assertRaises(ValueError):
            mypage_stats([], "decade", NOW)


class MyPageApiTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = Store(Path(self.tmp.name) / "test.sqlite3")
        self.service = AacService(self.store)
        self.app = create_app(self.service, 8765)

    def browser(self, session=None):
        client = TestClient(self.app, base_url="http://localhost:8765")
        if session:
            client.cookies.set("aac_session", session)
        return client

    def sign_in(self, anonymous_profile_id=None, subject="google-1"):
        user, profile = self.store.login_identity("google", subject, f"{subject}@example.com", "주희", anonymous_profile_id)
        return self.store.create_session(user["id"]), profile["id"]

    def confirm(self, client, symbols, profile_id=""):
        message_id = str(uuid.uuid4())
        body = {"id": message_id, "selected": symbols, "sentence": "문장", "selection_count": len(symbols), "elapsed_ms": 1000}
        response = client.post("/api/confirm", json=body, headers={"X-Profile-ID": profile_id})
        self.assertEqual(response.status_code, 200)
        return message_id

    def test_mypage_requires_a_signed_in_session(self):
        anonymous = self.service.create_profile("나")
        response = self.browser().get("/api/mypage", headers={"X-Profile-ID": anonymous["id"]})
        self.assertEqual(response.status_code, 401)
        self.assertIn("로그인", response.json()["error"])
        self.assertEqual(self.browser("forged-token").get("/api/mypage").status_code, 401)

    def test_mypage_shows_account_ranking_and_history_linked_at_first_login(self):
        anonymous = self.service.create_profile("나")
        self.confirm(self.browser(), ["eat", "bread"], anonymous["id"])
        session, _ = self.sign_in(anonymous["id"])
        client = self.browser(session)
        self.confirm(client, ["eat", "rice"])
        data = client.get("/api/mypage").json()
        self.assertEqual(data["user"]["email"], "google-1@example.com")
        self.assertEqual(data["summary"]["messages"], 2)
        top = data["ranking"][0]
        self.assertEqual((top["id"], top["label"], top["count"], top["image"]), ("eat", "먹고 싶어요", 2, None))
        bread = next(row for row in data["ranking"] if row["id"] == "bread")
        self.assertEqual(bread["image"], "/symbols/bread.svg")
        self.assertEqual(data["pairs"][0]["from"]["label"], "먹고 싶어요")
        self.assertNotIn("personalized", data)
        self.assertEqual(len(data["activity"]), 7)
        self.assertEqual(client.get("/api/mypage", params={"period": "year"}).json()["period"], "year")
        self.assertEqual(client.get("/api/mypage", params={"period": "decade"}).status_code, 400)

    def test_mypage_never_mixes_accounts(self):
        mine, _ = self.sign_in(subject="me")
        other, _ = self.sign_in(subject="other")
        self.confirm(self.browser(other), ["drink", "water"])
        self.assertEqual(self.browser(mine).get("/api/mypage").json()["summary"]["messages"], 0)

    def test_deleting_one_message_updates_history_and_weights(self):
        profile = self.service.create_profile("나")["id"]
        client = self.browser()
        keep = self.confirm(client, ["eat", "rice"], profile)
        drop = self.confirm(client, ["eat", "bread"], profile)
        response = client.post("/api/history/delete", json={"id": drop}, headers={"X-Profile-ID": profile})
        self.assertEqual(response.json(), {"deleted": True})
        history = client.get("/api/history", headers={"X-Profile-ID": profile}).json()["messages"]
        self.assertEqual([row["id"] for row in history], [keep])
        usage = self.store.usage(profile)
        self.assertNotIn("bread", usage["symbols"])
        self.assertAlmostEqual(usage["transitions"]["eat"]["rice"], 1, places=3)
        again = client.post("/api/history/delete", json={"id": drop}, headers={"X-Profile-ID": profile})
        self.assertEqual(again.status_code, 404)
        self.assertIn("찾을 수 없어요", again.json()["error"])

    def test_cannot_delete_someone_elses_message(self):
        owner = self.service.create_profile("나")["id"]
        stranger = self.service.create_profile("나")["id"]
        client = self.browser()
        message_id = self.confirm(client, ["eat"], owner)
        response = client.post("/api/history/delete", json={"id": message_id}, headers={"X-Profile-ID": stranger})
        self.assertEqual(response.status_code, 404)
        self.assertEqual(len(self.store.history(owner)), 1)
        invalid = client.post("/api/history/delete", json={"id": "not-a-uuid"}, headers={"X-Profile-ID": owner})
        self.assertEqual(invalid.status_code, 400)

    def test_history_pages_with_a_cursor(self):
        profile = self.service.create_profile("나")["id"]
        client = self.browser()
        ids = [self.confirm(client, ["eat"], profile) for _ in range(5)]
        with closing(sqlite3.connect(self.store.path)) as db, db:
            for index, message_id in enumerate(ids):
                created = (NOW - timedelta(minutes=5 - index)).isoformat()
                db.execute("UPDATE messages SET created_at=? WHERE id=?", (created, message_id))
        headers = {"X-Profile-ID": profile}
        first = client.get("/api/history", params={"limit": 2}, headers=headers).json()
        self.assertEqual([row["id"] for row in first["messages"]], ids[:2:-1])
        second = client.get("/api/history", params={"limit": 2, "before": first["next_before"]}, headers=headers).json()
        last = client.get("/api/history", params={"limit": 2, "before": second["next_before"]}, headers=headers).json()
        self.assertEqual([row["id"] for row in second["messages"] + last["messages"]], ids[2::-1])
        self.assertIsNone(last["next_before"])
        for params in ({"limit": 0}, {"limit": 101}, {"before": "yesterday"}):
            with self.subTest(params=params):
                self.assertEqual(client.get("/api/history", params=params, headers=headers).status_code, 400)


if __name__ == "__main__":
    unittest.main()
