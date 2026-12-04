"""Local SQLite persistence. Store only explicitly confirmed utterances."""

from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import secrets
import sqlite3
import uuid


class ProfileNotFound(LookupError):
    pass


class MessageNotFound(LookupError):
    pass


class Store:
    def __init__(self, path):
        self.path = str(path)
        Path(path).parent.mkdir(parents=True, exist_ok=True)

        with self.connect() as db:
            db.executescript("""
                PRAGMA journal_mode=WAL;

                CREATE TABLE IF NOT EXISTS profiles (
                    id TEXT PRIMARY KEY, name TEXT NOT NULL,
                    cloud_enabled INTEGER NOT NULL DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id TEXT PRIMARY KEY, profile_id TEXT NOT NULL REFERENCES profiles(id),
                    symbols TEXT NOT NULL, sentence TEXT NOT NULL, mode TEXT NOT NULL,
                    context TEXT NOT NULL, selection_count INTEGER NOT NULL,
                    elapsed_ms INTEGER NOT NULL, created_at TEXT NOT NULL, cards_seen INTEGER
                );

                CREATE INDEX IF NOT EXISTS messages_by_profile
                ON messages(profile_id, created_at DESC);

                CREATE TABLE IF NOT EXISTS users (
                    id TEXT PRIMARY KEY, email TEXT NOT NULL,
                    name TEXT NOT NULL, created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS user_identities (
                    provider TEXT NOT NULL, subject TEXT NOT NULL,
                    user_id TEXT NOT NULL REFERENCES users(id),
                    PRIMARY KEY (provider, subject)
                );

                CREATE TABLE IF NOT EXISTS sessions (
                    token_hash TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL REFERENCES users(id),
                    created_at TEXT NOT NULL, expires_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS oauth_states (
                    state_hash TEXT PRIMARY KEY, verifier TEXT NOT NULL,
                    profile_id TEXT, created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS favorites (
                    profile_id TEXT NOT NULL REFERENCES profiles(id),
                    symbol_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (profile_id, symbol_id)
                );

                CREATE TABLE IF NOT EXISTS usage_weights (
                    profile_id TEXT NOT NULL REFERENCES profiles(id),
                    kind TEXT NOT NULL,
                    prefix TEXT NOT NULL,
                    symbol_id TEXT NOT NULL,
                    weight REAL NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (profile_id, kind, prefix, symbol_id)
                );
            """)

            # Serialize migrations for concurrent openers.
            db.execute("BEGIN IMMEDIATE")

            if "cards_seen" not in {
                row["name"]
                for row in db.execute("PRAGMA table_info(messages)")
            }:
                db.execute(
                    "ALTER TABLE messages ADD COLUMN cards_seen INTEGER"
                )

            # Databases created before accounts existed gain the link column.
            columns = {
                row["name"]
                for row in db.execute("PRAGMA table_info(profiles)")
            }

            if "user_id" not in columns:
                db.execute(
                    "ALTER TABLE profiles ADD COLUMN user_id TEXT REFERENCES users(id)"
                )

            db.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS profiles_by_user "
                "ON profiles(user_id) WHERE user_id IS NOT NULL"
            )

            if db.execute("PRAGMA user_version").fetchone()[0] < 1:
                for row in db.execute(
                    "SELECT DISTINCT profile_id FROM messages"
                ).fetchall():
                    _rebuild_usage(db, row["profile_id"])

                db.execute("PRAGMA user_version=1")

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")

        try:
            with db:
                yield db
        finally:
            db.close()

    def create_profile(self, name, user_id=None):
        profile_id = str(uuid.uuid4())

        with self.connect() as db:
            db.execute(
                "INSERT INTO profiles(id, name, user_id) VALUES (?, ?, ?)",
                (profile_id, name, user_id)
            )

        return self.profile(profile_id)

    def profile(self, profile_id):
        with self.connect() as db:
            row = db.execute(
                "SELECT * FROM profiles WHERE id=?",
                (profile_id,)
            ).fetchone()

        if not row:
            raise ProfileNotFound(
                "사용자 정보를 찾을 수 없어요. 페이지를 새로 열어 주세요."
            )

        return dict(
            row,
            cloud_enabled=bool(row["cloud_enabled"])
        )

    def update_profile(self, profile_id, name, cloud_enabled):
        with self.connect() as db:
            db.execute(
                "UPDATE profiles SET name=?, cloud_enabled=? WHERE id=?",
                (name, int(cloud_enabled), profile_id)
            )

        return self.profile(profile_id)

    def history(self, profile_id, limit=100, before=None):
        """Newest first. `before` (an ISO timestamp from a previous page) continues an older page."""
        with self.connect() as db:
            if before:
                rows = db.execute("SELECT * FROM messages WHERE profile_id=? AND created_at < ? ORDER BY created_at DESC LIMIT ?",
                                  (profile_id, before, limit)).fetchall()
            else:
                rows = db.execute("SELECT * FROM messages WHERE profile_id=? ORDER BY created_at DESC LIMIT ?",
                                  (profile_id, limit)).fetchall()
        return [dict(row, symbols=json.loads(row["symbols"])) for row in rows]

    def timeline(self, profile_id):
        """Every confirmed message in time order, only the fields statistics need."""
        with self.connect() as db:
            rows = db.execute("SELECT symbols, created_at, elapsed_ms FROM messages WHERE profile_id=? ORDER BY created_at",
                              (profile_id,)).fetchall()
        return [dict(row, symbols=json.loads(row["symbols"])) for row in rows]

    def delete_message(self, profile_id, message_id):
        """Remove one confirmed message and recompute usage weights so it no longer shapes recommendations."""
        with self.connect() as db:
            deleted = db.execute("DELETE FROM messages WHERE id=? AND profile_id=?", (message_id, profile_id)).rowcount
            if not deleted:
                raise MessageNotFound("이야기를 찾을 수 없어요. 이미 지웠을 수 있어요.")
            _rebuild_usage(db, profile_id)

    def confirm(self, profile_id, message_id, symbols, sentence, mode, context, selection_count, elapsed_ms,
                cards_seen=None):
        with self.connect() as db:
            # Prevent duplicate learning data.
            existing = db.execute(
                "SELECT profile_id FROM messages WHERE id=?",
                (message_id,)
            ).fetchone()

            if existing and existing["profile_id"] != profile_id:
                raise ValueError("메시지 식별자가 중복되었습니다.")

            now = datetime.now(timezone.utc)

            inserted = db.execute(
                """INSERT OR IGNORE INTO messages
                   (id, profile_id, symbols, sentence, mode, context,
                    selection_count, elapsed_ms, created_at, cards_seen)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    message_id,
                    profile_id,
                    json.dumps(symbols),
                    sentence,
                    mode,
                    context,
                    selection_count,
                    elapsed_ms,
                    now.isoformat(),
                    cards_seen
                )
            ).rowcount

            # Only newly confirmed messages update usage weights.
            if inserted:
                _add_usage(db, profile_id, symbols, now)

        return {
            "id": message_id,
            "saved": True
        }

    # Favorites

    def get_favorites(self, profile_id):
        """Return the user's favorite symbol IDs."""

        with self.connect() as db:
            rows = db.execute(
                """SELECT symbol_id FROM favorites
                   WHERE profile_id=?
                   ORDER BY created_at DESC, symbol_id ASC""",
                (profile_id,)
            ).fetchall()

        return [
            row["symbol_id"]
            for row in rows
        ]

    def add_favorite(self, profile_id, symbol_id):
        """Add a symbol to favorites without creating duplicates."""

        with self.connect() as db:
            db.execute(
                """INSERT OR IGNORE INTO favorites
                   (profile_id, symbol_id, created_at)
                   VALUES (?, ?, ?)""",
                (profile_id, symbol_id, _now())
            )

        return self.get_favorites(profile_id)

    def remove_favorite(self, profile_id, symbol_id):
        """Remove a symbol from favorites."""

        with self.connect() as db:
            db.execute(
                """DELETE FROM favorites
                   WHERE profile_id=? AND symbol_id=?""",
                (profile_id, symbol_id)
            )

        return self.get_favorites(profile_id)

    # History-based sentence recommendations

    def recommended_sentences(self, profile_id, limit=3):
        """Return frequently confirmed symbol sequences."""

        with self.connect() as db:
            rows = db.execute(
                """SELECT symbols,
                          COUNT(*) AS frequency,
                          MAX(created_at) AS last_used
                   FROM messages
                   WHERE profile_id=?
                   GROUP BY symbols
                   ORDER BY frequency DESC,
                            last_used DESC,
                            symbols ASC
                   LIMIT ?""",
                (profile_id, limit)
            ).fetchall()

        return [
            {
                "symbols": json.loads(row["symbols"]),
                "frequency": row["frequency"],
                "last_used": row["last_used"]
            }
            for row in rows
        ]

    def clear_history(self, profile_id):
        with self.connect() as db:
            db.execute(
                "DELETE FROM messages WHERE profile_id=?",
                (profile_id,)
            )

            db.execute(
                "DELETE FROM usage_weights WHERE profile_id=?",
                (profile_id,)
            )

    def usage(self, profile_id, now=None):
        """Recency-weighted usage in the prediction usage_profile format."""

        now = now or datetime.now(timezone.utc)

        with self.connect() as db:
            rows = db.execute(
                """SELECT kind, prefix, symbol_id, weight, updated_at
                   FROM usage_weights
                   WHERE profile_id=?""",
                (profile_id,)
            ).fetchall()

        usage = {
            kind: {}
            for kind in USAGE_KINDS
        }

        for row in rows:
            weight = row["weight"] * _decay(
                row["updated_at"],
                now
            )

            if row["kind"] in ("symbols", "starts"):
                usage[row["kind"]][row["symbol_id"]] = weight
            else:
                prefix = json.loads(row["prefix"])

                key = (
                    prefix[0]
                    if row["kind"] == "transitions"
                    else tuple(prefix)
                )

                usage[row["kind"]].setdefault(
                    key, {}
                )[row["symbol_id"]] = weight

        return usage

    def rebuild_usage(self, profile_id):
        """Recompute aggregates from confirmed messages."""

        with self.connect() as db:
            _rebuild_usage(db, profile_id)

    def stats(self, profile_id):
        with self.connect() as db:
            rows = db.execute(
                """SELECT mode,
                          count(*) AS messages,
                          round(avg(selection_count), 2) AS average_selections,
                          round(avg(elapsed_ms)/1000.0, 2) AS average_seconds,
                          round(avg(cards_seen), 2) AS average_cards_seen,
                          count(cards_seen) AS measured_messages
                   FROM messages
                   WHERE profile_id=?
                   GROUP BY mode""",
                (profile_id,)
            ).fetchall()

        return [
            dict(row)
            for row in rows
        ]

    # Accounts

    def save_oauth_state(self, state, verifier, profile_id):
        with self.connect() as db:
            db.execute(
                "DELETE FROM oauth_states WHERE created_at < ?",
                (_ago(minutes=10),)
            )

            db.execute(
                """INSERT INTO oauth_states
                   (state_hash, verifier, profile_id, created_at)
                   VALUES (?, ?, ?, ?)""",
                (
                    token_hash(state),
                    verifier,
                    profile_id,
                    _now()
                )
            )

    def pop_oauth_state(self, state):
        """Return the pending login once."""

        with self.connect() as db:
            key = token_hash(state)

            row = db.execute(
                """SELECT verifier, profile_id
                   FROM oauth_states
                   WHERE state_hash=? AND created_at >= ?""",
                (key, _ago(minutes=10))
            ).fetchone()

            db.execute(
                "DELETE FROM oauth_states WHERE state_hash=?",
                (key,)
            )

        return dict(row) if row else None

    def login_identity(
        self,
        provider,
        subject,
        email,
        name,
        anonymous_profile_id=None
    ):
        """Find or create an account and return its user and profile."""

        with self.connect() as db:
            row = db.execute(
                """SELECT user_id FROM user_identities
                   WHERE provider=? AND subject=?""",
                (provider, subject)
            ).fetchone()

            if row:
                user_id = row["user_id"]

                db.execute(
                    "UPDATE users SET email=?, name=? WHERE id=?",
                    (email, name, user_id)
                )

            else:
                user_id = str(uuid.uuid4())

                db.execute(
                    """INSERT INTO users(id, email, name, created_at)
                       VALUES (?, ?, ?, ?)""",
                    (user_id, email, name, _now())
                )

                db.execute(
                    """INSERT INTO user_identities
                       (provider, subject, user_id)
                       VALUES (?, ?, ?)""",
                    (provider, subject, user_id)
                )

            profile = db.execute(
                "SELECT id FROM profiles WHERE user_id=?",
                (user_id,)
            ).fetchone()

            if not profile and anonymous_profile_id:
                # First login preserves the anonymous profile's data.
                db.execute(
                    """UPDATE profiles SET user_id=?
                       WHERE id=? AND user_id IS NULL""",
                    (user_id, anonymous_profile_id)
                )

                profile = db.execute(
                    "SELECT id FROM profiles WHERE user_id=?",
                    (user_id,)
                ).fetchone()

            if not profile:
                profile_id = str(uuid.uuid4())

                db.execute(
                    """INSERT INTO profiles(id, name, user_id)
                       VALUES (?, ?, ?)""",
                    (
                        profile_id,
                        name[:30] or "나",
                        user_id
                    )
                )

            else:
                profile_id = profile["id"]

        return (
            self.user(user_id),
            self.profile(profile_id)
        )

    def user(self, user_id):
        with self.connect() as db:
            row = db.execute(
                "SELECT id, email, name FROM users WHERE id=?",
                (user_id,)
            ).fetchone()

        if not row:
            raise ProfileNotFound(
                "로그인 정보를 찾을 수 없어요. 다시 로그인해 주세요."
            )

        return dict(row)

    def profile_for_user(self, user_id):
        with self.connect() as db:
            row = db.execute(
                "SELECT id FROM profiles WHERE user_id=?",
                (user_id,)
            ).fetchone()

        if not row:
            raise ProfileNotFound(
                "사용자 정보를 찾을 수 없어요. 다시 로그인해 주세요."
            )

        return self.profile(row["id"])

    def create_session(self, user_id, days=30):
        token = secrets.token_urlsafe(32)

        with self.connect() as db:
            db.execute(
                "DELETE FROM sessions WHERE expires_at < ?",
                (_now(),)
            )

            db.execute(
                """INSERT INTO sessions
                   (token_hash, user_id, created_at, expires_at)
                   VALUES (?, ?, ?, ?)""",
                (
                    token_hash(token),
                    user_id,
                    _now(),
                    _ago(days=-days)
                )
            )

        return token

    def session_user_id(self, token):
        if not token:
            return None

        with self.connect() as db:
            row = db.execute(
                """SELECT user_id FROM sessions
                   WHERE token_hash=? AND expires_at > ?""",
                (token_hash(token), _now())
            ).fetchone()

        return row["user_id"] if row else None

    def delete_session(self, token):
        if token:
            with self.connect() as db:
                db.execute(
                    "DELETE FROM sessions WHERE token_hash=?",
                    (token_hash(token),)
                )


USAGE_KINDS = (
    "symbols",
    "starts",
    "transitions",
    "continuations"
)

USAGE_HALF_LIFE_DAYS = 30


def usage_events(sequence):
    """Count usage events once per confirmed message."""

    if not sequence:
        return []

    events = [
        ("symbols", (), symbol_id)
        for symbol_id in dict.fromkeys(sequence)
    ]

    events.append(
        ("starts", (), sequence[0])
    )

    for index in range(1, len(sequence)):
        events.append(
            (
                "transitions",
                (sequence[index - 1],),
                sequence[index]
            )
        )

        if index >= 2:
            events.append(
                (
                    "continuations",
                    tuple(sequence[:index]),
                    sequence[index]
                )
            )

    return events


def _decay(updated_at, now):
    moment = datetime.fromisoformat(updated_at)

    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)

    age_days = max(
        0.0,
        (now - moment).total_seconds() / 86400
    )

    return 0.5 ** (
        age_days / USAGE_HALF_LIFE_DAYS
    )


def _prefix_key(prefix):
    return json.dumps(
        list(prefix),
        ensure_ascii=False,
        separators=(",", ":")
    )


def _add_usage(db, profile_id, sequence, now, amount=1.0):
    """Apply time decay and add the new usage weight."""

    for kind, prefix, symbol_id in usage_events(sequence):
        key = (
            profile_id,
            kind,
            _prefix_key(prefix),
            symbol_id
        )

        row = db.execute(
            """SELECT weight, updated_at FROM usage_weights
               WHERE profile_id=? AND kind=?
               AND prefix=? AND symbol_id=?""",
            key
        ).fetchone()

        weight = (
            row["weight"] * _decay(row["updated_at"], now)
            if row
            else 0.0
        ) + amount

        db.execute(
            """INSERT OR REPLACE INTO usage_weights
               (profile_id, kind, prefix, symbol_id, weight, updated_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (*key, weight, now.isoformat())
        )


def _rebuild_usage(db, profile_id):
    db.execute(
        "DELETE FROM usage_weights WHERE profile_id=?",
        (profile_id,)
    )

    now = datetime.now(timezone.utc)

    rows = db.execute(
        """SELECT symbols, created_at FROM messages
           WHERE profile_id=?""",
        (profile_id,)
    ).fetchall()

    for row in rows:
        _add_usage(
            db,
            profile_id,
            json.loads(row["symbols"]),
            now,
            amount=_decay(row["created_at"], now)
        )


def token_hash(token):
    return hashlib.sha256(token.encode()).hexdigest()


def _now():
    return datetime.now(timezone.utc).isoformat()


def _ago(**delta):
    return (
        datetime.now(timezone.utc) - timedelta(**delta)
    ).isoformat()