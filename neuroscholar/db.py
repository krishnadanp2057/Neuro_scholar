"""Saved chats for signed-in users: Postgres (Supabase) in production, SQLite for local use.

Every query is filtered by ``user_id``, so one user can never read, extend or delete another's chats.
The user id comes from the Google sign-in (the ``sub`` claim), never from anything the browser sends.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

MAX_CHATS_PER_USER = 100      # oldest chats are dropped beyond this (keeps a free database small)
MAX_TURNS_PER_CHAT = 60
TITLE_CHARS = 70
MIN_PASSWORD = 8
MAX_FAILED_LOGINS = 5         # then the account is locked for LOCK_SECONDS
LOCK_SECONDS = 15 * 60
CODE_SECONDS = 15 * 60        # lifetime of an emailed code
CODE_ATTEMPTS = 5
CODE_COOLDOWN = 60            # between two emails to one address
CODES_PER_HOUR = 5            # per address
CODES_PER_HOUR_TOTAL = 100    # protects the sending mailbox
SESSION_SECONDS = 7 * 24 * 3600


def _digest(*parts: str) -> str:
    return hashlib.sha256("|".join(parts).encode()).hexdigest()


def _account_error(email: str, username: str, password: str) -> str:
    if len(email) > 254 or not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
        return "Enter a valid email address."
    if not re.fullmatch(r"[a-z0-9_.]{3,30}", username):
        return "Username must be 3-30 letters, numbers, dots or underscores."
    return _password_error(password)


def _password_error(password: str) -> str:
    return "" if MIN_PASSWORD <= len(password) <= 128 else f"Password must be {MIN_PASSWORD}-128 characters."


def _hash(password: str, salt: bytes) -> str:
    return hashlib.scrypt(password.encode(), salt=salt, n=2 ** 14, r=8, p=1, dklen=32).hex()


class ChatStore:
    def __init__(self, database_url: str = "", sqlite_path: str = ":memory:"):
        self.pg = bool(database_url)
        self._url, self._path = database_url, sqlite_path
        self._lock = threading.Lock()
        self._memory_conn = None
        if not self.pg and sqlite_path != ":memory:":
            Path(sqlite_path).parent.mkdir(parents=True, exist_ok=True)
        self._create_tables()

    # ------------------------------------------------------------------ plumbing
    @contextmanager
    def _conn(self):
        if self.pg:
            import psycopg

            # prepare_threshold=None: works behind Supabase's pooler (pgbouncer, transaction mode)
            conn = psycopg.connect(self._url, prepare_threshold=None, connect_timeout=10)
        else:
            if self._path == ":memory:":
                if self._memory_conn is None:
                    self._memory_conn = sqlite3.connect(":memory:", check_same_thread=False)
                conn = self._memory_conn
            else:
                conn = sqlite3.connect(self._path, check_same_thread=False)
        try:
            with self._lock:
                yield conn
                conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            if self.pg or self._path != ":memory:":
                conn.close()

    def _sql(self, sql: str) -> str:
        return sql.replace("?", "%s") if self.pg else sql

    def _run(self, conn, sql: str, params: tuple = ()):
        cur = conn.cursor()
        cur.execute(self._sql(sql), params)
        return cur

    def _create_tables(self) -> None:
        turn_id = "BIGSERIAL PRIMARY KEY" if self.pg else "INTEGER PRIMARY KEY AUTOINCREMENT"
        with self._conn() as c:
            self._run(c, "CREATE TABLE IF NOT EXISTS conversations ("
                         "id TEXT PRIMARY KEY, user_id TEXT NOT NULL, title TEXT NOT NULL, "
                         "created_at DOUBLE PRECISION NOT NULL, updated_at DOUBLE PRECISION NOT NULL)")
            self._run(c, f"CREATE TABLE IF NOT EXISTS turns ("
                         f"id {turn_id}, conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE, "
                         f"question TEXT NOT NULL, result TEXT NOT NULL, created_at DOUBLE PRECISION NOT NULL)")
            self._run(c, "CREATE INDEX IF NOT EXISTS idx_conv_user ON conversations(user_id, updated_at)")
            self._run(c, "CREATE INDEX IF NOT EXISTS idx_turn_conv ON turns(conversation_id, id)")
            self._run(c, "CREATE TABLE IF NOT EXISTS users ("
                         "id TEXT PRIMARY KEY, email TEXT NOT NULL UNIQUE, username TEXT NOT NULL UNIQUE, "
                         "salt TEXT NOT NULL, password_hash TEXT NOT NULL, created_at DOUBLE PRECISION NOT NULL, "
                         "failed INTEGER NOT NULL DEFAULT 0, locked_until DOUBLE PRECISION NOT NULL DEFAULT 0)")
            self._run(c, "CREATE TABLE IF NOT EXISTS email_codes ("
                         "purpose TEXT NOT NULL, email TEXT NOT NULL, code_hash TEXT NOT NULL, payload TEXT NOT NULL, "
                         "expires_at DOUBLE PRECISION NOT NULL, attempts INTEGER NOT NULL, "
                         "sent_at DOUBLE PRECISION NOT NULL, window_start DOUBLE PRECISION NOT NULL, "
                         "sends INTEGER NOT NULL, PRIMARY KEY (purpose, email))")
            self._run(c, "CREATE TABLE IF NOT EXISTS sessions ("
                         "token_hash TEXT PRIMARY KEY, user_id TEXT NOT NULL, expires_at DOUBLE PRECISION NOT NULL)")
            if self.pg:
                # Supabase exposes public tables through its REST API; with RLS on and no policies,
                # that API can read nothing. This app connects directly as the database owner, which is unaffected.
                for table in ("conversations", "turns", "users", "email_codes", "sessions"):
                    self._run(c, f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY")
            else:
                self._run(c, "PRAGMA foreign_keys = ON")

    def _fk_on(self, c) -> None:
        if not self.pg:
            c.execute("PRAGMA foreign_keys = ON")

    # -------------------------------------------------------------- password accounts
    def create_user(self, email: str, username: str, password: str) -> tuple[dict | None, str]:
        """Returns (user, "") or (None, reason)."""
        email, username = email.strip().lower(), username.strip().lower()
        error = _account_error(email, username, password)
        if error:
            return None, error
        uid, salt = "pw:" + uuid.uuid4().hex, os.urandom(16)     # prefix: never collides with a Google id
        with self._conn() as c:
            cur = self._run(c, "INSERT INTO users(id, email, username, salt, password_hash, created_at) "
                               "VALUES (?,?,?,?,?,?) ON CONFLICT DO NOTHING",
                            (uid, email, username, salt.hex(), _hash(password, salt), time.time()))
            if cur.rowcount != 1:
                return None, "That email or username is already taken."
        return {"id": uid, "email": email, "name": username}, ""

    def verify_user(self, login: str, password: str) -> tuple[dict | None, str]:
        """``login`` is an email or a username."""
        login = login.strip().lower()
        wrong = "Wrong email/username or password."
        column = "email" if "@" in login else "username"
        with self._conn() as c:
            row = self._run(c, f"SELECT id, email, username, salt, password_hash, failed, locked_until "
                               f"FROM users WHERE {column}=?", (login,)).fetchone()
            if not row:
                _hash(password, b"0" * 16)                       # same work whether or not the account exists
                return None, wrong
            uid, email, username, salt, stored, failed, locked_until = row
            if locked_until > time.time():
                return None, "Too many wrong passwords. Try again in 15 minutes."
            if not hmac.compare_digest(_hash(password, bytes.fromhex(salt)), stored):
                failed += 1
                lock = time.time() + LOCK_SECONDS if failed >= MAX_FAILED_LOGINS else 0
                self._run(c, "UPDATE users SET failed=?, locked_until=? WHERE id=?",
                          (0 if lock else failed, lock, uid))
                return None, wrong
            self._run(c, "UPDATE users SET failed=0, locked_until=0 WHERE id=?", (uid,))
        return {"id": uid, "email": email, "name": username}, ""

    # --------------------------------------------------------------- emailed codes
    def _issue_code(self, c, purpose: str, email: str, payload: dict) -> tuple[str | None, str]:
        now = time.time()
        row = self._run(c, "SELECT sent_at, window_start, sends FROM email_codes WHERE purpose=? AND email=?",
                        (purpose, email)).fetchone()
        sent_at, start, sends = row or (0, now, 0)
        if now - start > 3600:
            start, sends = now, 0
        if now - sent_at < CODE_COOLDOWN:
            return None, "A code was just sent. Wait a minute before asking again."
        total = self._run(c, "SELECT COUNT(*) FROM email_codes WHERE sent_at>?", (now - 3600,)).fetchone()[0]
        if sends >= CODES_PER_HOUR or total >= CODES_PER_HOUR_TOTAL:
            return None, "Too many codes requested. Try again in an hour."
        code = f"{secrets.randbelow(10 ** 6):06d}"
        self._run(c, "DELETE FROM email_codes WHERE purpose=? AND email=?", (purpose, email))
        self._run(c, "INSERT INTO email_codes(purpose, email, code_hash, payload, expires_at, attempts, sent_at, "
                     "window_start, sends) VALUES (?,?,?,?,?,?,?,?,?)",
                  (purpose, email, _digest(purpose, email, code), json.dumps(payload),
                   now + CODE_SECONDS, 0, now, start, sends + 1))
        return code, ""

    def _check_code(self, c, purpose: str, email: str, code: str) -> dict | None:
        """The stored payload if the code is right, unexpired and not guessed too often. One use only."""
        row = self._run(c, "SELECT code_hash, payload, expires_at, attempts FROM email_codes "
                           "WHERE purpose=? AND email=?", (purpose, email)).fetchone()
        if not row or row[2] < time.time() or row[3] >= CODE_ATTEMPTS:
            return None
        if not hmac.compare_digest(_digest(purpose, email, code.strip()), row[0]):
            self._run(c, "UPDATE email_codes SET attempts=attempts+1 WHERE purpose=? AND email=?", (purpose, email))
            return None
        self._run(c, "UPDATE email_codes SET expires_at=0, payload='{}' WHERE purpose=? AND email=?", (purpose, email))
        return json.loads(row[1])

    BAD_CODE = "That code is wrong or has expired."

    def start_signup(self, email: str, username: str, password: str) -> tuple[str | None, str]:
        """Returns (code to email, ""). No account exists until the code is confirmed."""
        email, username = email.strip().lower(), username.strip().lower()
        error = _account_error(email, username, password)
        if error:
            return None, error
        salt = os.urandom(16)
        with self._conn() as c:
            if self._run(c, "SELECT 1 FROM users WHERE email=? OR username=?", (email, username)).fetchone():
                return None, "That email or username is already taken."
            return self._issue_code(c, "signup", email, {"username": username, "salt": salt.hex(),
                                                         "hash": _hash(password, salt)})

    def finish_signup(self, email: str, code: str) -> tuple[dict | None, str]:
        email = email.strip().lower()
        with self._conn() as c:
            data = self._check_code(c, "signup", email, code)
            if not data:
                return None, self.BAD_CODE
            uid = "pw:" + uuid.uuid4().hex
            cur = self._run(c, "INSERT INTO users(id, email, username, salt, password_hash, created_at) "
                               "VALUES (?,?,?,?,?,?) ON CONFLICT DO NOTHING",
                            (uid, email, data["username"], data["salt"], data["hash"], time.time()))
            if cur.rowcount != 1:
                return None, "That email or username is already taken."
        return {"id": uid, "email": email, "name": data["username"]}, ""

    def start_reset(self, email: str) -> str | None:
        """The code to email, or None. The caller shows the same message either way."""
        email = email.strip().lower()
        with self._conn() as c:
            if not self._run(c, "SELECT 1 FROM users WHERE email=?", (email,)).fetchone():
                return None
            return self._issue_code(c, "reset", email, {})[0]

    def finish_reset(self, email: str, code: str, password: str) -> str:
        """Returns "" on success, else the reason. Signs the account out everywhere."""
        email = email.strip().lower()
        if _password_error(password):
            return _password_error(password)
        with self._conn() as c:
            if self._check_code(c, "reset", email, code) is None:
                return self.BAD_CODE
            row = self._run(c, "SELECT id FROM users WHERE email=?", (email,)).fetchone()
            if not row:
                return self.BAD_CODE
            salt = os.urandom(16)
            self._run(c, "UPDATE users SET salt=?, password_hash=?, failed=0, locked_until=0 WHERE id=?",
                      (salt.hex(), _hash(password, salt), row[0]))
            self._run(c, "DELETE FROM sessions WHERE user_id=?", (row[0],))
        return ""

    # ------------------------------------------------------- stay signed in
    def create_session(self, user_id: str) -> str:
        token = secrets.token_urlsafe(32)
        with self._conn() as c:
            self._run(c, "DELETE FROM sessions WHERE expires_at<?", (time.time(),))
            self._run(c, "INSERT INTO sessions(token_hash, user_id, expires_at) VALUES (?,?,?)",
                      (_digest(token), user_id, time.time() + SESSION_SECONDS))
        return token

    def session_user(self, token: str) -> dict | None:
        with self._conn() as c:
            row = self._run(c, "SELECT u.id, u.email, u.username FROM sessions s JOIN users u ON u.id=s.user_id "
                               "WHERE s.token_hash=? AND s.expires_at>?", (_digest(token), time.time())).fetchone()
        return {"id": row[0], "email": row[1], "name": row[2]} if row else None

    def end_session(self, token: str) -> None:
        with self._conn() as c:
            self._run(c, "DELETE FROM sessions WHERE token_hash=?", (_digest(token),))

    # ------------------------------------------------------------------- API
    def create_conversation(self, user_id: str, title: str) -> str:
        cid, now = uuid.uuid4().hex, time.time()
        title = " ".join(title.split())[:TITLE_CHARS] or "New chat"
        with self._conn() as c:
            self._fk_on(c)
            self._run(c, "INSERT INTO conversations(id, user_id, title, created_at, updated_at) VALUES (?,?,?,?,?)",
                      (cid, user_id, title, now, now))
            extra = self._run(c, "SELECT id FROM conversations WHERE user_id=? ORDER BY updated_at DESC",
                              (user_id,)).fetchall()[MAX_CHATS_PER_USER:]
            for (old,) in extra:
                self._run(c, "DELETE FROM turns WHERE conversation_id=?", (old,))
                self._run(c, "DELETE FROM conversations WHERE id=? AND user_id=?", (old, user_id))
        return cid

    def _owns(self, c, user_id: str, cid: str) -> bool:
        return self._run(c, "SELECT 1 FROM conversations WHERE id=? AND user_id=?", (cid, user_id)).fetchone() is not None

    def add_turn(self, user_id: str, cid: str, question: str, result: dict) -> bool:
        with self._conn() as c:
            self._fk_on(c)
            if not self._owns(c, user_id, cid):
                return False
            n = self._run(c, "SELECT COUNT(*) FROM turns WHERE conversation_id=?", (cid,)).fetchone()[0]
            if n >= MAX_TURNS_PER_CHAT:
                return False
            now = time.time()
            self._run(c, "INSERT INTO turns(conversation_id, question, result, created_at) VALUES (?,?,?,?)",
                      (cid, question, json.dumps(result, ensure_ascii=False, default=str), now))
            self._run(c, "UPDATE conversations SET updated_at=? WHERE id=? AND user_id=?", (now, cid, user_id))
        return True

    def list_conversations(self, user_id: str, limit: int = 30) -> list[dict]:
        with self._conn() as c:
            rows = self._run(c, "SELECT id, title, updated_at FROM conversations WHERE user_id=? "
                                "ORDER BY updated_at DESC LIMIT ?", (user_id, limit)).fetchall()
        return [{"id": r[0], "title": r[1], "updated_at": r[2]} for r in rows]

    def get_turns(self, user_id: str, cid: str) -> list[dict]:
        with self._conn() as c:
            rows = self._run(c, "SELECT t.question, t.result FROM turns t JOIN conversations v ON v.id=t.conversation_id "
                                "WHERE v.id=? AND v.user_id=? ORDER BY t.id", (cid, user_id)).fetchall()
        return [{"question": q, "result": json.loads(r)} for q, r in rows]

    def delete_conversation(self, user_id: str, cid: str) -> bool:
        with self._conn() as c:
            self._fk_on(c)
            if not self._owns(c, user_id, cid):
                return False
            self._run(c, "DELETE FROM turns WHERE conversation_id=?", (cid,))
            self._run(c, "DELETE FROM conversations WHERE id=? AND user_id=?", (cid, user_id))
        return True

    def delete_all(self, user_id: str) -> int:
        with self._conn() as c:
            self._fk_on(c)
            ids = [r[0] for r in self._run(c, "SELECT id FROM conversations WHERE user_id=?", (user_id,)).fetchall()]
            for cid in ids:
                self._run(c, "DELETE FROM turns WHERE conversation_id=?", (cid,))
            self._run(c, "DELETE FROM conversations WHERE user_id=?", (user_id,))
        return len(ids)


_STORES: dict[tuple, ChatStore] = {}
_STORES_LOCK = threading.Lock()


def get_store(database_url: str = "", sqlite_path: str = "") -> ChatStore:
    """One store per database, shared across Streamlit reruns."""
    key = (database_url, sqlite_path)
    with _STORES_LOCK:
        if key not in _STORES:
            _STORES[key] = ChatStore(database_url, sqlite_path or ":memory:")
        return _STORES[key]
