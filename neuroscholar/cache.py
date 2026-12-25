"""SQLite store of every paper the agent has ever fetched.

It acts as the local "knowledge base": each new question is answered from live search
results *plus* anything cached from earlier questions. On hosts with an ephemeral disk the
cache simply starts empty after a restart - nothing breaks.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path

from .tools import Paper


class PaperCache:
    def __init__(self, path: str = ":memory:"):
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._lock = threading.Lock()
        with self._lock:
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS papers ("
                "uid TEXT PRIMARY KEY, dedup TEXT, data TEXT NOT NULL, fetched_at REAL)"
            )
            self._conn.execute("CREATE INDEX IF NOT EXISTS idx_dedup ON papers(dedup)")
            self._conn.commit()

    def upsert(self, papers: list[Paper]) -> int:
        """Insert papers (de-duplicated by DOI/PMID/title). Returns how many were new."""
        new = 0
        with self._lock:
            for p in papers:
                key = p.dedup_key()
                exists = self._conn.execute(
                    "SELECT 1 FROM papers WHERE uid=? OR dedup=?", (p.uid, key)).fetchone()
                if exists:
                    continue
                self._conn.execute(
                    "INSERT INTO papers(uid, dedup, data, fetched_at) VALUES (?,?,?,?)",
                    (p.uid, key, json.dumps(p.to_dict()), time.time()))
                new += 1
            self._conn.commit()
        return new

    def all_papers(self) -> list[Paper]:
        with self._lock:
            rows = self._conn.execute("SELECT data FROM papers ORDER BY fetched_at DESC").fetchall()
        return [Paper.from_dict(json.loads(r[0])) for r in rows]

    def count(self) -> int:
        with self._lock:
            return self._conn.execute("SELECT COUNT(*) FROM papers").fetchone()[0]


_CACHES: dict[str, PaperCache] = {}
_CACHES_LOCK = threading.Lock()


def get_cache(path: str) -> PaperCache:
    """Process-wide singleton per database path (Streamlit re-runs the script often)."""
    with _CACHES_LOCK:
        if path not in _CACHES:
            try:
                _CACHES[path] = PaperCache(path)
            except (OSError, sqlite3.Error):  # read-only filesystem -> fall back to memory
                _CACHES[path] = PaperCache(":memory:")
        return _CACHES[path]
