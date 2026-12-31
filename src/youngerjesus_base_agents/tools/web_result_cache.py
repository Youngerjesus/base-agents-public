"""같은 프로필의 같은 요청을 합친다. 실패·대체 결과는 보관하지 않는다."""

from concurrent.futures import Future
from contextlib import closing
from hashlib import sha256
import json
import os
import sqlite3
from threading import Lock
import time


class WebCache:
    def __init__(self, home, ttl):
        self.path = home / "cache" / "web.sqlite3"
        self.ttl = ttl
        self.lock = Lock()
        self.pending = {}

    def load(self, key, fetch):
        digest = sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
        with self.lock:
            pending = self.pending.get(digest)
            if not pending:
                future = self.pending[digest] = Future()
        if pending:
            return pending.result()[0], "shared"
        try:
            data, state = self.cached(digest, fetch)
            future.set_result((data, state))
            return data, state
        except BaseException as exc:
            future.set_exception(exc)
            raise
        finally:
            with self.lock:
                self.pending.pop(digest, None)

    def cached(self, digest, fetch):
        if not self.ttl:
            return fetch(), "miss"
        self.path.parent.mkdir(mode=0o700, exist_ok=True)
        if self.path.parent.is_symlink() or self.path.is_symlink():
            raise ValueError("웹 캐시 경로를 확인하세요")
        fd = os.open(self.path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        os.close(fd)
        with closing(sqlite3.connect(self.path)) as db:
            db.execute("CREATE TABLE IF NOT EXISTS entries (id TEXT PRIMARY KEY, at REAL, data TEXT)")
            row = db.execute("SELECT data FROM entries WHERE id=? AND at>?",
                             (digest, time.time()-self.ttl)).fetchone()
            if row:
                return json.loads(row[0]), "hit"
            data = fetch()
            if not data.get("rescue"):
                with db:
                    db.execute("DELETE FROM entries WHERE at<=?", (time.time()-self.ttl,))
                    db.execute("INSERT OR REPLACE INTO entries VALUES(?,?,?)",
                               (digest, time.time(), json.dumps(data, ensure_ascii=False)))
            return data, "miss"
