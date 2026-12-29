import json
import os
import sqlite3
import subprocess
import threading
from pathlib import Path

import pytest
from cryptography.fernet import Fernet

from clipengine import store_sync


def _git(cwd, *args):
    return subprocess.run(["git", *args], cwd=str(cwd), check=True, capture_output=True, text=True).stdout.strip()


def _make_db(path, jobs=(), settings=(), seen=()):
    path = Path(path)
    if path.exists():
        path.unlink()
    c = sqlite3.connect(str(path))
    c.execute("CREATE TABLE jobs (job_id TEXT PRIMARY KEY, status TEXT NOT NULL, updated_at REAL NOT NULL)")
    c.execute("CREATE TABLE settings (key TEXT PRIMARY KEY, value TEXT NOT NULL, updated_at REAL NOT NULL)")
    c.execute("CREATE TABLE seen_videos (video_id TEXT PRIMARY KEY, status TEXT NOT NULL, seen_at REAL NOT NULL)")
    c.executemany("INSERT INTO jobs VALUES (?, ?, ?)", jobs)
    c.executemany("INSERT INTO settings VALUES (?, ?, ?)", settings)
    c.executemany("INSERT INTO seen_videos VALUES (?, ?, ?)", seen)
    c.commit()
    c.close()


def _rows(path, table):
    c = sqlite3.connect(str(path))
    try:
        return sorted(c.execute(f"SELECT * FROM {table}").fetchall())
    finally:
        c.close()


@pytest.fixture
def key(monkeypatch):
    k = Fernet.generate_key().decode()
    monkeypatch.setenv("STORE_KEY", k)
    return k


class Env:
    """A bare remote with a data branch, and checkouts that mimic the workflow's store worktree."""

    def __init__(self, root: Path, key: str):
        self.root = root
        self.key = key
        self.remote = root / "remote.git"
        _git(root, "init", "-q", "--bare", str(self.remote))
        seed = root / "seed"
        seed.mkdir()
        _make_db(seed / "clipengine.sqlite", jobs=[("old1", "done", 1.0)], settings=[("last_digest_run_at", "1", 1.0)])
        self._encrypt(seed / "clipengine.sqlite", seed / "clipengine.sqlite.enc")
        (seed / "clipengine.sqlite").unlink()
        (seed / "store.json.enc").write_bytes(Fernet(key.encode()).encrypt(json.dumps({"tg_offset": 10}).encode()))
        _git(seed, "init", "-q", "-b", "data")
        _git(seed, "add", "-A")
        _git(seed, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "seed")
        _git(seed, "push", "-q", str(self.remote), "data:data")

    def _encrypt(self, src, dst):
        Path(dst).write_bytes(Fernet(self.key.encode()).encrypt(Path(src).read_bytes()))

    def checkout(self, name):
        d = self.root / name
        d.mkdir()
        store = d / "store"
        _git(d, "clone", "-q", "-b", "data", str(self.remote), "store")
        (store / "clipengine.sqlite").write_bytes(
            Fernet(self.key.encode()).decrypt((store / "clipengine.sqlite.enc").read_bytes())
        )
        store_sync.snapshot(store)
        return store

    def read_remote(self, name):
        d = self.root / f"read-{name}"
        _git(self.root, "clone", "-q", "-b", "data", str(self.remote), d.name)
        db = self.root / f"{name}-db.sqlite"
        db.write_bytes(Fernet(self.key.encode()).decrypt((d / "clipengine.sqlite.enc").read_bytes()))
        js = json.loads(Fernet(self.key.encode()).decrypt((d / "store.json.enc").read_bytes()))
        files = sorted(p.name for p in d.iterdir() if p.name != ".git")
        return db, js, files


def _edit(db, sql, args=()):
    c = sqlite3.connect(str(db))
    c.execute(sql, args)
    c.commit()
    c.close()


def test_poller_save_merges_digest_changes_instead_of_failing(tmp_path, key, monkeypatch):
    env = Env(tmp_path, key)
    poller = env.checkout("poller")
    digest = env.checkout("digest")

    # digest runs during the poller session and saves first (this used to make the poller push fail)
    _edit(digest / "clipengine.sqlite", "UPDATE settings SET value='99', updated_at=99 WHERE key='last_digest_run_at'")
    _edit(digest / "clipengine.sqlite", "INSERT INTO seen_videos VALUES ('digestvid', 'analyzed', 5)")
    monkeypatch.setenv("STORE_DIR", str(digest))
    monkeypatch.setenv("CLIPENGINE_DB", str(digest / "clipengine.sqlite"))
    assert store_sync.save(digest, message="daily digest state update", encrypt_sqlite=True, prefer="theirs") == "saved"

    # poller processed jobs and advanced the Telegram offset
    _edit(poller / "clipengine.sqlite", "INSERT INTO jobs VALUES ('new1', 'done', 50)")
    (poller / "store.json.enc").write_bytes(Fernet(key.encode()).encrypt(json.dumps({"tg_offset": 42}).encode()))
    monkeypatch.setenv("CLIPENGINE_DB", str(poller / "clipengine.sqlite"))
    assert store_sync.save(poller, message="store update", encrypt_sqlite=True) == "saved"

    db, js, files = env.read_remote("a")
    assert [r[0] for r in _rows(db, "jobs")] == ["new1", "old1"]
    assert _rows(db, "settings") == [("last_digest_run_at", "99", 99.0)]
    assert _rows(db, "seen_videos") == [("digestvid", "analyzed", 5.0)]
    assert js["tg_offset"] == 42
    assert files == ["clipengine.sqlite.enc", "store.json.enc"]


def test_digest_save_after_poller_keeps_poller_jobs(tmp_path, key, monkeypatch):
    env = Env(tmp_path, key)
    poller = env.checkout("poller")
    digest = env.checkout("digest")
    _edit(poller / "clipengine.sqlite", "INSERT INTO jobs VALUES ('p1', 'done', 20)")
    monkeypatch.setenv("CLIPENGINE_DB", str(poller / "clipengine.sqlite"))
    assert store_sync.save(poller, encrypt_sqlite=True) == "saved"
    _edit(digest / "clipengine.sqlite", "INSERT INTO seen_videos VALUES ('d1', 'new', 3)")
    monkeypatch.setenv("CLIPENGINE_DB", str(digest / "clipengine.sqlite"))
    assert store_sync.save(digest, encrypt_sqlite=True, prefer="theirs") == "saved"
    db, _, _ = env.read_remote("b")
    assert [r[0] for r in _rows(db, "jobs")] == ["old1", "p1"]
    assert _rows(db, "seen_videos") == [("d1", "new", 3.0)]


def test_concurrent_saves_keep_both_sides(tmp_path, key):
    env = Env(tmp_path, key)
    a = env.checkout("a")
    b = env.checkout("b")
    _edit(a / "clipengine.sqlite", "INSERT INTO jobs VALUES ('ja', 'done', 30)")
    _edit(b / "clipengine.sqlite", "INSERT INTO seen_videos VALUES ('vb', 'new', 30)")
    results = {}

    def run(name, store, prefer):
        e = dict(os.environ, STORE_DIR=str(store), CLIPENGINE_DB=str(store / "clipengine.sqlite"), STORE_KEY=key)
        p = subprocess.run(
            ["python3", "-m", "clipengine.store_sync", "save", "--encrypt-sqlite", "--prefer", prefer],
            cwd=str(Path(__file__).resolve().parents[1]), env=e, capture_output=True, text=True,
        )
        results[name] = (p.returncode, p.stdout, p.stderr)

    ts = [threading.Thread(target=run, args=("a", a, "ours")), threading.Thread(target=run, args=("b", b, "theirs"))]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert all(rc == 0 for rc, _, _ in results.values()), results
    db, _, _ = env.read_remote("c")
    assert "ja" in [r[0] for r in _rows(db, "jobs")]
    assert "vb" in [r[0] for r in _rows(db, "seen_videos")]


def test_plain_save_without_conflict_and_no_plain_db_committed(tmp_path, key, monkeypatch):
    env = Env(tmp_path, key)
    poller = env.checkout("poller")
    _edit(poller / "clipengine.sqlite", "INSERT INTO jobs VALUES ('solo', 'done', 9)")
    monkeypatch.setenv("CLIPENGINE_DB", str(poller / "clipengine.sqlite"))
    assert store_sync.save(poller, encrypt_sqlite=True) == "saved"
    db, _, files = env.read_remote("d")
    assert "solo" in [r[0] for r in _rows(db, "jobs")]
    assert "clipengine.sqlite" not in files


def test_merge_keeps_new_tables_and_deletions(tmp_path):
    base = tmp_path / "base.sqlite"
    ours = tmp_path / "ours.sqlite"
    theirs = tmp_path / "theirs.sqlite"
    _make_db(base, seen=[("s1", "new", 1), ("s2", "new", 1)])
    _make_db(ours, seen=[("s1", "new", 1)])  # poller removed s2
    c = sqlite3.connect(str(ours))
    c.execute("CREATE TABLE old_interview_seen (key TEXT PRIMARY KEY, video_id TEXT NOT NULL, seen_at REAL NOT NULL)")
    c.execute("INSERT INTO old_interview_seen VALUES ('moment:x:1:2', 'x', 5)")
    c.commit()
    c.close()
    _make_db(theirs, seen=[("s1", "new", 1), ("s2", "new", 1), ("s3", "new", 2)])  # digest added s3
    out = tmp_path / "out.sqlite"
    store_sync.merge_sqlite(base, ours, theirs, out)
    assert [r[0] for r in _rows(out, "seen_videos")] == ["s1", "s3"]
    assert _rows(out, "old_interview_seen") == [("moment:x:1:2", "x", 5.0)]
