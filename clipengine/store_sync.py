"""Safe persistence of the shared state store (data branch).

The Telegram poller, the daily digest and the source monitor all keep their state in one
encrypted SQLite file (clipengine.sqlite.enc) on the repo's data branch. Each job checks the
branch out when it starts and pushes when it ends. The poller runs for ~5.5 h, so a digest
run almost always pushes in between; the poller's plain `git push` was then rejected
("fetch first") and everything the poller saved during that session was lost.

This module replaces that push:
  python -m clipengine.store_sync snapshot   # right after the store is decrypted at job start
  python -m clipengine.store_sync save --message "store update" [--encrypt-sqlite]

save does a row-level three-way merge (base = snapshot at job start, ours = this job's state,
theirs = whatever is on the data branch now) and retries if another job pushes in between, so
neither side's changes are discarded.
"""
from __future__ import annotations

import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

BASE_DIRNAME = ".store-base"  # kept NEXT TO the store dir, never inside it, so it is never committed
GIT_ID = ["-c", "user.name=ClipCut Pro", "-c", "user.email=hakunaonchain-sketch@users.noreply.github.com"]


def _store_dir() -> Path:
    return Path(os.environ.get("STORE_DIR", "store"))


def _db_path(store: Path) -> Path:
    explicit = (os.environ.get("CLIPENGINE_DB") or "").strip()
    return Path(explicit) if explicit else store / "clipengine.sqlite"


def _git(args: List[str], cwd: Path, check: bool = True) -> subprocess.CompletedProcess:
    p = subprocess.run(["git", *args], cwd=str(cwd), capture_output=True, text=True)
    if check and p.returncode:
        raise RuntimeError(f"git {args}: {p.stderr.strip()}")
    return p


def _rev(cwd: Path, ref: str) -> Optional[str]:
    p = _git(["rev-parse", "-q", "--verify", ref], cwd, check=False)
    return p.stdout.strip() or None


# ---------------------------------------------------------------- snapshot
def _base_dir(store: Path) -> Path:
    explicit = (os.environ.get("STORE_BASE_DIR") or "").strip()
    return Path(explicit) if explicit else store.resolve().parent / BASE_DIRNAME


def snapshot(store: Optional[Path] = None) -> Path:
    store = Path(store or _store_dir())
    base = _base_dir(store)
    if base.exists():
        shutil.rmtree(base)
    base.mkdir(parents=True)
    db = _db_path(store)
    if db.exists():
        from .db_crypto import checkpoint_sqlite
        checkpoint_sqlite(db)
        shutil.copy2(db, base / "clipengine.sqlite")
    js = store / "store.json.enc"
    if js.exists():
        shutil.copy2(js, base / "store.json.enc")
    sha = _rev(store, "HEAD") if (store / ".git").exists() else None
    (base / "base.json").write_text(json.dumps({"sha": sha}), encoding="utf-8")
    return base


# ---------------------------------------------------------------- sqlite merge
def _tables(conn: sqlite3.Connection) -> Dict[str, str]:
    rows = conn.execute(
        "SELECT name, sql FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
    ).fetchall()
    return {r[0]: r[1] for r in rows}


def _columns(conn: sqlite3.Connection, table: str) -> List[Tuple[str, int]]:
    return [(r[1], int(r[5])) for r in conn.execute(f'PRAGMA table_info("{table}")').fetchall()]


def _read_table(path: Optional[Path], table: str):
    if path is None or not Path(path).exists():
        return None
    conn = sqlite3.connect(str(path))
    try:
        if table not in _tables(conn):
            return None
        cols = _columns(conn, table)
        names = [c for c, _ in cols]
        pk = [c for c, p in sorted(cols, key=lambda x: x[1]) if p > 0]
        rows = {}
        for i, r in enumerate(conn.execute(f'SELECT {", ".join(chr(34)+n+chr(34) for n in names)} FROM "{table}"')):
            d = dict(zip(names, r))
            key = tuple(d[c] for c in pk) if pk else tuple(r)
            rows[key] = d
        return {"cols": names, "pk": pk, "rows": rows}
    finally:
        conn.close()


def _recency(row: Optional[dict]) -> float:
    if not row:
        return -1.0
    best = -1.0
    for k in ("updated_at", "seen_at", "added_at", "created_at"):
        v = row.get(k)
        try:
            if v is not None:
                best = max(best, float(v))
        except (TypeError, ValueError):
            pass
    return best


def merge_sqlite(base: Optional[Path], ours: Path, theirs: Path, out: Path, prefer: str = "ours") -> Dict[str, int]:
    """Three-way row merge of SQLite databases. Writes the result to `out` (a copy of `theirs`)."""
    ours, theirs, out = Path(ours), Path(theirs), Path(out)
    if out.exists():
        out.unlink()
    shutil.copy2(theirs, out)
    stats = {"kept_ours": 0, "kept_theirs": 0, "deleted": 0, "conflicts": 0}

    o_conn = sqlite3.connect(str(ours))
    try:
        o_tables = _tables(o_conn)
    finally:
        o_conn.close()
    t_conn = sqlite3.connect(str(theirs))
    try:
        t_tables = _tables(t_conn)
    finally:
        t_conn.close()

    dst = sqlite3.connect(str(out))
    try:
        for table in sorted(set(o_tables) | set(t_tables)):
            if table not in t_tables and table in o_tables:
                dst.execute(o_tables[table])
            o = _read_table(ours, table)
            t = _read_table(theirs, table)
            b = _read_table(base, table)
            if o is None:
                continue  # only theirs has it
            if t is None:
                t = {"cols": o["cols"], "pk": o["pk"], "rows": {}}
            b_rows = b["rows"] if b else {}
            cols = [c for c in o["cols"] if c in t["cols"]] or o["cols"]
            merged: Dict[tuple, dict] = {}
            for key in set(o["rows"]) | set(t["rows"]) | set(b_rows):
                bv, ov, tv = b_rows.get(key), o["rows"].get(key), t["rows"].get(key)
                if ov == tv:
                    pick = ov
                elif ov == bv:
                    pick = tv
                    stats["kept_theirs"] += 1
                elif tv == bv:
                    pick = ov
                    stats["kept_ours"] += 1
                else:
                    stats["conflicts"] += 1
                    if ov is None or tv is None:
                        pick = ov if tv is None else tv  # a modification beats a deletion
                        if bv is None:
                            pick = ov or tv
                    elif _recency(ov) != _recency(tv):
                        pick = ov if _recency(ov) > _recency(tv) else tv
                    else:
                        pick = ov if prefer == "ours" else tv
                if pick is None:
                    if bv is not None:
                        stats["deleted"] += 1
                    continue
                merged[key] = pick
            q = '"' + table + '"'
            dst.execute(f"DELETE FROM {q}")
            if merged:
                collist = ", ".join('"' + c + '"' for c in cols)
                ph = ", ".join("?" for _ in cols)
                dst.executemany(
                    f"INSERT OR REPLACE INTO {q} ({collist}) VALUES ({ph})",
                    [tuple(r.get(c) for c in cols) for r in merged.values()],
                )
        dst.commit()
        dst.execute("PRAGMA wal_checkpoint(TRUNCATE);")
    finally:
        dst.close()
    for suffix in ("-wal", "-shm"):
        p = Path(str(out) + suffix)
        if p.exists():
            p.unlink()
    return stats


# ---------------------------------------------------------------- store.json merge
def _load_json_bytes(raw: Optional[bytes]) -> Optional[dict]:
    if raw is None:
        return None
    key = os.environ.get("STORE_KEY")
    if key:
        from cryptography.fernet import Fernet
        raw = Fernet(key.encode()).decrypt(raw)
    return json.loads(raw)


def _dump_json(data: dict) -> bytes:
    raw = json.dumps(data, ensure_ascii=False).encode()
    key = os.environ.get("STORE_KEY")
    if key:
        from cryptography.fernet import Fernet
        raw = Fernet(key.encode()).encrypt(raw)
    return raw


def merge_store_json(base: Optional[dict], ours: Optional[dict], theirs: Optional[dict]) -> Optional[dict]:
    if ours == theirs:
        return ours
    if ours == base:
        return theirs
    if theirs == base:
        return ours
    out = dict(theirs or {})
    for k, v in (ours or {}).items():
        bv = (base or {}).get(k)
        tv = (theirs or {}).get(k)
        if v == bv:
            continue
        if k == "tg_offset":
            try:
                out[k] = max(int(v or 0), int(tv or 0))
                continue
            except (TypeError, ValueError):
                pass
        out[k] = v
    return out


# ---------------------------------------------------------------- save
def _show(repo: Path, ref: str, name: str) -> Optional[bytes]:
    p = subprocess.run(["git", "show", f"{ref}:{name}"], cwd=str(repo), capture_output=True)
    return p.stdout if p.returncode == 0 else None


def _decrypt_bytes(raw: Optional[bytes], dest: Path) -> Optional[Path]:
    if raw is None:
        return None
    key = os.environ.get("STORE_KEY", "").strip()
    if key:
        from cryptography.fernet import Fernet
        raw = Fernet(key.encode()).decrypt(raw)
    dest.write_bytes(raw)
    return dest


def _ensure_repo(store: Path) -> None:
    if (store / ".git").exists():
        return
    _git(["init", "-q", "-b", "data"], store)
    top = _git(["rev-parse", "--show-toplevel"], store.parent).stdout.strip()
    url = _git(["remote", "get-url", "origin"], Path(top), check=False).stdout.strip()
    if url:
        _git(["remote", "add", "origin", url], store, check=False)
    hdr = _git(["config", "--get", "http.https://github.com/.extraheader"], Path(top), check=False).stdout.strip()
    if hdr:
        _git(["config", "http.https://github.com/.extraheader", hdr], store, check=False)


def save(store: Optional[Path] = None, message: str = "store update", encrypt_sqlite: bool = False,
         prefer: str = "ours", attempts: int = 6, remote: str = "origin", branch: str = "data") -> str:
    store = Path(store or _store_dir())
    db = _db_path(store)
    if encrypt_sqlite and db.exists():
        from .db_crypto import encrypt_db
        if not (os.environ.get("STORE_KEY") or "").strip():
            raise RuntimeError("STORE_KEY is required to encrypt clipengine.sqlite for data branch.")
        encrypt_db(db, remove_plain=True)
    for name in ("clipengine.sqlite", "clipengine.sqlite-wal", "clipengine.sqlite-shm"):
        p = store / name
        if p.exists():
            p.unlink()
    if not (store / "store.json.enc").exists() and not (store / "clipengine.sqlite.enc").exists():
        return "nothing"
    _ensure_repo(store)
    _git(["rm", "-f", "-q", "--ignore-unmatch", "clipengine.sqlite"], store, check=False)

    base_dir = _base_dir(store)
    base_meta = {}
    if (base_dir / "base.json").exists():
        base_meta = json.loads((base_dir / "base.json").read_text(encoding="utf-8"))
    base_sha = base_meta.get("sha")

    # Our final files, kept outside the worktree so checkouts cannot touch them.
    tmp = Path(tempfile.mkdtemp(prefix="store-sync-"))
    ours_db_enc = (store / "clipengine.sqlite.enc").read_bytes() if (store / "clipengine.sqlite.enc").exists() else None
    ours_json = (store / "store.json.enc").read_bytes() if (store / "store.json.enc").exists() else None
    ours_db = _decrypt_bytes(ours_db_enc, tmp / "ours.sqlite")
    base_db = base_dir / "clipengine.sqlite"
    base_db = base_db if base_db.exists() else None
    base_json_raw = (base_dir / "store.json.enc").read_bytes() if (base_dir / "store.json.enc").exists() else None

    try:
        for attempt in range(1, attempts + 1):
            fetched = _git(["fetch", "-q", remote, branch], store, check=False)
            remote_sha = _rev(store, f"{remote}/{branch}") if fetched.returncode == 0 else None
            head = _rev(store, "HEAD")
            if base_sha is None:
                base_sha = head

            if remote_sha is None or remote_sha == base_sha or remote_sha == head:
                # Nobody else pushed since we started: plain save.
                (store / "clipengine.sqlite.enc").write_bytes(ours_db_enc) if ours_db_enc is not None else None
                if ours_json is not None:
                    (store / "store.json.enc").write_bytes(ours_json)
            else:
                # Someone else pushed since we started: merge their state with ours.
                _git(["checkout", "-q", "-f", "-B", branch, f"{remote}/{branch}"], store)
                theirs_db = _decrypt_bytes(_show(store, remote_sha, "clipengine.sqlite.enc"), tmp / "theirs.sqlite")
                theirs_json_raw = _show(store, remote_sha, "store.json.enc")
                if ours_db is not None and theirs_db is not None:
                    merged = tmp / "merged.sqlite"
                    st = merge_sqlite(base_db, ours_db, theirs_db, merged, prefer=prefer)
                    from .db_crypto import encrypt_db
                    enc = encrypt_db(merged)
                    if enc is None:
                        shutil.copy2(merged, store / "clipengine.sqlite.enc")
                    else:
                        shutil.copy2(enc, store / "clipengine.sqlite.enc")
                    print(f"store merge with {remote_sha[:7]}: {st}", flush=True)
                elif ours_db is not None:
                    (store / "clipengine.sqlite.enc").write_bytes(ours_db_enc)
                merged_json = merge_store_json(
                    _load_json_bytes(base_json_raw), _load_json_bytes(ours_json), _load_json_bytes(theirs_json_raw)
                )
                if merged_json is not None:
                    (store / "store.json.enc").write_bytes(_dump_json(merged_json))

            _git(["add", "-A"], store)
            # never commit the snapshot or plain databases
            _git(["rm", "-q", "--cached", "--ignore-unmatch", "clipengine.sqlite"], store, check=False)
            staged = _git(["diff", "--cached", "--name-only"], store).stdout.strip()
            if staged:
                _git([*GIT_ID, "commit", "-q", "-m", message], store)
            elif not _rev(store, "HEAD"):
                return "nothing"
            if remote_sha is not None and _rev(store, "HEAD") == remote_sha:
                return "unchanged"
            push = _git(["push", "-q", remote, f"HEAD:{branch}"], store, check=False)
            if push.returncode == 0:
                return "saved"
            print(f"store push attempt {attempt} failed; retrying with a fresh merge", flush=True)
            time.sleep(min(2 * attempt, 8))
        raise RuntimeError("could not save the state store after several merge attempts")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main(argv: Optional[List[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] not in ("snapshot", "save"):
        print("usage: python -m clipengine.store_sync snapshot | save [--message MSG] [--encrypt-sqlite] [--prefer ours|theirs]", file=sys.stderr)
        return 2
    if args[0] == "snapshot":
        snapshot()
        print("store snapshot saved")
        return 0
    message = "store update"
    if "--message" in args:
        message = args[args.index("--message") + 1]
    prefer = "ours"
    if "--prefer" in args:
        prefer = args[args.index("--prefer") + 1]
    res = save(message=message, encrypt_sqlite="--encrypt-sqlite" in args, prefer=prefer)
    print(f"store save: {res}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
