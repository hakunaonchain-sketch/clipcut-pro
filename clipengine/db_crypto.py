"""Fernet encryption helper for clipengine.sqlite on the GitHub data branch.

Matches clipengine/store.py's STORE_KEY pattern so no unencrypted SQLite database
is ever committed to a public repository's data branch.
"""
from __future__ import annotations

import os
import sqlite3
import sys
from pathlib import Path
from typing import Optional


def checkpoint_sqlite(db_path: str | Path) -> None:
    """Flush SQLite WAL into the main DB file and remove -wal/-shm sidecars."""
    p = Path(db_path)
    if p.exists():
        conn = sqlite3.connect(str(p), timeout=30)
        try:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        finally:
            conn.close()
    for suffix in ("-wal", "-shm"):
        sidecar = Path(str(p) + suffix)
        if sidecar.exists():
            try:
                sidecar.unlink()
            except OSError:
                pass


def _get_fernet(key: Optional[str] = None):
    raw_key = (key if key is not None else os.environ.get("STORE_KEY", "")).strip()
    if not raw_key:
        return None
    from cryptography.fernet import Fernet
    return Fernet(raw_key.encode("utf-8"))


def encrypt_db(
    db_path: str | Path,
    enc_path: Optional[str | Path] = None,
    key: Optional[str] = None,
    remove_plain: bool = False,
) -> Optional[Path]:
    """Checkpoint SQLite DB and encrypt it to <db_path>.enc using STORE_KEY.

    If STORE_KEY is unset (e.g. local dev), returns None without failing.
    """
    src = Path(db_path)
    if not src.exists():
        return None
    checkpoint_sqlite(src)
    f = _get_fernet(key)
    if f is None:
        return None
    dst = Path(enc_path) if enc_path else Path(str(src) + ".enc")
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(dst) + ".tmp")
    tmp.write_bytes(f.encrypt(src.read_bytes()))
    tmp.replace(dst)
    if remove_plain:
        try:
            src.unlink()
        except OSError:
            pass
    return dst


def decrypt_db(
    enc_path: str | Path,
    db_path: Optional[str | Path] = None,
    key: Optional[str] = None,
) -> Optional[Path]:
    """Decrypt <db_path>.enc to <db_path> using STORE_KEY."""
    src = Path(enc_path)
    if not src.exists():
        return None
    f = _get_fernet(key)
    if f is None:
        raise RuntimeError("Encrypted database exists but STORE_KEY is not set.")
    if db_path is not None:
        dst = Path(db_path)
    elif str(src).endswith(".enc"):
        dst = Path(str(src)[:-4])
    else:
        dst = src.with_suffix(".sqlite")
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(dst) + ".tmp")
    tmp.write_bytes(f.decrypt(src.read_bytes()))
    tmp.replace(dst)
    return dst


def main(argv: Optional[list[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) < 2 or args[0] not in ("encrypt", "decrypt"):
        print("Usage: python3 -m clipengine.db_crypto <encrypt|decrypt> <path> [--remove-plain] [--require-key]", file=sys.stderr)
        return 2
    action, target = args[0], args[1]
    remove_plain = "--remove-plain" in args[2:]
    require_key = "--require-key" in args[2:]

    if action == "encrypt":
        if require_key and not (os.environ.get("STORE_KEY") or "").strip():
            print("ERROR: STORE_KEY is required to encrypt clipengine.sqlite for data branch.", file=sys.stderr)
            return 1
        out = encrypt_db(target, remove_plain=remove_plain)
        print(f"Encrypted -> {out}" if out else "Skipped encryption (missing DB or STORE_KEY).")
        return 0

    out = decrypt_db(target)
    print(f"Decrypted -> {out}" if out else "No encrypted DB found; starting fresh.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
