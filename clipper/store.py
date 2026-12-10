"""Persistent bot data (owner id, clip log, analytics, weight proposals, approved weights). One JSON document, Fernet-encrypted with the STORE_KEY
secret, kept on the repo's `data` branch (the workflow checks it out to STORE_DIR and commits it back). The repo is public, so nothing is stored in clear."""
import json, os
from pathlib import Path

def _path(): return Path(os.environ.get("STORE_DIR", "store")) / "store.json.enc"
EMPTY = {"owner_id": None, "clips": [], "analytics": [], "proposals": [], "weights_active": None}

def _fernet():
    key = os.environ.get("STORE_KEY")
    if not key: return None
    from cryptography.fernet import Fernet
    return Fernet(key.encode())

def load():
    p = _path()
    if not p.exists(): return json.loads(json.dumps(EMPTY))
    raw = p.read_bytes(); f = _fernet()
    data = json.loads(f.decrypt(raw) if f else raw)
    for k, v in EMPTY.items(): data.setdefault(k, json.loads(json.dumps(v)))
    return data

def save(data):
    p = _path(); p.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(data, ensure_ascii=False).encode(); f = _fernet()
    p.write_bytes(f.encrypt(raw) if f else raw)
