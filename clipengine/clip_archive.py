"""Durable encrypted storage for delivered clips, used by the Thumbnail button after a poller restart.

Clips are stored byte-for-byte as GitHub release assets. The repository is public, so uploads are
always encrypted with STORE_KEY; if the key is missing, nothing is uploaded.
"""
from __future__ import annotations

import os
import re
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

RELEASE_TAG = "clipcut-thumbnail-archive"
API = "https://api.github.com"
UPLOADS = "https://uploads.github.com"
RETENTION_DAYS = 30
MAX_ASSETS = 200
MAX_TOTAL_BYTES = 4 * 1024 * 1024 * 1024
_ASSET_RE = re.compile(r"^clipcut-thumb-[A-Za-z0-9_-]+\.mp4\.enc$")
_LOCK = threading.RLock()
_release_ids: Dict[str, int] = {}


class ArchiveError(RuntimeError):
    pass


def enabled() -> bool:
    return all((os.environ.get(k) or "").strip() for k in ("CLIP_ARCHIVE_TOKEN", "CLIP_ARCHIVE_REPO", "STORE_KEY"))


def asset_name(chat_id: Any, message_id: Any, job_id: Any, idx: int) -> str:
    def safe(v: Any) -> str:
        return re.sub(r"[^A-Za-z0-9-]", "-", str(v if v is not None else "none"))
    return f"clipcut-thumb-c{safe(chat_id)}_m{safe(message_id)}_j{safe(job_id)}_i{int(idx)}.mp4.enc"


def _fernet():
    from cryptography.fernet import Fernet
    key = (os.environ.get("STORE_KEY") or "").strip()
    if not key:
        raise ArchiveError("STORE_KEY is not set; clip archive is disabled")
    return Fernet(key.encode("utf-8"))


def _repo() -> str:
    repo = (os.environ.get("CLIP_ARCHIVE_REPO") or "").strip()
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo):
        raise ArchiveError("clip archive repository is not configured")
    return repo


def _req(method: str, path_or_url: str, **kw):
    url = path_or_url if path_or_url.startswith("https://") else f"{API}/repos/{_repo()}{path_or_url}"
    headers = {
        "Authorization": f"Bearer {(os.environ.get('CLIP_ARCHIVE_TOKEN') or '').strip()}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    headers.update(kw.pop("headers", {}))
    timeout = kw.pop("timeout", 60)
    return requests.request(method, url, headers=headers, timeout=timeout, **kw)


def _check(r, what: str, ok=(200, 201, 204)):
    if r.status_code not in ok:
        raise ArchiveError(f"{what} failed (HTTP {r.status_code})")
    return r


def _release_id(create: bool = False) -> Optional[int]:
    repo = _repo()
    if repo in _release_ids:
        return _release_ids[repo]
    r = _req("GET", f"/releases/tags/{RELEASE_TAG}")
    if r.status_code == 404:
        if not create:
            return None
        r = _req("POST", "/releases", json={
            "tag_name": RELEASE_TAG,
            "target_commitish": "main",
            "name": "ClipCut Pro encrypted clip archive",
            "body": "Encrypted copies of recently delivered clips, used by the Thumbnail button. Old clips are deleted automatically.",
            "draft": False,
            "prerelease": True,
            "make_latest": "false",
        })
        if r.status_code == 422:  # created concurrently
            r = _req("GET", f"/releases/tags/{RELEASE_TAG}")
    _check(r, "finding clip archive")
    rid = int(r.json()["id"])
    _release_ids[repo] = rid
    return rid


def _list_assets(rid: int) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for page in range(1, 21):
        r = _req("GET", f"/releases/{rid}/assets", params={"per_page": 100, "page": page})
        _check(r, "listing clip archive")
        batch = r.json()
        out.extend(a for a in batch if _ASSET_RE.fullmatch(str(a.get("name") or "")))
        if len(batch) < 100:
            break
    return out


def _age_seconds(a: Dict[str, Any], now: float) -> float:
    try:
        dt = datetime.fromisoformat(str(a.get("created_at")).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return now - dt.timestamp()
    except (TypeError, ValueError):
        return 0.0


def _delete(asset: Dict[str, Any]) -> None:
    r = _req("DELETE", f"/releases/assets/{int(asset['id'])}")
    _check(r, "deleting archived clip", ok=(204, 404))


def cleanup(rid: Optional[int] = None, protect: str = "") -> int:
    """Delete expired archive assets and trim the oldest ones if size limits are exceeded."""
    with _LOCK:
        rid = rid or _release_id(create=False)
        if rid is None:
            return 0
        assets = _list_assets(rid)
        assets.sort(key=lambda a: (a.get("name") == protect, str(a.get("created_at") or "")), reverse=True)
        now = time.time()
        kept = 0
        total = 0
        deleted = 0
        for a in assets:
            size = int(a.get("size") or 0)
            expired = _age_seconds(a, now) > RETENTION_DAYS * 86400
            over = kept + 1 > MAX_ASSETS or total + size > MAX_TOTAL_BYTES
            if a.get("name") != protect and (expired or over):
                _delete(a)
                deleted += 1
            else:
                kept += 1
                total += size
        return deleted


def _check_name(name: str) -> None:
    if not _ASSET_RE.fullmatch(name or ""):
        raise ArchiveError("invalid clip archive name")


def save_clip(path: str | Path, name: str) -> None:
    """Encrypt and upload the exact delivered clip. Raises ArchiveError on failure."""
    _check_name(name)
    encrypted = _fernet().encrypt(Path(path).read_bytes())
    with _LOCK:
        last: Optional[Exception] = None
        for attempt in range(3):
            try:
                rid = _release_id(create=True)
                existing = [a for a in _list_assets(rid) if a.get("name") == name]
                if existing and existing[0].get("state") == "uploaded" and int(existing[0].get("size") or 0) == len(encrypted):
                    # Already stored earlier in this process or a previous attempt.
                    last = None
                    break
                for a in existing:
                    _delete(a)
                r = _req(
                    "POST", f"{UPLOADS}/repos/{_repo()}/releases/{rid}/assets",
                    params={"name": name},
                    headers={"Content-Type": "application/octet-stream"},
                    data=encrypted, timeout=300,
                )
                if r.status_code == 404:
                    _release_ids.pop(_repo(), None)
                _check(r, "uploading clip archive")
                data = r.json()
                if data.get("state") != "uploaded" or int(data.get("size") or 0) != len(encrypted):
                    raise ArchiveError("uploading clip archive returned an incomplete asset")
                last = None
                break
            except requests.RequestException as exc:
                last = ArchiveError(f"clip archive network error ({type(exc).__name__})")
            except ArchiveError as exc:
                last = exc
            if attempt < 2:
                time.sleep(2 * (attempt + 1))
        if last is not None:
            raise last
        try:
            cleanup(protect=name)
        except Exception as exc:
            print(f"clip archive cleanup failed: {type(exc).__name__}", flush=True)


def restore_clip(name: str, dest: str | Path) -> Path:
    """Download and decrypt an archived clip into dest."""
    _check_name(name)
    f = _fernet()
    dest = Path(dest)
    last: Optional[Exception] = None
    for attempt in range(2):
        try:
            rid = _release_id(create=False)
            if rid is None:
                raise ArchiveError("clip archive does not exist")
            match = next((a for a in _list_assets(rid) if a.get("name") == name and a.get("state") == "uploaded"), None)
            if match is None:
                raise ArchiveError("clip is not in the archive")
            r = _req("GET", f"/releases/assets/{int(match['id'])}",
                     headers={"Accept": "application/octet-stream"}, timeout=300)
            _check(r, "downloading clip archive")
            plain = f.decrypt(r.content)
            if not plain:
                raise ArchiveError("archived clip is empty")
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_name(dest.name + ".part")
            tmp.write_bytes(plain)
            tmp.replace(dest)
            return dest
        except requests.RequestException as exc:
            last = ArchiveError(f"clip archive network error ({type(exc).__name__})")
        if attempt == 0:
            time.sleep(1)
    raise last or ArchiveError("could not restore clip")
