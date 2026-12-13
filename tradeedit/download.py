import inspect, os, re, sys
from pathlib import Path

import requests

PRIVATE = "This Google Drive file is private. Set sharing to Anyone with the link, then send the link again."
_ID = re.compile(r"(?:/file/(?:u/\d+/)?d/|[?&]id=)([-\w]{10,})")
_PRIVATE_MARK = re.compile(r"access denied|sign in|you need access|request access|cannot retrieve the public link|not found or isn't public|permission", re.I)

def _file_id(url):
    m = _ID.search(url)
    return m.group(1) if m else None

def _is_html(head, content_type=""):
    if "text/html" in (content_type or "").lower():
        return True
    s = (head or b"").lstrip()[:64].lower()
    return s.startswith(b"<!doctype html") or s.startswith(b"<html")

def _fail(detail=""):
    detail = (detail or "").strip()
    if _PRIVATE_MARK.search(detail):
        raise RuntimeError(PRIVATE)
    raise RuntimeError(("Couldn't download the Google Drive file. " + detail).strip()[:500])

def _gdown(url, dest):
    import gdown
    kwargs = {"url": url, "output": str(dest), "quiet": True}
    sig = inspect.signature(gdown.download).parameters
    if "fuzzy" in sig:
        kwargs["fuzzy"] = True
    if "use_cookies" in sig:
        kwargs["use_cookies"] = False
    return gdown.download(**kwargs)

def _write_stream(resp, dest):
    ctype = resp.headers.get("content-type", "")
    it = resp.iter_content(1 << 20)
    first = next(it, b"")
    if _is_html(first, ctype):
        text = (first + b"".join(it)).decode("utf-8", "replace")
        uuid = re.search(r'name="uuid"\s+value="([^"]+)"', text)
        confirm = re.search(r'name="confirm"\s+value="([^"]+)"', text)
        fid = re.search(r'name="id"\s+value="([^"]+)"', text)
        if confirm or uuid:
            return {"retry": True, "id": fid.group(1) if fid else None, "confirm": confirm.group(1) if confirm else "t", "uuid": uuid.group(1) if uuid else None}
        if _PRIVATE_MARK.search(text) or "accounts.google.com" in text.lower():
            raise RuntimeError(PRIVATE)
        raise RuntimeError(PRIVATE)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with open(dest, "wb") as f:
        if first:
            f.write(first)
        for chunk in it:
            if chunk:
                f.write(chunk)
    return {"retry": False}

def _direct(file_id, dest):
    params = {"id": file_id, "export": "download", "confirm": "t"}
    url = "https://drive.usercontent.google.com/download"
    for _ in range(3):
        with requests.get(url, params=params, stream=True, timeout=300, allow_redirects=True) as r:
            r.raise_for_status()
            info = _write_stream(r, dest)
        if not info.get("retry"):
            return dest
        params = {"id": info.get("id") or file_id, "export": "download", "confirm": info.get("confirm") or "t"}
        if info.get("uuid"):
            params["uuid"] = info["uuid"]
    raise RuntimeError(PRIVATE)

def _ok(dest):
    if not dest.exists() or dest.stat().st_size < 64:
        return False
    head = dest.read_bytes()[:256]
    if _is_html(head):
        dest.unlink(missing_ok=True)
        return False
    return True

def fetch(url, outdir, section=None):
    """Download a link to outdir/source.mp4. Google Drive links via gdown (Python API), then a direct Drive fallback. Everything else via yt-dlp."""
    import subprocess
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    dest = outdir / "source.mp4"
    if re.search(r"drive\.google\.com|docs\.google\.com", url):
        errors = []
        try:
            _gdown(url, dest)
            if _ok(dest):
                return dest
            errors.append("gdown saved a webpage, not a video")
        except Exception as e:
            errors.append(str(e) or type(e).__name__)
            dest.unlink(missing_ok=True)
        fid = _file_id(url)
        if fid:
            try:
                _direct(fid, dest)
                if _ok(dest):
                    return dest
                errors.append("direct download saved a webpage, not a video")
            except Exception as e:
                errors.append(str(e) or type(e).__name__)
                dest.unlink(missing_ok=True)
        _fail(" | ".join(errors) or "no file id in the link")
    yt = bool(re.search(r"youtube\.com|youtu\.be", url))
    # YouTube bot-checks datacenter IPs on the default web client; other player clients often still work.
    clients = [None, "android_vr", "tv_simply,mweb", "ios"] if yt else [None]
    tail = ""
    for pc in clients:
        for f in outdir.glob("source.*"):
            f.unlink(missing_ok=True)
        cmd = [sys.executable, "-m", "yt_dlp", "-f", "bv*[height<=1080]+ba/b[height<=1080]/b", "--merge-output-format", "mp4",
               "--no-playlist", "--max-filesize", "3G", "-o", str(outdir / "source.%(ext)s")]
        if section:
            a, b = section
            cmd += ["--download-sections", f"*{a:.2f}-{b:.2f}" if b else f"*{a:.2f}-inf"]
        if pc:
            cmd += ["--extractor-args", f"youtube:player_client={pc}"]
        if yt and os.environ.get("YT_COOKIES"):   # optional GitHub secret: cookies.txt text, for when YouTube bot-checks GitHub servers
            ck = outdir / "cookies.txt"; ck.write_text(os.environ["YT_COOKIES"]); cmd += ["--cookies", str(ck)]
        p = subprocess.run(cmd + [url], capture_output=True, text=True)
        if p.returncode == 0 and any(outdir.glob("source.*")):
            break
        tail = (p.stderr or p.stdout or "")[-400:]
    else:
        hint = " YouTube often blocks GitHub's servers (bot check). Try a Google Drive link or upload a file under 20 MB." if yt else ""
        raise RuntimeError(f"Download failed: {tail.strip()}{hint}")
    found = sorted(outdir.glob("source.*"))
    if not found:
        raise RuntimeError("Download produced no file")
    return found[0]
