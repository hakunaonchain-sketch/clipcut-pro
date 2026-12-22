"""Multi-input media ingestion: YouTube, X/Twitter, Google Drive and direct video links, uploaded videos, and long-form podcasts.

Handles:
- YouTube downloads via yt-dlp selecting native 16:9 up to 1080p when available.
- X/Twitter post videos and other direct links via yt-dlp; Google Drive via gdown + direct fallback.
- Local uploaded video or audio files.
- Reliable ffprobe metadata inspection.
- 16 kHz mono WAV/MP3 audio extraction for speech-to-text.
- Silence-aware audio chunking for long podcasts (>20 MB or >25 min) while preserving
  exact global timestamp offsets across chunks.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple


class IngestError(RuntimeError):
    """Raised when downloading, probing, or extracting media fails."""


@dataclass
class MediaInfo:
    source_path: Path
    source_type: str  # "youtube" | "x" | "drive" | "direct" | "upload" | "audio"
    source_url: Optional[str] = None
    title: str = ""
    channel: str = ""
    channel_handle: str = ""
    width: int = 0
    height: int = 0
    fps: float = 0.0
    duration: float = 0.0
    has_video: bool = False
    has_audio: bool = False
    aspect_ratio: float = 0.0
    file_size_bytes: int = 0
    extra: Dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "source_path": str(self.source_path),
            "source_type": self.source_type,
            "source_url": self.source_url,
            "title": self.title,
            "channel": self.channel,
            "channel_handle": self.channel_handle,
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
            "duration": self.duration,
            "has_video": self.has_video,
            "has_audio": self.has_audio,
            "aspect_ratio": self.aspect_ratio,
            "file_size_bytes": self.file_size_bytes,
            "extra": self.extra,
        }


@dataclass
class AudioChunk:
    path: Path
    offset_s: float
    duration_s: float
    index: int


YOUTUBE_RE = re.compile(
    r"https?://(?:www\.|m\.)?(?:youtube\.com/(?:watch\?(?:[^\s#]*&)?v=|shorts/|live/|embed/)|youtu\.be/)[A-Za-z0-9_-]{6,}[^\s]*",
    re.IGNORECASE,
)


def is_youtube_url(text: str) -> bool:
    return bool(YOUTUBE_RE.search(text or ""))


def _require_tool(name: str) -> str:
    found = shutil.which(name)
    if not found:
        raise IngestError(f"Required system dependency '{name}' is not installed or not in PATH.")
    return found


def _run(cmd: List[str], timeout: int = 1800) -> subprocess.CompletedProcess:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise IngestError(f"Command timed out after {timeout}s: {' '.join(cmd[:4])}") from exc
    except FileNotFoundError as exc:
        raise IngestError(f"Executable not found: {cmd[0]}") from exc
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()[-600:]
        raise IngestError(f"Command failed (rc={proc.returncode}): {err}")
    return proc


def _parse_fps(rate_str: str) -> float:
    if not rate_str or rate_str == "0/0":
        return 0.0
    if "/" in rate_str:
        num, den = rate_str.split("/", 1)
        try:
            d = float(den)
            return round(float(num) / d, 3) if d else 0.0
        except ValueError:
            return 0.0
    try:
        return round(float(rate_str), 3)
    except ValueError:
        return 0.0


def probe_media(path: str | Path) -> MediaInfo:
    """Inspect a local media file with ffprobe and return normalized MediaInfo."""
    _require_tool("ffprobe")
    p = Path(path)
    if not p.exists() or not p.is_file():
        raise IngestError(f"Media file does not exist: {p}")

    proc = _run(
        [
            "ffprobe",
            "-v", "error",
            "-print_format", "json",
            "-show_format",
            "-show_streams",
            str(p),
        ],
        timeout=60,
    )
    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise IngestError(f"ffprobe returned invalid JSON for {p.name}") from exc

    streams = data.get("streams") or []
    fmt = data.get("format") or {}
    vstream = next((s for s in streams if s.get("codec_type") == "video"), None)
    astream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    width = int(vstream.get("width") or 0) if vstream else 0
    height = int(vstream.get("height") or 0) if vstream else 0
    fps = _parse_fps(vstream.get("avg_frame_rate") or vstream.get("r_frame_rate") or "") if vstream else 0.0
    try:
        duration = float(fmt.get("duration") or (vstream or astream or {}).get("duration") or 0.0)
    except (TypeError, ValueError):
        duration = 0.0
    if duration <= 0:
        raise IngestError(f"Could not determine valid media duration for {p.name}")

    aspect = round(width / height, 4) if width > 0 and height > 0 else 0.0
    tags = fmt.get("tags") or {}

    return MediaInfo(
        source_path=p.resolve(),
        source_type="upload" if vstream else "audio",
        title=str(tags.get("title") or p.stem),
        width=width,
        height=height,
        fps=fps,
        duration=duration,
        has_video=vstream is not None,
        has_audio=astream is not None,
        aspect_ratio=aspect,
        file_size_bytes=p.stat().st_size,
    )


def _write_yt_cookies(workdir: Path) -> Optional[Path]:
    cookies = os.environ.get("YT_COOKIES", "").strip()
    if not cookies:
        return None
    cookie_file = workdir / "yt_cookies.txt"
    cookie_file.write_text(cookies + "\n", encoding="utf-8")
    try:
        os.chmod(cookie_file, 0o600)
    except OSError:
        pass
    return cookie_file


def _youtube_runtime_args() -> List[str]:
    """Enable a JS runtime (needed to solve YouTube's challenges) and the EJS solver scripts."""
    args: List[str] = []
    if shutil.which("deno"):
        args += ["--js-runtimes", "deno"]
    if shutil.which("node"):
        # Deno is enabled by default; node is only used when explicitly enabled.
        args += ["--js-runtimes", "node"]
    args += ["--remote-components", "ejs:github"]
    return args


def youtube_video_id(url: str) -> Optional[str]:
    m = re.search(
        r"(?:youtube\.com/(?:watch\?(?:[^\s#]*&)?v=|shorts/|live/|embed/)|youtu\.be/)([A-Za-z0-9_-]{11})",
        url or "",
        re.IGNORECASE,
    )
    return m.group(1) if m else None


def youtube_publicly_available(url: str) -> Optional[bool]:
    """Check YouTube's public oEmbed endpoint. True = public, False = private/removed/unavailable, None = unknown."""
    vid = youtube_video_id(url)
    if not vid:
        return None
    import urllib.error
    import urllib.request

    req = urllib.request.Request(
        f"https://www.youtube.com/oembed?url=https%3A%2F%2Fwww.youtube.com%2Fwatch%3Fv%3D{vid}&format=json",
        headers={"User-Agent": "Mozilla/5.0"},
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            return 200 <= resp.status < 300
    except urllib.error.HTTPError as exc:
        if exc.code in (400, 401, 403, 404):
            return False
        return None
    except Exception:
        return None


# Errors that mean the video itself is gone/private (still re-checked across clients and via oEmbed).
_YT_GONE_MARKERS = (
    "video unavailable", "private video", "has been removed", "does not exist",
    "account associated with this video has been terminated", "removed by the uploader",
)
_YT_BOT_MARKERS = ("sign in to confirm", "confirm you", "not a bot", "captcha", "cookies-from-browser",
                   "exporting-youtube-cookies")


def _youtube_failure_message(url: str, errors: List[str]) -> str:
    joined = " | ".join(errors)
    low = joined.lower()
    public = youtube_publicly_available(url)
    if public is False or (public is None and any(k in low for k in _YT_GONE_MARKERS) and "isn't available" not in low):
        return (
            "This YouTube video isn't available: it looks private, deleted, members-only, or blocked in the download "
            "server's country. If you can play it yourself, download it, upload it to Google Drive (sharing: "
            "'Anyone with the link') and send me the Drive link."
        )
    if any(k in low for k in _YT_BOT_MARKERS):
        return (
            "YouTube blocked the download server with a bot check ('Sign in to confirm you're not a bot') on every "
            "download method. Please upload the video to Google Drive (sharing: 'Anyone with the link') and send me "
            "the Drive link, or send the video as a file."
        )
    if public is True:
        return (
            "YouTube refused to hand this video to the download server right now, although the video is public. "
            "Please try the link again in a few minutes, or upload the video to Google Drive (sharing: "
            "'Anyone with the link') and send me the Drive link."
        )
    tail = (errors[-1] if errors else "unknown error")[-300:]
    return (
        "Couldn't download that YouTube video after trying every download method. Please try again later, or upload "
        "the video to Google Drive (sharing: 'Anyone with the link') and send me the Drive link. "
        f"Details: {tail}"
    )


def download_youtube(url: str, workdir: str | Path, max_height: int = 1080) -> MediaInfo:
    """Download a YouTube video via yt-dlp in native 16:9 up to 1080p when source permits.

    Tries yt-dlp's default clients first, then a series of alternate player clients. A failure on one client
    (including "This content isn't available", which YouTube returns to some clients / datacenter IPs even for
    public videos) never stops the loop; every client is tried, with a second pass after a short pause.
    """
    url = (url or "").strip()
    if not is_youtube_url(url) or url.startswith("-"):
        raise IngestError(f"Invalid or unsupported YouTube URL: {url!r}")
    _require_tool("ffmpeg")
    _require_tool("ffprobe")
    wdir = Path(workdir)
    wdir.mkdir(parents=True, exist_ok=True)
    cookie_file = _write_yt_cookies(wdir)

    # yt-dlp's own default clients (tv, visionos / tv_downgraded as of late 2026) are the most reliable;
    # alternate clients are fallbacks for bot checks on datacenter IPs.
    clients: List[Optional[str]] = [
        None, "default,web_embedded", "tv", "web_safari", "mweb", "android_vr", "web_embedded", "ios",
    ]
    proxy_url = os.environ.get("YT_PROXY", "").strip()
    runtime_args = _youtube_runtime_args()

    title = ""
    channel = ""
    handle = ""
    out_tmpl = str(wdir / "source.%(ext)s")
    fmt_selector = (
        f"bestvideo[height<={max_height}][ext=mp4]+bestaudio[ext=m4a]/"
        f"bestvideo[height<={max_height}]+bestaudio/"
        f"best[height<={max_height}]/best"
    )

    def base_cmd(pc: Optional[str]) -> List[str]:
        cmd = [sys.executable, "-m", "yt_dlp", "--no-playlist", "--no-warnings", *runtime_args]
        if pc:
            cmd += ["--extractor-args", f"youtube:player_client={pc}"]
        if cookie_file:
            cmd += ["--cookies", str(cookie_file)]
        if proxy_url:
            cmd += ["--proxy", proxy_url]
        return cmd

    errors: List[str] = []
    success = False
    try:
        for pc in clients:
            try:
                meta_proc = _run(base_cmd(pc) + ["--dump-single-json", "--skip-download", "--", url], timeout=90)
                meta = json.loads(meta_proc.stdout)
                title = str(meta.get("title") or "")
                channel = str(meta.get("channel") or meta.get("uploader") or "")
                uid = str(meta.get("uploader_id") or "")
                handle = uid if uid.startswith("@") else (f"@{uid}" if uid else "")
                break
            except Exception:
                continue

        passes = 2
        for attempt in range(passes):
            for pc in clients:
                _clear_sources(wdir)
                dl_cmd = base_cmd(pc) + [
                    "--merge-output-format", "mp4",
                    "-f", fmt_selector,
                    "-o", out_tmpl,
                    "--retries", "3",
                    "--fragment-retries", "3",
                    "--concurrent-fragments", os.environ.get("YT_CONCURRENT_FRAGMENTS", "8"),
                    "--", url,
                ]
                try:
                    _run(dl_cmd, timeout=1800)
                except Exception as exc:
                    errors.append(f"[{pc or 'default'}] {str(exc)[:400]}")
                    continue
                got = _source_candidates(wdir)
                if not got:
                    errors.append(f"[{pc or 'default'}] no output file")
                    continue
                try:
                    probe = probe_media(got[0])
                except IngestError as exc:
                    errors.append(f"[{pc or 'default'}] unreadable output: {str(exc)[-200:]}")
                    continue
                if not probe.has_audio:
                    # Video-only output (e.g. SABR/missing audio formats): try another client.
                    errors.append(f"[{pc or 'default'}] downloaded video without an audio track")
                    continue
                success = True
                break
            if success:
                break
            if attempt + 1 < passes:
                time.sleep(float(os.environ.get("YT_RETRY_SLEEP", "20") or 0))
        if not success:
            _clear_sources(wdir)
            raise IngestError(_youtube_failure_message(url, errors))
    finally:
        if cookie_file and cookie_file.exists():
            try:
                cookie_file.unlink()
            except OSError:
                pass

    candidates = _source_candidates(wdir)
    if not candidates:
        raise IngestError(f"yt-dlp completed but no output media file was found in {wdir}")

    info = probe_media(candidates[0])
    info.source_type = "youtube"
    info.source_url = url
    if title:
        info.title = title
    if channel:
        info.channel = channel
    if handle:
        info.channel_handle = handle
    return info


# ---------------------------------------------------------------------------
# URL classification: YouTube, X/Twitter, Google Drive, and other direct links
# ---------------------------------------------------------------------------

_URL_IN_TEXT_RE = re.compile(r"https?://[^\s<>\"']+", re.IGNORECASE)
_TRAILING_PUNCT = ".,;:!?)]}>\"'"

X_HOSTS = {
    "x.com", "www.x.com", "mobile.x.com", "m.x.com",
    "twitter.com", "www.twitter.com", "mobile.twitter.com", "m.twitter.com",
    "vxtwitter.com", "www.vxtwitter.com", "fixvx.com", "www.fixvx.com",
    "fxtwitter.com", "www.fxtwitter.com", "fixupx.com", "www.fixupx.com",
}
DRIVE_HOSTS = {"drive.google.com", "docs.google.com"}
_X_STATUS_RE = re.compile(r"/(?:[^/]+/)?status(?:es)?/(\d{5,25})(?:/|$)", re.IGNORECASE)
_DRIVE_ID_RES = (
    re.compile(r"/file/(?:u/\d+/)?d/([-\w]{10,})"),
    re.compile(r"[?&]id=([-\w]{10,})"),
    re.compile(r"/(?:document|presentation|spreadsheets)/(?:u/\d+/)?d/([-\w]{10,})"),
)
_HOST_RE = re.compile(r"^(?=.{1,253}$)(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}$")


def extract_first_url(text: str) -> Optional[str]:
    """Return the first http(s) URL found in a message, with trailing punctuation removed."""
    m = _URL_IN_TEXT_RE.search(text or "")
    if not m:
        return None
    return m.group(0).rstrip(_TRAILING_PUNCT) or None


def _split_url(url: str):
    from urllib.parse import urlsplit
    try:
        parts = urlsplit((url or "").strip())
    except ValueError:
        return None
    if parts.scheme.lower() not in ("http", "https"):
        return None
    host = (parts.hostname or "").lower().rstrip(".")
    if not host or not _HOST_RE.match(host):
        return None
    if any(ch.isspace() for ch in url):
        return None
    return parts, host


def is_x_url(url: str) -> bool:
    parsed = _split_url(url or "")
    if not parsed:
        return False
    parts, host = parsed
    return host in X_HOSTS and bool(_X_STATUS_RE.search(parts.path or ""))


def drive_file_id(url: str) -> Optional[str]:
    parsed = _split_url(url or "")
    if not parsed:
        return None
    parts, host = parsed
    if host not in DRIVE_HOSTS:
        return None
    target = (parts.path or "") + ("?" + parts.query if parts.query else "")
    for rx in _DRIVE_ID_RES:
        m = rx.search(target)
        if m:
            return m.group(1)
    return None


def is_drive_url(url: str) -> bool:
    return drive_file_id(url) is not None


def classify_url(url: str) -> Optional[str]:
    """Classify a single URL: 'youtube' | 'x' | 'drive' | 'direct' | None (invalid / not a URL)."""
    u = (url or "").strip()
    if not u or u.startswith("-"):
        return None
    parsed = _split_url(u)
    if not parsed:
        return None
    parts, host = parsed
    if host in ("youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com", "youtu.be", "www.youtu.be"):
        return "youtube" if is_youtube_url(u) else None
    if host in X_HOSTS:
        return "x" if is_x_url(u) else None
    if host in DRIVE_HOSTS:
        return "drive" if is_drive_url(u) else None
    if host in ("localhost",) or re.match(r"^\d+\.\d+\.\d+\.\d+$", host):
        return None
    return "direct"


def classify_text_url(text: str) -> Tuple[Optional[str], Optional[str]]:
    """Find the first URL in free text and classify it. Returns (url, kind)."""
    url = extract_first_url(text or "")
    if not url:
        return None, None
    return url, classify_url(url)


SOURCE_LABELS = {
    "youtube": "YouTube",
    "x": "X",
    "drive": "Google Drive",
    "direct": "link",
    "telegram_file": "upload",
    "upload": "upload",
}


# ---------------------------------------------------------------------------
# Google Drive download (gdown, then direct usercontent fallback)
# ---------------------------------------------------------------------------

_DRIVE_PRIVATE = (
    "This Google Drive file is private or not shared. Set sharing to 'Anyone with the link' and send the link again."
)
_DRIVE_PRIVATE_MARK = re.compile(
    r"access denied|sign in|you need access|request access|cannot retrieve the public link|"
    r"not found or isn't public|permission|too many users",
    re.IGNORECASE,
)


def _is_html(head: bytes, content_type: str = "") -> bool:
    if "text/html" in (content_type or "").lower():
        return True
    s = (head or b"").lstrip()[:64].lower()
    return s.startswith(b"<!doctype html") or s.startswith(b"<html")


def _drive_ok(dest: Path) -> bool:
    if not dest.exists() or dest.stat().st_size < 64:
        return False
    with open(dest, "rb") as f:
        head = f.read(256)
    if _is_html(head):
        dest.unlink(missing_ok=True)
        return False
    return True


def _gdown_fetch(url: str, dest: Path) -> None:
    import inspect
    import gdown

    kwargs = {"url": url, "output": str(dest), "quiet": False}
    sig = inspect.signature(gdown.download).parameters
    if "fuzzy" in sig:
        kwargs["fuzzy"] = True
    if "use_cookies" in sig:
        kwargs["use_cookies"] = False
    gdown.download(**kwargs)


def _drive_write_stream(resp, dest: Path):
    ctype = resp.headers.get("content-type", "")
    it = resp.iter_content(1 << 20)
    first = next(it, b"")
    if _is_html(first, ctype):
        text = (first + b"".join(it)).decode("utf-8", "replace")
        uuid = re.search(r'name="uuid"\s+value="([^"]+)"', text)
        confirm = re.search(r'name="confirm"\s+value="([^"]+)"', text)
        fid = re.search(r'name="id"\s+value="([^"]+)"', text)
        if confirm or uuid:
            return {"retry": True, "id": fid.group(1) if fid else None,
                    "confirm": confirm.group(1) if confirm else "t", "uuid": uuid.group(1) if uuid else None}
        return {"retry": False, "private": True}
    dest.parent.mkdir(parents=True, exist_ok=True)
    with open(dest, "wb") as f:
        if first:
            f.write(first)
        for chunk in it:
            if chunk:
                f.write(chunk)
    return {"retry": False}


def _drive_direct(file_id: str, dest: Path) -> None:
    import requests

    params = {"id": file_id, "export": "download", "confirm": "t"}
    url = "https://drive.usercontent.google.com/download"
    for _ in range(3):
        with requests.get(url, params=params, stream=True, timeout=300, allow_redirects=True) as r:
            r.raise_for_status()
            info = _drive_write_stream(r, dest)
        if info.get("private"):
            raise IngestError(_DRIVE_PRIVATE)
        if not info.get("retry"):
            return
        params = {"id": info.get("id") or file_id, "export": "download", "confirm": info.get("confirm") or "t"}
        if info.get("uuid"):
            params["uuid"] = info["uuid"]
    raise IngestError(_DRIVE_PRIVATE)


def download_drive(url: str, workdir: str | Path) -> MediaInfo:
    """Download a Google Drive video via gdown, falling back to a direct Drive download."""
    url = (url or "").strip()
    fid = drive_file_id(url)
    if not fid or url.startswith("-"):
        raise IngestError(f"Invalid or unsupported Google Drive URL: {url!r}")
    _require_tool("ffprobe")
    wdir = Path(workdir)
    wdir.mkdir(parents=True, exist_ok=True)
    dest = wdir / "source.mp4"
    errors: List[str] = []
    try:
        _gdown_fetch(url, dest)
        if not _drive_ok(dest):
            errors.append("gdown saved a web page instead of a video")
    except Exception as exc:  # gdown raises several exception types
        errors.append(str(exc) or type(exc).__name__)
        dest.unlink(missing_ok=True)
    if not dest.exists():
        try:
            _drive_direct(fid, dest)
            if not _drive_ok(dest):
                errors.append("direct download saved a web page instead of a video")
        except IngestError as exc:
            errors.append(str(exc))
            dest.unlink(missing_ok=True)
        except Exception as exc:
            errors.append(str(exc) or type(exc).__name__)
            dest.unlink(missing_ok=True)
    if not dest.exists():
        detail = " | ".join(e for e in errors if e)
        if _DRIVE_PRIVATE_MARK.search(detail) or _DRIVE_PRIVATE in detail:
            raise IngestError(_DRIVE_PRIVATE)
        raise IngestError(("Couldn't download the Google Drive file. " + detail).strip()[:600])
    try:
        info = probe_media(dest)
    except IngestError as exc:
        raise IngestError(f"The Google Drive file is not a readable video/audio file: {exc}") from exc
    if not info.has_audio:
        raise IngestError(
            "The Google Drive file downloaded fine, but it has no audio track (it looks like a video-only file), "
            "so there is no speech to transcribe. Please upload the full video with sound to Google Drive "
            "(sharing: 'Anyone with the link') and send that link."
        )
    info.source_type = "drive"
    info.source_url = url
    info.extra["drive_file_id"] = fid
    return info


# ---------------------------------------------------------------------------
# X / Twitter and other direct video links (yt-dlp)
# ---------------------------------------------------------------------------

def _clear_sources(wdir: Path) -> None:
    for stale in wdir.glob("source.*"):
        try:
            stale.unlink()
        except OSError:
            pass


def _source_candidates(wdir: Path) -> List[Path]:
    return sorted(
        [p for p in wdir.glob("source.*") if p.suffix.lower() not in (".part", ".ytdl", ".txt", ".json")],
        key=lambda p: p.stat().st_size,
        reverse=True,
    )


def download_link(url: str, workdir: str | Path, source_type: str = "direct", max_height: int = 1080) -> MediaInfo:
    """Download an X/Twitter post video or another direct video link with yt-dlp into source.mp4."""
    url = (url or "").strip()
    kind = classify_url(url)
    if kind not in ("x", "direct") or url.startswith("-"):
        raise IngestError(f"Invalid or unsupported URL: {url!r}")
    _require_tool("ffmpeg")
    _require_tool("ffprobe")
    wdir = Path(workdir)
    wdir.mkdir(parents=True, exist_ok=True)
    proxy_url = os.environ.get("YT_PROXY", "").strip()
    fmt_selector = (
        f"bestvideo[height<={max_height}][ext=mp4]+bestaudio[ext=m4a]/"
        f"bestvideo[height<={max_height}]+bestaudio/"
        f"best[height<={max_height}]/best"
    )
    _clear_sources(wdir)
    cmd = [
        sys.executable, "-m", "yt_dlp",
        "--no-playlist",
        "--merge-output-format", "mp4",
        "-f", fmt_selector,
        "-o", str(wdir / "source.%(ext)s"),
        "--write-info-json",
        "--retries", "3",
        "--fragment-retries", "3",
        "--concurrent-fragments", os.environ.get("YT_CONCURRENT_FRAGMENTS", "8"),
        "--no-warnings",
    ]
    if proxy_url:
        cmd += ["--proxy", proxy_url]
    cmd += ["--", url]
    try:
        _run(cmd, timeout=1800)
    except IngestError as exc:
        _clear_sources(wdir)
        label = "X post" if source_type == "x" else "link"
        raise IngestError(
            f"Couldn't download that {label}: {str(exc)[-500:]} "
            "If the post is private, deleted, or has no video, upload the video to Google Drive "
            "(Anyone with the link) or send it here as a file."
        ) from exc
    candidates = _source_candidates(wdir)
    if not candidates:
        raise IngestError("The download finished but no video file was produced (does the link contain a video?)")
    src = candidates[0]
    if src.suffix.lower() != ".mp4":
        mp4 = wdir / "source.mp4"
        try:
            _run(["ffmpeg", "-y", "-i", str(src), "-c", "copy", "-movflags", "+faststart", str(mp4)], timeout=900)
            if mp4.exists() and mp4.stat().st_size > 0 and mp4 != src:
                src.unlink(missing_ok=True)
                src = mp4
        except IngestError:
            mp4.unlink(missing_ok=True)
    meta: Dict[str, object] = {}
    info_json = wdir / "source.info.json"
    if info_json.exists():
        try:
            meta = json.loads(info_json.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            meta = {}
    info = probe_media(src)
    info.source_type = source_type
    info.source_url = url
    title = str(meta.get("title") or meta.get("description") or "").strip()
    if title:
        info.title = title[:200]
    channel = str(meta.get("uploader") or meta.get("channel") or "").strip()
    if channel:
        info.channel = channel
    uid = str(meta.get("uploader_id") or "").strip()
    if source_type == "x":
        m = re.search(r"(?:x|twitter|vxtwitter|fxtwitter|fixvx|fixupx)\.com/([^/?#]+)/status", url, re.IGNORECASE)
        handle = m.group(1) if m and m.group(1).lower() not in ("i", "web") else uid
        if handle:
            info.channel_handle = handle if handle.startswith("@") else f"@{handle}"
        if not info.channel and handle:
            info.channel = handle.lstrip("@")
    elif uid:
        info.channel_handle = uid if uid.startswith("@") else f"@{uid}"
    return info


def ingest_source(source: str | Path, workdir: str | Path, max_height: int = 1080) -> MediaInfo:
    """Unified entry point: YouTube, X/Twitter, Google Drive, other direct video links, or a local uploaded file."""
    wdir = Path(workdir)
    wdir.mkdir(parents=True, exist_ok=True)
    s = str(source).strip()
    if re.match(r"^https?://", s, re.IGNORECASE):
        kind = classify_url(s)
        if kind == "youtube":
            return download_youtube(s, wdir, max_height=max_height)
        if kind == "drive":
            return download_drive(s, wdir)
        if kind in ("x", "direct"):
            return download_link(s, wdir, source_type=kind, max_height=max_height)
        raise IngestError(f"Unsupported or invalid URL: {s}")

    p = Path(s)
    if p.exists() and p.is_file():
        return probe_media(p)

    raise IngestError(f"Unsupported or missing media source: {s}")


def extract_audio(
    source_path: str | Path,
    dest_path: str | Path,
    sample_rate: int = 16000,
    fmt: str = "mp3",
) -> Path:
    """Extract reliable 16 kHz mono audio for speech-to-text transcription."""
    _require_tool("ffmpeg")
    src = Path(source_path)
    dst = Path(dest_path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    codec_args = ["-c:a", "libmp3lame", "-b:a", "48k"] if fmt == "mp3" else ["-c:a", "pcm_s16le"]
    cmd = [
        "ffmpeg", "-y",
        "-i", str(src),
        "-vn",
        "-ac", "1",
        "-ar", str(sample_rate),
        *codec_args,
        str(dst),
    ]
    _run(cmd, timeout=600)
    if not dst.exists() or dst.stat().st_size == 0:
        raise IngestError(f"Audio extraction produced an empty file: {dst}")
    return dst


def _detect_silences(audio_path: Path, noise_db: str = "-32dB", min_silence_s: float = 0.6) -> List[Tuple[float, float]]:
    """Use FFmpeg silencedetect to find natural pause midpoints for safe chunk splits."""
    proc = subprocess.run(
        [
            "ffmpeg", "-i", str(audio_path),
            "-af", f"silencedetect=noise={noise_db}:d={min_silence_s}",
            "-f", "null", "-",
        ],
        capture_output=True,
        text=True,
        timeout=300,
    )
    stderr = proc.stderr or ""
    starts: List[float] = []
    silences: List[Tuple[float, float]] = []
    for line in stderr.splitlines():
        m_start = re.search(r"silence_start:\s*([0-9.]+)", line)
        if m_start:
            starts.append(float(m_start.group(1)))
        m_end = re.search(r"silence_end:\s*([0-9.]+)", line)
        if m_end and starts:
            silences.append((starts.pop(0), float(m_end.group(1))))
    return silences


def chunk_audio_silence_aware(
    audio_path: str | Path,
    chunks_dir: str | Path,
    max_chunk_bytes: int = 20 * 1024 * 1024,
    max_chunk_seconds: float = 1500.0,  # 25 minutes
) -> List[AudioChunk]:
    """Split long audio (>20 MB or >25 min) at silence midpoints with exact global offsets.

    Short files that fit within both limits are returned as a single chunk with offset_s=0.0.
    """
    _require_tool("ffmpeg")
    _require_tool("ffprobe")
    src = Path(audio_path)
    out_dir = Path(chunks_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    info = probe_media(src)
    total_dur = info.duration
    size_bytes = src.stat().st_size

    if size_bytes <= max_chunk_bytes and total_dur <= max_chunk_seconds:
        return [AudioChunk(path=src, offset_s=0.0, duration_s=total_dur, index=0)]

    # Compute target chunk duration respecting both byte budget and time budget
    bytes_per_sec = max(size_bytes / max(total_dur, 1.0), 1.0)
    byte_limited_dur = (max_chunk_bytes * 0.90) / bytes_per_sec
    target_dur = max(60.0, min(max_chunk_seconds, byte_limited_dur))

    silences = _detect_silences(src)
    silence_mids = [(a + b) / 2.0 for a, b in silences]

    split_points: List[float] = [0.0]
    cursor = 0.0
    while total_dur - cursor > target_dur:
        ideal = cursor + target_dur
        # Pick the silence midpoint closest to ideal within [cursor + 0.6*target, ideal]
        window_lo = cursor + target_dur * 0.6
        candidates = [m for m in silence_mids if window_lo <= m <= ideal]
        cut = max(candidates) if candidates else ideal
        if cut <= cursor + 1.0:
            cut = min(total_dur, cursor + target_dur)
        split_points.append(round(cut, 3))
        cursor = cut
    split_points.append(round(total_dur, 3))

    chunks: List[AudioChunk] = []
    ext = src.suffix or ".mp3"
    codec_args = ["-c:a", "libmp3lame", "-b:a", "48k"] if ext.lower() == ".mp3" else ["-c:a", "pcm_s16le"]

    for idx in range(len(split_points) - 1):
        start_s = split_points[idx]
        end_s = split_points[idx + 1]
        dur_s = round(end_s - start_s, 3)
        if dur_s <= 0.1:
            continue
        chunk_path = out_dir / f"chunk_{idx:03d}{ext}"
        _run(
            [
                "ffmpeg", "-y",
                "-ss", f"{start_s:.3f}",
                "-t", f"{dur_s:.3f}",
                "-i", str(src),
                "-ac", "1",
                "-ar", "16000",
                *codec_args,
                str(chunk_path),
            ],
            timeout=300,
        )
        chunks.append(AudioChunk(path=chunk_path, offset_s=start_s, duration_s=dur_s, index=idx))

    return chunks
