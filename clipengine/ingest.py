"""Multi-input media ingestion: YouTube URLs, uploaded videos, and long-form podcasts.

Handles:
- YouTube downloads via yt-dlp selecting native 16:9 up to 1080p when available.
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
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple


class IngestError(RuntimeError):
    """Raised when downloading, probing, or extracting media fails."""


@dataclass
class MediaInfo:
    source_path: Path
    source_type: str  # "youtube" | "upload" | "audio"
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


def download_youtube(url: str, workdir: str | Path, max_height: int = 1080) -> MediaInfo:
    """Download a YouTube video via yt-dlp in native 16:9 up to 1080p when source permits."""
    url = (url or "").strip()
    if not is_youtube_url(url) or url.startswith("-"):
        raise IngestError(f"Invalid or unsupported YouTube URL: {url!r}")
    _require_tool("ffmpeg")
    _require_tool("ffprobe")
    wdir = Path(workdir)
    wdir.mkdir(parents=True, exist_ok=True)
    cookie_file = _write_yt_cookies(wdir)

    # YouTube frequently bot-checks datacenter IPs on the default web client;
    # cycle alternative player clients first when no YT_COOKIES secret is set.
    clients: list[Optional[str]] = [None, "mweb,tv,web_safari", "android_vr", "tv_simply,mweb", "ios"] if cookie_file else ["mweb,tv,web_safari", "android_vr", "tv_simply,mweb", "ios", None]
    proxy_url = os.environ.get("YT_PROXY", "").strip()

    title = ""
    channel = ""
    handle = ""
    out_tmpl = str(wdir / "source.%(ext)s")
    # Prefer mp4/h264+aac up to max_height without upscaling; fallback cleanly to best <= max_height
    fmt_selector = (
        f"bestvideo[height<={max_height}][ext=mp4]+bestaudio[ext=m4a]/"
        f"bestvideo[height<={max_height}]+bestaudio/"
        f"best[height<={max_height}]/best"
    )

    try:
        # Lightweight metadata fetch (try client fallbacks cleanly)
        for pc in clients:
            meta_cmd = [
                sys.executable, "-m", "yt_dlp",
                "--no-playlist",
                "--dump-single-json",
                "--no-warnings",
            ]
            if pc:
                meta_cmd += ["--extractor-args", f"youtube:player_client={pc}"]
            if cookie_file:
                meta_cmd += ["--cookies", str(cookie_file)]
            if proxy_url:
                meta_cmd += ["--proxy", proxy_url]
            meta_cmd += ["--", url]
            try:
                meta_proc = _run(meta_cmd, timeout=90)
                meta = json.loads(meta_proc.stdout)
                title = str(meta.get("title") or "")
                channel = str(meta.get("channel") or meta.get("uploader") or "")
                uid = str(meta.get("uploader_id") or "")
                handle = uid if uid.startswith("@") else (f"@{uid}" if uid else "")
                break
            except Exception:
                continue

        # Media download with multi-client fallback
        last_err: Optional[Exception] = None
        for pc in clients:
            for stale in wdir.glob("source.*"):
                try:
                    stale.unlink()
                except OSError:
                    pass
            dl_cmd = [
                sys.executable, "-m", "yt_dlp",
                "--no-playlist",
                "--merge-output-format", "mp4",
                "-f", fmt_selector,
                "-o", out_tmpl,
                "--retries", "3",
                "--fragment-retries", "3",
                "--no-warnings",
            ]
            if pc:
                dl_cmd += ["--extractor-args", f"youtube:player_client={pc}"]
            if cookie_file:
                dl_cmd += ["--cookies", str(cookie_file)]
            if proxy_url:
                dl_cmd += ["--proxy", proxy_url]
            dl_cmd += ["--", url]
            try:
                _run(dl_cmd, timeout=1800)
                if any(
                    f.suffix.lower() not in (".part", ".ytdl", ".txt", ".json")
                    for f in wdir.glob("source.*")
                ):
                    last_err = None
                    break
            except Exception as exc:
                last_err = exc
                continue
        if last_err is not None:
            err_text = str(last_err)
            if "Sign in to confirm you're not a bot" in err_text or "confirm you" in err_text:
                raise IngestError(
                    "YouTube blocked GitHub's datacenter IP ('Sign in to confirm you're not a bot') across all player clients. "
                    "Fix: add a YT_COOKIES secret (cookies.txt from a signed-in YouTube browser session) in GitHub repo Secrets, "
                    "or send the video as a file upload / Google Drive link."
                ) from last_err
            raise IngestError(err_text) from last_err
    finally:
        if cookie_file and cookie_file.exists():
            try:
                cookie_file.unlink()
            except OSError:
                pass

    candidates = sorted(
        [p for p in wdir.glob("source.*") if p.suffix.lower() not in (".part", ".ytdl", ".txt", ".json")],
        key=lambda p: p.stat().st_size,
        reverse=True,
    )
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


def ingest_source(source: str | Path, workdir: str | Path, max_height: int = 1080) -> MediaInfo:
    """Unified entry point: accepts a YouTube URL or a local uploaded video/audio file."""
    wdir = Path(workdir)
    wdir.mkdir(parents=True, exist_ok=True)
    s = str(source).strip()
    if is_youtube_url(s):
        return download_youtube(s, wdir, max_height=max_height)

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
