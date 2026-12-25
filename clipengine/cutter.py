"""FFmpeg 16:9 Landscape Video Clipping Engine."""
from __future__ import annotations

import os

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from .ingest import MediaInfo, probe_media
from .moments import Moment
from .subtitles import SubtitleCue, build_clip_words, fallback_cues_from_transcript, generate_ass, generate_srt
from .transcribe import WordToken


class CutterError(RuntimeError):
    """Raised when FFmpeg clipping or subtitle burn-in fails."""


@dataclass
class ClipArtifact:
    video_path: Path
    width: int
    height: int
    duration_s: float
    clip_start_s: float
    clip_end_s: float
    is_preview: bool
    has_subtitles: bool
    srt_path: Optional[Path] = None
    ass_path: Optional[Path] = None

    def to_dict(self) -> dict:
        return {
            "video_path": str(self.video_path),
            "width": self.width,
            "height": self.height,
            "duration_s": round(self.duration_s, 3),
            "clip_start_s": round(self.clip_start_s, 3),
            "clip_end_s": round(self.clip_end_s, 3),
            "is_preview": self.is_preview,
            "has_subtitles": self.has_subtitles,
            "srt_path": str(self.srt_path) if self.srt_path else None,
            "ass_path": str(self.ass_path) if self.ass_path else None,
        }


def compute_safe_boundaries(
    moment: Moment,
    all_words: Sequence[WordToken],
    media_duration: float,
    pad_before_s: float = 0.22,
    pad_after_s: float = 0.24,
    min_pad_before_s: float = 0.12,
) -> Tuple[float, float]:
    if not isinstance(moment, Moment):
        raise CutterError("Cutter requires a validated Moment object; arbitrary timestamps are not allowed.")
    if moment.end_s <= moment.start_s:
        raise CutterError(f"Invalid moment bounds: {moment.start_s} -> {moment.end_s}")

    prev_word_end = 0.0
    next_word_start = media_duration

    if all_words:
        for w in all_words:
            if w.id < moment.word_start_id and w.end <= moment.start_s:
                prev_word_end = max(prev_word_end, w.end)
            elif w.id > moment.word_end_id and w.start >= moment.end_s:
                next_word_start = min(next_word_start, w.start)
                break

    avail_before = max(0.0, moment.start_s - prev_word_end)
    avail_after = max(0.0, next_word_start - moment.end_s)

    if prev_word_end > 0:
        # Ensure at least ~0.12s leading audio pad when room exists so the opening syllable is never
        # clipped, while staying strictly after prev_word_end.
        target_before = min(pad_before_s, max(min_pad_before_s, avail_before * 0.75))
        safe_before = min(target_before, max(0.0, avail_before - 0.015)) if avail_before > 0.02 else avail_before * 0.5
    else:
        safe_before = min(pad_before_s, moment.start_s)
    safe_after = min(pad_after_s, avail_after * 0.65) if next_word_start < media_duration else min(pad_after_s, max(0.0, media_duration - moment.end_s))

    clip_start = max(0.0, round(moment.start_s - safe_before, 3))
    clip_end = min(media_duration, round(moment.end_s + safe_after, 3))

    clip_start = min(clip_start, moment.start_s)
    clip_end = max(clip_end, min(media_duration, moment.end_s))
    return round(clip_start, 3), round(clip_end, 3)


def _target_16_9_resolution(src_w: int, src_h: int, max_height: int) -> Tuple[int, int]:
    if src_w <= 0 or src_h <= 0:
        h = min(max_height, 720)
        return (int(round(h * 16 / 9)) // 2 * 2, h // 2 * 2)

    is_16_9 = abs((src_w / src_h) - (16.0 / 9.0)) <= 0.03
    if is_16_9:
        if src_h <= max_height:
            return (src_w - (src_w % 2), src_h - (src_h % 2))
        target_h = max_height - (max_height % 2)
        target_w = int(round(target_h * 16 / 9))
        target_w -= target_w % 2
        return target_w, target_h

    target_h = min(src_h, max_height)
    target_h = max(360, target_h - (target_h % 2))
    target_w = int(round(target_h * 16 / 9))
    target_w -= target_w % 2
    return target_w, target_h


def _escape_ffmpeg_filter_path(path: Path) -> str:
    """Escape a filesystem path for FFmpeg two-level filtergraph option parsing (ass=filename=...)."""
    s = str(path.resolve())
    s = s.replace("\\", "\\\\")
    s = s.replace(":", "\\:")
    s = s.replace("'", "\\\\\\'")
    for ch in ("[", "]", ",", ";"):
        s = s.replace(ch, "\\" + ch)
    return s


def cut_clip(
    source_path: str | Path,
    moment: Moment,
    output_path: str | Path,
    all_words: Sequence[WordToken] = (),
    media_info: Optional[MediaInfo] = None,
    burn_subtitles: bool = True,
    custom_cues: Optional[Sequence[SubtitleCue]] = None,
    preview: bool = False,
    max_height: Optional[int] = None,
) -> ClipArtifact:
    if not shutil.which("ffmpeg"):
        raise CutterError("ffmpeg is not installed or not in PATH.")

    src = Path(source_path)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    info = media_info or probe_media(src)
    audio_only = not info.has_video
    if audio_only and not info.has_audio:
        raise CutterError("Source has neither video nor audio stream.")

    clip_start, clip_end = compute_safe_boundaries(moment, all_words, info.duration)
    clip_dur = round(clip_end - clip_start, 3)

    cap_h = max_height if max_height is not None else (720 if preview else 1080)
    if audio_only:
        target_w, target_h = (1280, 720) if preview else (1920, 1080)
    else:
        target_w, target_h = _target_16_9_resolution(info.width, info.height, max_height=cap_h)

    vf_parts: List[str] = []
    if not audio_only and (info.width, info.height) != (target_w, target_h):
        vf_parts.append(
            f"scale={target_w}:{target_h}:force_original_aspect_ratio=decrease:flags=lanczos"
        )
        vf_parts.append(
            f"pad={target_w}:{target_h}:(ow-iw)/2:(oh-ih)/2:color=black"
        )
    vf_parts.append("setsar=1")

    srt_path: Optional[Path] = None
    ass_path: Optional[Path] = None
    if burn_subtitles:
        clip_words = build_clip_words(
            all_words,
            clip_start_s=clip_start,
            clip_end_s=clip_end,
            word_start_id=moment.word_start_id if all_words else None,
            word_end_id=moment.word_end_id if all_words else None,
        )
        effective_cues = custom_cues
        if effective_cues is None and not clip_words and (moment.verbatim_transcript or "").strip():
            effective_cues = fallback_cues_from_transcript(moment.verbatim_transcript, clip_dur)
        srt_path = out.with_suffix(".srt")
        ass_path = out.with_suffix(".ass")
        generate_srt(clip_words, dest_path=srt_path, cues=effective_cues)
        generate_ass(clip_words, dest_path=ass_path, video_width=target_w, video_height=target_h, cues=effective_cues)
        vf_parts.append(f"ass=filename={_escape_ffmpeg_filter_path(ass_path)}")

    vf_expr = ",".join(vf_parts)
    # ClipCut renders finals with the veryfast preset (same CRF, visually identical, much faster encode).
    preset = "ultrafast" if preview else (os.environ.get("EXPORT_PRESET", "veryfast") or "veryfast")
    crf = "28" if preview else "18"
    audio_bitrate = "128k" if preview else "192k"

    if audio_only:
        cmd = [
            "ffmpeg", "-y",
            "-f", "lavfi",
            "-i", f"color=c=#111318:s={target_w}x{target_h}:r=30:d={clip_dur:.3f}",
            "-ss", f"{clip_start:.3f}",
            "-i", str(src),
            "-t", f"{clip_dur:.3f}",
            "-map", "0:v:0",
            "-map", "1:a:0",
            "-vf", vf_expr,
        ]
    else:
        cmd = [
            "ffmpeg", "-y",
            "-ss", f"{clip_start:.3f}",
            "-i", str(src),
            "-t", f"{clip_dur:.3f}",
            "-vf", vf_expr,
        ]
    cmd += [
        "-c:v", "libx264",
        "-preset", preset,
        "-crf", crf,
        "-pix_fmt", "yuv420p",
    ]
    if info.has_audio:
        cmd += [
            "-af", "aresample=async=1:first_pts=0",
            "-c:a", "aac",
            "-b:a", audio_bitrate,
            "-ar", "48000",
        ]
    else:
        cmd += ["-an"]

    cmd += [
        "-movflags", "+faststart",
        "-avoid_negative_ts", "make_zero",
        str(out),
    ]

    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    if proc.returncode != 0:
        raise CutterError(f"FFmpeg failed (rc={proc.returncode}): {(proc.stderr or '')[-500:]}")
    if not out.exists() or out.stat().st_size == 0:
        raise CutterError(f"FFmpeg produced an empty output file: {out}")

    out_info = probe_media(out)
    return ClipArtifact(
        video_path=out.resolve(),
        width=out_info.width,
        height=out_info.height,
        duration_s=out_info.duration,
        clip_start_s=clip_start,
        clip_end_s=clip_end,
        is_preview=preview,
        has_subtitles=burn_subtitles,
        srt_path=srt_path,
        ass_path=ass_path,
    )


def render_preview(
    source_path: str | Path,
    moment: Moment,
    output_path: str | Path,
    all_words: Sequence[WordToken] = (),
    media_info: Optional[MediaInfo] = None,
    burn_subtitles: bool = False,
    custom_cues: Optional[Sequence[SubtitleCue]] = None,
) -> ClipArtifact:
    return cut_clip(
        source_path=source_path,
        moment=moment,
        output_path=output_path,
        all_words=all_words,
        media_info=media_info,
        burn_subtitles=burn_subtitles,
        custom_cues=custom_cues,
        preview=True,
    )


def render_final_export(
    source_path: str | Path,
    moment: Moment,
    output_path: str | Path,
    all_words: Sequence[WordToken] = (),
    media_info: Optional[MediaInfo] = None,
    burn_subtitles: bool = True,
    custom_cues: Optional[Sequence[SubtitleCue]] = None,
) -> ClipArtifact:
    return cut_clip(
        source_path=source_path,
        moment=moment,
        output_path=output_path,
        all_words=all_words,
        media_info=media_info,
        burn_subtitles=burn_subtitles,
        custom_cues=custom_cues,
        preview=False,
    )
