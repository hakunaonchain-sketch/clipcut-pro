"""Exact word-timed subtitle generation (SRT & ASS), editing, and removal."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence

from .transcribe import WordToken


@dataclass
class SubtitleCue:
    index: int
    start: float
    end: float
    text: str


def build_clip_words(
    all_words: Sequence[WordToken],
    clip_start_s: float,
    clip_end_s: float,
    word_start_id: Optional[int] = None,
    word_end_id: Optional[int] = None,
) -> List[WordToken]:
    clip_dur = max(0.05, clip_end_s - clip_start_s)
    selected: List[WordToken] = []
    for w in all_words:
        if word_start_id is not None and word_end_id is not None:
            if not (word_start_id <= w.id <= word_end_id):
                continue
        else:
            if w.end <= clip_start_s or w.start >= clip_end_s:
                continue
        rel_start = max(0.0, round(w.start - clip_start_s, 3))
        rel_end = min(clip_dur, max(rel_start + 0.04, round(w.end - clip_start_s, 3)))
        selected.append(WordToken(id=w.id, word=w.word, start=rel_start, end=rel_end, speaker=w.speaker))
    return selected


def group_words_into_cues(
    clip_words: Sequence[WordToken],
    max_words_per_cue: int = 7,
    max_chars_per_cue: int = 44,
    pause_gap_s: float = 0.65,
) -> List[SubtitleCue]:
    cues: List[SubtitleCue] = []
    buf: List[WordToken] = []

    def flush() -> None:
        if not buf:
            return
        text = " ".join(w.word for w in buf).strip()
        cues.append(
            SubtitleCue(
                index=len(cues) + 1,
                start=buf[0].start,
                end=max(buf[0].start + 0.08, buf[-1].end),
                text=text,
            )
        )
        buf.clear()

    for w in clip_words:
        projected_len = sum(len(x.word) + 1 for x in buf) + len(w.word)
        if buf and (
            (w.start - buf[-1].end) > pause_gap_s
            or len(buf) >= max_words_per_cue
            or projected_len > max_chars_per_cue
        ):
            flush()
        buf.append(w)
        if w.word.endswith((".", "?", "!")):
            flush()
    flush()
    return cues


def _fmt_srt_time(seconds: float) -> str:
    ms = int(round(max(0.0, seconds) * 1000))
    hrs = ms // 3_600_000
    ms %= 3_600_000
    mins = ms // 60_000
    ms %= 60_000
    secs = ms // 1000
    rem_ms = ms % 1000
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{rem_ms:03d}"


def _fmt_ass_time(seconds: float) -> str:
    cs = int(round(max(0.0, seconds) * 100))
    hrs = cs // 360_000
    cs %= 360_000
    mins = cs // 6_000
    cs %= 6_000
    secs = cs // 100
    rem_cs = cs % 100
    return f"{hrs:d}:{mins:02d}:{secs:02d}.{rem_cs:02d}"


def generate_srt(
    clip_words: Sequence[WordToken],
    dest_path: Optional[str | Path] = None,
    cues: Optional[Sequence[SubtitleCue]] = None,
) -> str:
    cue_list = list(cues) if cues is not None else group_words_into_cues(clip_words)
    blocks = []
    for i, c in enumerate(cue_list, start=1):
        blocks.append(f"{i}\n{_fmt_srt_time(c.start)} --> {_fmt_srt_time(c.end)}\n{c.text}\n")
    srt_text = "\n".join(blocks).strip() + ("\n" if blocks else "")
    if dest_path is not None:
        p = Path(dest_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(srt_text, encoding="utf-8")
    return srt_text


def _escape_ass(text: str) -> str:
    return text.replace("\\", r"\\").replace("{", r"\{").replace("}", r"\}").replace("\n", r"\N")


def fallback_cues_from_transcript(
    transcript_text: str,
    duration_s: float,
    max_words_per_cue: int = 6,
    max_chars_per_cue: int = 40,
) -> List[SubtitleCue]:
    """Synthesize evenly timed cues from verbatim transcript when word timestamps are absent."""
    words = [w for w in (transcript_text or "").strip().split() if w]
    if not words:
        return []
    total_dur = max(0.5, float(duration_s or 1.0))
    chunks: List[List[str]] = []
    buf: List[str] = []
    for w in words:
        proj = sum(len(x) + 1 for x in buf) + len(w)
        if buf and (len(buf) >= max_words_per_cue or proj > max_chars_per_cue):
            chunks.append(buf)
            buf = []
        buf.append(w)
        if w.endswith((".", "?", "!")):
            chunks.append(buf)
            buf = []
    if buf:
        chunks.append(buf)
    total_words = sum(len(c) for c in chunks)
    cues: List[SubtitleCue] = []
    cursor = 0.0
    for idx, ch in enumerate(chunks, start=1):
        span = total_dur * (len(ch) / max(1, total_words))
        start = round(cursor, 3)
        end = round(min(total_dur, cursor + max(0.25, span)), 3)
        cues.append(SubtitleCue(index=idx, start=start, end=max(start + 0.1, end), text=" ".join(ch)))
        cursor = end
    return cues


def generate_ass(
    clip_words: Sequence[WordToken],
    dest_path: Optional[str | Path] = None,
    video_width: int = 1920,
    video_height: int = 1080,
    cues: Optional[Sequence[SubtitleCue]] = None,
) -> str:
    cue_list = list(cues) if cues is not None else group_words_into_cues(clip_words)
    # Sleek, compact burned-in captions. PlayResX/PlayResY are set to the real output
    # resolution below, so Fontsize is in actual pixels and scales consistently from 720p to 1080p.
    # Landscape: ~3.2% of frame height (23px @720p, 35px @1080p).
    # Portrait: ~3.3% of frame width (36px @1080 wide), since the narrow frame wraps sooner.
    is_portrait = video_height > video_width
    if is_portrait:
        font_size = max(20, int(round(video_width * 0.033)))
    else:
        font_size = max(16, int(round(video_height * 0.032)))
    outline_px = max(1.5, round(font_size * 0.065, 1))
    shadow_px = max(0.8, round(font_size * 0.035, 1))
    margin_lr = max(40, int(round(video_width * (0.08 if is_portrait else 0.06))))
    margin_v = max(30, int(round(video_height * (0.15 if is_portrait else 0.07))))

    header = (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        f"PlayResX: {video_width}\n"
        f"PlayResY: {video_height}\n"
        "WrapStyle: 0\n"
        "ScaledBorderAndShadow: yes\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, "
        "Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Default,DejaVu Sans,{font_size},&H00FFFFFF,&H0000FFFF,&H00000000,&H80000000,"
        f"-1,0,0,0,100,100,0,0,1,{outline_px},{shadow_px},2,{margin_lr},{margin_lr},{margin_v},1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )
    events = [
        f"Dialogue: 0,{_fmt_ass_time(c.start)},{_fmt_ass_time(c.end)},Default,,0,0,0,,{_escape_ass(c.text)}"
        for c in cue_list
    ]
    ass_text = header + "\n".join(events) + "\n"
    if dest_path is not None:
        p = Path(dest_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(ass_text, encoding="utf-8")
    return ass_text


_SRT_TIME_RE = re.compile(
    r"(\d{2}):(\d{2}):(\d{2}),(\d{3})\s*-->\s*(\d{2}):(\d{2}):(\d{2}),(\d{3})"
)


def parse_srt(srt_text: str) -> List[SubtitleCue]:
    cues: List[SubtitleCue] = []
    blocks = re.split(r"\r?\n\r?\n+", srt_text.strip())
    for block in blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if len(lines) < 2:
            continue
        time_idx = 1 if _SRT_TIME_RE.search(lines[1]) else 0
        m = _SRT_TIME_RE.search(lines[time_idx])
        if not m:
            continue
        h1, m1, s1, ms1, h2, m2, s2, ms2 = map(int, m.groups())
        start = h1 * 3600 + m1 * 60 + s1 + ms1 / 1000.0
        end = h2 * 3600 + m2 * 60 + s2 + ms2 / 1000.0
        text = " ".join(lines[time_idx + 1 :]).strip()
        cues.append(SubtitleCue(index=len(cues) + 1, start=round(start, 3), end=round(end, 3), text=text))
    return cues


def edit_subtitles(
    original_cues: Sequence[SubtitleCue],
    edited_text: str,
) -> List[SubtitleCue]:
    raw = (edited_text or "").strip()
    if not raw:
        return []

    if _SRT_TIME_RE.search(raw):
        parsed = parse_srt(raw)
        if parsed:
            return parsed

    updated = [SubtitleCue(c.index, c.start, c.end, c.text) for c in original_cues]
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]

    numbered_matches = [re.match(r"^(\d+)\s*[:.)]\s*(.+)$", ln) for ln in lines]
    if numbered_matches and all(m is not None for m in numbered_matches):
        by_idx = {c.index: c for c in updated}
        for m in numbered_matches:
            assert m is not None
            idx = int(m.group(1))
            if idx in by_idx:
                by_idx[idx].text = m.group(2).strip()
        return updated

    if not updated:
        return []

    if len(lines) == len(updated):
        for cue, new_line in zip(updated, lines):
            cue.text = new_line
        return updated

    words = raw.split()
    if not words:
        return []
    total_dur = sum(max(0.1, c.end - c.start) for c in updated)
    cursor = 0
    for i, cue in enumerate(updated):
        if i == len(updated) - 1:
            chunk = words[cursor:]
        else:
            share = max(1, int(round(len(words) * (max(0.1, cue.end - cue.start) / total_dur))))
            chunk = words[cursor : cursor + share]
            cursor += share
        cue.text = " ".join(chunk).strip()
    return [c for c in updated if c.text]
