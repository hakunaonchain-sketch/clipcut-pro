"""Telegram Bot Integration for ClipCut Pro's Automated Clipping Engine."""
from __future__ import annotations

import os
import re
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .caption_intelligence import (
    PACK_STYLE_LABELS,
    format_caption_pack_message,
    generate_caption_pack,
)
from .caption_shortform import generate_shortform_copy
from .caption_x_premium import generate_premium_x_caption, regenerate_premium_x_hook
from .captions import (
    apply_manual_caption_edit,
    generate_all_caption_styles,
    select_yonann_hook,
    switch_caption_style,
)
from .cutter import compute_safe_boundaries, render_final_export, render_preview
from .digest import DigestSettingsStore, run_daily_digest
from .ingest import SOURCE_LABELS, classify_text_url, extract_first_url, ingest_source
from .moments import Moment, detect_moments, get_last_detection_stats
from .ranking import (
    filter_qualifying_moments,
    format_no_qualifying_message,
    min_qualifying_score,
)
from .monitor import SourceMonitor
from .queue_manager import ClipJob, ClipJobQueue, JobStatus
from .subtitles import SubtitleCue, build_clip_words, edit_subtitles, group_words_into_cues
from .transcribe import WordToken, transcribe_media


# "/clip" glued directly to a link, e.g. "/cliphttps://..." or "/clip@Bothttps://..." (no space typed).
_GLUED_CLIP_RE = re.compile(r"^(/clip(?:@[A-Za-z0-9_]+)?)(?=https?://)", re.IGNORECASE)


def normalize_command_text(text: str) -> str:
    """Insert the missing space in "/clip<url>" so it is handled exactly like "/clip <url>"."""
    t = text or ""
    stripped = t.lstrip()
    m = _GLUED_CLIP_RE.match(stripped)
    if not m:
        return t
    lead = t[: len(t) - len(stripped)]
    return lead + m.group(1) + " " + stripped[m.end(1):]


CLIP_COMMANDS = (
    "/start", "/help", "/status", "/cancel",
    "/clip", "/queue", "/editsubs", "/editcaption", "/captionpack", "/reghook", "/shortscopy",
    "/sources", "/addsource", "/removesource", "/prioritize", "/prioritizesource", "/checksources",
    "/digest", "/setdigest", "/settings", "/setlimit", "/setfreq",
)

TG_DOWNLOAD_LIMIT = 20 * 1024 * 1024

HELP_TEXT = "ClipCut Pro: automated podcast / interview clipping.\n\nSend me a video and I'll find the best standalone moments, rank them 0-100, and send previews, exports and captions. You can simply paste or upload, no command needed:\n- a YouTube link\n- an X / Twitter post link\n- a Google Drive link (sharing set to 'Anyone with the link')\n- a video file (up to 20 MB; bigger files: send a Google Drive link)\n\n/clip <url>  same as pasting the link\n/queue  view clip jobs\n/status  what is queued or running\n/cancel [job_id]  cancel queued (not yet started) jobs\n/editsubs <job_id> <moment_idx> <text>  edit subtitle cues\n/editcaption <job_id> <moment_idx> <text>  edit the active X caption\n/captionpack <job_id> <moment_idx>  Full 6-variant Caption Intelligence Pack\n/reghook <job_id> <moment_idx>  Regenerate a stronger X hook (keeps original transcript unchanged)\n/shortscopy <job_id> <moment_idx>  TikTok & YouTube Shorts copy\n/sources, /addsource, /removesource, /prioritizesource, /checksources  monitored YouTube channels\n/digest, /settings, /setlimit <N>, /setfreq <hours>  daily clipping digest (human approval only)\n\nEach moment card has buttons: Preview Clip, Export 1080p Raw, Export + Subtitles, Edit/Remove Subtitles, Best X / Alt X / Short X / Caption Pack (6), Yonan / Katsu / Hybrid Style, Hook 1 / 2 / 3, Edit Caption, TikTok & Shorts Copy."


def _media_attachment(m: dict):
    """Return (attachment, kind) for a video / video document / audio upload, else (None, None)."""
    if m.get("video"):
        return m["video"], "video"
    if m.get("video_note"):
        return m["video_note"], "video"
    if m.get("animation"):
        return m["animation"], "video"
    doc = m.get("document") or None
    if doc:
        mime = str(doc.get("mime_type") or "").lower()
        name = str(doc.get("file_name") or "").lower()
        if mime.startswith("video/") or mime.startswith("audio/") or Path(name).suffix in (
            ".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi", ".mp3", ".m4a", ".wav", ".aac", ".ogg"
        ):
            return doc, "document"
        return doc, "other_document"
    if m.get("audio"):
        return m["audio"], "audio"
    return None, None


def _db_path() -> Path:
    explicit = (os.environ.get("CLIPENGINE_DB") or "").strip()
    if explicit:
        p = Path(explicit)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p
    store_dir = Path(os.environ.get("STORE_DIR", "store"))
    store_dir.mkdir(parents=True, exist_ok=True)
    return store_dir / "clipengine.sqlite"


def _reconstruct_moment(d: Dict[str, Any]) -> Moment:
    return Moment(
        start_ts=d["start_ts"],
        end_ts=d["end_ts"],
        start_s=float(d["start_s"]),
        end_s=float(d["end_s"]),
        duration_s=float(d["duration_s"]),
        verbatim_transcript=d["verbatim_transcript"],
        speaker=d.get("speaker", "Speaker 1"),
        opening_sentence=d.get("opening_sentence", ""),
        why_interesting=d.get("why_interesting", ""),
        standalone_score=float(d.get("standalone_score", 0.0)),
        hook_score=float(d.get("hook_score", 0.0)),
        shareability_score=float(d.get("shareability_score", 0.0)),
        overall_ranking=int(d.get("overall_ranking", 1)),
        composite_score=float(d.get("composite_score", 0.0)),
        editorial_score=float(d.get("editorial_score", 0.0)),
        score_breakdown=d.get("score_breakdown") or {},
        penalties_applied=d.get("penalties_applied") or [],
        score_explanation=d.get("score_explanation", ""),
        matched_criteria=d.get("matched_criteria") or [],
        word_start_id=int(d.get("word_start_id", 0)),
        word_end_id=int(d.get("word_end_id", 0)),
        segment_start_id=int(d.get("segment_start_id", 0)),
        segment_end_id=int(d.get("segment_end_id", 0)),
    )


def _reconstruct_words(raw: List[dict]) -> List[WordToken]:
    return [
        WordToken(
            id=int(w["id"]),
            word=str(w["word"]),
            start=float(w["start"]),
            end=float(w["end"]),
            speaker=str(w.get("speaker") or "Speaker 1"),
        )
        for w in (raw or [])
    ]


def build_moment_keyboard(job_id: str, moment_idx: int, active_style: str = "premium_x") -> dict:
    """Single-button keyboard for delivered X captions (no Katsu/Yonann/Caption Pack buttons)."""
    return {
        "inline_keyboard": [
            [
                {"text": "\U0001f504 Regenerate caption", "callback_data": f"ce:reghook:{job_id}:{moment_idx}"},
            ]
        ]
    }

def build_clip_video_keyboard(job_id: str, moment_idx: int) -> dict:
    """Buttons attached to the delivered clip video itself (not the X caption message)."""
    return {
        "inline_keyboard": [
            [
                {"text": "🖼 Thumbnail", "callback_data": f"ce:thumb:{job_id}:{moment_idx}"},
            ]
        ]
    }


def _send_clip_video(tg_mod: Any, chat_id: int, path: str, caption: str, width: int, height: int, reply_markup: dict):
    """Send the clip video with its Thumbnail button when the Telegram module supports reply_markup."""
    try:
        import inspect
        params = inspect.signature(tg_mod.send_video).parameters
        supports = "reply_markup" in params or any(p.kind == p.VAR_KEYWORD for p in params.values())
    except (TypeError, ValueError):
        supports = True
    if supports:
        return tg_mod.send_video(chat_id, path, caption, width, height, reply_markup=reply_markup)
    return tg_mod.send_video(chat_id, path, caption, width, height)


def _video_file_ref(resp: Any) -> Tuple[Optional[str], Optional[int]]:
    """Telegram file_id and size of a sent video, so the clip can be fetched again after a runner restart."""
    if not isinstance(resp, dict):
        return None, None
    res = resp.get("result") or resp
    if not isinstance(res, dict):
        return None, None
    media = res.get("video") or res.get("document") or {}
    return media.get("file_id"), media.get("file_size")


def format_moment_card(
    job_id: str,
    moment_idx: int,
    m: Moment,
    active_caption: Dict[str, Any],
    caption_pack: Optional[Dict[str, Any]] = None,
) -> str:
    style = active_caption.get("style", "premium_x")
    style_label = "Premium X" if style == "premium_x" else PACK_STYLE_LABELS.get(style, style)
    lines = [
        f"Moment #{m.overall_ranking} (Job {job_id}, idx {moment_idx}) · Score {m.editorial_score:.1f}/100",
    ]
    if caption_pack:
        if caption_pack.get("clip_title"):
            lines.append(f"Clip Title: {caption_pack['clip_title']}")
        if caption_pack.get("niche_label"):
            lines.append(f"Niche: {caption_pack['niche_label']}")
        if caption_pack.get("video_hook"):
            lines.append(f"3s Video Hook: {caption_pack['video_hook']}")
        rec_key = caption_pack.get("recommended_key", "best_x")
        rec_name = PACK_STYLE_LABELS.get(rec_key, "Best X")
        rec_reason = caption_pack.get("recommendation_reason") or ""
        lines.append(f"Recommended: {rec_name}" + (f" — {rec_reason}" if rec_reason else ""))
    lines.extend([
        f"Timestamps: {m.start_ts} -> {m.end_ts} ({m.duration_s:.1f}s)",
        f"Speaker: {m.speaker}",
        f"Opening: {m.opening_sentence}",
        f"Why interesting: {m.why_interesting}",
        f"Scores: Standalone {m.standalone_score}/10 | Hook {m.hook_score}/10 | Shareability {m.shareability_score}/10",
        f"Editorial Potential: {m.editorial_score:.1f}/100",
        f"Explanation: {m.score_explanation}",
        f"Verbatim transcript:\n{m.verbatim_transcript[:1200]}",
        f"\n--- X Caption ({style_label}) ---\n{active_caption.get('caption', '')}",
        *(
            [f"\n--- Self-reply (attribution, @pengs_love style) ---\n{(caption_pack or {}).get('attribution_reply', '')}"]
            if (caption_pack or {}).get("attribution_reply") and (style in PACK_STYLE_LABELS or style == "premium_x")
            else []
        ),
        f"\nNote: {m.score_disclaimer}",
    ])
    return "\n".join(lines)


def _send_tg_message(tg_mod: Any, chat_id: int, text: str, reply_markup=None, reply_to_message_id=None):
    """Send a Telegram message with optional reply_to_message_id, staying compatible with minimal test stubs."""
    if reply_to_message_id is not None:
        try:
            return tg_mod.send_message(chat_id, text, reply_markup=reply_markup, reply_to_message_id=reply_to_message_id)
        except TypeError:
            pass
    return tg_mod.send_message(chat_id, text, reply_markup=reply_markup)


def format_video_delivery_caption(clip_no: int, total: int, m: Moment) -> str:
    """Compact mobile video caption: Clip 1/N · 44s · Score 86.5/100 + 1-line why-it-hits reason."""
    header = f"Clip {clip_no}/{total} \u00b7 {round(m.duration_s):.0f}s \u00b7 Score {m.editorial_score:.1f}/100"
    why = re.sub(r"\s+", " ", (m.why_interesting or "").strip())
    if why:
        if len(why) > 160:
            why = why[:157].rstrip() + "..."
        return f"{header}\n{why}"
    return header


def extract_copyable_x_caption(entry: Dict[str, Any]) -> str:
    """Return ONLY the clean, 1-tap copy-paste X caption (hook + blank line + verbatim quotes).

    Contains zero 'Clip 1', zero 'Score', zero headers, and zero metadata labels.
    """
    active_style = entry.get("active_style", "premium_x")
    if active_style == "premium_x":
        prem = entry.get("premium_x") or {}
        body = (prem.get("post_body") or "").strip()
        if body:
            return body
        cap = (prem.get("caption") or "").strip()
        return re.sub(r"^CLIP\s+\d+\s*\u00b7\s*X CAPTION\s*\n\n", "", cap).strip()
    caps = entry.get("captions") or {}
    active_cap = caps.get(active_style) or caps.get("premium_x") or caps.get("best_x") or {}
    if isinstance(active_cap, dict):
        body = (active_cap.get("post_body") or active_cap.get("caption") or "").strip()
        return re.sub(r"^CLIP\s+\d+\s*\u00b7\s*X CAPTION\s*\n\n", "", body).strip()
    return ""


TELEGRAM_TEXT_LIMIT = 4096


def clip_transcript_text(entry: Dict[str, Any], words: Optional[Sequence[Any]] = None) -> str:
    """Word-for-word transcript of the exact trimmed clip window.

    Prefers the stored word tokens inside the moment's word_start_id..word_end_id range (the same
    range the cutter and burned-in subtitles use), falling back to the moment's verbatim transcript.
    Whitespace is normalised only; the words themselves are never rewritten.
    """
    moment = entry.get("moment") or {}
    text = ""
    try:
        ws = moment.get("word_start_id")
        we = moment.get("word_end_id")
        if words and ws is not None and we is not None and int(we) >= int(ws):
            picked = []
            for w in words:
                wid = w.get("id") if isinstance(w, dict) else getattr(w, "id", None)
                if wid is None:
                    continue
                if int(ws) <= int(wid) <= int(we):
                    picked.append(str(w.get("word") if isinstance(w, dict) else getattr(w, "word", "")))
            text = " ".join(picked)
    except Exception:
        text = ""
    if not text.strip():
        text = str(moment.get("verbatim_transcript") or "")
    text = re.sub(r"\s+", " ", text).strip()
    if text and text[0].islower():
        text = text[0].upper() + text[1:]
    return text


def format_clip_transcript_messages(clip_no: int, transcript: str, limit: int = TELEGRAM_TEXT_LIMIT) -> List[str]:
    """Build the separate transcript message(s): '📝 Transcript (Clip X)' + clean readable text.

    Splits safely under Telegram's 4096-character limit, preferring sentence boundaries.
    """
    body = re.sub(r"\s+", " ", (transcript or "")).strip()
    if not body:
        return [f"\U0001f4dd Transcript (Clip {clip_no})\n\nNo transcript text was available for this clip."]

    header = f"\U0001f4dd Transcript (Clip {clip_no})"
    single = f"{header}\n\n{body}"
    if len(single) <= limit:
        return [single]

    # Reserve room for a part marker like " (2/3)".
    budget = max(200, limit - len(header) - 16)
    sentences = re.split(r"(?<=[.!?])\s+", body)
    pieces: List[str] = []
    for sent in sentences:
        while len(sent) > budget:
            cut = sent.rfind(" ", 0, budget)
            if cut <= 0:
                cut = budget
            pieces.append(sent[:cut].strip())
            sent = sent[cut:].strip()
        if sent:
            pieces.append(sent)

    chunks: List[str] = []
    cur = ""
    for piece in pieces:
        cand = f"{cur} {piece}".strip() if cur else piece
        if len(cand) <= budget:
            cur = cand
        else:
            if cur:
                chunks.append(cur)
            cur = piece
    if cur:
        chunks.append(cur)

    total = len(chunks)
    return [f"{header} ({i}/{total})\n\n{chunk}" for i, chunk in enumerate(chunks, start=1)]


def send_clip_transcript(tg_mod: Any, chat_id: int, clip_no: int, entry: Dict[str, Any], words: Optional[Sequence[Any]] = None) -> None:
    """Send the clip transcript in its own message(s). Never raises, so clip delivery cannot break."""
    try:
        text = clip_transcript_text(entry, words)
        for msg in format_clip_transcript_messages(clip_no, text):
            tg_mod.send_message(chat_id, msg)
    except Exception:
        pass


def number_of(entry: Dict[str, Any]) -> int:
    return int((entry.get("premium_x") or {}).get("clip_number") or 1)


def _renumber_premium(entry: Dict[str, Any], n: int) -> None:
    """Keep the 'CLIP N' header equal to the card position when an earlier moment had no usable captions."""
    old_no = number_of(entry)
    old_h = f"CLIP {old_no} \u00b7 X CAPTION"
    new_h = f"CLIP {n} \u00b7 X CAPTION"
    prem = entry.get("premium_x") or {}
    for holder in (prem, (entry.get("captions") or {}).get("premium_x") or {}):
        cap = holder.get("caption")
        if isinstance(cap, str) and cap.startswith(old_h):
            holder["caption"] = new_h + cap[len(old_h):]
    if prem:
        prem["clip_number"] = n


class ClipEngineTelegramController:
    def __init__(self, tg_mod: Any, db_path: Optional[Path] = None, max_workers: int = 1) -> None:
        self.tg = tg_mod
        self.db_path = Path(db_path) if db_path else _db_path()
        self.queue = ClipJobQueue(self.db_path, max_workers=max_workers)
        self.monitor = SourceMonitor(self.db_path)
        self.settings = DigestSettingsStore(self.db_path)
        self._bg_lock = threading.Lock()
        self._bg_running: set[str] = set()
        self._bg_futures: List[Future] = []
        self._bg_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="clipbg")
        self.queue.start_workers(self._process_clip_job, on_error=self._on_job_error)

    def _submit_background_task(self, task_key: str, chat_id: int, ack_text: str, fn) -> bool:
        with self._bg_lock:
            if task_key in self._bg_running:
                self.tg.send_message(
                    chat_id,
                    f"A {task_key} run is already in progress in the background. I'll send results when it finishes.",
                )
                return False
            self._bg_running.add(task_key)
        self.tg.send_message(chat_id, ack_text)

        def _runner() -> None:
            try:
                fn()
            except Exception as exc:
                self.tg.send_message(chat_id, f"Background {task_key} failed: {str(exc)[:800]}")
            finally:
                with self._bg_lock:
                    self._bg_running.discard(task_key)

        fut = self._bg_executor.submit(_runner)
        with self._bg_lock:
            self._bg_futures = [f for f in self._bg_futures if not f.done()]
            self._bg_futures.append(fut)
        return True

    def wait_for_background_tasks(self, timeout_s: float = 15.0) -> None:
        with self._bg_lock:
            futs = list(self._bg_futures)
        for f in futs:
            f.result(timeout=timeout_s)

    def shutdown(self, wait: bool = True) -> None:
        self.queue.stop_workers(wait=wait)
        self._bg_executor.shutdown(wait=wait)
        if getattr(self, "_archive_executor", None) is not None:
            self._archive_executor.shutdown(wait=wait)

    def _on_job_error(self, job: ClipJob, exc: Exception) -> None:
        self.tg.send_message(job.chat_id, f"Clip job {job.job_id} failed: {str(exc)[:800]}")

    def _process_clip_job(self, job: ClipJob) -> Dict[str, Any]:
        chat_id = job.chat_id
        workdir = Path(job.workdir)
        workdir.mkdir(parents=True, exist_ok=True)  # workdir may be gone after a runner restart
        src = job.source
        if job.source_type == "telegram_file":
            ext = str((job.payload or {}).get("file_ext") or ".mp4")
            if not re.match(r"^\.[A-Za-z0-9]{1,6}$", ext):
                ext = ".mp4"
            dest = workdir / f"uploaded_source{ext}"
            self.tg.download_file(src, dest)
            src = str(dest)

        info = ingest_source(src, workdir, max_height=1080)
        tx = transcribe_media(info.source_path, workdir)
        moments = detect_moments(tx, title=info.title, channel=info.channel, max_moments=10)
        if (job.payload or {}).get("qualifying_override"):
            # Owner pressed "Send top clip anyway": keep only the single best-scored moment.
            moments = sorted(moments, key=lambda m: m.editorial_score, reverse=True)[:1]
        else:
            # Strict qualifying-score filter BEFORE caption generation (Groq) and any cutting/export.
            bar = min_qualifying_score()
            found = len(moments)
            best = max((m.editorial_score for m in moments), default=None)
            moments, _dropped = filter_qualifying_moments(moments, threshold=bar)
            if not moments:
                stats = get_last_detection_stats()
                failed_parts = int(stats.get("chunks_failed") or 0)
                total_parts = int(stats.get("chunks_total") or 0)
                if failed_parts > 0:
                    # Parts of the video were never analysed by the AI (rate limit / invalid fallback answer).
                    # Say so, instead of implying the content itself failed the score bar.
                    backup = " The backup scorer checked those parts instead." if stats.get("heuristic_used") else ""
                    reason = "The AI limit was hit" if stats.get("rate_limited") else "The AI could not analyse part of this video"
                    msg = (
                        f"Job {job.job_id}: {reason}, so {failed_parts} of {total_parts} parts of this video "
                        f"were not analysed by the AI.{backup} "
                        + format_no_qualifying_message(bar, best, found)
                    )
                else:
                    msg = f"Job {job.job_id}: " + format_no_qualifying_message(bar, best, found)
                self.tg.send_message(
                    chat_id,
                    msg
                    + (" Use the button to send the top clip anyway." if found else ""),
                    reply_markup=(
                        {"inline_keyboard": [[{"text": "Send top clip anyway", "callback_data": f"ce:sendtop:{job.job_id}"}]]}
                        if found else None
                    ),
                )
                return {"media": info.to_dict(), "moments": [], "awaiting_preview": False,
                        "qualifying_threshold": bar, "best_score": best, "candidates_found": found}

        if not moments:
            self.tg.send_message(
                chat_id,
                f"Job {job.job_id} finished: no standalone moments passed the editorial quality bar.",
            )
            return {"media": info.to_dict(), "moments": [], "awaiting_preview": False}

        moments_data: List[Dict[str, Any]] = []
        caption_failures: List[str] = []
        used_hook_patterns: List[str] = []
        used_premium_patterns: List[str] = []
        def _captions_for_moment(item):
            number, m = item
            if not (m.verbatim_transcript or "").strip():
                return None, "moment had no spoken text"
            seg_texts: Optional[List[str]] = None
            if getattr(tx, "segments", None) and m.segment_end_id >= m.segment_start_id >= 0:
                sliced = [
                    (s.text or "").strip()
                    for s in tx.segments[m.segment_start_id : m.segment_end_id + 1]
                    if (s.text or "").strip()
                ]
                if sliced:
                    seg_texts = sliced
            try:
                styles = generate_all_caption_styles(m, source_channel=info.channel, source_handle=info.channel_handle)
                pack = generate_caption_pack(
                    m,
                    source_title=info.title,
                    source_channel=info.channel,
                    source_handle=info.channel_handle,
                    used_hook_patterns=list(used_hook_patterns),
                )
                premium_x = generate_premium_x_caption(
                    m,
                    clip_number=number,
                    source_title=info.title,
                    source_channel=info.channel,
                    source_handle=info.channel_handle,
                    original_segments=seg_texts,
                    used_patterns=list(used_premium_patterns),
                )
            except Exception as exc:
                # One moment whose captions fail must not sink the whole job when other moments are fine.
                return None, str(exc)[:200]
            merged_captions = dict(styles)
            merged_captions.update(pack.to_caption_entries())
            merged_captions["premium_x"] = premium_x.to_caption_entry()
            return {
                "entry": {
                    "moment": m.to_dict(),
                    "active_style": "premium_x",
                    "captions": merged_captions,
                    "caption_pack": pack.to_dict(),
                    "premium_x": premium_x.to_dict(),
                    "transcript_segments": list(premium_x.original_captions),
                    "custom_cues": None,
                    "subtitles_enabled": True,
                },
                "pack_pattern": pack.hook_pattern,
                "premium_pattern": premium_x.hook_pattern,
            }, None

        # ClipCut's fast path: caption every moment at the same time (each moment's calls stay in order),
        # then join results in ranking order. CLIP numbers follow the final card order.
        items = list(enumerate(moments, 1))
        workers = max(1, min(len(items), int(os.environ.get("CAPTION_WORKERS", "4") or 4)))
        if workers > 1 and len(items) > 1:
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="clipcaps") as ex:
                outcomes = list(ex.map(_captions_for_moment, items))
        else:
            outcomes = [_captions_for_moment(it) for it in items]
        for res, err in outcomes:
            if res is None:
                caption_failures.append(err or "caption failed")
                continue
            used_hook_patterns.append(res["pack_pattern"])
            used_premium_patterns.append(res["premium_pattern"])
            entry = res["entry"]
            final_no = len(moments_data) + 1
            if final_no != number_of(entry):
                _renumber_premium(entry, final_no)
            moments_data.append(entry)

        if not moments_data:
            self.tg.send_message(
                chat_id,
                f"Job {job.job_id} finished: {len(moments)} moment(s) were found, but none had usable spoken "
                f"lines to quote in an X caption, so no clip cards were created. "
                f"Try a different part of the video or another source.",
            )
            return {"media": info.to_dict(), "moments": [], "awaiting_preview": False,
                    "caption_failures": caption_failures}

        result = {
            "media": info.to_dict(),
            "words": [w.to_dict() for w in tx.words],
            "moments": moments_data,
            "awaiting_preview": True,
        }
        self.queue.update_job(job.job_id, status=JobStatus.AWAITING_PREVIEW, result=result)

        self.tg.send_message(
            chat_id,
            f'Job {job.job_id}: found {len(moments_data)} ranked standalone moment(s) from "{info.title or "source"}".',
        )

        src_on_disk = bool(info.source_path and Path(info.source_path).exists())
        can_send_video = src_on_disk and hasattr(self.tg, "send_video")
        if can_send_video:
            # Fast parallel clip rendering (preserves e513b99 pipeline) -> deliver video first with
            # compact metadata caption, followed immediately by a reply to that exact video containing
            # ONLY the pure 1-tap copy-paste X caption + inline buttons.
            out_dir = workdir / "exports"
            out_dir.mkdir(parents=True, exist_ok=True)
            total_clips = len(moments_data)

            def _render_one(pair):
                idx_i, ent_i = pair
                m_i = _reconstruct_moment(ent_i["moment"])
                out_f = out_dir / f"export_sub_m{idx_i}.mp4"
                try:
                    art_i = render_final_export(info.source_path, m_i, out_f, all_words=tx.words, burn_subtitles=True)
                    return idx_i, art_i, None
                except Exception as exc:
                    return idx_i, None, str(exc)[:200]

            render_workers = max(1, min(total_clips, int(os.environ.get("CUT_WORKERS", "2") or 2)))
            pairs = list(enumerate(moments_data))
            if render_workers > 1 and total_clips > 1:
                with ThreadPoolExecutor(max_workers=render_workers, thread_name_prefix="clipcut") as ex:
                    rendered = list(ex.map(_render_one, pairs))
            else:
                rendered = [_render_one(p) for p in pairs]

            for idx, art, r_err in rendered:
                entry = moments_data[idx]
                m_obj = _reconstruct_moment(entry["moment"])
                active_style = entry.get("active_style", "premium_x")
                kb = build_moment_keyboard(job.job_id, idx, active_style=active_style)
                if art is not None:
                    vid_caption = format_video_delivery_caption(idx + 1, total_clips, m_obj)
                    vid_resp = _send_clip_video(
                        self.tg, chat_id, str(art.video_path), vid_caption, art.width, art.height,
                        build_clip_video_keyboard(job.job_id, idx),
                    )
                    vid_msg_id = None
                    if isinstance(vid_resp, dict):
                        vid_msg_id = (vid_resp.get("result") or {}).get("message_id") or vid_resp.get("message_id")
                    entry["video_message_id"] = vid_msg_id
                    entry["exported_video_path"] = str(art.video_path)
                    file_id, file_size = _video_file_ref(vid_resp)
                    if file_id:
                        entry["video_file_id"] = file_id
                        entry["video_file_size"] = file_size
                    clean_x_caption = extract_copyable_x_caption(entry)
                    _send_tg_message(
                        self.tg,
                        chat_id,
                        clean_x_caption,
                        reply_markup=kb,
                        reply_to_message_id=vid_msg_id,
                    )
                    send_clip_transcript(self.tg, chat_id, idx + 1, entry, tx.words)
                    if not (isinstance(vid_resp, dict) and vid_resp.get("ok") is False):
                        self._archive_sent_clip(chat_id, job.job_id, idx, entry)
                else:
                    active_cap = entry["captions"].get(active_style) or entry["captions"].get("best_x") or entry["captions"]["yonann"]
                    card = format_moment_card(job.job_id, idx, m_obj, active_cap, caption_pack=entry.get("caption_pack"))
                    self.tg.send_message(chat_id, card, reply_markup=kb)
                    send_clip_transcript(self.tg, chat_id, idx + 1, entry, tx.words)
            self.queue.update_job(job.job_id, status=JobStatus.AWAITING_PREVIEW, result=result)
        else:
            for idx, entry in enumerate(moments_data):
                m_obj = _reconstruct_moment(entry["moment"])
                active_style = entry.get("active_style", "premium_x")
                active_cap = entry["captions"].get(active_style) or entry["captions"].get("best_x") or entry["captions"]["yonann"]
                card = format_moment_card(job.job_id, idx, m_obj, active_cap, caption_pack=entry.get("caption_pack"))
                kb = build_moment_keyboard(job.job_id, idx, active_style=active_style)
                self.tg.send_message(chat_id, card, reply_markup=kb)
                send_clip_transcript(self.tg, chat_id, idx + 1, entry, tx.words)

        return result

    def is_clip_message(self, m: dict) -> bool:
        """True for clipping commands, pasted links, and video/audio uploads."""
        text = normalize_command_text((m.get("text") or m.get("caption") or "")).strip()
        if text.startswith("/"):
            return text.split()[0].lower().split("@")[0] in CLIP_COMMANDS
        if extract_first_url(text):
            return True
        return _media_attachment(m)[0] is not None

    def _enqueue_url(self, chat_id: int, url: str, kind: str) -> None:
        try:
            job = self.queue.enqueue(chat_id, url, source_type=kind)
        except RuntimeError as exc:
            self.tg.send_message(chat_id, str(exc))
            return
        label = SOURCE_LABELS.get(kind, kind)
        self.tg.send_message(chat_id, f"Queued {label} clip job {job.job_id}. Use /queue to track status.")

    def _enqueue_upload(self, chat_id: int, vid: dict, kind: str) -> None:
        if (vid.get("file_size") or 0) > TG_DOWNLOAD_LIMIT:
            self.tg.send_message(
                chat_id,
                "That file is over 20 MB, and Telegram only lets bots download files up to 20 MB. "
                "Upload it to Google Drive, set sharing to 'Anyone with the link', and send me the link.",
            )
            return
        fname = str(vid.get("file_name") or "")
        ext = Path(fname).suffix.lower() if fname else (".mp3" if kind == "audio" else ".mp4")
        try:
            job = self.queue.enqueue(chat_id, vid["file_id"], source_type="telegram_file", payload={"file_ext": ext or ".mp4"})
        except RuntimeError as exc:
            self.tg.send_message(chat_id, str(exc))
            return
        self.tg.send_message(chat_id, f"Queued uploaded media clip job {job.job_id}. Use /queue to track status.")

    def _handle_source(self, chat_id: int, m: dict, text: str, usage: str) -> bool:
        """Queue a URL found in text or an uploaded media file. Shared by /clip and plain pasted messages."""
        url, kind = classify_text_url(text)
        if url and kind:
            self._enqueue_url(chat_id, url, kind)
            return True
        vid, vkind = _media_attachment(m)
        if vid and vkind == "other_document":
            mime = str(vid.get("mime_type") or "unknown")
            self.tg.send_message(chat_id, f"Unsupported document type ({mime}). Upload a video or audio file, or send a YouTube, X or Google Drive link.")
            return True
        if vid:
            self._enqueue_upload(chat_id, vid, vkind)
            return True
        if url:
            self.tg.send_message(chat_id, f"That link doesn't look like a supported video link: {url[:200]}\nSend a YouTube, X / Twitter or Google Drive link, or upload a video file.")
            return True
        self.tg.send_message(chat_id, usage)
        return True

    def handle_message(self, m: dict) -> bool:
        chat_id = (m.get("chat") or {}).get("id")
        if not chat_id:
            return False
        text = normalize_command_text((m.get("text") or m.get("caption") or "")).strip()
        parts = text.split()
        first = parts[0] if parts else ""
        if not first.startswith("/"):
            # Pasted link or uploaded/forwarded video: queue directly, no /clip needed.
            if text or _media_attachment(m)[0]:
                return self._handle_source(
                    chat_id, m, text,
                    "Send a YouTube, X / Twitter or Google Drive link, or upload a video file, and I'll clip it. /help lists all commands.",
                )
            return False
        cmd = first.lower().split("@")[0]
        if cmd not in CLIP_COMMANDS:
            self.tg.send_message(chat_id, f"Unknown command {cmd}. Send /help to see what I can do.")
            return True

        if cmd in ("/start", "/help"):
            self.tg.send_message(chat_id, HELP_TEXT)
            return True

        if cmd == "/clip":
            rest = text[len(parts[0]):].strip()
            return self._handle_source(
                chat_id, m, rest,
                "Usage: /clip <YouTube, X or Google Drive URL>, or upload a video file. You can also just paste the link or upload the video without /clip.",
            )

        if cmd == "/queue":
            jobs = self.queue.list_jobs(chat_id=chat_id, limit=10)
            if not jobs:
                self.tg.send_message(chat_id, "No clip jobs in the queue yet.")
                return True
            lines = ["Clip Engine Queue:"]
            for j in jobs:
                err = f" ({j.error[:80]})" if j.error else ""
                lines.append(f"- {j.job_id} | {j.status} | {j.source[:60]}{err}")
            self.tg.send_message(chat_id, "\n".join(lines))
            return True

        if cmd == "/editsubs":
            m_edit = re.match(r"^/editsubs\s+(\S+)\s+(\d+)\s+(.+)$", text, re.DOTALL | re.IGNORECASE)
            if not m_edit:
                self.tg.send_message(chat_id, "Usage: /editsubs <job_id> <moment_idx> <edited subtitle lines or SRT>")
                return True
            job_id, idx_s, new_sub_text = m_edit.groups()
            self._apply_subtitle_edit(chat_id, job_id, int(idx_s), new_sub_text)
            return True

        if cmd == "/editcaption":
            m_cap = re.match(r"^/editcaption\s+(\S+)\s+(\d+)\s+(.+)$", text, re.DOTALL | re.IGNORECASE)
            if not m_cap:
                self.tg.send_message(chat_id, "Usage: /editcaption <job_id> <moment_idx> <edited X caption>")
                return True
            job_id, idx_s, new_cap_text = m_cap.groups()
            self._apply_caption_edit(chat_id, job_id, int(idx_s), new_cap_text)
            return True

        if cmd == "/captionpack":
            if len(parts) < 3 or not parts[2].isdigit():
                self.tg.send_message(chat_id, "Usage: /captionpack <job_id> <moment_idx>")
                return True
            self._send_caption_pack(chat_id, parts[1], int(parts[2]))
            return True

        if cmd == "/reghook":
            if len(parts) < 3 or not parts[2].isdigit():
                self.tg.send_message(chat_id, "Usage: /reghook <job_id> <moment_idx>")
                return True
            self._regenerate_hook(chat_id, parts[1], int(parts[2]))
            return True

        if cmd == "/shortscopy":
            if len(parts) < 3 or not parts[2].isdigit():
                self.tg.send_message(chat_id, "Usage: /shortscopy <job_id> <moment_idx>")
                return True
            self._send_shortform_copy(chat_id, parts[1], int(parts[2]))
            return True

        if cmd == "/sources":
            srcs = self.monitor.list_sources()
            lines = [f"Monitored Sources ({len(srcs)} total, top 25 shown):"]
            for s in srcs[:25]:
                lines.append(f"- [P{s.priority}] {s.channel_name} ({s.niche}) | {s.channel_id}")
            self.tg.send_message(chat_id, "\n".join(lines))
            return True

        if cmd == "/addsource":
            if len(parts) < 3:
                self.tg.send_message(chat_id, "Usage: /addsource <channel_id> <niche> [priority 1-5] [channel_name]")
                return True
            cid = parts[1]
            niche = parts[2].replace("_", " ")
            prio = int(parts[3]) if len(parts) >= 4 and parts[3].isdigit() else 3
            name = " ".join(parts[4:]) if len(parts) >= 5 else cid
            url = cid if cid.startswith("http") else f"https://www.youtube.com/channel/{cid}"
            self.monitor.add_source(cid, name, url, niche, priority=prio)
            self.tg.send_message(chat_id, f"Added source {name} ({cid}) in '{niche}' with priority {prio}.")
            return True

        if cmd == "/removesource":
            if len(parts) < 2:
                self.tg.send_message(chat_id, "Usage: /removesource <channel_id_or_name>")
                return True
            ident = " ".join(parts[1:])
            ok = self.monitor.remove_source(ident)
            self.tg.send_message(chat_id, f"Removed source '{ident}'." if ok else f"Source '{ident}' not found.")
            return True

        if cmd in ("/prioritize", "/prioritizesource"):
            if len(parts) < 3 or not parts[-1].isdigit():
                self.tg.send_message(chat_id, "Usage: /prioritizesource <channel_id_or_name> <1-5>")
                return True
            prio = int(parts[-1])
            ident = " ".join(parts[1:-1])
            ok = self.monitor.set_priority(ident, prio)
            self.tg.send_message(chat_id, f"Updated '{ident}' priority to {prio}." if ok else f"Source '{ident}' not found.")
            return True

        if cmd == "/checksources":
            def _do_check() -> None:
                found = self.monitor.check_sources(max_alerts_per_run=8)
                if not found:
                    self.tg.send_message(chat_id, "Checked monitored sources: no new long-form videos found.")
                    return
                self.tg.send_message(chat_id, f"Found {len(found)} new long-form video(s) (nothing auto-downloaded):")
                for v in found:
                    kb = {"inline_keyboard": [[{"text": "Queue for Clipping", "callback_data": f"ce:qvid:{v.video_id}"}]]}
                    self.tg.send_message(
                        chat_id,
                        f"[{v.suitability_score:.1f}] {v.channel_name} ({v.niche})\n{v.title}\n{v.url}",
                        reply_markup=kb,
                    )

            self._submit_background_task(
                "checksources",
                chat_id,
                "Checking monitored YouTube sources in the background... I'll reply as soon as it finishes.",
                _do_check,
            )
            return True

        if cmd == "/digest":
            cfg = self.settings.get_all()
            def _do_digest() -> None:
                _, msgs = run_daily_digest(self.db_path, force=True)
                for msg in msgs:
                    self.tg.send_message(chat_id, msg)

            self._submit_background_task(
                "digest",
                chat_id,
                f"Started daily digest in the background (limit={cfg['daily_recommendation_limit']}, "
                f"freq={cfg['monitor_frequency_hours']}h, max_videos={cfg['max_videos_per_digest']})... "
                "You can keep sending commands while it runs.",
                _do_digest,
            )
            return True

        if cmd == "/status":
            jobs = self.queue.list_jobs(chat_id=chat_id, limit=50)
            counts: Dict[str, int] = {}
            for j in jobs:
                counts[j.status] = counts.get(j.status, 0) + 1
            running = [j for j in jobs if j.status == JobStatus.RUNNING.value]
            lines = ["ClipCut Pro is online."]
            if running:
                lines.append("Working on: " + ", ".join(f"{j.job_id} ({j.source[:60]})" for j in running))
            else:
                lines.append("Idle, no clip job running.")
            lines.append(
                "Jobs: " + (", ".join(f"{k} {v}" for k, v in sorted(counts.items())) if counts else "none yet")
            )
            self.tg.send_message(chat_id, "\n".join(lines))
            return True

        if cmd == "/cancel":
            target = parts[1] if len(parts) > 1 else None
            n = self.queue.cancel_pending(chat_id, target)
            if n:
                self.tg.send_message(chat_id, f"Cancelled {n} queued job(s). A job that is already running finishes normally.")
            else:
                self.tg.send_message(chat_id, "No queued (not yet started) jobs to cancel." + (f" Job {target} was not found or already started." if target else ""))
            return True

        if cmd == "/settings":
            cfg = self.settings.get_all()
            self.tg.send_message(
                chat_id,
                "Digest settings:\n"
                f"- daily recommendation limit: {cfg['daily_recommendation_limit']} (/setlimit <N>)\n"
                f"- monitor frequency: every {cfg['monitor_frequency_hours']} h (/setfreq <hours>)\n"
                f"- max videos per digest: {cfg['max_videos_per_digest']} (/setdigest maxvideos <N>)",
            )
            return True

        if cmd in ("/setlimit", "/setfreq"):
            if len(parts) < 2 or not parts[1].isdigit():
                self.tg.send_message(chat_id, f"Usage: {cmd} <number>")
                return True
            key = "daily_recommendation_limit" if cmd == "/setlimit" else "monitor_frequency_hours"
            updated = self.settings.set_setting(key, int(parts[1]))
            self.tg.send_message(chat_id, f"Updated digest settings: {updated}")
            return True

        if cmd == "/setdigest":
            if len(parts) < 3 or not parts[2].isdigit():
                self.tg.send_message(chat_id, "Usage: /setdigest <limit|freq|maxvideos> <number>")
                return True
            key_map = {
                "limit": "daily_recommendation_limit",
                "freq": "monitor_frequency_hours",
                "maxvideos": "max_videos_per_digest",
            }
            key = key_map.get(parts[1].lower())
            if not key:
                self.tg.send_message(chat_id, "Unknown option. Use: limit, freq, or maxvideos.")
                return True
            updated = self.settings.set_setting(key, int(parts[2]))
            self.tg.send_message(chat_id, f"Updated digest settings: {updated}")
            return True

        return False

    def _handle_send_top(self, chat_id: int, job_id: str) -> bool:
        """Override button: re-run the job but send only the single top-scored clip."""
        job = self.queue.get_job(job_id)
        if not job or int(job.chat_id) != int(chat_id):
            self.tg.send_message(chat_id, f"Job {job_id} not found.")
            return True
        try:
            new_job = self.queue.enqueue(
                chat_id, job.source, source_type=job.source_type,
                payload={**(job.payload or {}), "qualifying_override": True, "override_of": job_id},
            )
        except RuntimeError as exc:
            self.tg.send_message(chat_id, str(exc))
            return True
        self.tg.send_message(chat_id, f"Queued job {new_job.job_id}: sending the top-scored clip from job {job_id} anyway.")
        return True

    def handle_callback(self, cb: dict) -> bool:
        data = str(cb.get("data") or "")
        if not data.startswith("ce:"):
            return False
        cb_id = cb.get("id")
        chat_id = ((cb.get("message") or {}).get("chat") or {}).get("id")
        if cb_id:
            try:
                self.tg.answer_callback_query(cb_id)
            except Exception:
                pass
        if not chat_id:
            return True

        parts = data.split(":")
        action = parts[1] if len(parts) > 1 else ""

        if action == "sendtop" and len(parts) >= 3:
            return self._handle_send_top(chat_id, parts[2])

        if action == "qvid" and len(parts) >= 3:
            vid = parts[2]
            if not re.match(r"^[A-Za-z0-9_-]{6,20}$", vid):
                self.tg.send_message(chat_id, "Invalid video ID in callback.")
                return True
            url = f"https://www.youtube.com/watch?v={vid}"
            job = self.queue.enqueue(chat_id, url, source_type="youtube")
            self.monitor.mark_video_status(vid, "queued")
            self.tg.send_message(chat_id, f"Queued {url} as job {job.job_id}.")
            return True

        if len(parts) < 4:
            return True
        job_id = parts[2]
        try:
            idx = int(parts[3])
        except ValueError:
            self.tg.send_message(chat_id, "Invalid moment index in callback.")
            return True
        job = self.queue.get_job(job_id)
        if not job or int(job.chat_id) != int(chat_id) or not job.result.get("moments") or idx < 0 or idx >= len(job.result["moments"]):
            self.tg.send_message(chat_id, f"Job {job_id} moment {idx} not found.")
            return True

        entry = job.result["moments"][idx]
        m_obj = _reconstruct_moment(entry["moment"])
        words = _reconstruct_words(job.result.get("words") or [])
        src_path = (job.result.get("media") or {}).get("source_path")
        custom_cues = [SubtitleCue(**c) for c in entry["custom_cues"]] if entry.get("custom_cues") else None

        if action in ("prev", "expraw", "expsub"):
            if not src_path or not Path(src_path).exists():
                self.tg.send_message(chat_id, "Source media is no longer on disk; please re-queue with /clip.")
                return True
            out_dir = Path(job.workdir) / "exports"
            out_dir.mkdir(parents=True, exist_ok=True)
            if action == "prev":
                out_file = out_dir / f"preview_m{idx}.mp4"
                art = render_preview(src_path, m_obj, out_file, all_words=words, burn_subtitles=bool(entry.get("subtitles_enabled")), custom_cues=custom_cues)
                self.tg.send_video(chat_id, str(art.video_path), f"Preview M#{m_obj.overall_ranking} ({art.width}x{art.height}, {art.duration_s:.1f}s)", art.width, art.height)
            elif action == "expraw":
                out_file = out_dir / f"export_raw_m{idx}.mp4"
                art = render_final_export(src_path, m_obj, out_file, all_words=words, burn_subtitles=False)
                self.tg.send_video(chat_id, str(art.video_path), f"Final 16:9 Raw M#{m_obj.overall_ranking} ({art.width}x{art.height}, {art.duration_s:.1f}s)", art.width, art.height)
            else:
                out_file = out_dir / f"export_sub_m{idx}.mp4"
                art = render_final_export(src_path, m_obj, out_file, all_words=words, burn_subtitles=True, custom_cues=custom_cues)
                self.tg.send_video(chat_id, str(art.video_path), f"Final 16:9 + Subtitles M#{m_obj.overall_ranking} ({art.width}x{art.height})", art.width, art.height)
            return True

        if action == "rmsub":
            entry["subtitles_enabled"] = False
            entry["custom_cues"] = None
            self.queue.update_job(job_id, result=job.result)
            self.tg.send_message(chat_id, f"Subtitles removed for job {job_id} moment {idx}. Use Export 1080p Raw for clean output.")
            return True

        if action == "edsub":
            media_dur = float((job.result.get("media") or {}).get("duration") or m_obj.end_s)
            clip_start, clip_end = compute_safe_boundaries(m_obj, words, media_dur)
            clip_words = build_clip_words(words, clip_start, clip_end, m_obj.word_start_id, m_obj.word_end_id)
            cues = custom_cues or group_words_into_cues(clip_words)
            cue_lines = "\n".join(f"{c.index}: {c.text}" for c in cues)
            self.tg.send_message(
                chat_id,
                f"Current subtitle lines for {job_id} moment {idx}:\n{cue_lines}\n\n"
                f"Send edits with:\n/editsubs {job_id} {idx} 1: Your edited line",
            )
            return True

        if action == "thumb":
            self._send_thumbnail(chat_id, job_id, idx)
            return True

        if action == "premx":
            prem_dict = self._ensure_premium_x(job, entry, m_obj, clip_number=idx + 1)
            entry["active_style"] = "premium_x"
            self.queue.update_job(job_id, result=job.result)
            kb = build_moment_keyboard(job_id, idx, active_style="premium_x")
            self.tg.send_message(chat_id, prem_dict["caption"], reply_markup=kb)
            return True

        if action == "reghook":
            self._regenerate_hook(chat_id, job_id, idx)
            return True

        if action == "pack" and len(parts) >= 5:
            variant = parts[4]
            pack_dict = self._ensure_caption_pack(job, entry, m_obj)
            if variant == "all":
                self._send_caption_pack(chat_id, job_id, idx)
                return True
            if variant in ("best_x", "alt_x", "short_x"):
                cap = entry.get("captions", {}).get(variant)
                if not cap:
                    cap = {
                        "style": variant,
                        "label": PACK_STYLE_LABELS.get(variant, variant),
                        "caption": pack_dict.get(
                            {"best_x": "best_x_caption", "alt_x": "alternative_x_caption", "short_x": "short_x_caption"}[variant],
                            "",
                        ),
                    }
                    entry.setdefault("captions", {})[variant] = cap
                entry["active_style"] = variant
                self.queue.update_job(job_id, result=job.result)
                kb = build_moment_keyboard(job_id, idx, active_style=variant)
                label = PACK_STYLE_LABELS.get(variant, variant)
                rec_badge = " [RECOMMENDED]" if pack_dict.get("recommended_key") == variant else ""
                self.tg.send_message(
                    chat_id,
                    f"Switched to {label}{rec_badge} ({pack_dict.get('niche_label', '')}):\n\n{cap['caption']}",
                    reply_markup=kb,
                )
            return True

        if action == "sty" and len(parts) >= 5:
            style = parts[4]
            cap = switch_caption_style(m_obj, style, cached_styles=entry.get("captions"))
            entry["active_style"] = style
            entry.setdefault("captions", {})[style] = cap
            self.queue.update_job(job_id, result=job.result)
            kb = build_moment_keyboard(job_id, idx, active_style=style)
            self.tg.send_message(chat_id, f"Switched to {style} style:\n\n{cap['caption']}", reply_markup=kb)
            return True

        if action == "hook" and len(parts) >= 5:
            try:
                hook_idx = int(parts[4])
            except ValueError:
                self.tg.send_message(chat_id, "Invalid hook index.")
                return True
            if hook_idx < 0:
                hook_idx = 0
            yon = entry.get("captions", {}).get("yonann")
            if yon:
                updated_yon = select_yonann_hook(yon, hook_idx)
                entry["captions"]["yonann"] = updated_yon
                entry["active_style"] = "yonann"
                self.queue.update_job(job_id, result=job.result)
                kb = build_moment_keyboard(job_id, idx, active_style="yonann")
                self.tg.send_message(chat_id, f"Yonan Hook #{hook_idx + 1} (verbatim excerpts unchanged):\n\n{updated_yon['caption']}", reply_markup=kb)
            return True

        if action == "edcap":
            self.tg.send_message(
                chat_id,
                f"To edit the caption for job {job_id} moment {idx}, send:\n"
                f"/editcaption {job_id} {idx} <your edited caption>",
            )
            return True

        if action == "short":
            self._send_shortform_copy(chat_id, job_id, idx)
            return True

        return True

    def _apply_subtitle_edit(self, chat_id: int, job_id: str, idx: int, new_text: str) -> None:
        job = self.queue.get_job(job_id)
        if not job or int(job.chat_id) != int(chat_id) or idx < 0 or idx >= len(job.result.get("moments") or []):
            self.tg.send_message(chat_id, f"Job {job_id} moment {idx} not found.")
            return
        entry = job.result["moments"][idx]
        m_obj = _reconstruct_moment(entry["moment"])
        words = _reconstruct_words(job.result.get("words") or [])
        media_dur = float((job.result.get("media") or {}).get("duration") or m_obj.end_s)
        clip_start, clip_end = compute_safe_boundaries(m_obj, words, media_dur)
        clip_words = build_clip_words(words, clip_start, clip_end, m_obj.word_start_id, m_obj.word_end_id)
        orig_cues = [SubtitleCue(**c) for c in entry["custom_cues"]] if entry.get("custom_cues") else group_words_into_cues(clip_words)
        new_cues = edit_subtitles(orig_cues, new_text)
        entry["custom_cues"] = [{"index": c.index, "start": c.start, "end": c.end, "text": c.text} for c in new_cues]
        entry["subtitles_enabled"] = True
        self.queue.update_job(job_id, result=job.result)
        self.tg.send_message(chat_id, f"Updated subtitles ({len(new_cues)} cues) for job {job_id} moment {idx}. Tap Export + Subtitles to burn them in.")

    def _apply_caption_edit(self, chat_id: int, job_id: str, idx: int, new_text: str) -> None:
        job = self.queue.get_job(job_id)
        if not job or int(job.chat_id) != int(chat_id) or idx < 0 or idx >= len(job.result.get("moments") or []):
            self.tg.send_message(chat_id, f"Job {job_id} moment {idx} not found.")
            return
        entry = job.result["moments"][idx]
        m_obj = _reconstruct_moment(entry["moment"])
        style = entry.get("active_style", "yonann")
        cur_cap = entry.get("captions", {}).get(style) or {"style": style, "caption": ""}
        try:
            updated = apply_manual_caption_edit(cur_cap, new_text, verbatim_transcript=m_obj.verbatim_transcript, enforce_verbatim=True)
        except Exception as exc:
            self.tg.send_message(chat_id, f"Caption edit rejected by verbatim/rule validator: {exc}")
            return
        entry.setdefault("captions", {})[style] = updated
        self.queue.update_job(job_id, result=job.result)
        self.tg.send_message(chat_id, f"Saved edited {style} caption:\n\n{updated['caption']}")

    def _ensure_caption_pack(self, job: ClipJob, entry: Dict[str, Any], m_obj: Moment) -> Dict[str, Any]:
        pack_dict = entry.get("caption_pack")
        if pack_dict:
            return pack_dict
        media = job.result.get("media") or {}
        pack = generate_caption_pack(
            m_obj,
            source_title=str(media.get("title") or ""),
            source_channel=str(media.get("channel") or ""),
            source_handle=str(media.get("channel_handle") or ""),
        )
        pack_dict = pack.to_dict()
        entry["caption_pack"] = pack_dict
        entry.setdefault("captions", {}).update(pack.to_caption_entries())
        self.queue.update_job(job.job_id, result=job.result)
        return pack_dict

    def _ensure_premium_x(
        self,
        job: ClipJob,
        entry: Dict[str, Any],
        m_obj: Moment,
        *,
        clip_number: int = 1,
    ) -> Dict[str, Any]:
        prem_dict = entry.get("premium_x")
        if prem_dict and prem_dict.get("caption"):
            return prem_dict
        media = job.result.get("media") or {}
        prem = generate_premium_x_caption(
            m_obj,
            clip_number=clip_number,
            source_title=str(media.get("title") or ""),
            source_channel=str(media.get("channel") or ""),
            source_handle=str(media.get("channel_handle") or ""),
            original_segments=entry.get("transcript_segments") or None,
        )
        prem_dict = prem.to_dict()
        entry["premium_x"] = prem_dict
        entry["transcript_segments"] = list(prem.original_captions)
        entry.setdefault("captions", {})["premium_x"] = prem.to_caption_entry()
        self.queue.update_job(job.job_id, result=job.result)
        return prem_dict

    THUMB_GONE_MSG = ("Sorry, I can't make a thumbnail for this clip anymore because the clip file is no longer "
                      "available. Please send the podcast link again to get fresh clips, then tap Thumbnail.")

    def _locate_clip_file(self, job: ClipJob, idx: int, entry: Dict[str, Any], out_dir: Path) -> Optional[Path]:
        """Find the delivered clip: local export, Telegram copy of the sent video, or a re-render from the source."""
        local = entry.get("exported_video_path")
        if local and Path(local).exists() and Path(local).stat().st_size > 0:
            return Path(local)
        archive = entry.get("clip_archive")
        if archive:
            try:
                from . import clip_archive
                if clip_archive.enabled():
                    pending = getattr(self, "_archive_futures", {}).get(archive)
                    if pending is not None:
                        try:
                            pending.result(timeout=300)
                        except Exception:
                            pass
                    dest = out_dir / f"thumb_archive_m{idx}.mp4"
                    return clip_archive.restore_clip(archive, dest)
            except Exception as exc:
                print(f"clip archive restore failed for job {job.job_id} clip {idx + 1}: {type(exc).__name__}", flush=True)
        file_id = entry.get("video_file_id")
        if file_id and hasattr(self.tg, "download_file"):
            dest = out_dir / f"thumb_src_m{idx}.mp4"
            try:
                self.tg.download_file(file_id, str(dest))
                if dest.exists() and dest.stat().st_size > 0:
                    return dest
            except Exception:
                pass
        src_path = (job.result.get("media") or {}).get("source_path")
        if src_path and Path(src_path).exists():
            try:
                m_obj = _reconstruct_moment(entry["moment"])
                words = _reconstruct_words(job.result.get("words") or [])
                cues = [SubtitleCue(**c) for c in entry["custom_cues"]] if entry.get("custom_cues") else None
                out_file = out_dir / f"export_sub_m{idx}.mp4"
                art = render_final_export(src_path, m_obj, out_file, all_words=words,
                                          burn_subtitles=bool(entry.get("subtitles_enabled", True)), custom_cues=cues)
                return Path(art.video_path)
            except Exception:
                return None
        return None

    def _archive_sent_clip(self, chat_id: int, job_id: str, idx: int, entry: Dict[str, Any]) -> None:
        """Save an encrypted copy of the delivered clip in the background. Never interrupts delivery."""
        try:
            from . import clip_archive
            if not clip_archive.enabled():
                return
            name = clip_archive.asset_name(chat_id, entry.get("video_message_id"), job_id, idx)
            path = str(entry.get("exported_video_path") or "")
            if not path:
                return
            entry["clip_archive"] = name

            def _upload() -> None:
                try:
                    clip_archive.save_clip(path, name)
                except Exception as exc:
                    detail = str(exc) if isinstance(exc, clip_archive.ArchiveError) else type(exc).__name__
                    print(f"clip archive upload failed for job {job_id} clip {idx + 1}: {detail}", flush=True)

            with self._bg_lock:
                if getattr(self, "_archive_executor", None) is None:
                    self._archive_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cliparchive")
                    self._archive_futures = {}
                fut = self._archive_executor.submit(_upload)
                self._archive_futures = {k: v for k, v in self._archive_futures.items() if not v.done()}
                self._archive_futures[name] = fut
                self._bg_futures = [f for f in self._bg_futures if not f.done()]
                self._bg_futures.append(fut)
        except Exception as exc:
            print(f"clip archive could not start for job {job_id} clip {idx + 1}: {type(exc).__name__}", flush=True)

    def _send_thumbnail(self, chat_id: int, job_id: str, idx: int) -> None:
        from . import thumbnail as thumb_mod

        job = self.queue.get_job(job_id)
        if not job or int(job.chat_id) != int(chat_id) or idx < 0 or idx >= len(job.result.get("moments") or []):
            self.tg.send_message(chat_id, f"Job {job_id} moment {idx} not found.")
            return
        entry = job.result["moments"][idx]
        clip_no = idx + 1
        out_dir = Path(job.workdir) / "thumbnails"
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
        except Exception:
            out_dir = Path(job.workdir)
        clip = self._locate_clip_file(job, idx, entry, out_dir)
        if clip is None:
            self.tg.send_message(chat_id, self.THUMB_GONE_MSG)
            return
        self.tg.send_message(chat_id, f"\U0001f5bc Making the 16:9 thumbnail for Clip {clip_no}...")
        try:
            media = job.result.get("media") or {}
            words = job.result.get("words") or []
            transcript = clip_transcript_text(entry, words)
            caption = extract_copyable_x_caption(entry)
            m = entry.get("moment") or {}
            res = thumb_mod.make_thumbnail(
                clip, out_dir, transcript=transcript, caption=caption,
                title=str(media.get("title") or ""), speaker=str(m.get("speaker") or ""),
                stem=f"clip{clip_no}_m{idx}",
            )
            hook = res["hook"]
            self.tg.send_photo(chat_id, res["thumbnail"], f"\U0001f5bc Clip {clip_no} thumbnail (1280x720): {hook}")
            stamped = res["stamped"]
            self.tg.send_video(
                chat_id, res["clip"],
                f"Clip {clip_no} with the thumbnail as its opening frame ({stamped['duration']:.0f}s)",
                stamped["width"], stamped["height"],
            )
        except Exception as exc:
            self.tg.send_message(
                chat_id,
                f"Sorry, the thumbnail for Clip {clip_no} couldn't be made this time. Please try the Thumbnail button again in a minute.",
            )
            detail = str(exc)
            for key in ("TELEGRAM_BOT_TOKEN", "GROQ_API_KEY", "GEMINI_API_KEY", "CLIP_ARCHIVE_TOKEN", "GITHUB_TOKEN", "STORE_KEY"):
                secret = os.environ.get(key)
                if secret:
                    detail = detail.replace(secret, "[REDACTED]")
            detail = re.sub(r"\d{6,}:[A-Za-z0-9_-]{20,}", "[REDACTED]", detail)
            print(f"thumbnail failed for job {job_id} clip {clip_no}: {type(exc).__name__}: {detail[:300]}", flush=True)

    def _regenerate_hook(self, chat_id: int, job_id: str, idx: int) -> None:
        job = self.queue.get_job(job_id)
        if not job or int(job.chat_id) != int(chat_id) or idx < 0 or idx >= len(job.result.get("moments") or []):
            self.tg.send_message(chat_id, f"Job {job_id} moment {idx} not found.")
            return
        entry = job.result["moments"][idx]
        m_obj = _reconstruct_moment(entry["moment"])
        media = job.result.get("media") or {}
        existing = self._ensure_premium_x(job, entry, m_obj, clip_number=idx + 1)
        regenerated = regenerate_premium_x_hook(
            existing,
            m_obj,
            source_title=str(media.get("title") or ""),
            source_channel=str(media.get("channel") or ""),
            source_handle=str(media.get("channel_handle") or ""),
        )
        prem_dict = regenerated.to_dict()
        entry["premium_x"] = prem_dict
        entry.setdefault("captions", {})["premium_x"] = regenerated.to_caption_entry()
        entry["active_style"] = "premium_x"
        self.queue.update_job(job_id, result=job.result)
        kb = build_moment_keyboard(job_id, idx, active_style="premium_x")
        vid_msg_id = entry.get("video_message_id")
        if vid_msg_id:
            _send_tg_message(
                self.tg,
                chat_id,
                extract_copyable_x_caption(entry),
                reply_markup=kb,
                reply_to_message_id=vid_msg_id,
            )
        else:
            self.tg.send_message(chat_id, extract_copyable_x_caption(entry), reply_markup=kb)

    def _send_caption_pack(self, chat_id: int, job_id: str, idx: int) -> None:
        job = self.queue.get_job(job_id)
        if not job or int(job.chat_id) != int(chat_id) or idx < 0 or idx >= len(job.result.get("moments") or []):
            self.tg.send_message(chat_id, f"Job {job_id} moment {idx} not found.")
            return
        entry = job.result["moments"][idx]
        m_obj = _reconstruct_moment(entry["moment"])
        pack_dict = self._ensure_caption_pack(job, entry, m_obj)
        msg = format_caption_pack_message(pack_dict, job_id=job_id, moment_ranking=m_obj.overall_ranking)
        kb = build_moment_keyboard(job_id, idx, active_style=entry.get("active_style", "best_x"))
        self.tg.send_message(chat_id, msg, reply_markup=kb)

    def _send_shortform_copy(self, chat_id: int, job_id: str, idx: int) -> None:
        job = self.queue.get_job(job_id)
        if not job or int(job.chat_id) != int(chat_id) or idx < 0 or idx >= len(job.result.get("moments") or []):
            self.tg.send_message(chat_id, f"Job {job_id} moment {idx} not found.")
            return
        entry = job.result["moments"][idx]
        m_obj = _reconstruct_moment(entry["moment"])
        channel = (job.result.get("media") or {}).get("channel", "")
        pkg = generate_shortform_copy(m_obj, source_channel=channel)
        msg = (
            f"TikTok & YouTube Shorts Copy (Job {job_id}, M#{m_obj.overall_ranking})\n\n"
            f"TIKTOK\n"
            f"- On-screen opening text: {pkg.tiktok.opening_display_text}\n"
            f"- Short caption: {pkg.tiktok.short_caption}\n"
            f"- Keywords: {', '.join(pkg.tiktok.searchable_keywords)}\n"
            f"- Optional hashtags: {' '.join(pkg.tiktok.optional_hashtags)}\n\n"
            f"YOUTUBE SHORTS\n"
            f"- Searchable title: {pkg.youtube_shorts.searchable_title}\n"
            f"- Short description: {pkg.youtube_shorts.short_description}\n"
            f"- Keywords: {', '.join(pkg.youtube_shorts.searchable_keywords)}\n"
            f"- Optional hashtags: {' '.join(pkg.youtube_shorts.optional_hashtags)}\n\n"
            f"EXTRAS\n"
            f"- Suggested video title: {pkg.suggested_video_title}\n"
            f"- Suggested thumbnail text: {pkg.suggested_thumbnail_text}\n"
            f"- Alternative opening hooks:\n"
            + "\n".join(f"  {i + 1}. {h}" for i, h in enumerate(pkg.alternative_opening_hooks))
        )
        self.tg.send_message(chat_id, msg)
