"""Telegram Bot Integration for ClipCut Pro's Automated Clipping Engine."""
from __future__ import annotations

import os
import re
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional

from .caption_shortform import generate_shortform_copy
from .captions import (
    apply_manual_caption_edit,
    generate_all_caption_styles,
    select_yonann_hook,
    switch_caption_style,
)
from .cutter import compute_safe_boundaries, render_final_export, render_preview
from .digest import DigestSettingsStore, run_daily_digest
from .ingest import ingest_source, is_youtube_url
from .moments import Moment, detect_moments
from .monitor import SourceMonitor
from .queue_manager import ClipJob, ClipJobQueue, JobStatus
from .subtitles import SubtitleCue, build_clip_words, edit_subtitles, group_words_into_cues
from .transcribe import WordToken, transcribe_media


CLIP_COMMANDS = (
    "/clip", "/queue", "/editsubs", "/editcaption", "/shortscopy",
    "/sources", "/addsource", "/removesource", "/prioritize", "/checksources",
    "/digest", "/setdigest",
)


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


def build_moment_keyboard(job_id: str, moment_idx: int, active_style: str = "yonann") -> dict:
    rows = [
        [
            {"text": "Preview Clip", "callback_data": f"ce:prev:{job_id}:{moment_idx}"},
            {"text": "Export 1080p Raw", "callback_data": f"ce:expraw:{job_id}:{moment_idx}"},
            {"text": "Export + Subtitles", "callback_data": f"ce:expsub:{job_id}:{moment_idx}"},
        ],
        [
            {"text": "Edit Subtitles", "callback_data": f"ce:edsub:{job_id}:{moment_idx}"},
            {"text": "Remove Subtitles", "callback_data": f"ce:rmsub:{job_id}:{moment_idx}"},
        ],
        [
            {"text": ("* " if active_style == "yonann" else "") + "Yonan Style", "callback_data": f"ce:sty:{job_id}:{moment_idx}:yonann"},
            {"text": ("* " if active_style == "katsuxbt" else "") + "Katsu Style", "callback_data": f"ce:sty:{job_id}:{moment_idx}:katsuxbt"},
            {"text": ("* " if active_style == "hybrid" else "") + "Hybrid Style", "callback_data": f"ce:sty:{job_id}:{moment_idx}:hybrid"},
        ],
    ]
    if active_style == "yonann":
        rows.append([
            {"text": "Hook 1", "callback_data": f"ce:hook:{job_id}:{moment_idx}:0"},
            {"text": "Hook 2", "callback_data": f"ce:hook:{job_id}:{moment_idx}:1"},
            {"text": "Hook 3", "callback_data": f"ce:hook:{job_id}:{moment_idx}:2"},
        ])
    rows.append([
        {"text": "Edit Caption", "callback_data": f"ce:edcap:{job_id}:{moment_idx}"},
        {"text": "TikTok & Shorts Copy", "callback_data": f"ce:short:{job_id}:{moment_idx}"},
    ])
    return {"inline_keyboard": rows}


def format_moment_card(job_id: str, moment_idx: int, m: Moment, active_caption: Dict[str, Any]) -> str:
    style = active_caption.get("style", "yonann")
    lines = [
        f"Moment #{m.overall_ranking} (Job {job_id}, idx {moment_idx})",
        f"Timestamps: {m.start_ts} -> {m.end_ts} ({m.duration_s:.1f}s)",
        f"Speaker: {m.speaker}",
        f"Opening: {m.opening_sentence}",
        f"Why interesting: {m.why_interesting}",
        f"Scores: Standalone {m.standalone_score}/10 | Hook {m.hook_score}/10 | Shareability {m.shareability_score}/10",
        f"Editorial Potential: {m.editorial_score:.1f}/100",
        f"Explanation: {m.score_explanation}",
        f"Verbatim transcript:\n{m.verbatim_transcript[:1200]}",
        f"\n--- X Caption ({style}) ---\n{active_caption.get('caption', '')}",
        f"\nNote: {m.score_disclaimer}",
    ]
    return "\n".join(lines)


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
                self.tg.send_message(chat_id, f"Background {task_key} failed: {str(exc)[:300]}")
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

    def _on_job_error(self, job: ClipJob, exc: Exception) -> None:
        self.tg.send_message(job.chat_id, f"Clip job {job.job_id} failed: {str(exc)[:300]}")

    def _process_clip_job(self, job: ClipJob) -> Dict[str, Any]:
        chat_id = job.chat_id
        workdir = Path(job.workdir)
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

        if not moments:
            self.tg.send_message(
                chat_id,
                f"Job {job.job_id} finished: no standalone moments passed the editorial quality bar.",
            )
            return {"media": info.to_dict(), "moments": [], "awaiting_preview": False}

        moments_data: List[Dict[str, Any]] = []
        for idx, m in enumerate(moments):
            styles = generate_all_caption_styles(m, source_channel=info.channel, source_handle=info.channel_handle)
            moments_data.append({
                "moment": m.to_dict(),
                "active_style": "yonann",
                "captions": styles,
                "custom_cues": None,
                "subtitles_enabled": False,
            })

        result = {
            "media": info.to_dict(),
            "words": [w.to_dict() for w in tx.words],
            "moments": moments_data,
            "awaiting_preview": True,
        }
        self.queue.update_job(job.job_id, status=JobStatus.AWAITING_PREVIEW, result=result)

        self.tg.send_message(
            chat_id,
            f'Job {job.job_id}: found {len(moments)} ranked standalone moment(s) from "{info.title or "source"}".',
        )
        for idx, entry in enumerate(moments_data):
            m_obj = _reconstruct_moment(entry["moment"])
            active_cap = entry["captions"]["yonann"]
            card = format_moment_card(job.job_id, idx, m_obj, active_cap)
            kb = build_moment_keyboard(job.job_id, idx, active_style="yonann")
            self.tg.send_message(chat_id, card, reply_markup=kb)

        return result

    def is_clip_message(self, m: dict) -> bool:
        text = (m.get("text") or m.get("caption") or "").strip()
        if not text:
            return False
        cmd = text.split()[0].lower().split("@")[0]
        return cmd in CLIP_COMMANDS

    def handle_message(self, m: dict) -> bool:
        chat_id = (m.get("chat") or {}).get("id")
        if not chat_id:
            return False
        text = (m.get("text") or m.get("caption") or "").strip()
        if not self.is_clip_message(m):
            return False

        parts = text.split()
        cmd = parts[0].lower().split("@")[0]

        if cmd == "/clip":
            doc = m.get("document")
            doc_mime = str((doc or {}).get("mime_type") or "").lower()
            valid_doc = doc if (doc and (doc_mime.startswith("video/") or doc_mime.startswith("audio/"))) else None
            vid = m.get("video") or m.get("audio") or valid_doc
            url_match = re.search(r"https?://\S+", text)
            if url_match and is_youtube_url(url_match.group(0)):
                job = self.queue.enqueue(chat_id, url_match.group(0), source_type="youtube")
                self.tg.send_message(chat_id, f"Queued YouTube clip job {job.job_id}. Use /queue to track status.")
                return True
            if doc and not valid_doc and not m.get("video") and not m.get("audio"):
                self.tg.send_message(chat_id, f"Unsupported document type ({doc_mime or 'unknown'}). Upload a video or audio file, or send a YouTube URL.")
                return True
            if vid:
                if (vid.get("file_size") or 0) > 20 * 1024 * 1024:
                    self.tg.send_message(chat_id, "Telegram bots can only download uploads up to 20 MB. Send a YouTube URL or smaller file.")
                    return True
                fname = str(vid.get("file_name") or "")
                ext = Path(fname).suffix.lower() if fname else (".mp3" if m.get("audio") else ".mp4")
                job = self.queue.enqueue(chat_id, vid["file_id"], source_type="telegram_file", payload={"file_ext": ext or ".mp4"})
                self.tg.send_message(chat_id, f"Queued uploaded media clip job {job.job_id}. Use /queue to track status.")
                return True
            self.tg.send_message(chat_id, "Usage: /clip <youtube_url> or upload a video/audio file with caption /clip")
            return True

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

        if cmd == "/prioritize":
            if len(parts) < 3 or not parts[-1].isdigit():
                self.tg.send_message(chat_id, "Usage: /prioritize <channel_id_or_name> <1-5>")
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
