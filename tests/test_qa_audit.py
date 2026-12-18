"""Independent Senior QA Audit Regression Test Suite for ClipCut Pro.

Covers all 18 audit areas and regression-tests every real bug fixed during the QA audit.
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from clipengine.caption_rules import CaptionValidationError, verify_verbatim_quotes
from clipengine.captions import apply_manual_caption_edit, generate_all_caption_styles
from clipengine.cutter import compute_safe_boundaries, render_final_export, render_preview
from clipengine.digest import DigestSettingsStore, run_daily_digest
from clipengine.ingest import (
    AudioChunk,
    IngestError,
    _detect_silences,
    chunk_audio_silence_aware,
    download_youtube,
    is_youtube_url,
    probe_media,
)
from clipengine.moments import Moment, detect_moments
from clipengine.monitor import (
    LONGFORM_SIGNALS_RE,
    MonitoredSource,
    SourceMonitor,
    _parse_iso8601_duration,
    is_likely_longform,
)
from clipengine.queue_manager import ClipJobQueue, JobStatus
from clipengine.subtitles import SubtitleCue, build_clip_words, parse_srt
from clipengine.telegram_flow import ClipEngineTelegramController, _db_path
from clipengine.transcribe import Segment, TranscriptResult, WordToken, _groq_transcribe_chunk


class FakeTelegram:
    def __init__(self) -> None:
        self.messages: list[tuple[int, str, object]] = []
        self.videos: list[tuple[int, str, str]] = []
        self.callbacks_answered: list[str] = []

    def send_message(self, chat_id, text, reply_markup=None):
        self.messages.append((int(chat_id), str(text), reply_markup))

    def send_video(self, chat_id, path, caption=None, width=None, height=None):
        self.videos.append((int(chat_id), str(path), str(caption or "")))

    def answer_callback_query(self, cb_id, text=None):
        self.callbacks_answered.append(str(cb_id))

    def download_file(self, file_id, dest):
        Path(dest).write_bytes(b"fake-media")
        return dest


def _make_sample_moment() -> tuple[list[WordToken], Moment]:
    words = [
        WordToken(0, "Before", 0.0, 0.35),
        WordToken(1, "We", 1.0, 1.25),
        WordToken(2, "lost", 1.3, 1.6),
        WordToken(3, "forty", 1.65, 2.0),
        WordToken(4, "million", 2.05, 2.45),
        WordToken(5, "dollars", 2.5, 2.9),
        WordToken(6, "overnight.", 2.95, 3.5),
        WordToken(7, "After", 4.1, 4.5),
    ]
    m = Moment(
        start_ts="00:00:01.000",
        end_ts="00:00:03.500",
        start_s=1.0,
        end_s=3.5,
        duration_s=2.5,
        verbatim_transcript="We lost forty million dollars overnight.",
        speaker="Alex Hormozi",
        opening_sentence="We lost forty million dollars overnight.",
        why_interesting="Founder admits losing forty million dollars overnight",
        standalone_score=9.0,
        hook_score=8.8,
        shareability_score=8.7,
        overall_ranking=1,
        composite_score=8.85,
        editorial_score=86.5,
        word_start_id=1,
        word_end_id=6,
        segment_start_id=0,
        segment_end_id=0,
    )
    return words, m


class TestQARegressions(unittest.TestCase):
    # Area 2 & 17: YouTube URL handling & flag-injection safety
    def test_youtube_url_validation_all_formats_and_rejections(self) -> None:
        valid = [
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            "https://m.youtube.com/watch?list=PL123&v=dQw4w9WgXcQ&t=30s",
            "https://www.youtube.com/shorts/abc123XYZ00",
            "https://www.youtube.com/live/abc123XYZ00",
            "https://www.youtube.com/embed/abc123XYZ00",
            "https://youtu.be/dQw4w9WgXcQ?t=12",
        ]
        for u in valid:
            self.assertTrue(is_youtube_url(u), f"Expected valid YouTube URL: {u}")

        invalid = [
            "https://youtubeXcom/watch?v=dQw4w9WgXcQ",
            "https://evil.com/watch?v=dQw4w9WgXcQ",
            "--exec=id",
            "https://www.youtube.com/playlist?list=PL123456",
            "not a url",
            "file:///etc/passwd",
        ]
        for u in invalid:
            self.assertFalse(is_youtube_url(u), f"Expected invalid YouTube URL: {u}")

        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(IngestError):
                download_youtube("--exec=whoami", tmp)

    # Area 4 & 5: Silence detection & Groq Whisper chunk offset math
    def test_real_ffmpeg_silence_detection_and_chunk_offset_math(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            aud = tdir / "with_silence.mp3"
            subprocess.run(
                [
                    "ffmpeg", "-y",
                    "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
                    "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono:d=1.5",
                    "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
                    "-filter_complex", "[0:a][1:a][2:a]concat=n=3:v=0:a=1[a]",
                    "-map", "[a]", str(aud),
                ],
                check=True,
                capture_output=True,
            )
            silences = _detect_silences(aud)
            self.assertGreaterEqual(len(silences), 1, "Expected silence_start/silence_end to be parsed")
            self.assertGreaterEqual(silences[0][1] - silences[0][0], 1.0)

            # Verify Groq chunk offset shifting math
            chunk = AudioChunk(path=aud, offset_s=1500.25, duration_s=5.5, index=1)
            fake_resp = mock.Mock(status_code=200)
            fake_resp.json.return_value = {
                "language": "en",
                "words": [{"word": "Bitcoin", "start": 1.25, "end": 1.75}],
            }
            with mock.patch("clipengine.transcribe.requests.post", return_value=fake_resp):
                shifted, lang = _groq_transcribe_chunk(chunk, api_key="test-key")
            self.assertEqual(lang, "en")
            self.assertEqual(shifted[0]["start"], 1501.5)
            self.assertEqual(shifted[0]["end"], 1502.0)

    # Area 6, 7, 8, 9: FFmpeg 16:9 output (720p no-upscale, 9:16 pillarbox, audio-only canvas, tricky path ASS, A/V sync)
    def test_ffmpeg_tricky_path_ass_720p_no_upscale_pillarbox_audio_only_and_av_sync(self) -> None:
        words, m = _make_sample_moment()
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            tricky = tdir / "hakuna's [clip], dir;1"
            tricky.mkdir(parents=True)

            # 1) 720p landscape source with apostrophes/brackets/commas in path + ASS burn-in
            vid720 = tricky / "src's.mp4"
            subprocess.run(
                [
                    "ffmpeg", "-y",
                    "-f", "lavfi", "-i", "testsrc=duration=5:size=1280x720:rate=30",
                    "-f", "lavfi", "-i", "sine=frequency=440:duration=5",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(vid720),
                ],
                check=True,
                capture_output=True,
            )
            art720 = render_final_export(vid720, m, tricky / "out's [1].mp4", all_words=words, burn_subtitles=True)
            self.assertEqual((art720.width, art720.height), (1280, 720))  # No upscaling 720p -> 1080p

            # Check A/V stream sync drift <= 0.12s
            p = subprocess.run(
                ["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", str(art720.video_path)],
                capture_output=True, text=True, check=True,
            )
            durs = {s["codec_type"]: float(s.get("duration", 0)) for s in json.loads(p.stdout)["streams"]}
            self.assertLessEqual(abs(durs["video"] - durs["audio"]), 0.12)

            # 2) Vertical 9:16 source -> 16:9 pillarboxed landscape without cropping
            vid916 = tdir / "vert.mp4"
            subprocess.run(
                [
                    "ffmpeg", "-y",
                    "-f", "lavfi", "-i", "testsrc=duration=5:size=360x640:rate=30",
                    "-f", "lavfi", "-i", "sine=frequency=440:duration=5",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(vid916),
                ],
                check=True,
                capture_output=True,
            )
            art_pb = render_preview(vid916, m, tdir / "pb.mp4", all_words=words, burn_subtitles=False)
            self.assertAlmostEqual(art_pb.width / art_pb.height, 16 / 9, delta=0.02)

            # 3) Audio-only podcast recording -> 16:9 dark canvas with synced audio
            aud_only = tdir / "podcast.mp3"
            subprocess.run(
                ["ffmpeg", "-y", "-f", "lavfi", "-i", "sine=frequency=330:duration=5", str(aud_only)],
                check=True,
                capture_output=True,
            )
            art_aud = render_preview(aud_only, m, tdir / "podcast_clip.mp4", all_words=words, burn_subtitles=True)
            self.assertEqual((art_aud.width, art_aud.height), (1280, 720))

    # Area 10 & 11: Adversarial verbatim quote preservation
    def test_adversarial_verbatim_quote_rejection(self) -> None:
        tx = "We lost forty million dollars overnight and had to rebuild from scratch."
        ok, errs = verify_verbatim_quotes('Hook\n\n"ab...cd...ef"', tx)
        self.assertFalse(ok, "Short ellipsis-split invented fragments must be rejected")

        ok2, _ = verify_verbatim_quotes('Hook\n\n"No!"', tx)
        self.assertFalse(ok2, "Short invented quote must be rejected")

        ok3, _ = verify_verbatim_quotes('Hook\n\n"We lost fifty million dollars overnight"', tx)
        self.assertFalse(ok3, "Altered number in quote must be rejected")

        ok4, _ = verify_verbatim_quotes('Hook\n\n"we lost forty million dollars overnight"', tx)
        self.assertFalse(ok4, "Altered casing in quote must be rejected")

        ok5, errs5 = verify_verbatim_quotes('Hook\n\n"We lost forty million dollars overnight"', tx)
        self.assertTrue(ok5, f"Exact verbatim substring should pass: {errs5}")

    # Area 12, 15: Monitor regexes, ISO8601 duration, finance 'short' title, no SQLite leaks
    def test_monitor_iso8601_longform_and_short_title_false_positive(self) -> None:
        self.assertEqual(_parse_iso8601_duration("PT1H23M45S"), 5025)
        self.assertEqual(_parse_iso8601_duration("PT15M"), 900)
        self.assertEqual(_parse_iso8601_duration("PT59S"), 59)
        self.assertTrue(LONGFORM_SIGNALS_RE.search("Ep. 142: Macro Outlook") is not None)
        self.assertTrue(
            is_likely_longform("https://www.youtube.com/watch?v=abc12345678", "Why I Went Short on Tesla")
        )
        self.assertFalse(
            is_likely_longform("https://www.youtube.com/watch?v=abc12345678", "Tesla crash #shorts")
        )
        self.assertFalse(
            is_likely_longform("https://www.youtube.com/shorts/abc12345678", "Any Title")
        )

    # Area 1, 3, 9, 13, 14, 16, 18: Telegram commands, multi-user isolation, callback guards, subtitle alignment, queue limits
    def test_telegram_isolation_callback_guards_subtitle_alignment_and_queue_limits(self) -> None:
        words, m = _make_sample_moment()
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            db = tdir / "ce.sqlite"
            ftg = FakeTelegram()
            ctrl = ClipEngineTelegramController(ftg, db_path=db, max_workers=1)
            try:
                # Command matching must not falsely match /clipper
                self.assertFalse(ctrl.is_clip_message({"text": "/clipper something"}))
                self.assertTrue(ctrl.is_clip_message({"text": "/clip@MyBot https://youtu.be/dQw4w9WgXcQ"}))

                # Reject non-media document uploads
                ctrl.handle_message({
                    "chat": {"id": 111},
                    "caption": "/clip",
                    "document": {"file_id": "doc1", "mime_type": "application/pdf", "file_size": 1000},
                })
                self.assertIn("Unsupported document type", ftg.messages[-1][1])

                # Reject >20MB upload
                ctrl.handle_message({
                    "chat": {"id": 111},
                    "caption": "/clip",
                    "video": {"file_id": "big1", "file_size": 25 * 1024 * 1024},
                })
                self.assertIn("20 MB", ftg.messages[-1][1])

                # Seed a job owned by chat 111
                job = ctrl.queue.enqueue(111, "https://youtu.be/dQw4w9WgXcQ", source_type="youtube")
                # Duplicate active job returns same job_id
                dup = ctrl.queue.enqueue(111, "https://youtu.be/dQw4w9WgXcQ", source_type="youtube")
                self.assertEqual(job.job_id, dup.job_id)

                styles = generate_all_caption_styles(m, source_channel="TestPod")
                ctrl.queue.update_job(
                    job.job_id,
                    status=JobStatus.AWAITING_PREVIEW,
                    result={
                        "media": {"duration": 5.0, "source_path": ""},
                        "words": [w.to_dict() for w in words],
                        "moments": [{
                            "moment": m.to_dict(),
                            "active_style": "yonann",
                            "captions": styles,
                            "custom_cues": None,
                            "subtitles_enabled": False,
                        }],
                    },
                )

                # Multi-user isolation: chat 222 CANNOT edit or view chat 111's job!
                ctrl.handle_message({"chat": {"id": 222}, "text": f"/editsubs {job.job_id} 0 1: Hacked"})
                self.assertIn("not found", ftg.messages[-1][1])
                ctrl.handle_message({"chat": {"id": 222}, "text": f"/editcaption {job.job_id} 0 Hacked"})
                self.assertIn("not found", ftg.messages[-1][1])
                ctrl.handle_callback({
                    "id": "cb1",
                    "data": f"ce:sty:{job.job_id}:0:katsuxbt",
                    "message": {"chat": {"id": 222}},
                })
                self.assertIn("not found", ftg.messages[-1][1])

                # Malformed & negative callback indices do not crash
                ctrl.handle_callback({"id": "cb2", "data": f"ce:prev:{job.job_id}:notanint", "message": {"chat": {"id": 111}}})
                self.assertIn("Invalid moment index", ftg.messages[-1][1])
                ctrl.handle_callback({"id": "cb3", "data": f"ce:prev:{job.job_id}:-1", "message": {"chat": {"id": 111}}})
                self.assertIn("not found", ftg.messages[-1][1])
                ctrl.handle_callback({"id": "cb4", "data": "ce:qvid:bad/../../id", "message": {"chat": {"id": 111}}})
                self.assertIn("Invalid video ID", ftg.messages[-1][1])

                # Subtitle edit timing aligns with compute_safe_boundaries (not 0.000s raw moment.start_s)
                ctrl.handle_message({"chat": {"id": 111}, "text": f"/editsubs {job.job_id} 0 1: Edited line"})
                updated = ctrl.queue.get_job(job.job_id)
                cues = updated.result["moments"][0]["custom_cues"]
                expected_start, _ = compute_safe_boundaries(m, words, 5.0)
                self.assertAlmostEqual(cues[0]["start"], round(m.start_s - expected_start, 3), places=2)
                self.assertGreater(cues[0]["start"], 0.1)  # Shifted by safe_before (~0.22s)!
            finally:
                ctrl.queue.stop_workers(wait=True)

            # Queue processing limit enforcement
            q2 = ClipJobQueue(tdir / "q2.sqlite", work_root=tdir / "w2", max_pending_per_chat=2)
            q2.enqueue(999, "https://youtu.be/aaaaaaaaaaa")
            q2.enqueue(999, "https://youtu.be/bbbbbbbbbbb")
            with self.assertRaises(RuntimeError):
                q2.enqueue(999, "https://youtu.be/ccccccccccc")
            q2.checkpoint()

    # Area 16: Malformed LLM responses & stale-job recovery
    def test_malformed_llm_responses_and_stale_job_recovery(self) -> None:
        words, _ = _make_sample_moment()
        tx = TranscriptResult(words=words, segments=[Segment(0, 1.0, 3.5, "We lost forty million dollars overnight.", 1, 6)], engine="test")
        for bad in (None, "bad", {"moments": "not-a-list"}, {"moments": [123, None, {"segment_start_id": "bad"}]}):
            res = detect_moments(tx, llm_caller=lambda s, u, b=bad: b)
            self.assertEqual(res, [])

        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "stale.sqlite"
            q1 = ClipJobQueue(db, work_root=Path(tmp) / "w", max_retries=2)
            j = q1.enqueue(1, "https://youtu.be/dQw4w9WgXcQ")
            q1.update_job(j.job_id, status=JobStatus.RUNNING)
            # Simulate process restart -> new ClipJobQueue recovers stale RUNNING job
            q2 = ClipJobQueue(db, work_root=Path(tmp) / "w", max_retries=2)
            rec = q2.get_job(j.job_id)
            self.assertEqual(rec.status, JobStatus.PENDING.value)
            self.assertEqual(rec.retries, 1)

    # Area 17: Token redaction in clipengine/tg.py
    def test_tg_exception_redacts_bot_token(self) -> None:
        from clipengine import tg
        import requests
        secret_tok = "123456:SUPER_SECRET_BOT_TOKEN_XYZ"
        with mock.patch.dict(os.environ, {"TELEGRAM_BOT_TOKEN": secret_tok}):
            with mock.patch("clipengine.tg.requests.post", side_effect=requests.ConnectionError(f"Failed url https://api.telegram.org/bot{secret_tok}/sendMessage")):
                with self.assertRaises(RuntimeError) as ctx:
                    tg._post(f"https://api.telegram.org/bot{secret_tok}/sendMessage", tries=1)
                self.assertNotIn(secret_tok, str(ctx.exception))
                self.assertIn("[REDACTED]", str(ctx.exception))

    # Area 12: CLIPENGINE_DB env var respected by telegram_flow._db_path
    def test_clipengine_db_env_var_respected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            custom = str(Path(tmp) / "nested" / "custom.sqlite")
            with mock.patch.dict(os.environ, {"CLIPENGINE_DB": custom}):
                self.assertEqual(str(_db_path()), custom)


    # Remaining Issue 1: Fernet encryption/decryption round-trip for clipengine.sqlite
    def test_sqlite_fernet_encryption_roundtrip(self) -> None:
        from cryptography.fernet import Fernet
        from clipengine.db_crypto import decrypt_db, encrypt_db

        key = Fernet.generate_key().decode("utf-8")
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            db = tdir / "clipengine.sqlite"
            q = ClipJobQueue(db, work_root=tdir / "w")
            j = q.enqueue(12345, "https://youtu.be/dQw4w9WgXcQ")

            enc = encrypt_db(db, key=key, remove_plain=True)
            self.assertIsNotNone(enc)
            self.assertTrue(enc.exists())
            self.assertFalse(db.exists(), "Plain SQLite must be removed when remove_plain=True")
            raw_enc = enc.read_bytes()
            self.assertNotIn(b"SQLite format 3", raw_enc)
            self.assertNotIn(b"dQw4w9WgXcQ", raw_enc)

            restored = decrypt_db(enc, db_path=db, key=key)
            self.assertEqual(restored, db)
            q2 = ClipJobQueue(db, work_root=tdir / "w")
            loaded = q2.get_job(j.job_id)
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded.chat_id, 12345)
            self.assertEqual(loaded.source, "https://youtu.be/dQw4w9WgXcQ")

    # Remaining Issue 2: Non-blocking /digest & /checksources + duplicate-run protection
    def test_async_digest_and_checksources_with_duplicate_guard(self) -> None:
        import threading
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            db = tdir / "async.sqlite"
            ftg = FakeTelegram()
            ctrl = ClipEngineTelegramController(ftg, db_path=db, max_workers=1)
            started = threading.Event()
            release = threading.Event()

            def slow_digest(*args, **kwargs):
                started.set()
                release.wait(timeout=5.0)
                return [], ["Digest finished async."]

            try:
                with mock.patch("clipengine.telegram_flow.run_daily_digest", side_effect=slow_digest):
                    ctrl.handle_message({"chat": {"id": 555}, "text": "/digest"})
                    self.assertTrue(started.wait(timeout=3.0), "/digest should run in background thread")
                    self.assertTrue(any("Started daily digest in the background" in m[1] for m in ftg.messages))
                    ctrl.handle_message({"chat": {"id": 555}, "text": "/digest"})
                    self.assertIn("already in progress", ftg.messages[-1][1])
                    release.set()
                    ctrl.wait_for_background_tasks(timeout_s=5.0)
                    self.assertTrue(any("Digest finished async." in m[1] for m in ftg.messages))
            finally:
                release.set()
                ctrl.shutdown(wait=True)

    # Remaining Issue 3: Dynamic monitor_frequency_hours gating
    def test_dynamic_monitor_frequency_hours_gating(self) -> None:
        import time as _time
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "freq.sqlite"
            store = DigestSettingsStore(db)
            store.set_setting("monitor_frequency_hours", 12)
            due0, _ = store.should_run_digest()
            self.assertTrue(due0, "First-ever run should always be due")

            now = _time.time()
            store.set_last_digest_run_at(now - 3600 * 4)
            due1, rem1 = store.should_run_digest(now=now)
            self.assertFalse(due1)
            self.assertGreater(rem1, 7.0)

            recs, msgs = run_daily_digest(db, feed_fetcher=lambda cid: "<feed xmlns='http://www.w3.org/2005/Atom'/>", force=False)
            self.assertEqual((recs, msgs), ([], []))

            recs2, msgs2 = run_daily_digest(db, feed_fetcher=lambda cid: "<feed xmlns='http://www.w3.org/2005/Atom'/>", force=True)
            self.assertGreaterEqual(len(msgs2), 1)

            store.set_last_digest_run_at(now - 3600 * 12)
            due2, rem2 = store.should_run_digest(now=now)
            self.assertTrue(due2)
            self.assertEqual(rem2, 0.0)



    def test_llm_rotates_on_groq_429_and_falls_back_to_gemini(self):
        from clipengine import llm

        llm.reset_cooldowns()
        calls = []

        class _FakeResp:
            def __init__(self, status_code, body, headers=None):
                self.status_code = status_code
                self.text = body if isinstance(body, str) else json.dumps(body)
                self.headers = headers or {}

            def json(self):
                return json.loads(self.text)

        def fake_post(url, **kwargs):
            if "api.groq.com" in url:
                mdl = kwargs["json"]["model"]
                calls.append(("groq", mdl))
                if mdl == "openai/gpt-oss-120b":
                    return _FakeResp(429, '{"error":{"message":"Rate limit reached. Please try again in 48m58s."}}')
                if mdl == "qwen/qwen3.8-27b":
                    return _FakeResp(200, {"choices": [{"message": {"content": '{"ok": true, "via": "qwen"}'}}]})
                return _FakeResp(429, '{"error":{"message":"Rate limit reached"}}')
            calls.append(("gemini", url))
            return _FakeResp(200, {"candidates": [{"content": {"parts": [{"text": '{"ok": true, "via": "gemini"}'}]}}]})

        with mock.patch.dict(os.environ, {"GROQ_API_KEY": "gsk_test", "GEMINI_API_KEY": "gem_test"}, clear=False):
            with mock.patch("clipengine.llm.requests.post", side_effect=fake_post):
                out1 = llm.call_llm_json("sys", "usr")
                self.assertEqual(out1.get("via"), "qwen")
                self.assertEqual(calls, [("groq", "openai/gpt-oss-120b"), ("groq", "qwen/qwen3.8-27b")])

                llm.reset_cooldowns()
                calls.clear()

                def all_groq_429(url, **kwargs):
                    if "api.groq.com" in url:
                        calls.append(("groq", kwargs["json"]["model"]))
                        return _FakeResp(429, '{"error":{"message":"TPD exhausted"}}')
                    calls.append(("gemini", url))
                    return _FakeResp(200, {"candidates": [{"content": {"parts": [{"text": '{"ok": true, "via": "gemini"}'}]}}]})

                with mock.patch("clipengine.llm.requests.post", side_effect=all_groq_429):
                    out2 = llm.call_llm_json("sys", "usr")
                    self.assertEqual(out2.get("via"), "gemini")
                    self.assertTrue(any(p == "gemini" for p, _ in calls))



    def test_llm_retries_gemini_503_spike_and_succeeds(self):
        from clipengine import llm

        llm.reset_cooldowns()
        attempts = {"gemini": 0}

        class _FakeResp:
            def __init__(self, status_code, body):
                self.status_code = status_code
                self.text = body if isinstance(body, str) else json.dumps(body)
                self.headers = {}

            def json(self):
                return json.loads(self.text)

        def fake_post(url, **kwargs):
            attempts["gemini"] += 1
            if attempts["gemini"] <= 2:
                return _FakeResp(503, '{"error":{"code":503,"message":"Spikes in demand are usually temporary."}}')
            return _FakeResp(200, {"candidates": [{"content": {"parts": [{"text": '{"ok": true, "recovered": true}'}]}}]})

        with mock.patch.dict(os.environ, {"GROQ_API_KEY": "", "GEMINI_API_KEY": "gem_test"}, clear=False):
            with mock.patch("clipengine.llm.time.sleep", return_value=None):
                with mock.patch("clipengine.llm.requests.post", side_effect=fake_post):
                    out = llm.call_llm_json("sys", "usr")
                    self.assertTrue(out.get("recovered"))
                    self.assertEqual(attempts["gemini"], 3)


if __name__ == "__main__":
    unittest.main()
