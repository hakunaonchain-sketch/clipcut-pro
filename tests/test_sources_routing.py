"""Tests for multi-source ingestion (YouTube, X, Google Drive, uploads), pasted-link routing,
the clipping-only poller, and removal of the trading-edit pipeline."""
from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from clipengine import bot, ingest
from clipengine.ingest import (
    IngestError,
    classify_text_url,
    classify_url,
    download_drive,
    download_link,
    ingest_source,
)
from clipengine.queue_manager import JobStatus
from clipengine.telegram_flow import ClipEngineTelegramController

ROOT = Path(__file__).resolve().parents[1]
YT = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
X = "https://x.com/naval/status/1002103360646823936"
TW = "https://twitter.com/naval/status/1002103360646823936"
DRIVE = "https://drive.google.com/file/d/1AbCdEfGhIj-KlMnOpQrStUv/view?usp=sharing"


class FakeTelegram:
    def __init__(self) -> None:
        self.messages: list[tuple[int, str, object]] = []
        self.downloads: list[tuple[str, str]] = []

    def send_message(self, chat_id, text, reply_markup=None):
        self.messages.append((int(chat_id), str(text), reply_markup))

    def send_video(self, chat_id, path, caption=None, width=None, height=None):
        return {"ok": True}

    def answer_callback_query(self, cb_id, text=None):
        pass

    def download_file(self, file_id, dest):
        self.downloads.append((file_id, str(dest)))
        Path(dest).write_bytes(b"fake-media")
        return dest

    @property
    def last(self) -> str:
        return self.messages[-1][1] if self.messages else ""


def _msg(text=None, chat=111, **extra):
    m = {"chat": {"id": chat}, "from": {"id": chat}}
    if text is not None:
        m["text"] = text
    m.update(extra)
    return m


class _CtrlCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tdir = Path(self._tmp.name)
        self.ftg = FakeTelegram()
        self.ctrl = ClipEngineTelegramController(self.ftg, db_path=self.tdir / "ce.sqlite", max_workers=1)
        # Don't let background workers actually download anything during routing tests.
        self.ctrl.queue.stop_workers(wait=True)

    def tearDown(self) -> None:
        self.ctrl.shutdown(wait=True)
        self._tmp.cleanup()

    def jobs(self, chat=111):
        return self.ctrl.queue.list_jobs(chat_id=chat, limit=50)


class TestUrlClassification(unittest.TestCase):
    def test_youtube(self):
        for u in (YT, "https://youtu.be/dQw4w9WgXcQ?t=3", "https://m.youtube.com/watch?v=dQw4w9WgXcQ",
                  "https://www.youtube.com/shorts/abc123XYZ00", "https://www.youtube.com/live/abc123XYZ00"):
            self.assertEqual(classify_url(u), "youtube", u)

    def test_x_and_twitter(self):
        for u in (X, TW, "https://mobile.twitter.com/naval/status/1002103360646823936",
                  "https://www.x.com/naval/status/1002103360646823936/video/1",
                  "https://vxtwitter.com/naval/status/1002103360646823936",
                  "https://fxtwitter.com/naval/status/1002103360646823936",
                  "https://x.com/i/status/1002103360646823936"):
            self.assertEqual(classify_url(u), "x", u)

    def test_google_drive(self):
        for u in (DRIVE, "https://drive.google.com/open?id=1AbCdEfGhIj-KlMnOpQrStUv",
                  "https://drive.google.com/uc?id=1AbCdEfGhIj-KlMnOpQrStUv&export=download",
                  "https://drive.google.com/file/u/0/d/1AbCdEfGhIj-KlMnOpQrStUv/view",
                  "https://docs.google.com/file/d/1AbCdEfGhIj-KlMnOpQrStUv/edit"):
            self.assertEqual(classify_url(u), "drive", u)
            self.assertEqual(ingest.drive_file_id(u), "1AbCdEfGhIj-KlMnOpQrStUv", u)

    def test_direct_links(self):
        self.assertEqual(classify_url("https://example.com/videos/podcast.mp4"), "direct")

    def test_invalid_rejected(self):
        for u in ("", "not a url", "hello world", "ftp://example.com/a.mp4", "file:///etc/passwd",
                  "--exec=id", "https://", "https://localhost/a.mp4", "http://127.0.0.1/v.mp4",
                  "https://x.com/naval", "https://twitter.com/home", "https://drive.google.com/drive/my-drive",
                  "https://www.youtube.com/playlist?list=PL123456", "javascript:alert(1)", "https://exa mple.com/v"):
            self.assertIsNone(classify_url(u), u)
        self.assertEqual(classify_text_url("just chatting"), (None, None))

    def test_extract_from_message_text(self):
        self.assertEqual(classify_text_url(f"clip this please {X}."), (X, "x"))
        self.assertEqual(classify_text_url(f"/clip {DRIVE}"), (DRIVE, "drive"))
        self.assertEqual(classify_text_url("<https://youtu.be/dQw4w9WgXcQ>"), ("https://youtu.be/dQw4w9WgXcQ", "youtube"))

    def test_ingest_source_rejects_invalid_urls(self):
        with tempfile.TemporaryDirectory() as tmp:
            for u in ("https://x.com/naval", "https://drive.google.com/drive/my-drive", "https://www.youtube.com/playlist?list=PL1"):
                with self.assertRaises(IngestError):
                    ingest_source(u, tmp)


def _fake_media(path: Path) -> None:
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=640x360:rate=25",
         "-f", "lavfi", "-i", "sine=frequency=440", "-t", "2", "-c:v", "libx264", "-pix_fmt", "yuv420p",
         "-c:a", "aac", "-shortest", str(path)],
        check=True,
    )


class TestDownloaders(unittest.TestCase):
    def test_x_download_preserves_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            media = tdir / "fixture.mp4"
            _fake_media(media)
            real_run = ingest._run

            def fake_run(cmd, timeout=1800):
                if cmd[0] == "ffprobe":
                    return real_run(cmd, timeout=timeout)
                self.assertIn("--", cmd)
                self.assertEqual(cmd[-1], X)
                (tdir / "source.mp4").write_bytes(media.read_bytes())
                (tdir / "source.info.json").write_text(json.dumps({
                    "title": "Naval on wealth", "uploader": "Naval", "uploader_id": "12345"}))
                return subprocess.CompletedProcess(cmd, 0, "", "")

            with mock.patch.object(ingest, "_run", side_effect=fake_run):
                info = download_link(X, tdir, source_type="x")
            self.assertEqual(info.source_type, "x")
            self.assertEqual(info.source_path.name, "source.mp4")
            self.assertEqual(info.title, "Naval on wealth")
            self.assertEqual(info.channel, "Naval")
            self.assertEqual(info.channel_handle, "@naval")
            self.assertTrue(info.has_video)

    def test_x_download_failure_is_clear(self):
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(ingest, "_run", side_effect=IngestError("Command failed: No video could be found")):
                with self.assertRaises(IngestError) as ctx:
                    download_link(TW, tmp, source_type="x")
            self.assertIn("Couldn't download that X post", str(ctx.exception))

    def test_ingest_source_routes_by_kind(self):
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(ingest, "download_youtube", return_value="yt") as yt, \
                 mock.patch.object(ingest, "download_drive", return_value="dr") as dr, \
                 mock.patch.object(ingest, "download_link", return_value="ln") as ln:
                self.assertEqual(ingest_source(YT, tmp), "yt")
                self.assertEqual(ingest_source(DRIVE, tmp), "dr")
                self.assertEqual(ingest_source(X, tmp), "ln")
                self.assertEqual(ln.call_args.kwargs["source_type"], "x")
                self.assertEqual(ingest_source("https://example.com/v.mp4", tmp), "ln")
                self.assertEqual(ln.call_args.kwargs["source_type"], "direct")
                self.assertEqual(yt.call_count, 1)
                self.assertEqual(dr.call_count, 1)

    def test_drive_uses_gdown_then_direct_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            media = tdir / "fixture.mp4"
            _fake_media(media)
            calls = []

            def bad_gdown(url, dest):
                calls.append("gdown")
                dest.write_text("<!doctype html><html>quota exceeded</html>" + "x" * 100)

            def good_direct(fid, dest):
                calls.append(("direct", fid))
                dest.write_bytes(media.read_bytes())

            with mock.patch.object(ingest, "_gdown_fetch", side_effect=bad_gdown), \
                 mock.patch.object(ingest, "_drive_direct", side_effect=good_direct):
                info = download_drive("https://drive.google.com/open?id=1AbCdEfGhIj-KlMnOpQrStUv", tdir)
            self.assertEqual(calls, ["gdown", ("direct", "1AbCdEfGhIj-KlMnOpQrStUv")])
            self.assertEqual(info.source_type, "drive")
            self.assertEqual(info.source_path.name, "source.mp4")

    def test_drive_gdown_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            media = tdir / "fixture.mp4"
            _fake_media(media)
            with mock.patch.object(ingest, "_gdown_fetch", side_effect=lambda url, dest: dest.write_bytes(media.read_bytes())), \
                 mock.patch.object(ingest, "_drive_direct", side_effect=AssertionError("fallback should not run")):
                info = download_drive(DRIVE, tdir)
            self.assertEqual(info.source_type, "drive")

    def test_drive_private_message(self):
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(ingest, "_gdown_fetch", side_effect=RuntimeError("Cannot retrieve the public link of the file.")), \
                 mock.patch.object(ingest, "_drive_direct", side_effect=IngestError(ingest._DRIVE_PRIVATE)):
                with self.assertRaises(IngestError) as ctx:
                    download_drive(DRIVE, tmp)
            self.assertIn("Anyone with the link", str(ctx.exception))


class TestPastedRouting(_CtrlCase):
    def test_pasted_links_queue_without_clip_command(self):
        for text, kind in ((YT, "youtube"), ("look at this " + X, "x"), (TW, "x"), (DRIVE, "drive"),
                           ("https://drive.google.com/open?id=1AbCdEfGhIj-KlMnOpQrStUv", "drive"),
                           ("https://drive.google.com/uc?id=1AbCdEfGhIj-KlMnOpQrStUv", "drive")):
            before = len(self.jobs())
            self.assertTrue(self.ctrl.handle_message(_msg(text)))
            jobs = self.jobs()
            self.assertEqual(len(jobs), before + 1, text)
            newest = max(jobs, key=lambda j: j.created_at)
            self.assertEqual(newest.source_type, kind, text)
            self.assertIn("Queued", self.ftg.last)

    def test_clip_command_still_works_for_all_sources(self):
        for text, kind in ((f"/clip {YT}", "youtube"), (f"/clip {X}", "x"), (f"/clip {DRIVE}", "drive")):
            self.ctrl.handle_message(_msg(text))
            newest = max(self.jobs(), key=lambda j: j.created_at)
            self.assertEqual(newest.source_type, kind)

    def test_video_and_document_uploads_queue_without_caption(self):
        self.ctrl.handle_message(_msg(video={"file_id": "vid1", "file_size": 1000}))
        self.assertEqual(self.jobs()[0].source_type, "telegram_file")
        self.assertEqual(self.jobs()[0].source, "vid1")
        self.ctrl.handle_message(_msg(document={"file_id": "doc1", "mime_type": "video/mp4", "file_name": "pod.mp4", "file_size": 2000},
                                      forward_origin={"type": "channel"}))
        self.assertEqual(self.jobs()[0].source, "doc1")
        self.assertIn("Queued uploaded media", self.ftg.last)

    def test_upload_limits_and_unsupported_documents(self):
        self.ctrl.handle_message(_msg(video={"file_id": "big", "file_size": 25 * 1024 * 1024}))
        self.assertIn("20 MB", self.ftg.last)
        self.assertIn("Google Drive", self.ftg.last)
        self.ctrl.handle_message(_msg(document={"file_id": "pdf", "mime_type": "application/pdf", "file_size": 10}))
        self.assertIn("Unsupported document type", self.ftg.last)
        self.assertEqual(self.jobs(), [])

    def test_invalid_link_and_plain_text_get_guidance(self):
        self.ctrl.handle_message(_msg("https://x.com/naval"))
        self.assertIn("doesn't look like a supported video link", self.ftg.last)
        self.ctrl.handle_message(_msg("hello there"))
        self.assertIn("Send a YouTube, X / Twitter or Google Drive link", self.ftg.last)
        self.assertEqual(self.jobs(), [])

    def test_existing_commands_still_work(self):
        checks = {
            "/start": "ClipCut Pro", "/help": "/prioritizesource", "/status": "ClipCut Pro is online",
            "/queue": "No clip jobs", "/sources": "Monitored Sources", "/settings": "Digest settings",
            "/setlimit 3": "Updated digest settings", "/setfreq 12": "Updated digest settings",
            "/cancel": "No queued",
        }
        for cmd, expect in checks.items():
            self.assertTrue(self.ctrl.is_clip_message(_msg(cmd)), cmd)
            self.ctrl.handle_message(_msg(cmd))
            self.assertIn(expect, self.ftg.last, cmd)
        self.ctrl.handle_message(_msg("/prioritizesource nope 4"))
        self.assertIn("not found", self.ftg.last)
        self.assertFalse(self.ctrl.is_clip_message(_msg("/clipper x")))
        self.ctrl.handle_message(_msg("/clipper x"))
        self.assertIn("Unknown command", self.ftg.last)
        for reply in [m[1] for m in self.ftg.messages]:
            low = reply.lower()
            self.assertNotIn("trad", low.replace("strategy", ""))
            self.assertNotIn("from=", low)

    def test_cancel_pending_job(self):
        self.ctrl.handle_message(_msg(X))
        jid = self.jobs()[0].job_id
        self.ctrl.handle_message(_msg(f"/cancel {jid}"))
        self.assertIn("Cancelled 1", self.ftg.last)
        self.assertEqual(self.ctrl.queue.get_job(jid).status, JobStatus.FAILED.value)

    def test_telegram_upload_is_downloaded_into_job_workspace(self):
        self.ctrl.handle_message(_msg(video={"file_id": "vidX", "file_size": 1000}))
        job = self.ctrl.queue.get_job(self.jobs()[0].job_id)
        seen = {}

        def fake_ingest(src, workdir, max_height=1080):
            seen["src"] = str(src)
            raise IngestError("stop here")

        with mock.patch("clipengine.telegram_flow.ingest_source", side_effect=fake_ingest):
            with self.assertRaises(IngestError):
                self.ctrl._process_clip_job(job)
        self.assertEqual(self.ftg.downloads[0][0], "vidX")
        self.assertTrue(seen["src"].startswith(str(Path(job.workdir))))


class TestPoller(unittest.TestCase):
    def test_poller_authorizes_owner_and_routes_updates(self):
        handled = []

        class Ctrl:
            def handle_message(self, m):
                handled.append(m)
                return True

            def handle_callback(self, cb):
                handled.append(cb)
                return True

        st = {"owner_id": None}
        sent = []
        with mock.patch.dict(os.environ, {"ALLOWED_USER_ID": "111"}), \
             mock.patch.object(bot.tg, "send_message", side_effect=lambda c, t, reply_markup=None: sent.append(t)):
            bot.handle_update(st, Ctrl(), {"message": _msg(X)})
            bot.handle_update(st, Ctrl(), {"message": _msg(DRIVE, chat=222)})
            bot.handle_update(st, Ctrl(), {"callback_query": {"id": "c1", "from": {"id": 111}, "data": "ce:qvid:abc",
                                                              "message": {"chat": {"id": 111}}}})
        self.assertEqual(len(handled), 2)
        self.assertTrue(sent and "private" in sent[-1])

    def test_legacy_trading_state_is_dropped_not_resumed(self):
        st = {"owner_id": 1, "current": {"text": "https://twitch.tv/videos/1", "attempts": 0}, "queue": [{"text": "x"}], "pending": [{"a": 1}]}
        self.assertTrue(bot._drop_legacy_trading_state(st))
        self.assertIsNone(st["current"])
        self.assertEqual(st["queue"], [])
        self.assertFalse(bot._drop_legacy_trading_state(st))

    def test_entrypoint_cli(self):
        p = subprocess.run([sys.executable, "-m", "clipengine.bot"], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(p.returncode, 2)
        self.assertIn("poll|fail", p.stdout)


class TestNoTradingEditRemnants(unittest.TestCase):
    def test_tradeedit_directory_removed(self):
        self.assertFalse((ROOT / "tradeedit").exists())

    def test_no_imports_of_removed_trading_modules(self):
        offenders = []
        for py in list(ROOT.glob("clipengine/*.py")) + list(ROOT.glob("tests/*.py")):
            tree = ast.parse(py.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                names = []
                if isinstance(node, ast.Import):
                    names = [a.name for a in node.names]
                elif isinstance(node, ast.ImportFrom):
                    names = [node.module or ""]
                for n in names:
                    if n.split(".")[0] in ("tradeedit", "cv2", "scipy", "pytesseract"):
                        # the Thumbnail button uses OpenCV face detection (not the removed trading editor)
                        if py.name == "thumbnail.py" and n.split(".")[0] == "cv2":
                            continue
                        offenders.append(f"{py.name}: {n}")
        self.assertEqual(offenders, [])

    def test_no_trading_references_in_code_workflows_or_docs(self):
        files = (list(ROOT.glob("clipengine/*.py")) + list(ROOT.glob(".github/workflows/*.yml"))
                 + [ROOT / "requirements.txt", ROOT / "README.md"])
        bad = []
        for f in files:
            text = f.read_text(encoding="utf-8").lower()
            for needle in ("tradeedit", "tesseract", "opencv", "scipy", "from=", "coin=", "streamer=", "trading-edit", "trading edit"):
                if needle in text:
                    # legacy-state cleanup in bot.py names the removed feature once, deliberately
                    if f.name == "bot.py" and needle in ("trading-edit",):
                        continue
                    if f.name in ("requirements.txt", "thumbnail.py") and needle == "opencv":
                        continue
                    bad.append(f"{f.relative_to(ROOT)}: {needle}")
        self.assertEqual(bad, [])

    def test_workflow_runs_clipengine_bot(self):
        yml = (ROOT / ".github/workflows/clipcut.yml").read_text(encoding="utf-8")
        self.assertIn("python -m clipengine.bot poll", yml)
        self.assertIn("python -m clipengine.bot fail", yml)
        self.assertIn("clipengine.sqlite.enc", yml)
        self.assertIn("store.json.enc", yml)
        self.assertIn("setup-deno", yml)
        self.assertIn("bgutil", yml)


if __name__ == "__main__":
    unittest.main()
