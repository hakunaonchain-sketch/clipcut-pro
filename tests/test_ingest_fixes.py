"""Regression tests: '/clip<url>' with no space, plain Google Drive links, Drive ID extraction,
and YouTube client fallback when a client answers "This content isn't available"."""
from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from clipengine import ingest
from clipengine.ingest import IngestError, download_drive, download_youtube, drive_file_id
from clipengine.telegram_flow import ClipEngineTelegramController, normalize_command_text

USER_DRIVE = "https://drive.google.com/file/d/145bfeTsgZ7kPayJwFSaLiSDTBQJFbWo0/view?usp=sharing"
USER_YT = "https://www.youtube.com/watch?v=HOvPEbYTPDE"


class FakeTelegram:
    def __init__(self) -> None:
        self.messages: list[tuple[int, str, object]] = []

    def send_message(self, chat_id, text, reply_markup=None):
        self.messages.append((int(chat_id), str(text), reply_markup))

    @property
    def last(self) -> str:
        return self.messages[-1][1] if self.messages else ""


def _media_with_audio(path: Path) -> None:
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=640x360:rate=25",
         "-f", "lavfi", "-i", "sine=frequency=440", "-t", "2", "-c:v", "libx264", "-pix_fmt", "yuv420p",
         "-c:a", "aac", "-shortest", str(path)],
        check=True,
    )


def _media_without_audio(path: Path) -> None:
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=640x360:rate=25",
         "-t", "2", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)],
        check=True,
    )


class _CtrlCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tdir = Path(self._tmp.name)
        self.ftg = FakeTelegram()
        self.ctrl = ClipEngineTelegramController(self.ftg, db_path=self.tdir / "ce.sqlite", max_workers=1)
        self.ctrl.queue.stop_workers(wait=True)

    def tearDown(self) -> None:
        self.ctrl.shutdown(wait=True)
        self._tmp.cleanup()

    def jobs(self):
        return self.ctrl.queue.list_jobs(chat_id=111, limit=50)

    def send(self, text: str) -> None:
        self.ctrl.handle_message({"chat": {"id": 111}, "text": text})


class TestGluedClipCommand(_CtrlCase):
    def test_normalize(self):
        self.assertEqual(normalize_command_text("/clip" + USER_DRIVE), "/clip " + USER_DRIVE)
        self.assertEqual(normalize_command_text("/clip" + USER_YT), "/clip " + USER_YT)
        self.assertEqual(normalize_command_text("/cliphttp://example.com/a.mp4"), "/clip http://example.com/a.mp4")
        self.assertEqual(normalize_command_text("/clip@ClipCutProHakunaBot" + USER_YT), "/clip@ClipCutProHakunaBot " + USER_YT)
        self.assertEqual(normalize_command_text("/CLIP" + USER_DRIVE), "/CLIP " + USER_DRIVE)
        # Untouched cases
        self.assertEqual(normalize_command_text("/clip " + USER_DRIVE), "/clip " + USER_DRIVE)
        self.assertEqual(normalize_command_text("/clipper something"), "/clipper something")
        self.assertEqual(normalize_command_text("/queue"), "/queue")

    def test_glued_drive_link_is_queued_with_original_case(self):
        self.send("/clip" + USER_DRIVE)
        jobs = self.jobs()
        self.assertEqual(len(jobs), 1)
        self.assertEqual(jobs[0].source_type, "drive")
        self.assertEqual(jobs[0].source, USER_DRIVE)  # Drive IDs are case-sensitive
        self.assertIn("Queued", self.ftg.last)
        self.assertNotIn("Unknown command", self.ftg.last)

    def test_glued_youtube_link_and_bot_suffix(self):
        self.send("/clip" + USER_YT)
        self.send("/clip@ClipCutProHakunaBot" + USER_YT)
        jobs = self.jobs()
        self.assertGreaterEqual(len(jobs), 1)
        self.assertTrue(all(j.source_type == "youtube" and j.source == USER_YT for j in jobs))
        self.assertIn("Queued", self.ftg.last)
        self.assertNotIn("Unknown command", self.ftg.last)

    def test_glued_command_counts_as_clip_message(self):
        self.assertTrue(self.ctrl.is_clip_message({"text": "/clip" + USER_DRIVE}))

    def test_unknown_command_still_reported(self):
        self.send("/clipper foo")
        self.assertIn("Unknown command", self.ftg.last)


class TestPlainDriveLink(_CtrlCase):
    def test_plain_drive_links_queue_without_command(self):
        for u in (USER_DRIVE,
                  "https://drive.google.com/open?id=145bfeTsgZ7kPayJwFSaLiSDTBQJFbWo0",
                  "https://drive.google.com/uc?id=145bfeTsgZ7kPayJwFSaLiSDTBQJFbWo0&export=download"):
            before = len(self.jobs())
            self.send(u)
            jobs = self.jobs()
            self.assertEqual(len(jobs), before + 1, u)
            newest = max(jobs, key=lambda j: j.created_at)
            self.assertEqual(newest.source_type, "drive", u)
            self.assertEqual(newest.source, u)


class TestDriveIds(unittest.TestCase):
    def test_drive_id_extraction_preserves_case(self):
        for u in (USER_DRIVE,
                  "https://drive.google.com/open?id=145bfeTsgZ7kPayJwFSaLiSDTBQJFbWo0",
                  "https://drive.google.com/uc?id=145bfeTsgZ7kPayJwFSaLiSDTBQJFbWo0&export=download",
                  "https://drive.google.com/file/u/0/d/145bfeTsgZ7kPayJwFSaLiSDTBQJFbWo0/view"):
            self.assertEqual(drive_file_id(u), "145bfeTsgZ7kPayJwFSaLiSDTBQJFbWo0", u)

    def test_drive_without_audio_gives_clear_message(self):
        with tempfile.TemporaryDirectory() as tmp:
            silent = Path(tmp) / "silent.mp4"
            _media_without_audio(silent)
            with mock.patch.object(ingest, "_gdown_fetch", side_effect=lambda url, dest: dest.write_bytes(silent.read_bytes())):
                with self.assertRaises(IngestError) as ctx:
                    download_drive(USER_DRIVE, tmp)
            self.assertIn("no audio", str(ctx.exception))

    def test_drive_with_audio_ok(self):
        with tempfile.TemporaryDirectory() as tmp:
            media = Path(tmp) / "ok.mp4"
            _media_with_audio(media)
            with mock.patch.object(ingest, "_gdown_fetch", side_effect=lambda url, dest: dest.write_bytes(media.read_bytes())):
                info = download_drive(USER_DRIVE, tmp)
            self.assertEqual(info.source_type, "drive")
            self.assertTrue(info.has_audio)


class TestYouTubeFallback(unittest.TestCase):
    def _run_with(self, tmp: Path, fail_clients, public=True):
        """Simulate yt-dlp: metadata always ok; downloads fail for clients in fail_clients."""
        media = tmp / "fixture.mp4"
        _media_with_audio(media)
        calls = []
        real_run = ingest._run

        def fake_run(cmd, timeout=1800):
            if cmd[0] == "ffprobe":
                return real_run(cmd, timeout=timeout)
            pc = None
            if "--extractor-args" in cmd:
                pc = cmd[cmd.index("--extractor-args") + 1].split("=", 1)[1]
            if "--dump-single-json" in cmd:
                return subprocess.CompletedProcess(cmd, 0, json.dumps({"title": "T", "channel": "C"}), "")
            calls.append(pc)
            if pc in fail_clients:
                raise IngestError(
                    "Command failed (rc=1): ERROR: [youtube] HOvPEbYTPDE: This content isn't available."
                )
            out = Path(cmd[cmd.index("-o") + 1].replace("%(ext)s", "mp4"))
            out.write_bytes(media.read_bytes())
            return subprocess.CompletedProcess(cmd, 0, "", "")

        with mock.patch.object(ingest, "_run", side_effect=fake_run), \
             mock.patch.object(ingest, "youtube_publicly_available", return_value=public), \
             mock.patch.object(ingest.time, "sleep"), \
             mock.patch.dict("os.environ", {"YT_COOKIES": ""}):
            try:
                info = download_youtube(USER_YT, tmp / "job")
                err = None
            except IngestError as exc:
                info, err = None, exc
        return info, err, calls

    def test_default_client_is_tried_first(self):
        with tempfile.TemporaryDirectory() as t:
            info, err, calls = self._run_with(Path(t), fail_clients=set())
            self.assertIsNone(err)
            self.assertEqual(calls[0], None)
            self.assertEqual(info.source_type, "youtube")

    def test_continues_after_content_not_available(self):
        with tempfile.TemporaryDirectory() as t:
            # Every client except the last one fails with "This content isn't available".
            last = "ios"
            fail = {None, "default,web_embedded", "tv", "web_safari", "mweb", "android_vr", "web_embedded"}
            info, err, calls = self._run_with(Path(t), fail_clients=fail)
            self.assertIsNone(err, err)
            self.assertIn(last, calls)
            self.assertTrue(info.has_audio)

    def test_second_pass_recovers_transient_failure(self):
        with tempfile.TemporaryDirectory() as t:
            tmp = Path(t)
            state = {"n": 0}
            media = tmp / "fixture.mp4"
            _media_with_audio(media)
            real_run = ingest._run

            def fake_run(cmd, timeout=1800):
                if cmd[0] == "ffprobe":
                    return real_run(cmd, timeout=timeout)
                if "--dump-single-json" in cmd:
                    return subprocess.CompletedProcess(cmd, 0, "{}", "")
                state["n"] += 1
                if state["n"] <= 8:  # first full pass fails on all 8 clients
                    raise IngestError("Command failed (rc=1): ERROR: [youtube] HOvPEbYTPDE: This content isn't available.")
                Path(cmd[cmd.index("-o") + 1].replace("%(ext)s", "mp4")).write_bytes(media.read_bytes())
                return subprocess.CompletedProcess(cmd, 0, "", "")

            with mock.patch.object(ingest, "_run", side_effect=fake_run), mock.patch.object(ingest.time, "sleep"), \
                 mock.patch.dict("os.environ", {"YT_COOKIES": ""}):
                info = download_youtube(USER_YT, tmp / "job")
            self.assertEqual(info.source_type, "youtube")
            self.assertEqual(state["n"], 9)

    def test_all_fail_but_public_gives_helpful_message(self):
        with tempfile.TemporaryDirectory() as t:
            allc = {None, "default,web_embedded", "tv", "web_safari", "mweb", "android_vr", "web_embedded", "ios"}
            info, err, calls = self._run_with(Path(t), fail_clients=allc, public=True)
            self.assertIsNotNone(err)
            msg = str(err)
            self.assertIn("public", msg)
            self.assertIn("Google Drive", msg)
            self.assertNotIn("Command failed", msg)
            self.assertEqual(len(calls), 16)  # 8 clients x 2 passes

    def test_all_fail_and_unavailable_says_unavailable(self):
        with tempfile.TemporaryDirectory() as t:
            allc = {None, "default,web_embedded", "tv", "web_safari", "mweb", "android_vr", "web_embedded", "ios"}
            info, err, calls = self._run_with(Path(t), fail_clients=allc, public=False)
            self.assertIsNotNone(err)
            self.assertIn("private, deleted", str(err))


if __name__ == "__main__":
    unittest.main()
