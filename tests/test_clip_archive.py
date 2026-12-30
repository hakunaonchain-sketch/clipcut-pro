"""Durable encrypted clip archive and Thumbnail taps after a poller restart."""
import os
import shutil
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock
from urllib.parse import urlparse

from cryptography.fernet import Fernet

from clipengine import bot, clip_archive as A, telegram_flow, thumbnail as T
from test_clip_transcript_message import AFTER, BEFORE, CLIP_TX, _moment_for_segment, _transcript, offline_styles
from test_thumbnail_button import FakeTg, _make_clip


class Resp:
    def __init__(self, status=200, data=None, content=b""):
        self.status_code = status
        self._data = data
        self.content = content

    def json(self):
        return self._data


class FakeGitHub:
    def __init__(self):
        self.release = False
        self.assets = {}
        self.next_id = 1
        self.fail_uploads = False

    def request(self, method, url, headers=None, timeout=None, **kw):
        path = urlparse(url).path
        base = "/repos/owner/repo"
        if method == "GET" and path == f"{base}/releases/tags/{A.RELEASE_TAG}":
            return Resp(200, {"id": 7}) if self.release else Resp(404, {})
        if method == "POST" and path == f"{base}/releases":
            self.release = True
            return Resp(201, {"id": 7})
        if method == "GET" and path == f"{base}/releases/7/assets":
            return Resp(200, [self.meta(a) for a in self.assets.values()])
        if method == "POST" and path == f"{base}/releases/7/assets":
            if self.fail_uploads:
                return Resp(500, {})
            aid = self.next_id
            self.next_id += 1
            self.assets[aid] = {
                "id": aid, "name": kw["params"]["name"], "state": "uploaded",
                "data": bytes(kw["data"]), "created_at": datetime.now(timezone.utc).isoformat(),
            }
            return Resp(201, self.meta(self.assets[aid]))
        prefix = f"{base}/releases/assets/"
        if path.startswith(prefix):
            aid = int(path[len(prefix):])
            if method == "DELETE":
                self.assets.pop(aid, None)
                return Resp(204)
            if method == "GET" and aid in self.assets:
                return Resp(200, content=self.assets[aid]["data"])
        return Resp(404, {})

    @staticmethod
    def meta(a):
        return {k: v for k, v in {**a, "size": len(a["data"])}.items() if k != "data"}


class DeliveryTg(FakeTg):
    def send_video(self, chat_id, path, caption=None, width=None, height=None, reply_markup=None):
        resp = super().send_video(chat_id, path, caption, width, height, reply_markup=reply_markup)
        self.events[-1][1]["bytes"] = Path(path).read_bytes()
        return resp

    def download_file(self, file_id, dest):
        raise RuntimeError("Bad Request: file is too big")


class TestClipArchive(unittest.TestCase):
    def setUp(self):
        self.gh = FakeGitHub()
        self.key = Fernet.generate_key().decode()
        self.patches = [
            mock.patch.dict(os.environ, {
                "CLIP_ARCHIVE_TOKEN": "fake-archive-token",
                "CLIP_ARCHIVE_REPO": "owner/repo",
                "STORE_KEY": self.key,
                "GROQ_API_KEY": "",
                "GEMINI_API_KEY": "",
            }),
            mock.patch.object(A.requests, "request", side_effect=self.gh.request),
            mock.patch.object(A.time, "sleep", lambda *_: None),
        ]
        for p in self.patches:
            p.start()
        A._release_ids.clear()
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()
        for p in reversed(self.patches):
            p.stop()
        A._release_ids.clear()

    def deliver(self, clip_bytes):
        from clipengine.cutter import ClipArtifact
        src = self.root / "source.mp4"
        src.write_bytes(b"source")

        class Info:
            title = "Conan O'Brien"
            channel = "Chan"
            channel_handle = ""
            source_path = str(src)
            duration = 60.0

            def to_dict(self):
                return {"title": self.title, "channel": self.channel, "source_path": self.source_path, "duration": 60.0}

        def render(source_path, m_obj, out_file, **kw):
            Path(out_file).write_bytes(clip_bytes)
            return ClipArtifact(video_path=Path(out_file), width=1280, height=720, duration_s=4.0,
                                clip_start_s=0, clip_end_s=4, is_preview=False, has_subtitles=True)

        tr = _transcript([BEFORE, CLIP_TX, AFTER])
        m = _moment_for_segment(tr, 1)
        tg = DeliveryTg()
        patches = [
            mock.patch.dict(os.environ, {"CAPTION_WORKERS": "1", "CUT_WORKERS": "1"}),
            mock.patch.object(telegram_flow, "ingest_source", return_value=Info()),
            mock.patch.object(telegram_flow, "transcribe_media", return_value=tr),
            mock.patch.object(telegram_flow, "detect_moments", return_value=[m]),
            mock.patch.object(telegram_flow, "generate_all_caption_styles", side_effect=offline_styles),
            mock.patch.object(telegram_flow, "render_final_export", side_effect=render),
            mock.patch.object(telegram_flow.ClipJobQueue, "start_workers", lambda *a, **k: None),
        ]
        for p in patches:
            p.start()
        ctrl = telegram_flow.ClipEngineTelegramController(tg, db_path=self.root / "db.sqlite")
        try:
            job = ctrl.queue.enqueue(42, "https://www.youtube.com/watch?v=abcdefghijk", source_type="youtube")
            ctrl._process_clip_job(job)
            ctrl.wait_for_background_tasks(timeout_s=30)
        finally:
            ctrl.shutdown(wait=True)
            for p in reversed(patches):
                p.stop()
        return tg, job

    def test_tap_after_restart_restores_exact_clip_larger_than_20mb(self):
        clip = _make_clip(self.root / "clip.mp4")
        # Add a valid MP4 free box so the delivered file exceeds Telegram's 20 MB download limit.
        padding = 21 * 1024 * 1024
        with open(clip, "ab") as f:
            f.write((padding + 8).to_bytes(4, "big") + b"free")
            f.write(b"\0" * padding)
        original = clip.read_bytes()

        tg, job = self.deliver(original)
        videos = [p for k, p in tg.events if k == "video"]
        self.assertEqual(len(videos), 1)
        self.assertEqual(videos[0]["bytes"], original)  # normal delivery is unchanged
        buttons = [b for row in videos[0]["reply_markup"]["inline_keyboard"] for b in row]
        self.assertEqual([b["text"] for b in buttons], ["\U0001f5bc Thumbnail"])
        caption_buttons = [
            [b["text"] for row in p["reply_markup"]["inline_keyboard"] for b in row]
            for k, p in tg.events if k == "message" and p.get("reply_markup")
        ]
        self.assertEqual(caption_buttons, [["\U0001f504 Regenerate caption"]])

        self.assertEqual(len(self.gh.assets), 1)
        stored = next(iter(self.gh.assets.values()))
        self.assertNotEqual(stored["data"], original)
        self.assertEqual(Fernet(self.key.encode()).decrypt(stored["data"]), original)

        # Simulate a fresh runner: local files and in-memory state are gone.
        shutil.rmtree(job.workdir, ignore_errors=True)
        (self.root / "source.mp4").unlink()
        clip.unlink()
        A._release_ids.clear()

        tg2 = DeliveryTg()
        seen = []
        real_make = T.make_thumbnail

        def spy(path, *args, **kw):
            seen.append(Path(path).read_bytes() == original)
            return real_make(path, *args, **kw)

        with mock.patch.object(telegram_flow.ClipJobQueue, "start_workers", lambda *a, **k: None):
            ctrl2 = telegram_flow.ClipEngineTelegramController(tg2, db_path=self.root / "db.sqlite")
        try:
            with mock.patch.object(bot, "tg", tg2), mock.patch.object(T, "make_thumbnail", side_effect=spy), \
                 mock.patch.object(T, "generate_hook", return_value={"hook": "Conan Lost His Dream Job", "highlight": "Lost", "source": "groq"}):
                bot.handle_update({"owner_id": "7"}, ctrl2, {"callback_query": {
                    "id": "cb", "from": {"id": 7}, "data": buttons[0]["callback_data"],
                    "message": {"chat": {"id": 42}},
                }})
            self.assertEqual(seen, [True])
            self.assertEqual(len([1 for k, _ in tg2.events if k == "photo"]), 1, tg2.events and [k for k, _ in tg2.events])
            out = [p for k, p in tg2.events if k == "video"]
            self.assertEqual(len(out), 1)
            self.assertTrue(out[0]["path"].endswith("_clip_with_thumbnail.mp4"))
        finally:
            ctrl2.shutdown(wait=False)
            shutil.rmtree(job.workdir, ignore_errors=True)

    def test_upload_failure_does_not_interrupt_clip_delivery(self):
        self.gh.fail_uploads = True
        tg, job = self.deliver(b"original video")
        try:
            kinds = [k for k, _ in tg.events]
            self.assertEqual(kinds, ["message", "video", "message", "message"])
            self.assertEqual(self.gh.assets, {})
        finally:
            shutil.rmtree(job.workdir, ignore_errors=True)

    def test_cleanup_removes_expired_assets_only_from_managed_names(self):
        f = self.root / "a.mp4"
        f.write_bytes(b"one")
        old = A.asset_name(1, 1, "job", 0)
        new = A.asset_name(1, 2, "job", 1)
        A.save_clip(f, old)
        A.save_clip(f, new)
        for a in self.gh.assets.values():
            if a["name"] == old:
                a["created_at"] = (datetime.now(timezone.utc) - timedelta(days=31)).isoformat()
        self.gh.assets[99] = {"id": 99, "name": "unrelated.zip", "state": "uploaded", "data": b"x",
                              "created_at": "2000-01-01T00:00:00+00:00"}
        self.assertEqual(A.cleanup(), 1)
        self.assertEqual(sorted(a["name"] for a in self.gh.assets.values()), sorted([new, "unrelated.zip"]))

    def test_disabled_without_encryption_key(self):
        with mock.patch.dict(os.environ, {"STORE_KEY": ""}):
            self.assertFalse(A.enabled())
            f = self.root / "a.mp4"
            f.write_bytes(b"one")
            with self.assertRaises(A.ArchiveError):
                A.save_clip(f, A.asset_name(1, 1, "job", 0))
        self.assertEqual(self.gh.assets, {})


if __name__ == "__main__":
    unittest.main()
