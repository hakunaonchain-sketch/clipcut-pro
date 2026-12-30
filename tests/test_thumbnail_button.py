"""Thumbnail button: 16:9 thumbnail + clip with the thumbnail as its opening frame."""
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from clipengine import telegram_flow, thumbnail as T


def _make_clip(path: Path, seconds: float = 4.0, size: str = "1280x720", fps: int = 30) -> Path:
    subprocess.run([
        "ffmpeg", "-y", "-v", "error",
        "-f", "lavfi", "-i", f"testsrc2=size={size}:rate={fps}:duration={seconds}",
        "-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=48000:duration={seconds}",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-shortest", str(path),
    ], check=True, timeout=120)
    return path


class TestHookText(unittest.TestCase):
    TX = "I had the Tonight Show on a Friday. On Monday we had no office, so we met at a Marie Callender's."

    def test_grounded_hook_accepts_names_and_numbers_from_transcript(self):
        self.assertTrue(T.hook_is_grounded("Conan O'Brien No Office", "Conan O'Brien " + self.TX))
        self.assertTrue(T.hook_is_grounded("Conan O'Brien's Friday", "Conan O'Brien " + self.TX))

    def test_invented_numbers_and_names_are_rejected(self):
        self.assertFalse(T.hook_is_grounded("Conan Lost $50 Million", "Conan O'Brien " + self.TX))
        self.assertFalse(T.hook_is_grounded("Letterman Fired Conan", "Conan O'Brien " + self.TX))

    def test_fallback_hook_is_three_to_five_words(self):
        for names in ([], ["Conan O'Brien"]):
            hook = T.fallback_hook(self.TX, names)
            self.assertTrue(3 <= len(hook.split()) <= 5, hook)

    def test_generate_hook_falls_back_when_groq_unavailable(self):
        with mock.patch("clipengine.llm.call_llm_json", side_effect=RuntimeError("down")):
            res = T.generate_hook(self.TX, "Conan O'Brien lost The Tonight Show.", "")
        self.assertEqual(res["source"], "fallback")
        self.assertTrue(3 <= len(res["hook"].split()) <= 5)

    def test_generate_hook_rejects_ungrounded_groq_output(self):
        with mock.patch("clipengine.llm.call_llm_json", return_value={"hook": "Conan lost 9 million", "highlight": "lost"}):
            res = T.generate_hook(self.TX, "", "Conan O'Brien")
        self.assertEqual(res["source"], "fallback")

    def _llm(self, scores):
        candidates = [
            {"hook": "Conan O'Brien No Office", "highlight": "Office"},
            {"hook": "Conan went to a restaurant", "highlight": "restaurant"},
            {"hook": "Conan lost his whole world", "highlight": "world"},
            {"hook": "Conan lost 9 million", "highlight": "lost"},
        ]
        calls = []

        def fake(system, user, **kw):
            calls.append((system, user))
            if system == T._HOOK_SYSTEM:
                return {"name": "Conan O'Brien", "candidates": candidates}
            return {"scores": scores, "improved": []}
        return fake, calls

    def test_generate_hook_scores_candidates_and_picks_best(self):
        fake, calls = self._llm([
            {"id": 0, "grammar": 9, "curiosity": 5, "faithfulness": 10, "highlight": "restaurant"},
            {"id": 1, "grammar": 9, "curiosity": 9, "faithfulness": 8, "highlight": "world"},
        ])
        with mock.patch("clipengine.llm.call_llm_json", side_effect=fake):
            res = T.generate_hook(self.TX + " I lost my whole world.", "", "Conan O'Brien")
        self.assertEqual(res, {"hook": "Conan Lost His Whole World", "highlight": "world", "source": "groq"})
        self.assertEqual(len(calls), 2)
        self.assertNotIn("O'Brien No Office", calls[1][1])
        self.assertNotIn("9 million", calls[1][1])

    def test_judge_rejections_lead_to_fallback(self):
        fake, _ = self._llm([
            {"id": 0, "grammar": 9, "curiosity": 4, "faithfulness": 10},
            {"id": 1, "grammar": 9, "curiosity": 9, "faithfulness": 2},
        ])
        with mock.patch("clipengine.llm.call_llm_json", side_effect=fake):
            res = T.generate_hook(self.TX, "", "Conan O'Brien")
        self.assertEqual(res["source"], "fallback")

    def test_fragments_missing_names_and_fake_questions_are_rejected(self):
        source = "Conan O'Brien " + self.TX
        self.assertTrue(T.hook_problem("Conan O'Brien No Office", source, "Conan O'Brien"))
        self.assertTrue(T.hook_problem("Conan At Marie Callender's", source, "Conan O'Brien"))
        self.assertTrue(T.hook_problem("Nobody Knew He Left", source, "Conan O'Brien"))
        self.assertTrue(T.hook_problem("Conan Lost His Office?", source, "Conan O'Brien"))
        self.assertEqual(T.hook_problem("Why did Conan lose?", source, "Conan O'Brien"), "")
        self.assertEqual(T.hook_problem("Conan's office disappeared overnight", source, "Conan O'Brien"), "")

    def test_guess_names_from_caption(self):
        self.assertEqual(T.guess_names("", "Jesse Itzler realised he didn't have 5 years left."), ["Jesse Itzler"])


class TestThumbnailRender(unittest.TestCase):
    def test_thumbnail_is_1280x720_and_stamped_clip_keeps_duration_audio_and_size(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as tmp:
            clip = _make_clip(Path(tmp) / "clip.mp4", seconds=5.0, size="1920x1080")
            res = T.make_thumbnail(clip, Path(tmp) / "out", hook={"hook": "Test Money Story", "highlight": "Money"}, stem="t")
            with Image.open(res["thumbnail"]) as im:
                self.assertEqual(im.size, (1280, 720))
            src, out = T.probe(clip), T.probe(res["clip"])
            self.assertEqual((out["width"], out["height"]), (src["width"], src["height"]))
            self.assertAlmostEqual(out["duration"], src["duration"], delta=0.1)
            self.assertLess(out["duration"], 60)
            self.assertAlmostEqual(out["fps"], src["fps"], delta=0.01)
            md5 = lambda p: subprocess.run(["ffmpeg", "-v", "error", "-i", str(p), "-map", "0:a", "-f", "md5", "-"],
                                          capture_output=True, text=True).stdout
            self.assertEqual(md5(clip), md5(res["clip"]))
            # first frame is the thumbnail, a frame after the hold is not
            def frame(p, n):
                f = Path(tmp) / f"{Path(p).stem}_{n}.png"
                subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(p), "-vf", f"select=eq(n\\,{n}),scale=1280:720",
                                "-frames:v", "1", str(f)], check=True)
                return f
            import numpy as np
            thumb = np.asarray(Image.open(res["thumbnail"]).convert("L"), dtype=float)
            first = np.asarray(Image.open(frame(res["clip"], 0)).convert("L"), dtype=float)
            later = np.asarray(Image.open(frame(res["clip"], res["stamped"]["hold_frames"] + 3)).convert("L"), dtype=float)
            self.assertLess(np.abs(first - thumb).mean(), 6.0)
            self.assertGreater(np.abs(later - thumb).mean(), 12.0)
            self.assertEqual(res["stamped"]["hold_frames"], 9)

    def test_frame_scoring_prefers_sharp_frames(self):
        import numpy as np
        sharp = (np.indices((360, 640)).sum(axis=0) % 2 * 255).astype("uint8")
        sharp = np.stack([sharp] * 3, axis=-1)
        blur = np.full((360, 640, 3), 120, dtype="uint8")
        scored = T.score_frames([(0.5, blur), (1.0, sharp), (1.5, blur)])
        self.assertEqual(max(scored, key=lambda s: s.score).t, 1.0)


class FakeTg:
    def __init__(self):
        self.events = []
        self._id = 100
        self.downloads = {}

    def send_video(self, chat_id, path, caption=None, width=None, height=None, reply_markup=None):
        self._id += 1
        self.events.append(("video", {"path": str(path), "caption": caption, "reply_markup": reply_markup}))
        return {"ok": True, "result": {"message_id": self._id, "video": {"file_id": "VID123", "file_size": 1000}}}

    def send_photo(self, chat_id, path, caption=None):
        self.events.append(("photo", {"path": str(path), "caption": caption}))
        return {"ok": True, "result": {"message_id": 1}}

    def send_message(self, chat_id, text, reply_markup=None, reply_to_message_id=None):
        self._id += 1
        self.events.append(("message", {"text": text, "reply_markup": reply_markup}))
        return {"ok": True, "result": {"message_id": self._id}}

    def answer_callback_query(self, cb_id, text=None):
        pass

    def download_file(self, file_id, dest):
        src = self.downloads[file_id]
        Path(dest).write_bytes(Path(src).read_bytes())
        return dest


class TestThumbnailButton(unittest.TestCase):
    def _job(self, tmp, clip_path=None, file_id=None):
        tg = FakeTg()
        with mock.patch.object(telegram_flow.ClipJobQueue, "start_workers", lambda *a, **k: None):
            ctrl = telegram_flow.ClipEngineTelegramController(tg, db_path=Path(tmp) / "db.sqlite")
        job = ctrl.queue.enqueue(42, "https://www.youtube.com/watch?v=abcdefghijk", source_type="youtube")
        entry = {"moment": {"start_ts": "0:00", "end_ts": "0:04", "start_s": 0.0, "end_s": 4.0, "duration_s": 4.0,
                            "verbatim_transcript": "We met at a Marie Callender's and I had no office.", "speaker": "Conan",
                            "opening_sentence": "", "why_interesting": "", "standalone_score": 80, "hook_score": 80,
                            "shareability_score": 80, "overall_ranking": 1, "composite_score": 80},
                 "premium_x": {"caption": "Conan O'Brien had no office."}}
        if clip_path:
            entry["exported_video_path"] = str(clip_path)
        if file_id:
            entry["video_file_id"] = file_id
        ctrl.queue.update_job(job.job_id, result={"media": {"title": "Conan O'Brien"}, "words": [], "moments": [entry]})
        return tg, ctrl, job

    def test_clip_video_keyboard_and_caption_keyboard_stay_separate(self):
        kb = telegram_flow.build_clip_video_keyboard("j1", 0)
        self.assertEqual([b["text"] for r in kb["inline_keyboard"] for b in r], ["\U0001f5bc Thumbnail"])
        cap = telegram_flow.build_moment_keyboard("j1", 0)
        self.assertEqual([b["text"] for r in cap["inline_keyboard"] for b in r], ["\U0001f504 Regenerate caption"])

    def test_callback_sends_thumbnail_photo_and_clip_with_opening_thumbnail(self):
        with tempfile.TemporaryDirectory() as tmp:
            clip = _make_clip(Path(tmp) / "clip.mp4")
            tg, ctrl, job = self._job(tmp, clip)
            try:
                with mock.patch.object(T, "generate_hook", return_value={"hook": "Conan No Office", "highlight": "Office", "source": "groq"}):
                    ok = ctrl.handle_callback({"id": "cb", "data": f"ce:thumb:{job.job_id}:0", "message": {"chat": {"id": 42}}})
                self.assertTrue(ok)
                kinds = [k for k, _ in tg.events]
                self.assertIn("photo", kinds)
                photo = next(p for k, p in tg.events if k == "photo")
                self.assertIn("Conan No Office", photo["caption"])
                vids = [p for k, p in tg.events if k == "video"]
                self.assertEqual(len(vids), 1)
                self.assertTrue(vids[0]["path"].endswith("_clip_with_thumbnail.mp4"))
                self.assertIsNone(vids[0]["reply_markup"])
            finally:
                ctrl.shutdown(wait=False)

    def test_callback_downloads_clip_from_telegram_when_local_file_is_gone(self):
        with tempfile.TemporaryDirectory() as tmp:
            clip = _make_clip(Path(tmp) / "clip.mp4")
            tg, ctrl, job = self._job(tmp, Path(tmp) / "missing.mp4", file_id="VID123")
            tg.downloads["VID123"] = clip
            try:
                with mock.patch.object(T, "generate_hook", return_value={"hook": "Conan No Office", "highlight": "", "source": "groq"}):
                    ctrl.handle_callback({"id": "cb", "data": f"ce:thumb:{job.job_id}:0", "message": {"chat": {"id": 42}}})
                self.assertIn("photo", [k for k, _ in tg.events])
            finally:
                ctrl.shutdown(wait=False)

    def test_callback_replies_politely_when_clip_is_gone(self):
        with tempfile.TemporaryDirectory() as tmp:
            tg, ctrl, job = self._job(tmp, Path(tmp) / "missing.mp4")
            try:
                ctrl.handle_callback({"id": "cb", "data": f"ce:thumb:{job.job_id}:0", "message": {"chat": {"id": 42}}})
                msgs = [p["text"] for k, p in tg.events if k == "message"]
                self.assertTrue(any("no longer available" in m for m in msgs), msgs)
                self.assertNotIn("photo", [k for k, _ in tg.events])
            finally:
                ctrl.shutdown(wait=False)

    def test_failure_during_generation_sends_friendly_message(self):
        with tempfile.TemporaryDirectory() as tmp:
            clip = _make_clip(Path(tmp) / "clip.mp4")
            tg, ctrl, job = self._job(tmp, clip)
            try:
                with mock.patch.object(T, "make_thumbnail", side_effect=RuntimeError("boom")):
                    ctrl.handle_callback({"id": "cb", "data": f"ce:thumb:{job.job_id}:0", "message": {"chat": {"id": 42}}})
                msgs = [p["text"] for k, p in tg.events if k == "message"]
                self.assertTrue(any("couldn't be made" in m for m in msgs), msgs)
            finally:
                ctrl.shutdown(wait=False)


if __name__ == "__main__":
    unittest.main()

