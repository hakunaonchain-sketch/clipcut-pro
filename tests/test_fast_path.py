
"""Fast path ported from the original ClipCut (telegram-clipper): parallel chunk transcription,
parallel moment detection, parallel per-moment captions, veryfast final exports."""
import os
import subprocess
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from clipengine import cutter, moments as MO, transcribe as TR
from clipengine.ingest import AudioChunk
from clipengine.transcribe import TranscriptResult, WordToken, build_segments_from_words


def _words(n, offset=0.0):
    out = []
    for i in range(n):
        out.append({"word": f"w{i}" + ("." if i % 8 == 7 else ""), "start": offset + i * 0.5, "end": offset + i * 0.5 + 0.4})
    return out


class ParallelTranscriptionTests(unittest.TestCase):
    def test_chunks_run_in_parallel_and_keep_order(self):
        chunks = [AudioChunk(path=Path(f"c{i}.mp3"), offset_s=i * 100.0, duration_s=100.0, index=i) for i in range(4)]
        active = {"now": 0, "max": 0}
        lock = threading.Lock()
        models_used = []

        def fake_groq(chunk, api_key, model="whisper-large-v3", language=None, tries=3):
            with lock:
                active["now"] += 1
                active["max"] = max(active["max"], active["now"])
                models_used.append(model)
            time.sleep(0.4)
            with lock:
                active["now"] -= 1
            return [{"word": f"chunk{chunk.index}", "start": chunk.offset_s + 1, "end": chunk.offset_s + 1.5}], "en"

        with mock.patch.dict(os.environ, {"GROQ_API_KEY": "k", "TRANSCRIBE_WORKERS": "4"}), \
             mock.patch.object(TR, "extract_audio", return_value=Path("a.mp3")), \
             mock.patch.object(TR, "chunk_audio_silence_aware", return_value=chunks), \
             mock.patch.object(TR, "_groq_transcribe_chunk", side_effect=fake_groq):
            t = time.time()
            tx = TR.transcribe_media("x.mp4", "/tmp/clipcut_fast_tx_test")
            dt = time.time() - t
        self.assertGreaterEqual(active["max"], 2, "chunks should be transcribed concurrently")
        self.assertLess(dt, 1.2, f"4 x 0.4s chunks should overlap, took {dt:.2f}s")
        self.assertEqual([w.word for w in tx.words], ["chunk0", "chunk1", "chunk2", "chunk3"])
        self.assertEqual([w.start for w in tx.words], sorted(w.start for w in tx.words))
        self.assertIn("whisper-large-v3-turbo", models_used)

    def test_groq_refusal_falls_back_to_gemini_before_local(self):
        chunk = AudioChunk(path=Path("c0.mp3"), offset_s=0.0, duration_s=10.0, index=0)
        with mock.patch.dict(os.environ, {"GROQ_API_KEY": "k"}), \
             mock.patch.object(TR, "extract_audio", return_value=Path("a.mp3")), \
             mock.patch.object(TR, "chunk_audio_silence_aware", return_value=[chunk]), \
             mock.patch.object(TR, "_groq_transcribe_chunk", side_effect=RuntimeError("429")), \
             mock.patch.object(TR, "_gemini_transcribe_chunk", return_value=(_words(12), "en")) as gem, \
             mock.patch.object(TR, "_local_transcribe_chunk", side_effect=AssertionError("local CPU whisper should not run")):
            tx = TR.transcribe_media("x.mp4", "/tmp/clipcut_fast_tx_test2")
        gem.assert_called_once()
        self.assertEqual(tx.engine, "gemini-audio")
        self.assertEqual(len(tx.words), 12)


def _transcript(n_segments=120):
    words = []
    for i in range(n_segments * 10):
        words.append(WordToken(id=i, word=f"word{i}" + ("." if i % 10 == 9 else ""), start=i * 0.4, end=i * 0.4 + 0.35))
    segs = build_segments_from_words(words)
    return TranscriptResult(words=words, segments=segs, engine="test", language="en",
                            full_text=" ".join(w.word for w in words))


class ParallelMomentTests(unittest.TestCase):
    def test_detection_chunks_run_in_parallel(self):
        tx = _transcript(400)
        active = {"now": 0, "max": 0}
        lock = threading.Lock()
        calls = {"n": 0}

        def caller(sys_p, usr_p):
            with lock:
                active["now"] += 1
                active["max"] = max(active["max"], active["now"])
                calls["n"] += 1
            time.sleep(0.3)
            with lock:
                active["now"] -= 1
            return {"moments": []}

        with mock.patch.dict(os.environ, {"MOMENT_WORKERS": "4"}):
            t = time.time()
            MO.detect_moments(tx, llm_caller=caller)
            dt = time.time() - t
        self.assertGreater(calls["n"], 1)
        self.assertGreaterEqual(active["max"], 2)
        self.assertLess(dt, 0.3 * calls["n"], "parallel detection should beat sequential time")


class ExportPresetTests(unittest.TestCase):
    def test_final_export_uses_veryfast_like_clipcut(self):
        import inspect
        src = inspect.getsource(cutter.cut_clip)
        self.assertIn('"veryfast"', src)
        self.assertNotIn('else "medium"', src)


if __name__ == "__main__":
    unittest.main()
