"""Tests for Emotional Twitter Storyteller clip selection, editorial scoring, and default burned-in video captions."""
from __future__ import annotations

import inspect
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from clipengine import cutter, telegram_flow
from clipengine.caption_x_premium import generate_premium_x_caption
from clipengine.cutter import ClipArtifact, compute_safe_boundaries, cut_clip, render_final_export
from clipengine.moments import (
    CLIP_MAX_MOMENT_S,
    Moment,
    _build_detection_prompts,
    detect_moments,
)
from clipengine.ranking import filter_qualifying_moments, score_moment_editorial
from clipengine.subtitles import build_clip_words, fallback_cues_from_transcript, generate_ass
from clipengine.telegram_flow import build_moment_keyboard
from clipengine.transcribe import Segment, TranscriptResult, WordToken


EMOTIONAL_STORY_TX = (
    "Robin Williams walked into Christopher Reeve's hospital room in a blue scrub hat speaking in a Russian accent. "
    "Days after the fall left Christopher paralyzed from the neck down, he lay frozen with the darkest thoughts. "
    "Robin burst through the door pretending to be his proctologist, and for the first time since the accident Christopher laughed. "
    "That quiet kindness saved his spirit and helped him believe he was going to be okay."
)

GENERIC_ADVICE_TX = (
    "If you want to build wealth, you have to wake up at 5am every morning and work harder than everyone else. "
    "Consistency is key and mindset is everything, so here are three tips to level up your morning routine. "
    "Believe in yourself, never give up, and take action today because success takes time."
)

DRY_NEWS_TX = (
    "According to a new report released this quarter, market analysts say the quarterly earnings report met consensus expectations. "
    "In other news, in this episode we cover routine macroeconomic tables and to summarize the data, growth was flat. "
    "Check the link in the description and like and subscribe to the channel, brought to you by our sponsor."
)


def _make_transcript_from_blocks(blocks: list[tuple[str, str]], word_step: float = 0.55) -> TranscriptResult:
    words: list[WordToken] = []
    segments: list[Segment] = []
    t = 1.0
    wid = 0
    for sid, (speaker, text) in enumerate(blocks):
        toks = [w for w in text.split() if w]
        seg_start_id = wid
        seg_start_t = t
        for tok in toks:
            words.append(WordToken(id=wid, word=tok, start=round(t, 3), end=round(t + word_step * 0.85, 3), speaker=speaker))
            t += word_step
            wid += 1
        segments.append(
            Segment(
                id=sid,
                start=round(seg_start_t, 3),
                end=round(words[-1].end, 3),
                text=text,
                speaker=speaker,
                word_start_id=seg_start_id,
                word_end_id=wid - 1,
            )
        )
        t += 1.0
    return TranscriptResult(
        words=words,
        segments=segments,
        engine="test",
        language="en",
        full_text=" ".join(b[1] for b in blocks),
    )


class TestStorytellerClipSelection(unittest.TestCase):
    def test_detection_prompt_targets_emotional_storyteller_and_rejects_generic_advice(self):
        tr = _make_transcript_from_blocks([("Will Reeve", EMOTIONAL_STORY_TX)])
        sys_p, _ = _build_detection_prompts(tr.segments, title="Reeve Documentary", channel="Podcast")
        low = sys_p.lower()
        self.assertIn("emotional twitter storyteller", low)
        self.assertIn("hidden grief", low)
        self.assertIn("loyalty", low)
        self.assertIn("sacrifice", low)
        self.assertIn("quiet kindness", low)
        self.assertIn("generic self-help", low)
        self.assertIn("dry news summaries", low)
        # Preserve existing viral trigger & length requirements
        self.assertIn("X-native viral triggers", sys_p)
        self.assertIn("25 to 58 seconds", sys_p)
        self.assertIn("Clean punchline/payoff ending", sys_p)

    def test_editorial_scorer_ranks_emotional_story_above_80_and_penalizes_generic_and_dry(self):
        emo = score_moment_editorial(
            EMOTIONAL_STORY_TX,
            EMOTIONAL_STORY_TX.split(".")[0],
            standalone_score=9.0,
            hook_score=9.0,
            shareability_score=9.0,
            matched_criteria=["Emotional moments", "Personal stories"],
        )
        advice = score_moment_editorial(
            GENERIC_ADVICE_TX,
            GENERIC_ADVICE_TX.split(".")[0],
            standalone_score=8.5,
            hook_score=8.5,
            shareability_score=8.5,
            matched_criteria=["Business lessons"],
        )
        dry = score_moment_editorial(
            DRY_NEWS_TX,
            DRY_NEWS_TX.split(".")[0],
            standalone_score=8.5,
            hook_score=8.5,
            shareability_score=8.5,
            matched_criteria=["Financial insights"],
        )

        self.assertGreaterEqual(emo.editorial_score, 85.0)
        self.assertLess(advice.editorial_score, 80.0)
        self.assertLess(dry.editorial_score, 80.0)
        self.assertGreater(emo.editorial_score, advice.editorial_score + 15.0)
        self.assertIn("generic_advice_or_cliche", {p.name for p in advice.penalties_applied})
        self.assertIn("flat_dry_summary", {p.name for p in dry.penalties_applied})

    def test_heuristic_fallback_prefers_emotional_story_over_generic_advice(self):
        def always_429(sys_p: str, usr_p: str):
            raise RuntimeError("429 rate limited")

        tr = _make_transcript_from_blocks([
            ("Host", GENERIC_ADVICE_TX),
            ("Will Reeve", EMOTIONAL_STORY_TX),
            ("Host", DRY_NEWS_TX),
        ], word_step=0.6)

        moments = detect_moments(tr, title="Reeve Interview", channel="Pod", llm_caller=always_429)
        self.assertTrue(moments, "Fallback should detect the emotional story moment")
        qual, dropped = filter_qualifying_moments(moments, threshold=80.0)
        self.assertTrue(qual, f"Emotional story should pass 80/100 bar, got {[m.editorial_score for m in moments]}")
        top = qual[0]
        self.assertIn("Robin Williams", top.verbatim_transcript)
        self.assertIn("emotional human story", top.why_interesting)
        for q in qual:
            self.assertNotIn("wake up at 5am", q.verbatim_transcript.lower())
            self.assertNotIn("according to a new report", q.verbatim_transcript.lower())

    def test_e2e_multi_segment_smoke_picks_story_and_builds_storyteller_caption_and_single_button(self):
        tr = _make_transcript_from_blocks([
            ("Host", GENERIC_ADVICE_TX),
            ("Will Reeve", EMOTIONAL_STORY_TX),
            ("Host", DRY_NEWS_TX),
        ], word_step=0.6)

        # Simulate an LLM returning both the generic advice and the emotional story
        def fake_llm(sys_p: str, usr_p: str):
            return {
                "moments": [
                    {
                        "segment_start_id": 0,
                        "segment_end_id": 0,
                        "speaker": "Host",
                        "matched_criteria": ["Business lessons"],
                        "why_interesting": "General morning routine advice",
                        "standalone_score": 8.4,
                        "hook_score": 8.3,
                        "shareability_score": 8.2,
                    },
                    {
                        "segment_start_id": 1,
                        "segment_end_id": 1,
                        "speaker": "Will Reeve",
                        "matched_criteria": ["Emotional moments", "Personal stories"],
                        "why_interesting": "Robin Williams made paralyzed Christopher Reeve laugh in the hospital",
                        "standalone_score": 9.2,
                        "hook_score": 9.3,
                        "shareability_score": 9.1,
                    },
                ]
            }

        moments = detect_moments(tr, title="Super/Man", channel="Podcast", llm_caller=fake_llm)
        qual, dropped = filter_qualifying_moments(moments, threshold=80.0)
        self.assertEqual(len(qual), 1, f"Only emotional story should pass 80/100; got {[(m.speaker, m.editorial_score) for m in moments]}")
        top = qual[0]
        self.assertGreaterEqual(top.editorial_score, 85.0)
        self.assertIn("Robin Williams", top.verbatim_transcript)
        self.assertLess(dropped[0].editorial_score, 80.0)

        cap = generate_premium_x_caption(top, use_llm=False)
        self.assertTrue(cap.qc.passed, f"Storyteller caption QC failed: {cap.qc.issues}")
        self.assertTrue(cap.sub_hook)

        kb = build_moment_keyboard("job123", 0)
        buttons = [b for row in kb["inline_keyboard"] for b in row]
        self.assertEqual(len(buttons), 1)
        self.assertIn("Regenerate caption", buttons[0]["text"])


class TestBurnedInVideoCaptionsDefault(unittest.TestCase):
    def test_cutter_and_telegram_flow_default_to_burned_in_captions(self):
        sig_cut = inspect.signature(cut_clip)
        sig_final = inspect.signature(render_final_export)
        self.assertIs(sig_cut.parameters["burn_subtitles"].default, True)
        self.assertIs(sig_final.parameters["burn_subtitles"].default, True)

        tf_src = inspect.getsource(telegram_flow)
        self.assertIn('"subtitles_enabled": True', tf_src)
        self.assertIn("render_final_export(info.source_path, m_i, out_f, all_words=tx.words, burn_subtitles=True)", tf_src)

    def test_subtitle_timing_alignment_and_16_9_vs_9_16_ass_styling(self):
        words = [
            WordToken(id=0, word="Okay.", start=0.0, end=0.80, speaker="Host"),
            WordToken(id=1, word="Robin", start=1.00, end=1.35, speaker="Will"),
            WordToken(id=2, word="Williams", start=1.38, end=1.80, speaker="Will"),
            WordToken(id=3, word="laughed.", start=1.85, end=2.40, speaker="Will"),
            WordToken(id=4, word="Interesting.", start=2.80, end=3.20, speaker="Host"),
        ]
        m = Moment(
            start_ts="00:00:01", end_ts="00:00:02", start_s=1.00, end_s=2.40, duration_s=1.40,
            verbatim_transcript="Robin Williams laughed.", speaker="Will",
            opening_sentence="Robin Williams laughed.", why_interesting="Story",
            standalone_score=9.0, hook_score=9.0, shareability_score=9.0,
            overall_ranking=1, composite_score=9.0, editorial_score=90.0,
            word_start_id=1, word_end_id=3, segment_start_id=0, segment_end_id=0,
        )
        clip_start, clip_end = compute_safe_boundaries(m, words, media_duration=5.0)
        # Leading audio pad >= 0.12s means clip_start <= 0.88s
        self.assertLessEqual(clip_start, 0.88)
        self.assertGreater(clip_start, 0.80)

        cw = build_clip_words(words, clip_start, clip_end, word_start_id=1, word_end_id=3)
        self.assertEqual([w.word for w in cw], ["Robin", "Williams", "laughed."])
        # First subtitle word is aligned to the leading pad offset (1.00 - clip_start)
        self.assertAlmostEqual(cw[0].start, round(1.00 - clip_start, 3), places=3)

        ass_16_9 = generate_ass(cw, video_width=1920, video_height=1080)
        ass_9_16 = generate_ass(cw, video_width=1080, video_height=1920)
        # Crisp BorderStyle=1 outline+shadow, safe margins on both aspect ratios
        self.assertIn(",1,2.3,1.2,2,115,115,76,1", ass_16_9)
        self.assertIn(",1,2.3,1.3,2,86,86,288,1", ass_9_16)

        fb = fallback_cues_from_transcript("Robin Williams walked into the hospital room.", 3.0)
        self.assertTrue(fb)
        self.assertGreaterEqual(fb[-1].end, 2.5)

    def test_real_ffmpeg_render_burns_visible_captions_into_video_frame(self):
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            src = tdir / "src.mp4"
            # Generate a 4-second solid dark-blue 1280x720 video with silent audio
            subprocess.run(
                [
                    "ffmpeg", "-y",
                    "-f", "lavfi", "-i", "color=c=#16243a:s=1280x720:r=24:d=4",
                    "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo",
                    "-t", "4", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", str(src),
                ],
                check=True, capture_output=True, text=True,
            )
            words = [
                WordToken(id=0, word="Robin", start=0.5, end=1.0, speaker="Will"),
                WordToken(id=1, word="Williams", start=1.0, end=1.6, speaker="Will"),
                WordToken(id=2, word="made", start=1.6, end=2.0, speaker="Will"),
                WordToken(id=3, word="him", start=2.0, end=2.4, speaker="Will"),
                WordToken(id=4, word="laugh.", start=2.4, end=3.2, speaker="Will"),
            ]
            m = Moment(
                start_ts="00:00:00", end_ts="00:00:03", start_s=0.5, end_s=3.2, duration_s=2.7,
                verbatim_transcript="Robin Williams made him laugh.", speaker="Will",
                opening_sentence="Robin Williams made him laugh.", why_interesting="Emotional story",
                standalone_score=9.2, hook_score=9.2, shareability_score=9.0,
                overall_ranking=1, composite_score=9.1, editorial_score=91.0,
                word_start_id=0, word_end_id=4, segment_start_id=0, segment_end_id=0,
            )
            out_sub = tdir / "clip_sub.mp4"
            out_raw = tdir / "clip_raw.mp4"
            # Default call (burn_subtitles defaults to True!)
            art_sub = render_final_export(src, m, out_sub, all_words=words)
            art_raw = render_final_export(src, m, out_raw, all_words=words, burn_subtitles=False)

            self.assertTrue(art_sub.has_subtitles)
            self.assertIsNotNone(art_sub.ass_path)
            self.assertTrue(art_sub.ass_path.exists())
            self.assertIn("Robin Williams made him laugh.", art_sub.ass_path.read_text(encoding="utf-8"))
            self.assertFalse(art_raw.has_subtitles)

            # Extract a frame at t=1.2s from both videos and prove pixels changed in the caption region
            frame_sub = tdir / "frame_sub.png"
            frame_raw = tdir / "frame_raw.png"
            for vid, png in ((out_sub, frame_sub), (out_raw, frame_raw)):
                subprocess.run(
                    ["ffmpeg", "-y", "-ss", "1.2", "-i", str(vid), "-frames:v", "1", str(png)],
                    check=True, capture_output=True, text=True,
                )
            self.assertTrue(frame_sub.exists() and frame_sub.stat().st_size > 0)
            self.assertNotEqual(
                frame_sub.read_bytes(),
                frame_raw.read_bytes(),
                "Burned-in subtitle frame must visibly differ from raw uncaptioned frame",
            )


if __name__ == "__main__":
    unittest.main()
