"""Burned-in caption sizing: compact, resolution-consistent, PlayRes locked to the real frame."""
from __future__ import annotations

import re
import unittest

from clipengine.subtitles import SubtitleCue, generate_ass


def _style(ass: str) -> dict:
    play_x = int(re.search(r"PlayResX: (\d+)", ass).group(1))
    play_y = int(re.search(r"PlayResY: (\d+)", ass).group(1))
    line = next(l for l in ass.splitlines() if l.startswith("Style: Default"))
    parts = line.split(",")
    return {
        "play_x": play_x,
        "play_y": play_y,
        "font": float(parts[2]),
        "bold": parts[7],
        "border_style": parts[15],
        "outline": float(parts[16]),
        "shadow": float(parts[17]),
        "margin_v": int(parts[21]),
    }


CUES = [SubtitleCue(1, 0.2, 2.0, "Robin Williams walked into the hospital room")]


class TestCompactBurnedInCaptionSize(unittest.TestCase):
    def test_playres_matches_output_resolution(self):
        for w, h in ((1280, 720), (1920, 1080), (1080, 1920)):
            st = _style(generate_ass([], video_width=w, video_height=h, cues=CUES))
            self.assertEqual((st["play_x"], st["play_y"]), (w, h))

    def test_landscape_captions_are_compact_and_scale_with_height(self):
        s720 = _style(generate_ass([], video_width=1280, video_height=720, cues=CUES))
        s1080 = _style(generate_ass([], video_width=1920, video_height=1080, cues=CUES))
        # Previously 35px @720p and 52px @1080p (4.8% of height); now ~3.2%.
        self.assertLessEqual(s720["font"], 25)
        self.assertGreaterEqual(s720["font"], 18)
        self.assertLessEqual(s1080["font"], 38)
        self.assertGreaterEqual(s1080["font"], 28)
        self.assertAlmostEqual(s720["font"] / 720, s1080["font"] / 1080, delta=0.003)
        for st in (s720, s1080):
            self.assertEqual(st["border_style"], "1")
            self.assertLess(st["outline"], 3.0)
            self.assertGreater(st["margin_v"], 0)

    def test_portrait_captions_are_compact(self):
        st = _style(generate_ass([], video_width=1080, video_height=1920, cues=CUES))
        # Previously 52px; now ~36px.
        self.assertLessEqual(st["font"], 40)
        self.assertGreaterEqual(st["font"], 30)
        self.assertEqual(st["border_style"], "1")
        self.assertGreaterEqual(st["margin_v"], 1920 * 0.12)


if __name__ == "__main__":
    unittest.main()
