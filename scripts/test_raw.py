"""Offline checks of raw mode: option parsing, gentle cuts, transcript tidy-up, and a render with nothing on screen. Run: python scripts/test_raw.py"""
import sys, os, subprocess, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pathlib import Path
from clipper import pipeline as PL, trim as TR, transcript as TS, render as R

# options: keyword in any place, with the other options, never triggered by a URL (bot strips URLs first) or by the word inside another word
o = PL.parse_options("raw"); assert o["raw"] and not o["badge"]
assert PL.parse_options("nocap clips=2")["raw"] and PL.parse_options("clips=2 speaker=Bob Smith raw")["raw"]
o = PL.parse_options("speaker=Bob Smith raw"); assert o["speaker"] == "Bob Smith", o
assert PL.parse_options("raw badge")["badge"] and not PL.parse_options("raw badge=off")["badge"]
assert not PL.parse_options("9:16 clips=3 len=short speaker=DegenLotus")["raw"] and not PL.parse_options("clips=3 speaker=Rawlings")["raw"]
base = PL.parse_options("9:16 clips=4"); assert base["n"] == 4 and base["trim"] is True and not base["raw"]   # captioned mode defaults unchanged

# cuts: words with a 1.5 s gap, a filler "um", a short natural gap
def W(t, a, b): return {"word": t, "start": a, "end": b}
words = [W("Money", 0.0, 0.4), W("is", 0.45, 0.6), W("made", 0.65, 1.0), W("here.", 1.05, 1.5),
         W("Um", 3.0, 3.35), W("And", 3.4, 3.6), W("then", 3.65, 3.9), W("it", 4.0, 4.1), W("broke.", 4.15, 4.8)]
cuts = TR.plan_cuts_raw(words, 0.0, 5.0)
gap = [c for c in cuts if c[0] < 2.0]; assert gap and abs(gap[0][0] - 1.62) < 0.01 and abs(gap[0][1] - (2.88)) < 0.2, cuts   # 120 ms of breath kept after "here."
assert any(2.9 < c[0] < 3.1 and 3.3 < c[1] < 3.4 for c in cuts), cuts                                                      # the "um"
for a, b in cuts:   # no cut touches a spoken word except the filler
    for w in words:
        if w["word"] == "Um": continue
        assert not (a < w["end"] and w["start"] < b), (a, b, w)
assert TR.plan_cuts_raw(words[:4], 0.0, 1.6) == []                      # nothing to cut in tight speech
# quiet-only: if the audio isn't measured quiet, the gap is not cut
assert not [c for c in TR.plan_cuts_raw(words, 0.0, 5.0, quiet=[]) if c[0] < 2.0]

# transcript: exact words, only spacing/punctuation/capitals fixed, paragraph at a long pause; cut words are not in it
kept = TS.kept_words(words, 0.0, 5.0, cuts)
assert [w["word"] for w in kept] == ["Money", "is", "made", "here.", "And", "then", "it", "broke."], kept
t = TS.format_transcript(kept); assert t == "Money is made here.\n\nAnd then it broke.", repr(t)
ws2 = [W("so", 0, .3), W("i", .3, .4), W("think", .4, .8), W(",", .8, .85), W("it..", .9, 1.1), W("works", 1.2, 1.6)]
assert TS.format_transcript(ws2) == "So I think, it. Works.", TS.format_transcript(ws2) or None   # spacing, 'i', capitals, double dot
assert TS.format_transcript([]) == ""
a = [W("one", 0, .3), W("two", .4, .7), W("three", 3.0, 3.3)]
assert TS.format_transcript(a) == "One two.\n\nThree.", TS.format_transcript(a)   # a 2 s+ pause starts a new paragraph even without a full stop
# fades
assert "afade=t=in:d=0.03" in R._cut_graph([(1.0, 2.0)], 5.0, False, None, 0.03) and "afade=t=in:d=0.012" in R._cut_graph([(1.0, 2.0)], 5.0, False)

# render: a tiny 16:9 and 9:16 with raw=True has no subtitles filter, no overlay, and (default) no badge; badge=True adds exactly the badge
tmp = Path(tempfile.mkdtemp())
subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=1280x720:d=2:r=15", "-f", "lavfi", "-i", "sine=f=300:d=2", "-shortest", "-pix_fmt", "yuv420p", str(tmp / "s.mp4")], check=True)
for ratio in ("16:9", "9:16"):
    out = tmp / f"o{ratio[:2]}.mp4"
    R.render_ratio(tmp / "s.mp4", "anull", [W("hello", .1, .5)], 0.0, 2.0, out, ratio, tmp, raw=True)
    g = (tmp / f"{out.stem}.filter").read_text(); assert "subtitles" not in g and "overlay" not in g, g
    assert not (tmp / f"{out.stem}.ass").exists() and not (tmp / f"{out.stem}-badge.png").exists()
    R.render_ratio(tmp / "s.mp4", "anull", [W("hello", .1, .5)], 0.0, 2.0, out, ratio, tmp, raw=True, badge=True)
    g = (tmp / f"{out.stem}.filter").read_text(); assert "subtitles" not in g and g.count("overlay") == 1, g
print("OK raw")
