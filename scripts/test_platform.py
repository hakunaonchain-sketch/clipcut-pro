"""Platform-smart output: raw 16:9 for X (no captions/banner/badge/cuts) + captioned 9:16 for TikTok/Shorts, X storytelling caption, `story` mode, /help, Telegram labels.
Offline: transcription and picking are stubbed; ffmpeg renders for real. Run: python scripts/test_platform.py"""
import sys, os, subprocess, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["STORE_DIR"] = tempfile.mkdtemp(); os.environ.pop("STORE_KEY", None)
from pathlib import Path
from clipper import pro, qc as Q, captions as C, pick as P, render as R, bot, tg

# options
o = pro.parse_options("speaker=Bob story clips=2"); assert o["story"] and o["len"] == "story" and o["n"] == 2 and not o["raw"] and o["speaker"] == "Bob", o
d = pro.parse_options("clips=3"); assert not d["story"] and d["len"] is None and not d["raw"]
assert not pro.parse_options("speaker=Storyteller")["story"] and not pro.parse_options("history")["story"]
assert pro.parse_options("raw")["raw"] and not pro.parse_options("raw")["story"]
assert P.cap_for("story") == P.STORY_MAX_S > 150 and P.cap_for(None) == P.MAX_S == 58.0 and P.LENGTHS["story"] == (60.0, 150.0)

# X storytelling caption: hook first, 2-4 exact quotes with speaker labels, no bait; a cliche/question/hashtag hook is replaced
q = ['I put it all on one trade.', 'I lost 90 percent in a week.', 'My wife did not know for a month.', 'I never told anyone how close I came.', 'extra fifth']
x = C.x_story_caption("Trader Bob reveals he lost 90% of his savings in a week and hid it from his wife.", "Bob", q)
parts = x.split("\n\n"); assert parts[0].startswith("Trader Bob") and len(parts) == 5 and all(p.startswith('Bob: "') and p.endswith('"') for p in parts[1:]), x
assert 'Bob: "extra fifth"' not in x and 'Bob: "I put it all on one trade."' in x
for bad in ("This shocking secret will change your trading!", "Why did he lose it all?", "Follow for more #trading"):
    assert C.x_story_caption(bad, "Bob", q[:2]).startswith("Bob, in their own words:"), bad
assert "wait for it" not in C.x_story_caption("Bob lost everything. Wait for it.", "Bob", q[:2]).lower()

# QC: story clips are scored on a 60-150 s target, natural pauses are not penalised, >155 s still rejected
W = Q.load_weights(); c = {"parts": {"hook": 80, "payoff": 80, "standalone": 80, "finance": 80}, "llm": {}, "host_question": None}
txt = "Buffett lost $10 billion in a week. He never sold. Here is why he held on."
s1 = Q.score(c, "Buffett lost $10 billion in a week.", 80, txt, 90, 3, 2, False, W, story=True); assert s1["parts"]["length"] == W["criteria"]["length"] and s1["parts"]["dead_space"] == W["criteria"]["dead_space"] and not s1["rejects"], s1
assert "longer than 60 s" in " ".join(Q.score(c, "Buffett lost $10 billion in a week.", 80, txt, 90, 0, 0, False, W)["rejects"])
assert any("155" in r for r in Q.score(c, "Buffett lost $10 billion in a week.", 80, txt, 170, 0, 0, False, W, story=True)["rejects"])

# _pick_quotes: 2-4 verbatim lines; finance-focused story lens in the moment prompt
L = [{"text": f"This is sentence number {i} of the story, in full."} for i in range(8)]
qs = P._pick_quotes(L, {"a": 0, "b": 7, "quote_lines": []}); assert 2 <= len(qs) <= 4 and all(t in [l["text"] for l in L] for t in qs), qs
assert len(P._pick_quotes(L, {"a": 0, "b": 7, "quote_lines": [1, 2, 3, 4, 5]})) == 4 and len(P._pick_quotes(L, {"a": 0, "b": 7, "quote_lines": [2]})) >= 2
assert "ALWAYS FINANCE" in P.PROMPT and "confessions" in P.PROMPT and "vague question openers" in P.PROMPT and "COMPLETE ARC" in P.PROMPT and "celebrity gossip" in P.PROMPT

# /help explains the dual output and story
h = bot.HELP; assert "FOR X: 16:9 RAW" in h and "FOR TIKTOK / SHORTS: 9:16 captioned" in h and "story" in h and "60-150 s" in h

# end to end with stubbed transcription/picking: default = 9:16 captioned + 16:9 raw; story = 16:9 raw only
tmp = Path(tempfile.mkdtemp())
subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=1280x720:d=40:r=15", "-f", "lavfi", "-i", "sine=f=300:d=40,volume=enable='between(t,5,6.4)+between(t,21.5,22.9)':volume=0", "-shortest", "-pix_fmt", "yuv420p", str(tmp / "s.mp4")], check=True)
words = []
for i in range(70):   # 0.5 s per word, a 1.5 s pause after word 9 and 39
    t = i * 0.5 + (1.5 if i >= 10 else 0) + (1.5 if i >= 40 else 0)
    words.append({"word": f"w{i}" + ("." if i % 10 == 9 else ""), "start": t, "end": t + 0.4})
lines = [{"id": k, "start": words[k * 10]["start"], "end": words[k * 10 + 9]["end"], "text": " ".join(w["word"] for w in words[k * 10:k * 10 + 10]), "i0": k * 10, "i1": k * 10 + 9} for k in range(7)]
def cand(a, b):
    return {"t0": words[a * 10]["start"], "t1": words[b * 10 + 9]["end"], "category": "educative", "hook": "Bob lost $10 billion and kept going.", "quotes": [lines[a]["text"], lines[b]["text"]],
            "clip_text": " ".join(l["text"] for l in lines[a:b + 1]), "i0": a * 10, "i1": b * 10 + 9, "headline": "Bob lost $10 billion", "title_score": 80,
            "options": [{"text": "Bob lost $10 billion", "score": 80, "type": "stakes"}], "opening": "Bob lost $10 billion in a week.", "hook_score": 80, "total": 80,
            "parts": {"hook": 80, "payoff": 80, "standalone": 80, "finance": 80}, "llm": {}, "host_question": False, "topic": "crash", "open_span": None, "open_text": None, "tangents": []}
pro.T.transcribe = lambda src, work: (words, "stub"); pro.T.make_lines = lambda w: lines
real_score = Q.score
pro.Q.score = lambda *a, **k: {**real_score(*a, **k), "verdict": "PUBLISH", "rejects": [], "total": 88}
filters = {}; real_render = R.render_ratio
def spy(tmpcut, ln, aw, t0, t1, out, ratio, workdir, **kw):
    info = real_render(tmpcut, ln, aw, t0, t1, out, ratio, workdir, **kw)
    filters[Path(out).name] = ((Path(workdir) / f"{Path(out).stem}.filter").read_text(), kw.get("raw"), kw.get("badge")); return info
pro.R.render_ratio = spy
def run(opts_text, n_lines):
    pro.P.pick = lambda *a, **k: ([cand(0, n_lines)], "stub")
    out = tmp / ("o-" + str(len(filters))); got = []
    res, rej = pro.run(tmp / "s.mp4", pro.parse_options(opts_text), out, lambda kind, **kw: got.append((kind, kw)) if kind == "clip" else None, {"clips": []}, "t")
    return res, got

filters.clear(); res, got = run("clips=1", 3)
r = res[0]; names = sorted(filters); assert set(r["paths"]) == {"9:16", "16:9"} and r["x_raw"], r["paths"]
xf = [n for n in names if "X-16x9-raw" in n][0]; tf = [n for n in names if "TikTok-9x16" in n][0]
g, raw, badge = filters[xf]; assert raw and not badge and "subtitles" not in g and "overlay" not in g, g                 # X: nothing on screen
g9, raw9, badge9 = filters[tf]; assert not raw9 and "subtitles" in g9 and "overlay" in g9, g9                              # TikTok: captions + hook band/badge
assert abs(r["x_duration_s"] - (r["source_len_s"])) < 0.6, (r["x_duration_s"], r["source_len_s"])                        # X = the whole source window, pauses kept
assert r["duration_s"] < r["x_duration_s"] - 1.0, (r["duration_s"], r["x_duration_s"])                                  # 9:16 trimmed the 1.5 s pause; X did not
assert r["x_caption"].startswith("Bob lost $10 billion and kept going.") and r["x_caption"].count('Speaker: "') == 2 and "Speaker" in r["x_caption"]
assert r["x_duration_s"] < 60

# Telegram labels + caption order
calls = []
tg.send_video = lambda chat, path, cap, *a: calls.append(("video", Path(path).name, cap)) or {"ok": True}
tg.send_message = lambda chat, text: calls.append(("msg", text)); tg.send_document = lambda chat, path, cap: calls.append(("doc", cap)) or {"ok": True}
bot.send_clip(1, got[0][1], W)
v = [c for c in calls if c[0] == "video"]; assert "FOR TIKTOK / SHORTS" in v[0][2] and "9:16 captioned" in v[0][2] and "FOR X" in v[1][2] and "RAW, no captions" in v[1][2], v
msgs = [c[1] for c in calls if c[0] == "msg"]; assert msgs[0].split("\n")[0].endswith("X caption (post with the 16:9 file):") and any("TikTok / Shorts caption + hashtags (post with the 9:16 file)" in m for m in msgs), msgs

# story mode: one raw 16:9 file, no 9:16, no cuts, no teaser, no srt
filters.clear(); res, got = run("story clips=1", 6)
r = res[0]; assert set(r["paths"]) == {"16:9"} and r["story"] and r["mode"] == "story" and r["srt"] is None and not r["teaser"] and r["removed_s"] == 0, r
g, raw, badge = list(filters.values())[0]; assert len(filters) == 1 and raw and not badge and "subtitles" not in g and "overlay" not in g
assert abs(r["x_duration_s"] - r["source_len_s"]) < 0.6
calls.clear(); bot.send_clip(1, r, W); assert [c[0] for c in calls].count("video") == 1 and "FOR X" in calls[0][2] and "STORY" in calls[0][2], calls
assert "STORY clip for X only" in pro.message(r, W)
print("OK platform")
