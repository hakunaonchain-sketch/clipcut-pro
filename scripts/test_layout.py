"""Offline checks for the caption placement (no on-screen title any more), two-speaker detection and bar detection. Run: python scripts/test_layout.py"""
import sys, tempfile, random
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from clipper import render as R, track

tmp = Path(tempfile.mkdtemp())
# captions: nothing of the title is left behind: no title card module, caption slot inside the safe box, clear of the badge (y 300-352), under the chin when it fits
import importlib.util
assert importlib.util.find_spec("clipper.titlecard") is not None   # ClipCut Pro brings back the headline card (top band layout)
for face in ((430, 270), (300, 200), None):
    cy = R.cap_slot_band(face, 1080, R.BAND); assert R.BAND + 90 <= cy - R._cap_h(R.LAYOUTS["9:16"]) / 2 and cy + R._cap_h(R.LAYOUTS["9:16"]) / 2 <= R.SAFE9["y1"] + 1, (face, cy)
L = R.LAYOUTS["9:16"]; C = R._cap_h(L)
for face in ((430, 270), (380, 200), (500, 330), (330, 160), (900, 300), (1100, 300), (200, 150), None):
    cy = R.cap_slot_9x16(face, 1080)
    assert 420 <= cy - C / 2 and cy + C / 2 <= R.SAFE9["y1"] + 1, (face, cy)
    if face and cy - C / 2 > 420 and cy + C / 2 < R.SAFE9["y1"] - 1:   # not clamped: the caption box starts below the chin, or ends above the head
        k = 1920 / 1080; chin, top = (face[0] + 0.58 * face[1]) * k, (face[0] - 0.62 * face[1]) * k
        assert cy - C / 2 >= chin + 35 or cy + C / 2 <= top - 25, (face, cy, chin, top)
assert R.LAYOUTS["16:9"].cap_y == 855   # wide captions sit in the lower third, unchanged

# two-speaker detection on synthetic face tracks (source px, 1920x1080)
def faces(n, left=True, right=True, act_l=1.0, act_r=1.0):
    out = []
    for i in range(n):
        fs = []
        if left: fs.append((560 + random.uniform(-6, 6), 430, 170, act_l if (i // 20) % 2 == 0 else 0.1))
        if right: fs.append((1360 + random.uniform(-6, 6), 440, 175, act_r if (i // 20) % 2 == 1 else 0.1))
        out.append(fs)
    return out
an = {"ok": True, "faces": faces(80)}
sp = track.detect_split(an, 1920, 1080)
assert sp and sp["A"]["cy"] > 0 and sp["A"]["xs"][5] < sp["B"]["xs"][5] and sp["cw"] <= 1920, sp
assert track.detect_split({"ok": True, "faces": faces(80, right=False)}, 1920, 1080) is None                      # one person
alt = [faces(1, right=False)[0] if (i // 10) % 2 == 0 else faces(1, left=False)[0] for i in range(80)]
assert track.detect_split({"ok": True, "faces": alt}, 1920, 1080) is None                                            # alternating shots: never together
assert track.detect_split({"ok": True, "faces": faces(80, act_r=0.0)}, 1920, 1080) is None   # listener who barely speaks
silent = [[(a, b, c, 1.0 if i % 2 else 0.0) if k == 0 else (a, b, c, 0.0) for k, (a, b, c, d) in enumerate(fs)] for i, fs in enumerate(faces(80))]
assert track.detect_split({"ok": True, "faces": silent}, 1920, 1080) is None                                         # second person never speaks
near = [[(900, 430, 170, 1.0), (1000, 430, 170, 1.0)] for _ in range(80)]
assert track.detect_split({"ok": True, "faces": near}, 1920, 1080) is None                                           # too close together to give each a panel
# baked-in bars are cropped away, a dark textured studio backdrop is not
import subprocess
def mk(path, vf, src="testsrc2=s=1280x720:d=6:r=15"):
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", src, "-vf", vf, "-pix_fmt", "yuv420p", str(path)], check=True)
mk(tmp / "bars.mp4", "scale=1280:648,pad=1280:720:0:36:black")
assert R.detect_content(tmp / "bars.mp4", 0, 6) == "1280:648:0:36", R.detect_content(tmp / "bars.mp4", 0, 6)
mk(tmp / "pill.mp4", "scale=540:720,pad=1280:720:370:0:0x14161b")
assert R.detect_content(tmp / "pill.mp4", 0, 6) == "540:720:370:0", R.detect_content(tmp / "pill.mp4", 0, 6)
mk(tmp / "dark.mp4", "format=gray,geq=lum='random(1)*30':cb=128:cr=128", "color=c=black:s=1280x720:d=6:r=15")
assert R.detect_content(tmp / "dark.mp4", 0, 6) is None
mk(tmp / "full.mp4", "null")
assert R.detect_content(tmp / "full.mp4", 0, 6) is None
print("OK layout")
