"""Automated QC: 1920x1080 16:9 30 fps, -14 LUFS +-1, no black frames, contact sheet (+ Gemini visual check when a key is set),
every card number traceable to an OCR read (or Hakuna's confirmation)."""
import json, re, subprocess
import cv2, numpy as np
from . import ocr

def lufs(p):
    e = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(p), "-af", "ebur128", "-f", "null", "-"], capture_output=True, text=True).stderr
    m = re.findall(r"I:\s+(-?[\d.]+) LUFS", e); return float(m[-1]) if m else None

def run(out, pl, recs, work):
    j = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,r_frame_rate:format=duration", "-of", "json", str(out)]))
    s = j["streams"][0]; num, den = map(int, s["r_frame_rate"].split("/"))
    checks = {}
    checks["16:9 1920x1080"] = (s["width"], s["height"]) == (1920, 1080)
    checks["30 fps"] = abs(num / den - 30) < 0.01
    L = lufs(out); checks["-14 LUFS +-1"] = L is not None and abs(L + 14) <= 1
    cap = cv2.VideoCapture(str(out)); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); tiles, dark = [], 0
    oz = int(pl["outro_at"] * 30); idx = [i for i in np.linspace(5, n - 10, 16).astype(int) if not (oz - 3 <= i <= oz + 15)][:12]   # skip the outro crossfade
    for i in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i)); ok, f = cap.read()
        if not ok: continue
        if f.mean() < 6: dark += 1
        tiles.append(cv2.resize(f, (480, 270)))
    while len(tiles) < 12: tiles.append(np.zeros((270, 480, 3), np.uint8))
    sheet = np.vstack([np.hstack(tiles[r * 4:r * 4 + 4]) for r in range(3)]); sp = str(work / "contact.jpg"); cv2.imwrite(sp, sheet)
    checks["no black frames"] = dark == 0
    seen = {r[k]["text"] for r in recs if r.get("visible") for k in ocr.LABELS if r.get(k)}
    untraced = [k for k, v in pl["numbers_used"].items() if v["text"] not in seen and not v.get("confirmed")]
    checks["card numbers traced to OCR"] = not untraced
    vis = ocr.gemini_json("Contact sheet of a 16:9 crypto trade edit. Answer JSON {\"ok\":true|false,\"problems\":\"...\"}: ok=false only if text overlaps badly, "
                          "is cut off/unreadable, frames are black/corrupt, or the footage is not landscape.", sp)
    if vis is not None: checks["visual check (vision model)"] = bool(vis.get("ok", True))
    return {"pass": all(checks.values()), "checks": checks, "lufs": L, "duration": float(j["format"]["duration"]), "contact": sp,
            "untraced": untraced, "visual_notes": (vis or {}).get("problems", "") if vis else ("vision check unavailable (" + (ocr.GEM_ERRORS[-1] if ocr.GEM_ERRORS else "no reply") + "): contact sheet checked automatically only")}
