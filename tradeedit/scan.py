"""Find trades in a long VOD without downloading it: take the HLS playlist, fetch only the first ~1.2 MB of every Nth segment
(enough for its opening keyframe), OCR the position panel there, and pair each buy (IN: Bought appears or changes) with its sell
(OUT: Sold turns non-zero for the same Bought). Only trades with both an IN and an OUT are returned as complete."""
import os, re, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
import cv2, numpy as np, requests
from . import ocr

def playlist(url):
    for fmt in ("1080p", "1080p60", "bv*[height>=1080]", "best"):
        p = subprocess.run([sys.executable, "-m", "yt_dlp", "-g", "-f", fmt, url], capture_output=True, text=True)
        if p.returncode == 0 and p.stdout.strip().startswith("http"):
            u = p.stdout.strip().splitlines()[0]
            if ".m3u8" not in u: return None
            txt = requests.get(u, timeout=30).text; base = u.rsplit("/", 1)[0] + "/"; segs = []; t = 0.0; d = None
            for l in txt.splitlines():
                if l.startswith("#EXTINF"): d = float(l.split(":")[1].split(",")[0])
                elif l and not l.startswith("#"):
                    segs.append((t, l if l.startswith("http") else base + l)); t += d or 10
            return segs
    return None

def _frame(seg_url):
    for k in range(3):
        try:
            b = requests.get(seg_url, headers={"Range": "bytes=0-1300000"}, timeout=60).content; break
        except requests.RequestException: b = None
    if not b: return None
    fd, p = tempfile.mkstemp(suffix=".ts"); os.write(fd, b); os.close(fd)
    r = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", p, "-frames:v", "1", "-vf", "scale=1920:1080", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True)
    os.unlink(p)
    if len(r.stdout) != 1920 * 1080 * 3: return None
    return np.frombuffer(r.stdout, np.uint8).reshape(1080, 1920, 3).copy()

def scan_vod(url, every_s=20, log=print):
    segs = playlist(url)
    if not segs: return None
    step = max(1, int(round(every_s / max(1e-6, (segs[1][0] - segs[0][0]) if len(segs) > 1 else 10))))
    picks = segs[::step]
    log(f"Scanning {segs[-1][0] / 60:.0f} min of video: {len(picks)} frames, one every {every_s} s")
    geoms = []
    def job(ts):
        t, u = ts; f = _frame(u)
        if f is None: return {"t": t, "visible": False}
        P = None
        for G in geoms:
            x0, y0, x1, y1 = G["lab"]; g = cv2.cvtColor(f[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
            if g.shape == G["tmpl"].shape and cv2.matchTemplate(g, G["tmpl"], cv2.TM_CCOEFF_NORMED).max() > 0.6: P = G; break
        if P is None:
            P = ocr.locate(f)
            if P:
                x0, y0, x1, y1 = P["lab"]; P["tmpl"] = cv2.cvtColor(f[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
                if len(geoms) < 6: geoms.append(P)
        if not P: return {"t": t, "visible": False}
        raw = ocr.read_frame(f, P); rec = {"t": t, "visible": True, "box": P["val"], "lab": P["lab"]}
        for k in ocr.LABELS: rec[k] = ocr.vote(raw[k], k, raw.get("pnl_color", 0) if k == "pnl" else 0) if k in raw else None
        return rec
    with ThreadPoolExecutor(max_workers=max(4, (os.cpu_count() or 4) * 2)) as ex: recs = list(ex.map(job, picks))
    recs = ocr.fix_dots(recs)
    log(f"Panel readable on {sum(1 for r in recs if r.get('consistent'))}/{len(recs)} frames")
    return recs, segs[-1][0]

def find_trades(recs, total, lead=6.0, tail=18.0, max_span=1800):
    """Pair IN and OUT. IN = first consistent frame with a new non-zero Bought (the buy happened after the previous frame);
    OUT = first later frame with the same Bought and Sold > 0."""
    good = [r for r in recs if r.get("consistent")]
    trades, cur, prev = [], None, None
    for r in good:
        b, s = r["bought"], r["sold"]
        if cur is None or b["text"] != cur["bought"]:
            if cur and not cur.get("out"): cur["partial"] = "no sell seen"; trades.append(cur)
            cur = None
            if b["value"] > 0 and s["value"] == 0:
                cur = {"bought": b["text"], "in_t": r["t"], "in_prev": prev["t"] if prev else None, "in_pnl": r["pnl"]["text"]}
                if prev is None: cur["partial"] = "already in the position when the stream starts"
            elif b["value"] > 0: cur = {"bought": b["text"], "partial": "no buy seen", "out": True}
        elif s["value"] > 0 and not cur.get("out"):
            cur.update(out=True, out_t=r["t"], out_prev=prev["t"], sold=s["text"], pnl=r["pnl"]["text"], pnl_value=r["pnl"]["value"], holding=r["holding"]["text"])
            trades.append(cur)
        prev = r
    if cur and not cur.get("out"): cur["partial"] = "no sell seen"; trades.append(cur)
    full, partial = [], []
    for t in trades:
        if t.get("partial") or t.get("in_prev") is None or "out_t" not in t: partial.append(t); continue
        t["start"] = max(0.0, t["in_prev"] - lead); t["end"] = min(total, t["out_t"] + tail)
        if t["end"] - t["start"] > max_span: t["partial"] = f"buy-to-sell span over {max_span // 60} min"; partial.append(t); continue
        full.append(t)
    return full, partial
