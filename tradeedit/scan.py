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

_SEGS = None
_GEOMS = []

def _match(f):
    for G in _GEOMS:
        x0, y0, x1, y1 = G["lab"]; g = cv2.cvtColor(f[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        if g.shape == G["tmpl"].shape and cv2.matchTemplate(g, G["tmpl"], cv2.TM_CCOEFF_NORMED).max() > 0.6: return G
    return None
BIG = re.compile(r"\d{4,}")

def _read(f, P, t):
    raw = ocr.read_frame(f, P); rec = {"t": t, "visible": True, "box": P["val"], "lab": P["lab"]}
    for k in ocr.LABELS: rec[k] = ocr.vote(raw[k], k, raw.get("pnl_color", 0) if k == "pnl" else 0) if k in raw else None
    return rec

def sanity(recs):
    """Decimal check: Axiom shows 4 significant digits and writes thousands with a comma ($1,348). A read with 4+ digits in a row and no
    comma (e.g. $2178 for $217.8) lost its decimal point, so the whole frame is not trusted."""
    for r in recs:
        if not r.get("consistent"): continue
        for k in ocr.LABELS:
            v = r.get(k)
            if v and BIG.search(v["text"].split("(")[0]): r["consistent"] = False; r["bad_decimal"] = v["text"]; break
    return recs

def _seg_frames(seg_url, t0, every=2.0):
    """All frames of one HLS segment, one every 'every' seconds (full segment download)."""
    b = None
    for k in range(3):
        try: b = requests.get(seg_url, timeout=90).content; break
        except requests.RequestException: pass
    if not b: return []
    fd, p = tempfile.mkstemp(suffix=".ts"); os.write(fd, b); os.close(fd)
    r = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", p, "-vf", f"fps={1 / every},scale=1920:1080", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True)
    os.unlink(p); n = len(r.stdout) // (1920 * 1080 * 3)
    return [(t0 + i * every, np.frombuffer(r.stdout[i * 1920 * 1080 * 3:(i + 1) * 1920 * 1080 * 3], np.uint8).reshape(1080, 1920, 3).copy()) for i in range(n)]

def dense(a, b, every=2.0, max_span=90):
    """Re-read the panel every ~2 s between two coarse frames a < b (the last flat and the first open one)."""
    if not _SEGS: return []
    a = max(a, b - max_span); picks = [(t, u) for t, u in _SEGS if a - 10 < t <= b]
    frames = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        for fl in ex.map(lambda s: _seg_frames(s[1], s[0], every), picks): frames += fl
    frames = [x for x in frames if a <= x[0] <= b]
    def job(x):
        t, f = x; P = _match(f)
        return _read(f, P, t) if P else {"t": t, "visible": False}
    with ThreadPoolExecutor(max_workers=max(4, (os.cpu_count() or 4) * 2)) as ex: recs = list(ex.map(job, frames))
    return sanity(ocr.fix_dots(sorted(recs, key=lambda r: r["t"])))

def scan_vod(url, every_s=20, log=print):
    segs = playlist(url)
    if not segs: return None
    step = max(1, int(round(every_s / max(1e-6, (segs[1][0] - segs[0][0]) if len(segs) > 1 else 10))))
    picks = segs[::step]
    log(f"Scanning {segs[-1][0] / 60:.0f} min of video: {len(picks)} frames, one every {every_s} s")
    geoms = _GEOMS; geoms.clear()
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
        return _read(f, P, t)
    with ThreadPoolExecutor(max_workers=max(4, (os.cpu_count() or 4) * 2)) as ex: recs = list(ex.map(job, picks))
    recs = sanity(ocr.fix_dots(recs))
    global _SEGS; _SEGS = segs
    log(f"Panel readable on {sum(1 for r in recs if r.get('consistent'))}/{len(recs)} frames")
    return recs, segs[-1][0]

IN_MAX = float(os.environ.get("IN_MAX_PCT", "12")) / 100

def _val(txt):
    m = re.match(r"^([+-]?)\x24?([\d,]*\.?\d+)", ocr.norm(txt) if not txt.strip().startswith("-") else txt.replace(" ", ""))
    if not m: return 0.0
    return float(m.group(2).replace(",", "")) * (-1 if m.group(1) == "-" else 1)

def find_trades(recs, total, lead=6.0, tail=18.0, max_span=1800, refine=True, log=print):
    """IN = first readable frame with an open position (Bought > 0, Sold $0) right after a flat frame (Bought $0, or the previous trade
    closed: Sold > 0 and Holding $0), with PnL still within +-30% (so the buy really happened since the last frame).
    OUT = first later frame of that same position (Bought within 10%) with Sold > 0. Bought moves with the SOL price, so text changes are not buys."""
    good = [r for r in recs if r.get("consistent")]
    def flat(r): return r["bought"]["value"] == 0 or (r["sold"]["value"] > 0 and r["holding"]["value"] == 0)
    trades, cur, prev = [], None, None
    for r in good:
        b, s = r["bought"], r["sold"]
        if cur and not cur.get("out") and (flat(r) and s["value"] == 0 or abs(b["value"] - cur["b0"]) > 0.1 * cur["b0"]):
            cur["partial"] = "position changed before a sell was seen"; trades.append(cur); cur = None
        if cur is None and not flat(r) and s["value"] == 0:
            if prev is not None and flat(prev):
                cur = {"bought": b["text"], "b0": b["value"], "in_t": r["t"], "in_prev": prev["t"], "in_pnl": r["pnl"]["text"], "in_how": "20 s scan"}
                if refine:
                    try:
                        d = [x for x in dense(prev["t"], r["t"]) if x.get("consistent")]
                        opn = [x for x in d if not flat(x) and x["sold"]["value"] == 0 and abs(x["bought"]["value"] - b["value"]) <= 0.1 * b["value"]]
                        if opn:
                            o = opn[0]; fl = [x for x in d if flat(x) and x["t"] < o["t"]]
                            cur.update(in_t=o["t"], in_pnl=o["pnl"]["text"], bought=o["bought"]["text"], in_how="2 s re-scan")
                            if fl: cur["in_prev"] = fl[-1]["t"]; cur["in_gap_s"] = o["t"] - fl[-1]["t"]
                    except Exception as e: log(f"dense re-scan failed at {r['t']}: {e}")
                pct = abs(_val(cur["in_pnl"])) / max(1e-6, b["value"])
                # The buy is pinned when a flat frame sits <= 4 s before the first open one (memecoins can be +40% by the time the buy
                # confirms, checked by eye at VOD 2114->2116 s: "Transaction Confirmed", balance 600.1 -> 596.5). Otherwise PnL must be near 0.
                if pct > IN_MAX and not cur.get("in_gap_s", 99) <= 4.1: cur["partial"] = f"already {cur['in_pnl']} at the first frame the position shows (buy itself not on screen)"
        elif cur is not None and not cur.get("out") and s["value"] > 0:
            cur.update(out=True, out_t=r["t"], out_prev=prev["t"], sold=s["text"], pnl=r["pnl"]["text"], pnl_value=r["pnl"]["value"], holding=r["holding"]["text"])
            trades.append(cur); cur = None
        prev = r
    if cur: cur["partial"] = "no sell seen"; trades.append(cur)
    full, partial = [], []
    for t in trades:
        if t.get("partial") or "out_t" not in t: partial.append(t); continue
        t["start"] = max(0.0, t["in_prev"] - lead); t["end"] = min(total, t["out_t"] + tail)
        if t["end"] - t["start"] > max_span: t["partial"] = f"buy-to-sell span over {max_span // 60} min"; partial.append(t); continue
        full.append(t)
    return full, partial
