"""Read trade numbers off the screen. Never invents: every value returned carries the source time it was read at and how many
independent reads agreed. Pipeline: locate the Bought/Sold/Holding/PnL label row with full-frame tesseract, track it with template
matching, OCR each value column with several preprocessing variants, keep a value only when reads agree, then cross-check with the
panel identity  PnL = Sold + Holding - Bought  (used only to choose between OCR'd candidates, never to compute a number)."""
import time, base64, json, os, re, subprocess, tempfile
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import cv2, numpy as np, requests

LABELS = ("bought", "sold", "holding", "pnl")
WL = "\x240123456789.,+-%()KMk"
NUM = re.compile(r"^([+-]?)\x24?(\d[\d,]*\.?\d*)([KM]?)(?:\(([+-]?\d[\d,]*\.?\d*)%\))?$")

def _tess(img, psm=7, wl=WL, tsv=False):
    fd, p = tempfile.mkstemp(suffix=".png"); os.close(fd); cv2.imwrite(p, img)
    cmd = ["tesseract", p, "-", "--psm", str(psm)] + (["-c", "tessedit_char_whitelist=" + wl] if wl else []) + (["tsv"] if tsv else [])
    out = subprocess.run(cmd, capture_output=True, text=True).stdout; os.unlink(p); return out

class Video:
    def __init__(self, path):
        self.cap = cv2.VideoCapture(str(path)); self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30
        self.n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)); self.dur = self.n / self.fps
    def at(self, t):
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, min(self.n - 1, int(round(t * self.fps))))); ok, f = self.cap.read(); return f if ok else None

def locate(frame):
    """Find the Bought/Sold/Holding/PnL label row. Returns geometry or None."""
    g = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    words = []
    for line in _tess(g, 11, None, True).splitlines()[1:]:
        p = line.split("\t")
        if len(p) == 12 and p[11].strip():
            words.append((p[11].strip(), int(p[6]) / 2, int(p[7]) / 2, int(p[8]) / 2, int(p[9]) / 2))
    best = None
    for w in words:
        if w[0].lower() != "bought": continue
        row = {"bought": w}
        for v in words:
            k = v[0].lower()
            if k in ("sold", "holding", "pnl") and abs(v[2] - w[2]) < 6 and v[1] > w[1] and v[1] - w[1] < 400 and k not in row: row[k] = v
        if "sold" in row and "holding" in row and (best is None or len(row) > len(best)): best = row
    if not best: return None
    b = best["bought"]; lh = max(8, b[4])
    xs = {k: v[1] for k, v in best.items()}
    if "pnl" not in xs: xs["pnl"] = xs["holding"] + (xs["holding"] - xs["sold"]) * 1.25
    x0 = int(xs["bought"] - 12); x1 = int(min(frame.shape[1], xs["pnl"] + 9 * lh + 60))
    return {"xs": xs, "lab": (x0, int(b[2] - 2), x1, int(b[2] + lh + 2)), "val": (x0, int(b[2] + lh + 2), x1, int(b[2] + lh + 3.4 * lh)), "lh": lh}

def _groups(crop):
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.int16); bg = np.median(g)
    m = (np.abs(g - bg) > 45).any(axis=0)
    gs, s, gap, e = [], None, 0, 0
    for x, v in enumerate(m):
        if v:
            if s is None: s = x
            gap = 0; e = x
        elif s is not None:
            gap += 1
            if gap >= 5: gs.append((s, e + 1)); s = None
    if s is not None: gs.append((s, e + 1))
    return gs

def _variants(c):
    g = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY); out = []
    for s in (5, 8):
        x = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_LANCZOS4)
        inv = 255 - cv2.normalize(x, None, 0, 255, cv2.NORM_MINMAX)
        _, th = cv2.threshold(x, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        for im in (inv, 255 - th): out.append(cv2.copyMakeBorder(im, 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=255))
    return out

def _color_sign(c):
    hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV); sat = hsv[..., 1] > 90
    if sat.sum() < 8: return 0
    h = hsv[..., 0][sat]; green = ((h > 40) & (h < 95)).sum(); red = ((h < 12) | (h > 150)).sum()
    return 1 if green > 2 * red else (-1 if red > 2 * green else 0)

def read_frame(frame, P):
    x0, y0, x1, y1 = P["val"]; row = frame[y0:y1, x0:x1]
    gs = _groups(row); xs = P["xs"]; cols = {}
    for (a, b) in gs:
        ax = x0 + a
        if ax < xs["bought"] - 25: continue
        k = min(LABELS, key=lambda k: abs(xs[k] - ax))
        if ax > xs["holding"] + (xs["pnl"] - xs["holding"]) * 0.7: k = "pnl"
        cols.setdefault(k, [a, b]); cols[k][0] = min(cols[k][0], a); cols[k][1] = max(cols[k][1], b)
    out = {}
    for k, (a, b) in cols.items():
        c = row[:, max(0, a - 3):b + 3]
        out[k] = [re.sub(r"\s+", "", _tess(v)) for v in _variants(c)]
        if k == "pnl": out["pnl_color"] = _color_sign(c)
    return out

def parse(s):
    m = NUM.match(s)
    if not m: return None
    sign, num, suf, pct = m.groups()
    return {"sign": sign, "num": num.replace(",", ""), "suf": suf, "pct": pct}

def vote(reads, col, color=0):
    """Agreeing value for one column in one frame, or None. Needs 2+ identical reads."""
    cands = []
    for s in reads:
        p = parse(s)
        if not p: continue
        if col == "pnl" and not p["pct"]: continue
        if col == "pnl": sign = "-" if color < 0 else ("+" if color > 0 else ("-" if p["sign"] == "-" else "+"))
        else: sign = ""
        pct = (p["pct"] or "").lstrip("+-")
        cands.append((sign, p["num"], p["suf"], pct))
    if not cands: return None
    c, n = Counter(cands).most_common(1)[0]
    if n < 2: return None
    sign, num, suf, pct = c
    text = sign + "\x24" + num + suf + (" (" + ("-" if sign == "-" else "+") + pct + "%)" if pct else "")
    return {"text": text, "value": (-1 if sign == "-" else 1) * float(num) * {"": 1, "K": 1e3, "M": 1e6, "k": 1e3}[suf], "agree": n, "of": len(reads),
            "digits": num.replace(".", ""), "has_dot": "." in num, "pct": pct}

def scan(path, t0=0.0, t1=None, step=0.25, log=print):
    V = Video(path); t1 = min(t1 or V.dur, V.dur - 0.05)
    P = None; tt = t0
    for tt in [t0 + 5.0, t0 + 0.3] + list(np.linspace(t0 + 1, t1 - 0.3, 8)):
        f = V.at(tt)
        if f is not None: P = locate(f)
        if P: break
    if not P: return None, []
    lx0, ly0, lx1, ly1 = P["lab"]; tmpl = cv2.cvtColor(V.at(tt)[ly0:ly1, lx0:lx1], cv2.COLOR_BGR2GRAY)
    frames = []
    for t in np.arange(t0, t1, step):
        f = V.at(t)
        if f is None: continue
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        sx0, sy0 = max(0, lx0 - 60), max(0, ly0 - 60)
        r = cv2.matchTemplate(g[sy0:ly1 + 60, sx0:lx1 + 60], tmpl, cv2.TM_CCOEFF_NORMED); _, sc, _, loc = cv2.minMaxLoc(r)
        if sc < 0.6: frames.append((round(float(t), 3), None, None)); continue
        dx, dy = sx0 + loc[0] - lx0, sy0 + loc[1] - ly0
        Q = dict(P, xs={k: v + dx for k, v in P["xs"].items()}, val=(P["val"][0] + dx, P["val"][1] + dy, P["val"][2] + dx, P["val"][3] + dy),
                 lab=(lx0 + dx, ly0 + dy, lx1 + dx, ly1 + dy))
        frames.append((round(float(t), 3), f, Q))
    def job(x):
        t, f, Q = x
        if f is None: return {"t": t, "visible": False}
        raw = read_frame(f, Q); rec = {"t": t, "visible": True, "box": Q["val"], "lab": Q["lab"], "raw": raw}
        for k in LABELS:
            rec[k] = vote(raw[k], k, raw.get("pnl_color", 0) if k == "pnl" else 0) if k in raw else None
        return rec
    with ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as ex: recs = list(ex.map(job, frames))
    log(f"OCR: panel at {P['val']}, {sum(r['visible'] for r in recs)}/{len(recs)} frames readable")
    return P, recs

def _consistent(r):
    """PnL = Sold + Holding - Bought on this frame's own readings."""
    try: return abs((r["sold"]["value"] + r["holding"]["value"] - r["bought"]["value"]) - r["pnl"]["value"]) <= 0.15 + 0.002 * abs(r["pnl"]["value"])
    except (KeyError, TypeError): return False

def _try_dot(r, k):
    """Insert a decimal point into an undotted read when that is the only way the panel identity holds (one placement only)."""
    v = r.get(k)
    if not v or v["has_dot"] or len(v["digits"]) < 2: return None
    hits = []
    for pos in range(1, len(v["digits"])):
        num = v["digits"][:pos] + "." + v["digits"][pos:]
        val = float(num) * (-1 if v["value"] < 0 else 1)
        text = v["text"].replace(v["digits"], num, 1)
        trial = dict(r); trial[k] = dict(v, text=text, value=val, has_dot=True, dot_inserted=True)
        if _consistent(trial): hits.append(trial[k])
    return hits[0] if len(hits) == 1 else None

def fix_dots(recs):
    """Undotted reads ($4528) become dotted only if (a) a neighbouring frame read the same digits with a dot, or (b) exactly one dot
    placement makes PnL = Sold + Holding - Bought hold. Otherwise the frame stays inconsistent and is never used."""
    for i, r in enumerate(recs):
        if not r.get("visible"): continue
        r["consistent"] = _consistent(r)
        if r["consistent"]: continue
        cand = dict(r)
        for k in LABELS:
            v = cand.get(k)
            if not v or v["has_dot"]: continue
            for j in sorted(range(max(0, i - 8), min(len(recs), i + 9)), key=lambda j: abs(j - i)):
                w = recs[j].get(k)
                if w and w["has_dot"] and w["digits"] == v["digits"]: cand[k] = dict(w, agree=v["agree"], borrowed=recs[j]["t"]); break
        if not _consistent(cand):
            for k in ("holding", "sold", "bought"):
                d = _try_dot(cand, k)
                if d: cand[k] = d; break
        if _consistent(cand): r.update(cand)
        r["consistent"] = _consistent(r)
    return recs

def _same(a, b, keys):
    return a.get("consistent") and b.get("consistent") and all(a[k]["text"] == b[k]["text"] for k in keys)

def events(recs):
    """Trade events. A value counts only when the frame satisfies the panel identity and the same reading holds on the next sample."""
    recs = fix_dots(recs); ev = {}
    st = [i for i in range(len(recs) - 1) if _same(recs[i], recs[i + 1], LABELS)]
    if not st: return ev, recs
    def pick(r, k): return {"t": r["t"], "text": r[k]["text"], "value": r[k]["value"], "lab": r["lab"], "box": r["box"],
                            "t2": recs[recs.index(r) + 1]["t"], "dot_inserted": bool(r[k].get("dot_inserted"))}
    def flat(r): return r["bought"]["value"] == 0 or (r["sold"]["value"] > 0 and r["holding"]["value"] == 0)
    pos = [i for i in st if not flat(recs[i])]
    if not pos: pos = [i for i in st if recs[i]["bought"]["value"] > 0]
    if not pos: return ev, recs
    # IN = first open frame right after a flat one (no position / previous trade closed). Bought on Axiom moves with the SOL price,
    # so a changed Bought text is NOT a buy.
    k0 = next((i for i in pos if any(flat(recs[j]) for j in st if j < i)), None)
    first = recs[k0 if k0 is not None else pos[0]]
    ev["buy"] = pick(first, "bought")
    pct = abs(first["pnl"]["value"]) / max(1e-6, first["bought"]["value"])
    ev["buy"]["in_seen"] = k0 is not None and pct <= 0.3
    b0 = first["bought"]["value"]
    pre = [i for i in pos if recs[i]["t"] >= first["t"] and recs[i]["sold"]["value"] == 0 and abs(recs[i]["bought"]["value"] - b0) <= 0.1 * b0]
    if pre:
        ev["first_pnl"] = pick(recs[pre[0]], "pnl")
        ev["peak"] = pick(recs[max(pre, key=lambda i: recs[i]["pnl"]["value"])], "pnl")
        ev["trough"] = pick(recs[min(pre, key=lambda i: recs[i]["pnl"]["value"])], "pnl")
    after = pre[-1] if pre else -1
    sold_reads = [recs[i]["sold"]["text"] for i in st if i > after and recs[i]["sold"]["value"] > 0]
    if sold_reads:
        final_sold = Counter(sold_reads).most_common(1)[0][0]      # skips partial fills
        i = next(i for i in st if i > after and recs[i]["sold"]["text"] == final_sold); r = recs[i]
        ev["sell"] = pick(r, "sold"); ev["pnl"] = pick(r, "pnl"); ev["holding"] = pick(r, "holding")
        if ev.get("buy") and r["bought"]["text"] != ev["buy"]["text"]: ev["bought_at_sell"] = pick(r, "bought")
    return ev, recs

def coin_name(path, P, t):
    V = Video(path); f = V.at(t)
    if f is None or not P: return None
    x0, y0, x1, y1 = P["val"]; h, w = f.shape[:2]
    crop = f[max(0, y0 - 600):min(h, y1 + 200), max(0, x0 - 150):w]
    g = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    m = Counter(re.findall(r"\bBuy\s+\x24?([A-Za-z][A-Za-z0-9]{1,14})\b", _tess(g, 11, None))).most_common(1)
    return m[0][0].upper() if m else None

def crop_image(path, lab, val, t, dest):
    f = Video(path).at(t); x0, y0, x1, y1 = lab[0], lab[1], val[2], val[3]
    c = f[max(0, y0 - 10):y1 + 10, max(0, x0 - 10):x1 + 10]; c = cv2.resize(c, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    cv2.imwrite(str(dest), c); return dest

GEM_MODELS = os.environ.get("GEMINI_VISION_MODEL", "gemini-3.5-flash,gemini-flash-latest,gemini-flash-lite-latest").split(",")
GEM_ERRORS = []
def gemini_json(prompt, img_path=None, _retry=False):
    key = os.environ.get("GEMINI_API_KEY")
    if not key: GEM_ERRORS.append("no GEMINI_API_KEY"); return None
    parts = [{"text": prompt}]
    if img_path: parts.append({"inline_data": {"mime_type": "image/png" if str(img_path).endswith(".png") else "image/jpeg", "data": base64.b64encode(open(img_path, "rb").read()).decode()}})
    for m in GEM_MODELS:
        try:
            r = requests.post(f"https://generativelanguage.googleapis.com/v1beta/models/{m.strip()}:generateContent", params={"key": key}, timeout=120,
                              json={"contents": [{"parts": parts}], "generationConfig": {"temperature": 0, "responseMimeType": "application/json"}})
            if r.status_code in (429, 500, 503) and not _retry:
                GEM_ERRORS.append(f"{m}: HTTP {r.status_code}"); time.sleep(15); return gemini_json(prompt, img_path, _retry=True)
            if r.status_code != 200: GEM_ERRORS.append(f"{m}: HTTP {r.status_code} {r.text[:160]}"); continue
            return json.loads(r.json()["candidates"][0]["content"]["parts"][0]["text"])
        except Exception as e: GEM_ERRORS.append(f"{m}: {type(e).__name__} {str(e)[:120]}"); continue
    return None

def gemini_read(img_path):
    return gemini_json("This is a crop of a crypto trading panel with columns Bought, Sold, Holding, PnL. Copy the four values exactly as displayed, "
                       "character for character (keep the dollar sign, sign, decimals and the percent in brackets). Unreadable -> null. Answer only JSON: "
                       '{"bought":"...","sold":"...","holding":"...","pnl":"..."}', img_path)

def norm(s): return re.sub(r"[\s,+]", "", str(s or ""))
