"""Coin (token) name per trade, from three independent sources: tesseract on the Buy/Sell button and token header, Gemini vision on the
frame, and the streamer saying it (transcript). Returns (ticker, how) or (None, reasons). Never used for numbers."""
import re
from collections import Counter
import cv2
from . import ocr

STOP = {"SOL", "USD", "USDC", "NOW", "IT", "MORE", "ALL", "MAX", "THE", "THIS", "PRESET", "TOKEN", "INFO", "NEW", "MARKET", "LIMIT", "ADV"}

def _button(frame):
    """Axiom's teal 'Buy <TICKER>' button (dark text on teal): find the bar by colour, OCR it. Checked: 'Buy P # NP' (P≠NP), 'Buy DOGE'."""
    import numpy as np
    x0 = frame.shape[1] * 2 // 3; reg = frame[:, x0:].astype(int); B, G, R = reg[..., 0], reg[..., 1], reg[..., 2]
    m = ((G > 170) & (B > 140) & (R < 170) & (G - R > 50)).astype("uint8")
    n, _, st, _ = cv2.connectedComponentsWithStats(m); names = []
    for i in range(1, n):
        x, y, w, h = st[i, :4]
        if not (w > 150 and 25 < h < 70 and w / h > 4): continue
        g = cv2.resize(cv2.cvtColor(frame[y:y + h, x0 + x:x0 + x + w], cv2.COLOR_BGR2GRAY), None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        txt = ocr._tess(cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1], 7, None)
        mm = re.search(r"\bBuy\s+\x24?(.{1,16})", txt)
        if mm:
            nm = re.sub(r"[<>»«|]", "", mm.group(1)).strip().upper()
            if nm and nm not in STOP and re.search(r"[A-Z]", nm): names.append(nm)
    return names[0] if names else None

def _ocr_names(frame, P):
    b = _button(frame)
    if b: return b
    h, w = frame.shape[:2]; x0, y0, x1, y1 = P["val"] if P else (int(w * 0.75), int(h * 0.4), w, int(h * 0.6))
    crop = frame[max(0, y0 - 650):min(h, y1 + 250), max(0, x0 - 250):w]
    g = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    names = []
    for im in (g, 255 - g, cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]):
        txt = ocr._tess(im, 11, None)
        names += [m.strip().upper() for m in re.findall(r"\b(?:Buy|Sell)\s+\x24?([A-Za-z0-9][^\n]{0,14}?)\s*$", txt, re.M)]
    names = [n for n in names if n not in STOP and not re.fullmatch(r"[\d.\s%]+", n)]
    return Counter(names).most_common(1)[0][0] if names else None

def _vision(frame, work):
    p = str(work / "coin_frame.jpg"); cv2.imwrite(p, cv2.resize(frame, (1280, 720)), [cv2.IMWRITE_JPEG_QUALITY, 85])
    g = ocr.gemini_json("This is a crypto trading terminal screenshot (e.g. Axiom). Which token is the open position / trade panel for? Read it from the "
                        "'Buy <name>' button, the token header above the chart, or the panel. Answer JSON {\"ticker\":\"...\",\"confidence\":0.0-1.0} with the "
                        "ticker exactly as shown (no $). If you cannot read it, ticker null.", p)
    if not g or not g.get("ticker"): return None, 0
    t = re.sub(r"\s+", " ", str(g["ticker"]).strip().lstrip("\x24")).upper()
    return (t or None), float(g.get("confidence") or 0)

def _spoken(words, cands):
    toks = [re.sub(r"[^A-Za-z0-9\x24]", "", w["word"]).upper() for w in words]
    for c in cands:
        if c and any(t.lstrip("\x24") == c for t in toks): return c
    tick = [t.lstrip("\x24") for t in toks if t.startswith("\x24") and len(t) > 2 and not t[1:].replace(".", "").isdigit()]
    return Counter(tick).most_common(1)[0][0] if tick else None

def _k(x): return re.sub(r"[^A-Z0-9]", "", x or "")

def detect(path, P, ts, work, words=None):
    """ts: candidate times (buy frame first: he is on the coin page when he buys). First frame with a vision or OCR name wins."""
    o = v = None; conf = 0
    for t in (ts if isinstance(ts, (list, tuple)) else [ts]):
        f = ocr.Video(path).at(t)
        if f is None: continue
        o = _ocr_names(f, P); v, conf = _vision(f, work)
        if v or o: break
    s = _spoken(words or [], [_k(v), _k(o)])
    if v and o and _k(v) == _k(o): return v, "vision + screen OCR"
    if v and s and _k(v) == s: return v, "vision + spoken"
    if v and (v == o or v == s): return v, "vision + " + ("screen OCR" if v == o else "spoken")
    if o and o == s: return o, "screen OCR + spoken"
    if v and conf >= 0.7: return v, "vision"
    if o and re.fullmatch(r"[A-Z0-9 .]+", o): return o, "screen OCR"
    # an OCR-only name with odd symbols (e.g. 'P # NP' for P≠NP) is not trusted: fall through, and ask if nothing else has it
    if s: return s, "spoken"
    return None, "not readable on screen and not said"
