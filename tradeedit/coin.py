"""Coin (token) name per trade, from three independent sources: tesseract on the Buy/Sell button and token header, Gemini vision on the
frame, and the streamer saying it (transcript). Returns (ticker, how) or (None, reasons). Never used for numbers."""
import re
from collections import Counter
import cv2
from . import ocr

STOP = {"SOL", "USD", "USDC", "NOW", "IT", "MORE", "ALL", "MAX", "THE", "THIS", "PRESET", "TOKEN", "INFO", "NEW", "MARKET", "LIMIT", "ADV"}

def _ocr_names(frame, P):
    h, w = frame.shape[:2]; x0, y0, x1, y1 = P["val"] if P else (int(w * 0.75), int(h * 0.4), w, int(h * 0.6))
    crop = frame[max(0, y0 - 650):min(h, y1 + 250), max(0, x0 - 250):w]
    g = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    names = []
    for im in (g, 255 - g, cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]):
        txt = ocr._tess(im, 11, None)
        names += [m.upper() for m in re.findall(r"\b(?:Buy|Sell)\s+\x24?([A-Za-z][A-Za-z0-9]{1,14})\b", txt)]
    names = [n for n in names if n not in STOP]
    return Counter(names).most_common(1)[0][0] if names else None

def _vision(frame, work):
    p = str(work / "coin_frame.jpg"); cv2.imwrite(p, cv2.resize(frame, (1280, 720)), [cv2.IMWRITE_JPEG_QUALITY, 85])
    g = ocr.gemini_json("This is a crypto trading terminal screenshot (e.g. Axiom). Which token is the open position / trade panel for? Read it from the "
                        "'Buy <name>' button, the token header above the chart, or the panel. Answer JSON {\"ticker\":\"...\",\"confidence\":0.0-1.0} with the "
                        "ticker exactly as shown (no $). If you cannot read it, ticker null.", p)
    if not g or not g.get("ticker"): return None, 0
    t = re.sub(r"[^A-Za-z0-9]", "", str(g["ticker"])).upper()
    return (t or None), float(g.get("confidence") or 0)

def _spoken(words, cands):
    toks = [re.sub(r"[^A-Za-z0-9\x24]", "", w["word"]).upper() for w in words]
    for c in cands:
        if c and any(t.lstrip("\x24") == c for t in toks): return c
    tick = [t.lstrip("\x24") for t in toks if t.startswith("\x24") and len(t) > 2 and not t[1:].replace(".", "").isdigit()]
    return Counter(tick).most_common(1)[0][0] if tick else None

def detect(path, P, t, work, words=None):
    f = ocr.Video(path).at(t)
    if f is None: return None, "no frame"
    o = _ocr_names(f, P); v, conf = _vision(f, work); s = _spoken(words or [], [v, o])
    if v and (v == o or v == s): return v, "vision + " + ("screen OCR" if v == o else "spoken")
    if o and o == s: return o, "screen OCR + spoken"
    if v and conf >= 0.7: return v, "vision"
    if o: return o, "screen OCR"
    if s: return s, "spoken"
    return None, "not readable on screen and not said"
