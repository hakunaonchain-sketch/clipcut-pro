"""Hook title card: black Poppins ExtraBold ALL-CAPS on a solid white rounded rectangle, drawn with Pillow (libass can't round corners) and overlaid
for the whole clip. Two balanced lines (three only when two would make the type too small). Never raises on layout: always returns a card."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

FONT = Path(__file__).resolve().parent.parent / "fonts-title" / "Poppins-ExtraBold.ttf"
SS = 2   # supersampling for smooth rounded corners

def _font(px): return ImageFont.truetype(str(FONT), int(px * SS))

def _splits(words, n):
    """All ways to cut `words` into n non-empty consecutive lines (n <= 3)."""
    k = len(words)
    if n == 1: return [[" ".join(words)]]
    out = []
    for i in range(1, k):
        if n == 2: out.append([" ".join(words[:i]), " ".join(words[i:])])
        else:
            for j in range(i + 1, k): out.append([" ".join(words[:i]), " ".join(words[i:j]), " ".join(words[j:])])
    return out

def layout(text, frame_w, max_frac, max_px, min_px, upper=True):
    """-> (lines, font_px). Biggest type (<= max_px) whose widest line fits max_frac of the frame width; balanced (narrowest widest-line) split."""
    words = (text.upper() if upper else text).split()
    probe = ImageDraw.Draw(Image.new("L", (8, 8)))
    avail = frame_w * max_frac - 2 * 0.5 * max_px * 0.9   # box width limit minus horizontal padding
    best = None
    for n in (1, 2, 3):
        if n > len(words): break
        if n == 1 and len(words) > 3: continue
        cand = None
        for lines in _splits(words, n):
            wmax = max(probe.textlength(l, font=_font(100)) / SS for l in lines)   # width at 100 px
            ux = avail / wmax * 100                                                 # biggest type this split allows (balanced = narrowest widest line)
            if cand is None or ux > cand[2]: cand = (lines, min(max_px, ux), ux)
        if cand and (cand[1] >= min_px or n == 3):
            best = cand[:2]
            if n >= 2: break                                                        # two lines are enough when the type is big enough
        elif cand and best is None: best = cand[:2]
    if best is None: best = ([" ".join(words)], min_px)
    return best

def make_card(text, out_png, frame_w, kind="9:16"):
    """Render the card. kind '9:16': type up to 92 px, box <= 74% of the frame width; '16:9': proportional (up to 60 px, box <= 40%).
    -> dict(path, w, h, lines, px) with w/h in output pixels."""
    upper = kind != "band"
    if kind == "9:16": max_frac, max_px, min_px = 0.74, 92, 62
    elif kind == "band": max_frac, max_px, min_px = 0.84, 76, 56   # ClipCut Pro: plain sentence-case headline in the top band
    else: max_frac, max_px, min_px = 0.40, 60, 38
    lines, px = layout(text, frame_w, max_frac, max_px, min_px, upper)
    px = int(px)
    f = _font(px)
    lh = int(px * 1.16 * SS)
    padx, pady = int(px * 0.50 * SS), int(px * 0.34 * SS)
    probe = ImageDraw.Draw(Image.new("L", (8, 8)))
    tw = max(probe.textlength(l, font=f) for l in lines)
    w, h = int(tw + 2 * padx), int(lh * len(lines) + 2 * pady - 0.12 * px * SS)
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.rounded_rectangle((0, 0, w - 1, h - 1), radius=int(px * 0.42 * SS), fill=(255, 255, 255, 255))
    for i, l in enumerate(lines):
        lw = probe.textlength(l, font=f)
        # anchor 'ls' = left/baseline: Poppins caps sit on the baseline, so line boxes stay visually centred
        base = pady + int(px * 0.80 * SS) - int(0.04 * px * SS) + i * lh
        d.text(((w - lw) / 2, base), l, font=f, fill=(10, 10, 10, 255), anchor="ls")
    im = im.resize((w // SS, h // SS), Image.LANCZOS)
    im.save(out_png)
    return {"path": str(out_png), "w": im.width, "h": im.height, "lines": lines, "px": px}


BOLD = Path(__file__).resolve().parent.parent / "fonts-ui" / "Poppins-Bold.ttf"

def make_label(text, out_png, px):
    """Small white rounded label with black Poppins Bold text (handle badge, speaker name tags). Pillow instead of a libass opaque box."""
    f = ImageFont.truetype(str(BOLD), int(px * SS))
    probe = ImageDraw.Draw(Image.new("L", (8, 8)))
    tw = probe.textlength(text, font=f)
    padx, pady = int(px * 0.55 * SS), int(px * 0.32 * SS)
    w, h = int(tw + 2 * padx), int(px * 1.0 * SS + 2 * pady)
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.rounded_rectangle((0, 0, w - 1, h - 1), radius=int(px * 0.3 * SS), fill=(255, 255, 255, 255))
    d.text((padx, pady + int(px * 0.78 * SS)), text, font=f, fill=(10, 10, 10, 255), anchor="ls")
    im = im.resize((w // SS, h // SS), Image.LANCZOS); im.save(out_png)
    return {"path": str(out_png), "w": im.width, "h": im.height}
