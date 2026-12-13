"""Frame renderer for a trade edit (port of the hand-built compose_v2). Everything it draws comes from the plan:
time map with speed-ramps, eased camera keyframes, spotlight dim + glow box on the panel, arrow, numbered step badges, hook banner,
captions with yellow key words, corner tag, outro card. 1920x1080, 30 fps."""
import math, subprocess
from pathlib import Path
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

W, H, FPS = 1920, 1080, 30
FD = Path(__file__).resolve().parent.parent / "fonts"
def F(sz, w="Black"): return ImageFont.truetype(str(FD / f"Poppins-{w}.ttf"), sz)
GREEN = (46, 230, 120); YEL = (255, 214, 10); WHITE = (255, 255, 255); RED = (255, 90, 110); GREY = (200, 205, 215)
COLORS = {"G": GREEN, "Y": YEL, "W": WHITE, "R": RED, "S": GREY}

def eio(x): x = min(max(x, 0), 1); return 4 * x ** 3 if x < .5 else 1 - (-2 * x + 2) ** 3 / 2
def eob(x, s=1.7): x = min(max(x, 0), 1) - 1; return 1 + (s + 1) * x ** 3 + s * x ** 2
def pop(t, t0, t1, fin=0.25, fout=0.2):
    if t < t0 or t > t1: return 0, 0
    d = t - t0; sc = 0.6 + 0.4 * eob(d / fin) if d < fin else 1.0
    return sc, min(1, d / 0.08) * min(1, (t1 - t) / fout)

def _runs(runs): return [(txt, COLORS.get(c, c) if isinstance(c, str) else tuple(c)) for txt, c in runs]
def pill(runs, sz=58, w="Black", bg=(12, 14, 20, 235), border=None, pad=(34, 16)):
    runs = _runs(runs); bg = tuple(bg); f = F(sz, w); tw = sum(f.getlength(r[0]) for r in runs); asc, desc = f.getmetrics(); th = asc + desc
    Wd = int(tw + 2 * pad[0]); Hd = int(th + 2 * pad[1]); r = Hd // 2
    im = Image.new("RGBA", (Wd + 40, Hd + 40), (0, 0, 0, 0))
    if border:
        border = COLORS.get(border, border); g = Image.new("RGBA", im.size, (0, 0, 0, 0))
        ImageDraw.Draw(g).rounded_rectangle((20, 20, 20 + Wd, 20 + Hd), r, outline=tuple(border) + (255,), width=8)
        im = Image.alpha_composite(im, g.filter(ImageFilter.GaussianBlur(9)))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((20, 20, 20 + Wd, 20 + Hd), r, fill=bg, outline=(tuple(border) + (255,)) if border else None, width=3)
    x = 20 + pad[0]; y = 20 + pad[1] - 2
    for txt, col in runs: d.text((x, y), txt, font=f, fill=col); x += f.getlength(txt)
    return np.array(im)

def textsp(runs, sz=80, w="ExtraBold", stroke=7):
    runs = _runs(runs); f = F(sz, w); tw = sum(f.getlength(r[0]) for r in runs); asc, desc = f.getmetrics()
    im = Image.new("RGBA", (int(tw) + 60, asc + desc + 40), (0, 0, 0, 0)); d = ImageDraw.Draw(im); x = 30
    for txt, col in runs: d.text((x, 18), txt, font=f, fill=col, stroke_width=stroke, stroke_fill=(0, 0, 0)); x += f.getlength(txt)
    return np.array(im)

def blit(img, sp, cx, cy, sc=1.0, al=1.0):
    if al <= 0.01 or sc <= 0.05: return
    if abs(sc - 1) > 1e-3: sp = cv2.resize(sp, None, fx=sc, fy=sc, interpolation=cv2.INTER_LINEAR)
    h, w = sp.shape[:2]; x0 = int(cx - w / 2); y0 = int(cy - h / 2)
    xa, ya = max(0, x0), max(0, y0); xb, yb = min(W, x0 + w), min(H, y0 + h)
    if xa >= xb or ya >= yb: return
    s = sp[ya - y0:yb - y0, xa - x0:xb - x0]; a = s[:, :, 3:4].astype(np.float32) / 255 * al
    roi = img[ya:yb, xa:xb].astype(np.float32); rgb = s[:, :, 2::-1].astype(np.float32)
    img[ya:yb, xa:xb] = (roi * (1 - a) + rgb * a).astype(np.uint8)

def card(lines):
    im = Image.new("RGBA", (1400, 660), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.rounded_rectangle((10, 10, 1390, 650), 44, fill=(14, 17, 24, 232), outline=(46, 230, 120, 255), width=4)
    for y, runs, sz, w in lines:
        runs = _runs(runs); f = F(sz, w); tw = sum(f.getlength(r[0]) for r in runs); x = (1400 - tw) / 2
        for txt, c in runs: d.text((x, y), txt, font=f, fill=c); x += f.getlength(txt)
    return np.array(im)

class Renderer:
    def __init__(self, src, plan):
        self.p = plan; self.cap = cv2.VideoCapture(str(src)); self.cache = {}
        self.segs = plan["segs"]; self.kf = plan["camera"]; self.total = plan["total"]; self.outro = plan["outro_at"]
        x0, y0, x1, y1 = plan["panel"]; self.PR = (x0, y0, x1, y1)
        yy, xx = np.mgrid[0:H, 0:W]
        dx = np.maximum(np.maximum(x0 - xx, xx - x1), 0); dy = np.maximum(np.maximum(y0 - yy, yy - y1), 0)
        self.SPOT = np.clip(np.sqrt(dx ** 2 + dy ** 2) / 60, 0, 1).astype(np.float32)[..., None]
        r = np.sqrt(((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2)
        self.VIG = np.clip(1 - 0.28 * np.maximum(r - 0.55, 0) ** 1.5, 0, 1).astype(np.float32)[..., None]
        del yy, xx, dx, dy, r
        self.sp = {k: pill(**v) for k, v in plan["sprites"].items()}
        self.caps = [(a, b, pill(runs, 72, "ExtraBold", bg=(8, 10, 14, 215), pad=(30, 10))) for a, b, runs in plan["captions"]]   # solid backing: legible over busy charts and the webcam
        self.tag = textsp([("@hakuna_clips", "W")], 34, "ExtraBold", 4)
        self.card = card(plan["card"])
        last = self.segs[-1][3]
        f = self.sframe(last); f = self.warp(f, *self.view(self.outro - 0.01)); f = cv2.GaussianBlur(f, (0, 0), 18); self.obg = (f * 0.45).astype(np.uint8)
    def src_t(self, t):
        for o0, o1, s0, s1 in self.segs:
            if t < o1: return s0 + (t - o0) / (o1 - o0) * (s1 - s0)
        return self.segs[-1][3]
    def sframe(self, st):
        i = int(round(st * FPS))
        if i not in self.cache:
            if len(self.cache) > 120: self.cache.clear()
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, i); ok, f = self.cap.read()
            if not ok: f = np.zeros((H, W, 3), np.uint8)
            if f.shape[:2] != (H, W): f = cv2.resize(f, (W, H))
            self.cache[i] = f
        return self.cache[i]
    def cam(self, t):
        K = self.kf
        if t <= K[0][0]: return K[0][1:]
        for a, b in zip(K, K[1:]):
            if t <= b[0]:
                e = eio((t - a[0]) / max(1e-6, b[0] - a[0])); return tuple(a[i] + (b[i] - a[i]) * e for i in (1, 2, 3))
        return K[-1][1:]
    def view(self, t):
        cx, cy, z = self.cam(t); vw, vh = W / z, H / z
        return min(max(cx, vw / 2), W - vw / 2), min(max(cy, vh / 2), H - vh / 2), z
    @staticmethod
    def warp(img, cx, cy, z):
        M = np.float32([[z, 0, W / 2 - z * cx], [0, z, H / 2 - z * cy]])
        return cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    def amt(self, t, wins):
        v = 0
        for a, b in wins: v = max(v, min(1, max(0, (t - a) / 0.5)) * min(1, max(0, (b - t) / 0.4)))
        return v
    def base(self, t):
        img = self.sframe(self.src_t(t)).copy(); s = self.amt(t, self.p["spot"])
        if s > 0.01:
            img = (img.astype(np.float32) * (1 - 0.6 * s * self.SPOT)).astype(np.uint8)
            pul = 0.75 + 0.25 * math.sin(t * 7); x0, y0, x1, y1 = self.PR
            ov = np.zeros_like(img); cv2.rectangle(ov, (x0 - 4, y0 - 4), (x1 - 2, y1 + 4), (120, 230, 46), 3, cv2.LINE_AA)
            bl = cv2.GaussianBlur(ov, (0, 0), 6)
            img = cv2.add(img, (bl * (2.2 * s * pul)).clip(0, 255).astype(np.uint8)); img = cv2.add(img, (ov * (s * pul)).astype(np.uint8))
        cx, cy, z = self.view(t); k = 1.0
        for h in self.p["hits"]:
            if t >= h: k += 0.035 * math.exp(-(t - h) / 0.12)
        img = self.warp(img, cx, cy, z * k)
        for c in self.p["cuts"]:
            dd = abs(t - c)
            if dd < 0.18:
                a = 1 - dd / 0.18; kk = int(3 + a * 30) | 1; img = cv2.addWeighted(img, 1 - 0.6 * a, cv2.blur(img, (kk, 1)), 0.6 * a, 0)
        fl = sum(0.22 * math.exp(-(t - h) / 0.08) for h in self.p["hits"] if t >= h)
        if fl > 0.01: img = cv2.add(img, np.full_like(img, int(255 * fl * 0.5)))
        img = (img.astype(np.float32) * self.VIG).astype(np.uint8)
        if t < 0.25: img = (img * (t / 0.25)).astype(np.uint8)
        return img
    def frame(self, t):
        p = self.p
        if t >= self.outro:
            img = self.obg.copy(); d = t - self.outro
            if d < 0.35: live = self.base(self.outro - 0.01); a = eio(d / 0.35); img = (live * (1 - a) + img * a).astype(np.uint8)
            sc = 0.85 + 0.15 * eob(d / 0.45) if d < 0.45 else 1 + 0.012 * (d - 0.45)
            blit(img, self.card, W / 2, H / 2, sc, min(1, d / 0.2) * min(1, (self.total - t) / 0.3))
            if t > self.total - 0.35: img = (img * max(0, (self.total - t) / 0.35)).astype(np.uint8)
            return img
        img = self.base(t); v = self.view(t)
        def scr(x, y): cx, cy, z = v; return (W / 2 + z * (x - cx), H / 2 + z * (y - cy))
        x0, y0 = scr(self.PR[0], self.PR[1]); x1, y1 = scr(self.PR[2], self.PR[3])
        for name, a, b, where in p["shows"]:
            sp = self.sp[name]; sc, al = pop(t, a, b)
            if not al: continue
            if where == "ban1": blit(img, sp, W / 2, 110 - 120 * (1 - eio(min(1, (t - a) / 0.35))), sc, al)
            elif where == "ban2": blit(img, sp, W / 2, 215, sc, al)
            elif where == "mid": blit(img, sp, W / 2, 190, sc, al)
            elif where in ("left1", "left2"):
                bx = min(x0 - 60, W - 40); py = (y0 + y1) / 2 + (-150 if where == "left1" else -30)
                bx = max(bx, sp.shape[1] * sc + 20); blit(img, sp, bx - sp.shape[1] * sc / 2, py, sc, al)
        if "corner" in self.sp and t > p["hook_end"]:
            sp = self.sp["corner"]; blit(img, sp, 30 + sp.shape[1] / 2, 24 + sp.shape[0] / 2, 1, min(1, (t - p["hook_end"]) / 0.3))
        bx = max(min(x0 - 60, W - 40), 400); py = (y0 + y1) / 2
        for a0, a1 in p["arrows"]:
            if a0 + 0.15 < t < a1 - 0.1:
                al = min(1, (t - a0 - 0.15) / 0.2) * min(1, (a1 - 0.1 - t) / 0.2); ov = img.copy()
                cv2.arrowedLine(ov, (int(bx - 10), int(py - 90)), (int(x0 + 12), int(py)), (10, 214, 255), 7, cv2.LINE_AA, tipLength=0.18)
                img[:] = cv2.addWeighted(img, 1 - al, ov, al, 0)
        for a, b, sp in self.caps:
            sc, al = pop(t, a, b, 0.12, 0.06)
            if al: blit(img, sp, W / 2, 935, sc, al)
        blit(img, self.tag, W - 150, H - 34, 0.85, 0.8 * min(1, t / 0.5))
        return img

def render(src, plan, out_silent, stills=None):
    R = Renderer(src, plan)
    if stills:
        for t in stills: cv2.imwrite(str(stills[t]), R.frame(t))
        return
    nf = int(round(plan["total"] * FPS))
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                          "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", str(out_silent)], stdin=subprocess.PIPE)
    for i in range(nf): p.stdin.write(R.frame(i / FPS).tobytes())
    p.stdin.close(); p.wait()
    if p.returncode: raise RuntimeError("video encode failed")
    return out_silent
