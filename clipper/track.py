"""Speaker-following crop for 9:16. Samples a few frames per second, finds faces (OpenCV YuNet, Haar fallback), picks the speaker
(mouth-region motion when 2+ faces, else the largest/most central), then builds a smooth pan: EMA + deadzone + max pan speed.
Never raises: any failure returns mode='center' so the clip is still rendered with a centre crop."""
import subprocess, sys
from pathlib import Path

MODEL = Path(__file__).parent / "models" / "face_detection_yunet_2023mar.onnx"
SAMPLE_FPS = 4.0
DET_W = 640

def log(*a): print(*a, file=sys.stderr, flush=True)

def _detector(w, h):
    import cv2
    try:
        d = cv2.FaceDetectorYN.create(str(MODEL), "", (w, h), 0.6, 0.3, 5000)
        return "yunet", d
    except Exception as e:
        log("YuNet unavailable, using Haar:", repr(e)[:120])
        return "haar", cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

def _faces(kind, det, bgr, gray):
    """-> list of dict(cx, cy, w, h, mouth=(x,y,w,h))"""
    import numpy as np
    out = []
    if kind == "yunet":
        _, f = det.detect(bgr)
        for r in (f if f is not None else []):
            x, y, w, h = [float(v) for v in r[:4]]
            lm = r[4:14].reshape(5, 2)
            mx, my = float((lm[3][0] + lm[4][0]) / 2), float((lm[3][1] + lm[4][1]) / 2)
            out.append({"cx": x + w / 2, "cy": y + h / 2, "w": w, "h": h, "mouth": (mx - w * .25, my - h * .12, w * .5, h * .24)})
    else:
        for (x, y, w, h) in det.detectMultiScale(gray, 1.15, 5, minSize=(max(24, gray.shape[1] // 40),) * 2):
            out.append({"cx": x + w / 2, "cy": y + h / 2, "w": float(w), "h": float(h), "mouth": (x + w * .25, y + h * .68, w * .5, h * .25)})
    return out

def _read_frames(video, dur):
    import numpy as np
    probe = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0:s=x", str(video)], text=True).strip()
    sw, sh = [int(x) for x in probe.split("x")]
    dw = DET_W; dh = int(round(sh * dw / sw / 2)) * 2
    p = subprocess.Popen(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(video), "-t", f"{dur:.2f}", "-vf", f"fps={SAMPLE_FPS},scale={dw}:{dh}",
                          "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    size = dw * dh * 3; frames = []
    while True:
        buf = p.stdout.read(size)
        if len(buf) < size: break
        frames.append(np.frombuffer(buf, np.uint8).reshape(dh, dw, 3))
        if len(frames) > SAMPLE_FPS * 130: break
    p.stdout.close(); p.wait(timeout=60)
    return frames, sw, sh, dw, dh

def pick_targets(per_frame, dw, debug=False):
    """per_frame: list of face lists (each face has 'act' = mouth-region motion). -> per-sample target cx (detection px) or None.
    Offline, so activity is smoothed over +-1 s (look-ahead): the first pick is already the right speaker and we switch only on clear, sustained evidence."""
    tracks = []   # dict(cx, obs{frame: act}, size)
    for i, faces in enumerate(per_frame):
        used = set()
        for f in faces:
            cand = [t for t in tracks if id(t) not in used and (i - 1 in t["obs"] or i - 2 in t["obs"]) and abs(t["cx"] - f["cx"]) < 0.18 * dw]
            t = min(cand, key=lambda t: abs(t["cx"] - f["cx"]), default=None)
            if t is None: t = {"cx": f["cx"], "obs": {}}; tracks.append(t)
            used.add(id(t)); t["cx"] = f["cx"]; t["obs"][i] = f["act"]; f["tid"] = id(t); f["_t"] = t
    def sm(t, i, r=4):
        v = [a for k, a in t["obs"].items() if abs(k - i) <= r]
        return sum(v) / len(v) if v else 0.0
    chosen, cur, streak = [], None, 0
    for i, faces in enumerate(per_frame):
        if not faces: chosen.append(None); continue
        if len(faces) == 1:
            cur = faces[0]["_t"]; streak = 0
        else:
            base = lambda f: f["w"] / dw * 2.0 - abs(f["cx"] - dw / 2) / dw   # largest / most central when nobody is clearly talking
            top = max(faces, key=lambda f: sm(f["_t"], i) + 0.001 * base(f))
            here = next((f for f in faces if f["_t"] is cur), None)
            if here is None: cur = top["_t"]; streak = 0
            elif top["_t"] is not cur and sm(top["_t"], i) > 1.3 * sm(cur, i) + 0.3:
                streak += 1
                if streak >= 2: cur = top["_t"]; streak = 0
            else: streak = 0
            if debug: print(i, [(round(f["cx"]), round(sm(f["_t"], i), 2)) for f in faces], "->", round(cur["cx"]))
        sel = next((f for f in faces if f["_t"] is cur), faces[0])
        chosen.append((sel["cx"], sel["cy"], sel["h"]))
    xs = _median([None if c is None else c[0] for c in chosen]); ys = _median([None if c is None else c[1] for c in chosen]); hs = _median([None if c is None else c[2] for c in chosen])
    return list(zip(xs, ys, hs)) if chosen else []

def _median(vals, r=2):
    """Drop one-sample glitches (a false detection) without delaying a real speaker change: median over +-r samples where data exists."""
    out = []
    for i, v in enumerate(vals):
        if v is None: out.append(None); continue
        w = sorted(x for x in vals[max(0, i - r):i + r + 1] if x is not None)
        out.append(w[len(w) // 2])
    return out

def smooth_path(targets, dt_s, cw, W, dur, step=0.5):
    """targets: per-sample cx in source px (or None). Returns keyframes [(t, x_left)] every `step` s. EMA + deadzone + max pan speed."""
    first = next((v for v in targets if v is not None), None)
    if first is None: return None
    n = int(dur * 20) + 1; cur = first; moving = False; held = 0.0; last_t = first
    path = []
    dz = 0.07 * cw
    for k in range(n):
        t = k / 20.0
        idx = t / dt_s; i0 = int(idx); i1 = min(i0 + 1, len(targets) - 1); i0 = min(i0, len(targets) - 1)
        a, b = targets[i0], targets[i1]
        if a is not None and b is not None: tgt = a + (b - a) * (idx - int(idx))
        elif a is not None or b is not None: tgt = a if a is not None else b
        else: tgt = None
        if tgt is None:
            held += 1 / 20.0; tgt = last_t   # face lost: hold position (never drift or jump)
        else: held = 0.0; last_t = tgt
        err = tgt - cur
        if not moving and abs(err) > dz: moving = True
        if moving and abs(err) < 0.25 * dz: moving = False
        if moving:
            vmax = (1.6 if abs(err) > 0.9 * cw else 0.45) * cw / 20.0   # fast pan only for a speaker switch
            step_px = max(-vmax, min(vmax, 0.12 * err))
            cur += step_px
        path.append(cur)
    out = []
    for j in range(int(dur / step) + 2):
        t = j * step; k = min(int(t * 20), len(path) - 1)
        out.append((round(t, 3), max(0.0, min(W - cw, path[k] - cw / 2))))
    return out

def analyse(video, dur):
    """Detect + choose the speaker once per clip. -> {'ok': bool, 'targets': [(x, y) | None] per sample in source px, 'W', 'H', 'info'}. Never raises."""
    an = {"ok": False, "targets": [], "W": 0, "H": 0, "info": ""}
    try:
        import cv2, numpy as np
        frames, sw, sh, dw, dh = _read_frames(video, dur)
        an.update(W=sw, H=sh)
        if len(frames) < 3: an["info"] = "too few frames"; return an
        kind, det = _detector(dw, dh)
        scale = sw / dw; per, prev = [], None; seen = 0
        for fr in frames:
            gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
            if kind == "yunet": det.setInputSize((dw, dh))
            faces = _faces(kind, det, fr, gray)
            for f in faces:
                mx, my, mw, mh = [int(max(0, v)) for v in f["mouth"]]
                patch = gray[my:my + max(4, mh), mx:mx + max(4, mw)].astype(np.float32)
                f["act"] = 0.0
                if prev is not None and patch.size:
                    pp = prev[my:my + max(4, mh), mx:mx + max(4, mw)].astype(np.float32)
                    if pp.shape == patch.shape: f["act"] = float(np.abs(patch - pp).mean())
            seen += 1 if faces else 0
            per.append(faces); prev = gray
        if seen < max(3, 0.2 * len(frames)):
            an["info"] = f"faces found in only {seen}/{len(frames)} samples"; return an
        tg = pick_targets(per, dw)
        an["targets"] = [None if v is None or v[0] is None else (v[0] * scale, v[1] * scale, v[2] * scale) for v in tg]
        multi = sum(1 for f in per if len(f) > 1)
        an["faces"] = [[(f["cx"] * scale, f["cy"] * scale, f["h"] * scale, f["act"]) for f in fs] for fs in per]   # every face per sample, source px
        an.update(ok=True, info=f"{kind}, faces in {seen}/{len(frames)} samples, {multi} with 2+ faces")
        return an
    except Exception as e:
        an["ok"] = False; an["info"] = f"tracking failed ({type(e).__name__}: {str(e)[:100]})"
        log(an["info"]); return an

def make_plan(an, cw, ch, dur, track_y=False):
    """Crop window cw x ch inside the source, following the speaker. Same smoothing for every ratio: EMA + deadzone + max pan speed.
    -> {'mode': 'tracked'|'center'|'full', 'keys': [(t, x)], 'ykeys': [(t, y)] | None, 'cw', 'ch', 'info'}"""
    plan = {"mode": "center", "keys": None, "ykeys": None, "cw": cw, "ch": ch, "info": an.get("info", "")}
    try:
        if not an.get("ok"): return plan
        W, H = an["W"], an["H"]
        if cw > W or ch > H: plan["info"] += "; crop larger than source"; return plan
        xs = [None if v is None else v[0] for v in an["targets"]]
        keys = smooth_path(xs, 1.0 / SAMPLE_FPS, cw, W, dur)
        if keys is None: plan["info"] += "; no usable face"; return plan
        plan.update(mode="tracked", keys=keys)
        cys = sorted(v[1] for v in an["targets"] if v is not None); hs = sorted(v[2] for v in an["targets"] if v is not None)
        plan["face_src"] = (cys[len(cys) // 2], hs[len(hs) // 2])   # median face centre-y and height in source px, used to place captions clear of the face
        if track_y and ch < H:
            ys = [None if v is None else v[1] + 0.1 * ch for v in an["targets"]]   # keep the face in the upper-middle of the frame, not dead centre
            plan["ykeys"] = smooth_path(ys, 1.0 / SAMPLE_FPS, ch, H, dur)
        plan["info"] += f", pan {min(k[1] for k in keys):.0f}-{max(k[1] for k in keys):.0f}px"
        return plan
    except Exception as e:
        plan.update(mode="center", keys=None, ykeys=None); plan["info"] = f"tracking failed ({type(e).__name__}: {str(e)[:100]})"
        log(plan["info"]); return plan

def crop_x_expr(keys):
    """ffmpeg expression for a piecewise-linear x(t) through the keyframes (commas escaped for a filtergraph)."""
    terms = []
    for (t0, x0), (t1, x1) in zip(keys, keys[1:]):
        if t1 <= t0: continue
        terms.append(f"gte(t,{t0:.2f})*lt(t,{t1:.2f})*({x0:.1f}+({x1 - x0:.2f})*(t-{t0:.2f})/{t1 - t0:.2f})")
    terms.append(f"gte(t,{keys[-1][0]:.2f})*{keys[-1][1]:.1f}")
    def tree(ts):   # balanced parentheses: ffmpeg's expression parser nests ~100 deep at most, a flat sum of 100+ terms fails
        if len(ts) == 1: return ts[0]
        m = len(ts) // 2
        return "(" + tree(ts[:m]) + "+" + tree(ts[m:]) + ")"
    return tree(terms)


def detect_split(an, sw, sh, min_share=0.2):
    """Two distinct speakers in the SAME frame, reliably? -> None or {'A': {'xs','cy','h'}, 'B': {...}, 'ch', 'cw', 'sep', 'why'}; A = left person (top panel), B = right (bottom).
    Needs: two stable slots (1-D clustering of face x), both present in >= 50% of samples and together in >= 40%, similar size, big enough, apart from each other, and both
    actually speaking (>= min_share of the mouth activity each). Alternating single-person shots never qualify (the two are never in frame together)."""
    try:
        faces = an.get("faces") or []
        n = len(faces)
        if not an.get("ok") or n < 8: return None
        allx = sorted(f[0] for fs in faces for f in fs)
        if len(allx) < 8: return None
        c1, c2 = allx[len(allx) // 6], allx[-1 - len(allx) // 6]
        if c2 - c1 < 0.12 * sw: return None
        for _ in range(8):   # 1-D k-means, k=2
            g1 = [x for x in allx if abs(x - c1) <= abs(x - c2)]; g2 = [x for x in allx if abs(x - c1) > abs(x - c2)]
            if not g1 or not g2: return None
            c1, c2 = sum(g1) / len(g1), sum(g2) / len(g2)
        sep = c2 - c1
        slot = {0: [], 1: []}; act = {0: 0.0, 1: 0.0}
        xs = {0: [None] * n, 1: [None] * n}
        ys = {0: [], 1: []}; hs = {0: [], 1: []}
        for i, fs in enumerate(faces):
            best = {}
            for f in fs:
                k = 0 if abs(f[0] - c1) <= abs(f[0] - c2) else 1
                if abs(f[0] - (c1, c2)[k]) > 0.45 * sep: continue
                if k not in best or f[2] > best[k][2]: best[k] = f   # largest face in the slot
            for k, f in best.items():
                xs[k][i] = f[0]; ys[k].append(f[1]); hs[k].append(f[2]); act[k] += f[3]
        pres = {k: sum(v is not None for v in xs[k]) / n for k in (0, 1)}
        both = sum(1 for i in range(n) if xs[0][i] is not None and xs[1][i] is not None) / n
        if min(pres.values()) < 0.5 or both < 0.4: return None
        med = lambda v: sorted(v)[len(v) // 2]
        h0, h1 = med(hs[0]), med(hs[1])
        if not (0.5 <= h0 / h1 <= 2.0) or min(h0, h1) < 0.07 * sh or max(h0, h1) > 0.45 * sh: return None
        tot = act[0] + act[1]
        if tot <= 0 or min(act[0], act[1]) / tot < min_share: return None
        fh = (h0 + h1) / 2
        ch = min(float(sh), max(0.45 * sh, 3.0 * fh)); ch = int(ch // 2 * 2)
        cw = int(ch * 9 / 8 // 2 * 2)   # panel 1080x960
        if cw > sw or sep < 0.7 * cw: return None
        A = {"xs": _median(xs[0]), "cy": med(ys[0]), "h": h0}; B = {"xs": _median(xs[1]), "cy": med(ys[1]), "h": h1}
        return {"A": A, "B": B, "ch": ch, "cw": cw, "sep": sep, "why": f"two speakers in frame (present {pres[0]:.0%}/{pres[1]:.0%}, together {both:.0%}, speech share {act[0]/tot:.0%}/{act[1]/tot:.0%})"}
    except Exception as e:
        log("split detection failed:", repr(e)[:120]); return None
