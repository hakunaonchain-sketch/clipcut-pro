"""16:9 (1280x720) X thumbnail generator for ClipCut Pro clips.

Picks the best frame of a delivered clip (sharp, clear face, eyes open, not a transition), writes a
bold 3-5 word hook over it without covering the face, and puts that thumbnail on the first ~0.3 s of
the clip so X shows it as the video preview.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

THUMB_W, THUMB_H = 1280, 720
HOLD_S = 0.3
FONT_PATH = Path(__file__).resolve().parent.parent / "fonts" / "Poppins-Black.ttf"
HIGHLIGHT = (255, 214, 10)
WHITE = (255, 255, 255)


class ThumbnailError(RuntimeError):
    pass


def probe(path: str | Path) -> Dict[str, Any]:
    cmd = ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if p.returncode != 0:
        raise ThumbnailError(f"ffprobe failed: {(p.stderr or '')[-300:]}")
    data = json.loads(p.stdout or "{}")
    v = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), None)
    a = next((s for s in data.get("streams", []) if s.get("codec_type") == "audio"), None)
    if not v:
        raise ThumbnailError("clip has no video stream")
    num, _, den = str(v.get("avg_frame_rate") or v.get("r_frame_rate") or "30/1").partition("/")
    try:
        fps = float(num) / float(den or 1)
    except (ValueError, ZeroDivisionError):
        fps = 30.0
    dur = float(data.get("format", {}).get("duration") or v.get("duration") or 0.0)
    return {
        "width": int(v["width"]), "height": int(v["height"]), "fps": fps or 30.0, "duration": dur,
        "has_audio": a is not None,
        "video_bitrate": int(v.get("bit_rate") or data.get("format", {}).get("bit_rate") or 0),
    }


@dataclass
class FrameScore:
    t: float
    sharp: float
    faces: List[Tuple[int, int, int, int]] = field(default_factory=list)
    frontal: bool = False
    eyes_open: Optional[bool] = None
    face_sharp: float = 0.0
    smile: bool = False
    scene_cut: bool = False
    dark: float = 0.0
    score: float = 0.0


def _cascades():
    import cv2
    base = cv2.data.haarcascades
    return {k: cv2.CascadeClassifier(base + n) for k, n in {
        "frontal": "haarcascade_frontalface_default.xml",
        "alt2": "haarcascade_frontalface_alt2.xml",
        "profile": "haarcascade_profileface.xml",
        "eye": "haarcascade_eye_tree_eyeglasses.xml",
        "smile": "haarcascade_smile.xml",
    }.items()}


def _detect_faces(gray, casc) -> Tuple[List[Tuple[int, int, int, int]], bool]:
    import cv2
    h, w = gray.shape[:2]
    min_side = max(30, int(h * 0.10))
    eq = cv2.equalizeHist(gray)
    found: List[Tuple[int, int, int, int]] = []
    for key in ("alt2", "frontal"):
        for (x, y, fw, fh) in casc[key].detectMultiScale(eq, 1.1, 6, minSize=(min_side, min_side)):
            found.append((int(x), int(y), int(fw), int(fh)))
        if found:
            break
    if found:
        merged: List[Tuple[int, int, int, int]] = []
        for f in sorted(found, key=lambda f: -f[2] * f[3]):
            cx, cy = f[0] + f[2] / 2, f[1] + f[3] / 2
            if not any(abs(cx - (m[0] + m[2] / 2)) < m[2] * 0.5 and abs(cy - (m[1] + m[3] / 2)) < m[3] * 0.5 for m in merged):
                merged.append(f)
        return merged, True
    prof = [tuple(int(v) for v in f) for f in casc["profile"].detectMultiScale(eq, 1.1, 6, minSize=(min_side, min_side))]
    if not prof:
        flipped = cv2.flip(eq, 1)
        for (x, y, fw, fh) in casc["profile"].detectMultiScale(flipped, 1.1, 6, minSize=(min_side, min_side)):
            prof.append((int(w - x - fw), int(y), int(fw), int(fh)))
    return prof, False


def _eyes_and_smile(gray, face, casc) -> Tuple[Optional[bool], bool]:
    x, y, w, h = face
    roi = gray[max(0, y):y + int(h * 0.62), max(0, x):x + w]
    if roi.size == 0:
        return None, False
    eyes = casc["eye"].detectMultiScale(roi, 1.1, 4, minSize=(max(8, w // 11), max(8, h // 11)))
    mouth = gray[y + int(h * 0.55):y + h, x:x + w]
    smile = False
    if mouth.size:
        smile = len(casc["smile"].detectMultiScale(mouth, 1.6, 20, minSize=(max(15, w // 4), max(10, h // 6)))) > 0
    return len(eyes) >= 1, smile


def _lap_var(img) -> float:
    import cv2
    if img.size == 0:
        return 0.0
    return float(cv2.Laplacian(img, cv2.CV_64F).var())


def sample_frames(video: str | Path, max_samples: int = 80) -> List[Tuple[float, Any]]:
    import cv2
    dur = probe(video)["duration"]
    if dur <= 0:
        raise ThumbnailError("could not read clip duration")
    start, end = min(0.4, dur * 0.05), max(dur - 0.4, dur * 0.95)
    n = int(max(6, min(max_samples, (end - start) / 0.35)))
    cap = cv2.VideoCapture(str(video))
    out = []
    try:
        for t in np.linspace(start, end, n):
            cap.set(cv2.CAP_PROP_POS_MSEC, float(t) * 1000.0)
            ok, frame = cap.read()
            if ok and frame is not None:
                out.append((float(t), frame))
    finally:
        cap.release()
    if not out:
        raise ThumbnailError("could not read any frames from the clip")
    return out


def score_frames(frames: List[Tuple[float, Any]], casc=None) -> List[FrameScore]:
    import cv2
    casc = casc or _cascades()
    scored: List[FrameScore] = []
    prev_hist = None
    for t, fr in frames:
        small = cv2.resize(fr, (640, max(1, int(640 * fr.shape[0] / fr.shape[1]))))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        hist = cv2.calcHist([small], [0, 1, 2], None, [8, 8, 8], [0, 256] * 3)
        cv2.normalize(hist, hist)
        cut = prev_hist is not None and cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL) < 0.6
        prev_hist = hist
        fs = FrameScore(t=t, sharp=_lap_var(gray), scene_cut=bool(cut), dark=float((gray < 28).mean()))
        faces, frontal = _detect_faces(gray, casc)
        fs.faces, fs.frontal = faces, frontal
        if faces:
            x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
            fs.face_sharp = _lap_var(gray[max(0, y):y + h, max(0, x):x + w])
            if frontal:
                fs.eyes_open, fs.smile = _eyes_and_smile(gray, (x, y, w, h), casc)
        scored.append(fs)

    med_sharp = float(np.median([s.sharp for s in scored])) or 1.0
    face_sharps = [s.face_sharp for s in scored if s.faces]
    med_face = float(np.median(face_sharps)) if face_sharps else 1.0
    any_face = bool(face_sharps)
    max_face = max([max(f[3] for f in s.faces) for s in scored if s.faces] or [1])
    min_dark = float(np.percentile([s.dark for s in scored], 10))
    for i, s in enumerate(scored):
        sc = 0.0
        if s.faces:
            main = max(s.faces, key=lambda f: f[2] * f[3])
            # prefer close-ups: a face much smaller than the biggest face seen in the clip is
            # usually a split-screen / picture-in-picture layout
            sc += 3.0 + 3.0 * (main[3] / max_face) ** 2
            sc += 1.5 * min(2.0, s.face_sharp / (med_face or 1.0))
            if not s.frontal:
                sc -= 0.8
            if s.eyes_open is True:
                sc += 1.5
            elif s.eyes_open is False:
                sc -= 2.5
            if s.smile:
                sc += 0.5
        elif any_face:
            sc -= 2.0
        sc += 1.0 * min(2.0, s.sharp / med_sharp)
        if s.sharp < 0.45 * med_sharp:
            sc -= 3.0
        if s.scene_cut or (i + 1 < len(scored) and scored[i + 1].scene_cut):
            sc -= 2.0
        if s.dark > min_dark + 0.18:
            sc -= 3.0  # black panels / letterbox layouts
        s.score = sc
    return scored


def choose_best_frame(video: str | Path) -> Tuple[Any, FrameScore, Dict[str, Any]]:
    import cv2
    casc = _cascades()
    frames = sample_frames(video)
    scored = score_frames(frames, casc)
    bi = max(range(len(scored)), key=lambda i: scored[i].score)
    best = scored[bi]
    full = frames[bi][1]
    faces_full, _ = _detect_faces(cv2.cvtColor(full, cv2.COLOR_BGR2GRAY), casc)
    debug = {"samples": len(scored), "any_face": any(bool(s.faces) for s in scored), "best_t": round(best.t, 2),
             "best_score": round(best.score, 2), "eyes_open": best.eyes_open, "faces": len(faces_full)}
    chosen = FrameScore(**{**best.__dict__, "faces": faces_full})
    return full, chosen, debug


# --------------------------------------------------------------------------- hook text

_STOP = set("""a an the and or but so if of to in on at for with from by as is are was were be been being it its it's this that
these those i you he she we they me him her us them my your his our their there here what which who whom whose when where why how
not no yes do does did done have has had can could will would shall should may might must just like really very about into than
then too also only even still up down out over again more most some any all each every one get got go going went know think said
say says yeah okay ok um uh right well now because""".split())


def _tokens(text: str) -> List[str]:
    return re.findall(r"[a-z0-9$%']+", (text or "").lower().replace("\u2019", "'"))


def hook_is_grounded(hook: str, source_text: str) -> bool:
    """Every number and every capitalised name in the hook must appear in the source text."""
    src_tokens = _tokens(source_text)
    src_words = set(src_tokens)
    src_digits = " ".join(src_tokens).replace(",", "")
    for num in re.findall(r"\d[\d,.]*", hook):
        if num.strip(".,").replace(",", "") not in src_digits:
            return False
    for i, w in enumerate(hook.split()):
        core = re.sub(r"[^A-Za-z'\-]", "", w.replace("\u2019", "'"))
        if not core or i == 0:
            continue
        if core[0].isupper() and core.lower() not in _STOP:
            low = core.lower()
            base = low[:-2] if low.endswith("'s") else low
            joined = {w.replace("'", "") for w in src_words}
            if low not in src_words and base not in src_words and base.replace("'", "") not in joined:
                return False
    return True


def _clean_hook(h: Any) -> str:
    h = re.sub(r"\s+", " ", str(h or "")).strip().strip('"\u201c\u201d')
    h = h.replace("\u2019", "'").replace("#", "")
    h = "".join(ch for ch in h if ord(ch) < 0x2190)  # drop emojis
    return h.strip().rstrip(".!,")


_NAME_STOP = {"The", "Podcast", "Show", "Interview", "Official", "Clip", "Clips", "With", "On", "And"}


def guess_names(title: str = "", caption: str = "") -> List[str]:
    """Recognisable person names: leading capitalised words of the caption, then of the title."""
    names: List[str] = []
    for text in (caption, title):
        m = re.match(r"\s*([A-Z][a-zA-Z'\-]+(?:\s+[A-Z][a-zA-Z'\-]+){0,2})", text or "")
        if m:
            parts = [p for p in m.group(1).split() if p not in _NAME_STOP]
            if parts and " ".join(parts) not in names:
                names.append(" ".join(parts))
    return names


def fallback_hook(transcript: str, names: Sequence[str] = (), caption: str = "") -> str:
    """Deterministic 3-5 word hook. Prefers the caption's opening words (already a hook), else transcript words."""
    if caption:
        first = re.split(r"[.!?\n]", caption.strip())[0]
        words = re.findall(r"[A-Za-z0-9'$]+", first)
        if len(words) >= 3:
            take = words[:5]
            while len(take) > 3 and take[-1].lower() in _STOP:
                take = take[:-1]
            return " ".join(take)
    name = names[0] if names else ""
    words = [w for w in re.findall(r"[A-Za-z']+", transcript or "") if w.lower() not in _STOP and len(w) > 3]
    picked: List[str] = []
    for w in words:
        if w.lower() not in [p.lower() for p in picked] and w.lower() not in name.lower().split():
            picked.append(w.capitalize())
        if len(picked) >= (5 - len(name.split()) if name else 4):
            break
    parts = (name.split() if name else []) + picked
    parts = parts[:5]
    fillers = ["The", "Untold", "Story"]
    while len(parts) < 3:
        parts.append(fillers[len(parts)])
    return " ".join(parts)


def generate_hook(transcript: str, caption: str = "", title: str = "", speaker: str = "",
                  names: Optional[Sequence[str]] = None) -> Dict[str, str]:
    """Ask Groq (shared rotation) for a 3-5 word thumbnail hook; fall back deterministically."""
    names = list(names) if names is not None else guess_names(title, caption)
    source = " ".join([transcript or "", caption or "", title or "", speaker or "", " ".join(names)])
    system = (
        "You write thumbnail text for finance, business and celebrity-story podcast clips posted on X. "
        'Return JSON only: {"hook": "...", "highlight": "..."}. '
        "Rules: the hook is 3 to 5 words, Title Case, and creates curiosity about the story (money, loss, a turning point, a confession). "
        "Use the recognisable person's name when one is given or clearly named in the transcript. "
        "Use ONLY facts, names and numbers that appear in the transcript or caption; never invent numbers, amounts or details. "
        "No hashtags, no emojis, no quotation marks, no full sentence. It must read naturally as a short headline, not a list of keywords. "
        "highlight is the single most powerful word of the hook, copied exactly from it."
    )
    user = (
        f"Source title: {title}\nSpeaker: {speaker}\nKnown names: {', '.join(names) or 'none'}\n"
        f"X caption:\n{caption}\n\nClip transcript (word for word):\n{transcript}\n"
    )
    try:
        from .llm import call_llm_json
        hook = ""
        res: Dict[str, Any] = {}
        prompt = user
        for attempt in range(3):
            res = call_llm_json(system, prompt, temperature=0.6, timeout=60,
                                validator=lambda d: isinstance(d, dict) and bool(str(d.get("hook") or "").strip()))
            hook = _clean_hook(res.get("hook", ""))
            if 3 <= len(hook.split()) <= 5 and hook_is_grounded(hook, source):
                break
            prompt = (user + f'\nYour previous hook "{hook}" was rejected: it must be 3-5 words and every name and '
                      "number in it must appear in the transcript or caption. Write a different, natural-sounding hook.")
        if 3 <= len(hook.split()) <= 5 and hook_is_grounded(hook, source):
            hl = _clean_hook(res.get("highlight", "")).split()
            hook_words = [w.lower().strip(".,?!'") for w in hook.split()]
            highlight = hl[0] if hl and hl[0].lower().strip(".,?!'") in hook_words else ""
            return {"hook": hook, "highlight": highlight, "source": "groq"}
    except Exception:
        pass
    return {"hook": fallback_hook(transcript or caption, names, caption), "highlight": "", "source": "fallback"}


def pick_highlight(hook: str, highlight: str = "") -> str:
    if highlight:
        return highlight.lower().strip(".,?!'")
    words = hook.split()
    cands = [w for w in words if w.lower().strip(".,?!'") not in _STOP]
    if not cands:
        return words[-1].lower() if words else ""
    nums = [w for w in cands if re.search(r"\d", w)]
    if nums:
        return nums[0].lower().strip(".,?!'")
    return max(cands, key=lambda w: len(w)).lower().strip(".,?!'")



# --------------------------------------------------------------------------- rendering

def _crop_params(src_w: int, src_h: int) -> Tuple[int, int, int, int]:
    target = THUMB_W / THUMB_H
    if src_w / src_h > target + 1e-3:
        cw = int(round(src_h * target))
        return (src_w - cw) // 2, 0, cw, src_h
    if src_w / src_h < target - 1e-3:
        ch = int(round(src_w / target))
        return 0, (src_h - ch) // 2, src_w, ch
    return 0, 0, src_w, src_h


def _fit_canvas(frame):
    import cv2
    h, w = frame.shape[:2]
    cx, cy, cw, ch = _crop_params(w, h)
    frame = frame[cy:cy + ch, cx:cx + cw]
    interp = cv2.INTER_AREA if cw > THUMB_W else cv2.INTER_LANCZOS4
    return cv2.resize(frame, (THUMB_W, THUMB_H), interpolation=interp)


def _wrap(words: List[str], font, max_w: int, draw) -> List[List[str]]:
    lines: List[List[str]] = []
    cur: List[str] = []
    for w in words:
        if cur and draw.textlength(" ".join(cur + [w]), font=font) > max_w:
            lines.append(cur)
            cur = [w]
        else:
            cur.append(w)
    if cur:
        lines.append(cur)
    return lines


def render_thumbnail(frame, faces: Sequence[Tuple[int, int, int, int]], hook: str, highlight: str,
                     out_path: str | Path) -> Dict[str, Any]:
    import cv2
    from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

    src_h, src_w = frame.shape[:2]
    img = Image.fromarray(cv2.cvtColor(_fit_canvas(frame), cv2.COLOR_BGR2RGB)).convert("RGB")
    crop_x, crop_y, cw, ch = _crop_params(src_w, src_h)
    sx, sy = THUMB_W / cw, THUMB_H / ch
    fboxes = [((x - crop_x) * sx, (y - crop_y) * sy, w * sx, h * sy) for (x, y, w, h) in faces]
    # ignore tiny false positives
    fboxes = [f for f in fboxes if f[3] >= THUMB_H * 0.10]

    img = ImageEnhance.Contrast(img).enhance(1.08)
    img = ImageEnhance.Color(img).enhance(1.10)
    draw = ImageDraw.Draw(img)

    words = hook.split()
    side = "left"
    if fboxes:
        main = max(fboxes, key=lambda f: f[2] * f[3])
        side = "right" if main[0] + main[2] / 2 < THUMB_W * 0.52 else "left"
    margin = 60
    block_w = 590 if fboxes else 860

    size = 124
    while True:
        font = ImageFont.truetype(str(FONT_PATH), size)
        lines = _wrap(words, font, block_w, draw)
        widest = max(draw.textlength(" ".join(l), font=font) for l in lines)
        if (len(lines) <= 3 and widest <= block_w) or size <= 52:
            break
        size -= 4
    line_h = int(size * 1.14)
    total_h = line_h * len(lines)
    x_left = margin if side == "left" else THUMB_W - margin - int(widest)
    y_top = (THUMB_H - total_h) // 2 - 8

    tx0, tx1 = x_left - 16, x_left + widest + 16

    def overlaps(y0: int, xa: float = tx0, xb: float = tx1) -> bool:
        for (fx, fy, fw, fh) in fboxes:
            # Haar boxes include some margin around the face; inset them so near-misses don't count
            ix, iy, iw, ih = fx + fw * 0.08, fy + fh * 0.05, fw * 0.84, fh * 0.95
            if ix < xb and ix + iw > xa and iy < y0 + total_h + 8 and iy + ih > y0 - 8:
                return True
        return False

    if overlaps(y_top):
        # narrow the text column so it stays beside the face, keeping the type as large as possible
        for bw in range(block_w - 30, 300, -30):
            size2 = 124
            while True:
                font2 = ImageFont.truetype(str(FONT_PATH), size2)
                lines2 = _wrap(words, font2, bw, draw)
                widest2 = max(draw.textlength(" ".join(l), font=font2) for l in lines2)
                if (len(lines2) <= 3 and widest2 <= bw) or size2 <= 52:
                    break
                size2 -= 4
            xl2 = margin if side == "left" else THUMB_W - margin - int(widest2)
            if not overlaps((THUMB_H - int(size2 * 1.14) * len(lines2)) // 2 - 8, xl2 - 16, xl2 + widest2 + 16):
                block_w, size, font, lines, widest, x_left = bw, size2, font2, lines2, widest2, xl2
                line_h = int(size * 1.14)
                total_h = line_h * len(lines)
                y_top = (THUMB_H - total_h) // 2 - 8
                tx0, tx1 = x_left - 16, x_left + widest + 16
                break

    # dark gradient behind the text side
    grad = Image.new("L", (THUMB_W, THUMB_H), 0)
    gd = ImageDraw.Draw(grad)
    span = int(min(THUMB_W, widest + 300))
    for i in range(span):
        a = int(200 * (1 - i / span) ** 1.25)
        x = i if side == "left" else THUMB_W - 1 - i
        gd.line([(x, 0), (x, THUMB_H)], fill=a)
    vg = Image.new("L", (THUMB_W, THUMB_H), 0)
    vd = ImageDraw.Draw(vg)
    for j in range(210):
        vd.line([(0, THUMB_H - 1 - j), (THUMB_W, THUMB_H - 1 - j)], fill=int(175 * (1 - j / 210) ** 1.2))
        vd.line([(0, j), (THUMB_W, j)], fill=int(50 * (1 - j / 150)))
    dark = Image.new("RGB", (THUMB_W, THUMB_H), (5, 7, 12))
    img = Image.composite(dark, img, grad)
    img = Image.composite(dark, img, vg)

    hl = pick_highlight(hook, highlight)
    positions = []
    y = y_top
    for line in lines:
        lw = draw.textlength(" ".join(line), font=font)
        x = x_left if side == "left" else x_left + widest - lw
        for w in line:
            positions.append((x, y, w))
            x += draw.textlength(w + " ", font=font)
        y += line_h

    stroke = max(6, size // 12)
    shadow = Image.new("RGBA", img.size, (0, 0, 0, 0))
    sd = ImageDraw.Draw(shadow)
    for (x, y, w) in positions:
        sd.text((x + 5, y + 8), w, font=font, fill=(0, 0, 0, 210), stroke_width=stroke + 2, stroke_fill=(0, 0, 0, 210))
    shadow = shadow.filter(ImageFilter.GaussianBlur(8))
    img = Image.alpha_composite(img.convert("RGBA"), shadow)
    d = ImageDraw.Draw(img)
    for (x, y, w) in positions:
        colour = HIGHLIGHT if w.lower().strip(".,?!'") == hl else WHITE
        d.text((x, y), w, font=font, fill=colour, stroke_width=stroke, stroke_fill=(0, 0, 0))

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    img.convert("RGB").save(out, "JPEG", quality=93, optimize=True)
    return {"side": side, "font_size": size, "lines": [" ".join(l) for l in lines], "highlight": hl,
            "text_box": [round(tx0), round(y_top), round(tx1), round(y_top + total_h)],
            "faces": [tuple(round(v) for v in f) for f in fboxes]}


# --------------------------------------------------------------------------- clip with thumbnail opening

def stamp_thumbnail_on_clip(clip: str | Path, thumb: str | Path, out_path: str | Path, hold_s: float = HOLD_S) -> Dict[str, Any]:
    """Copy of the clip whose first ~hold_s seconds show the thumbnail.

    The thumbnail replaces the opening frames instead of being inserted, so duration is unchanged, the
    audio is stream-copied (in sync, nothing delayed, no added silence) and a clip under 60 s stays under 60 s.
    """
    info = probe(clip)
    w, h, fps = info["width"], info["height"], info["fps"] or 30.0
    hold_frames = max(1, int(round(hold_s * fps)))
    vbr = info["video_bitrate"] or 3000000
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-i", str(clip),
        "-loop", "1", "-framerate", f"{fps:.6f}", "-i", str(thumb),
        "-filter_complex",
        f"[1:v]scale={w}:{h}:force_original_aspect_ratio=decrease:flags=lanczos,"
        f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,setsar=1,format=yuv420p[t];"
        f"[0:v][t]overlay=0:0:eof_action=repeat:enable='lt(n,{hold_frames})',format=yuv420p[v]",
        "-map", "[v]", "-map", "0:a?",
        "-c:v", "libx264", "-preset", os.environ.get("EXPORT_PRESET", "veryfast") or "veryfast",
        "-b:v", str(vbr), "-maxrate", str(int(vbr * 1.5)), "-bufsize", str(vbr * 2),
        "-pix_fmt", "yuv420p", "-fps_mode", "passthrough", "-t", f"{info['duration']:.3f}",
    ]
    if info["has_audio"]:
        cmd += ["-c:a", "copy"]
    cmd += ["-movflags", "+faststart", str(out_path)]
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    if p.returncode != 0 or not Path(out_path).exists():
        raise ThumbnailError(f"ffmpeg failed: {(p.stderr or '')[-300:]}")
    out = probe(out_path)
    return {"width": out["width"], "height": out["height"], "duration": out["duration"], "hold_frames": hold_frames}


def make_thumbnail(clip: str | Path, out_dir: str | Path, transcript: str = "", caption: str = "", title: str = "",
                   speaker: str = "", names: Optional[Sequence[str]] = None, hook: Optional[Dict[str, str]] = None,
                   stem: str = "thumbnail") -> Dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    frame, fs, debug = choose_best_frame(clip)
    hk = hook or generate_hook(transcript, caption, title, speaker, names)
    thumb_path = out_dir / f"{stem}_16x9.jpg"
    layout = render_thumbnail(frame, fs.faces, hk["hook"], hk.get("highlight", ""), thumb_path)
    clip_path = out_dir / f"{stem}_clip_with_thumbnail.mp4"
    stamped = stamp_thumbnail_on_clip(clip, thumb_path, clip_path)
    return {"thumbnail": str(thumb_path), "clip": str(clip_path), "hook": hk["hook"], "hook_source": hk.get("source"),
            "frame": debug, "layout": layout, "stamped": stamped}

