"""Gentle pause removal. Pauses longer than MIN_GAP between two words are shortened so that PAD seconds of the original remain on each side.
Cuts are only made where the audio is really quiet (ffmpeg silencedetect), so a wrong Whisper word time can never cut speech.
At most MAX_SHARE of the clip is removed (longest pauses first) so the pacing stays natural. Never raises: no trimming on any problem."""
import re, subprocess, sys

MIN_GAP, PAD, MAX_SHARE, MIN_CUT = 0.6, 0.14, 0.20, 0.15
NOISE_DB = -32

def log(*a): print(*a, file=sys.stderr, flush=True)

def silences(src, t0, t1):
    """Quiet intervals (seconds relative to t0, lasting >= 0.25 s) in source[t0:t1]."""
    p = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-ss", f"{t0:.3f}", "-to", f"{t1:.3f}", "-i", str(src), "-vn", "-af",
                        f"silencedetect=noise={NOISE_DB}dB:d=0.25", "-f", "null", "-"], capture_output=True, text=True, check=True)
    st = [float(x) for x in re.findall(r"silence_start: (-?[\d.]+)", p.stderr)]
    en = [float(x) for x in re.findall(r"silence_end: ([\d.]+)", p.stderr)]
    if len(st) == len(en) + 1: en.append(t1 - t0)
    return list(zip(st, en))

def plan_cuts(words, t0, t1, quiet=None, min_gap=MIN_GAP, pad=PAD, max_share=MAX_SHARE):
    """words: absolute-time dicts. Returns the list of removed intervals (relative to t0), sorted. quiet=None: trust word gaps only (tests)."""
    ws = [w for w in words if t0 - 0.04 <= (w["start"] + w["end"]) / 2 <= t1 + 0.04]
    cuts = []
    for a, b in zip(ws, ws[1:]):
        if b["start"] - a["end"] <= min_gap: continue
        lo, hi = a["end"] - t0 + pad, b["start"] - t0 - pad
        if hi - lo < MIN_CUT: continue
        if quiet is None: cuts.append((lo, hi)); continue
        for qa, qb in quiet:   # only the part that is both inside the word gap and measured quiet
            x, y = max(lo, qa + 0.03), min(hi, qb - 0.03)
            if y - x >= MIN_CUT: cuts.append((x, y))
    budget = (t1 - t0) * max_share
    keep, used = [], 0.0
    for c in sorted(cuts, key=lambda c: -(c[1] - c[0])):   # longest pauses first, within the budget
        if used + (c[1] - c[0]) <= budget: keep.append(c); used += c[1] - c[0]
    return sorted(keep)

def segments(dur, cuts):
    """Kept intervals (relative to t0) between the removed ones."""
    out, pos = [], 0.0
    for a, b in cuts:
        if a - pos > 0.05: out.append((pos, a))
        pos = b
    if dur - pos > 0.05: out.append((pos, dur))
    return out

def remap(words, t0, cuts):
    """Words re-based to the trimmed clip (start 0). Words never sit inside a cut by construction."""
    out = []
    for w in words:
        s, e = w["start"] - t0, w["end"] - t0
        rm = lambda t: sum(min(b, t) - a for a, b in cuts if t > a)
        out.append({**w, "start": s - rm(s), "end": e - rm(e) if e > s else s - rm(s)})
    return out

def effective_duration(words, t0, t1, i0=None):
    """Clip length after pause removal, estimated from word gaps only (used to choose clips by their final length)."""
    return (t1 - t0) - sum(b - a for a, b in plan_cuts(words, t0, t1))

FILLER = re.compile(r"^(um+|uh+|uhm+|er+m?|erm|ah+|hmm+|mm+|mhm)[,.!?]*$", re.I)

def plan_cuts_raw(words, t0, t1, quiet=None):
    """Raw mode: dead air over 0.45 s is cut down to 0.12 s of the original on each side of the gap (audible breath room, never tighter than ~120 ms),
    up to 45% of the clip, plus standalone filler sounds (um, uh, hmm) of 0.2 s or more. All cuts sit between words; pause cuts also need measured silence."""
    cuts = plan_cuts(words, t0, t1, quiet, min_gap=0.45, pad=0.12, max_share=0.45)
    ws = [w for w in words if t0 - 0.04 <= (w["start"] + w["end"]) / 2 <= t1 + 0.04]
    for i, w in enumerate(ws):
        if not FILLER.match(w["word"].strip()) or w["end"] - w["start"] < 0.2: continue
        lo = w["start"] - t0 - 0.01
        hi = w["end"] - t0 + 0.01
        if i > 0: lo = max(lo, ws[i - 1]["end"] - t0 + 0.02)
        if i + 1 < len(ws): hi = min(hi, ws[i + 1]["start"] - t0 - 0.02)
        if hi - lo >= 0.15 and not any(a < hi and lo < b for a, b in cuts): cuts.append((lo, hi))
    return sorted(cuts)
