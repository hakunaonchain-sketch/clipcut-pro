"""ClipCut Pro edit list: an optional cold-open teaser (the clip's boldest line, played first), then the moment with pauses, filler and off-topic
asides removed. All boundaries sit in the gaps between words; every join gets a short audio fade (render._cut_graph)."""
import re

def _gap_bounds(words, a, b):
    """Shrink/extend an absolute span [a, b] to word gaps: start 80 ms before the first word inside it, end 120 ms after the last one."""
    inside = [w for w in words if a - 0.05 <= (w["start"] + w["end"]) / 2 <= b + 0.05]
    if not inside: return None
    i0, i1 = words.index(inside[0]), words.index(inside[-1])
    lo = inside[0]["start"] - 0.08
    if i0 > 0: lo = max(lo, (words[i0 - 1]["end"] + inside[0]["start"]) / 2)
    hi = inside[-1]["end"] + 0.12
    if i1 + 1 < len(words): hi = min(hi, (inside[-1]["end"] + words[i1 + 1]["start"]) / 2)
    return lo, hi

def build(words, t0, t1, pause_cuts=(), tangents=(), open_span=None, teaser=True, max_len=58.0):
    """-> (segs, info). segs: [(a, b)] relative to t0 in play order. info: {"teaser": bool, "removed_s": float, "tangent_s": float}."""
    dur = t1 - t0
    cuts = [tuple(c) for c in pause_cuts]
    tang = 0.0
    for a, b in tangents or []:
        g = _gap_bounds(words, a, b)
        if g and g[0] - t0 > 1.0 and g[1] - t0 < dur - 1.0:
            cuts.append((g[0] - t0, g[1] - t0)); tang += g[1] - g[0]
    cuts.sort(); merged = []
    for a, b in cuts:
        if merged and a <= merged[-1][1]: merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
        else: merged.append((max(0.0, a), min(dur, b)))
    segs, pos = [], 0.0
    for a, b in merged:
        if a - pos > 0.05: segs.append((pos, a))
        pos = max(pos, b)
    if dur - pos > 0.05: segs.append((pos, dur))
    body = sum(b - a for a, b in segs)
    info = {"teaser": False, "removed_s": dur - body, "tangent_s": tang}
    if teaser and open_span:
        g = _gap_bounds(words, *open_span)
        if g and g[0] - t0 > 2.5 and 1.0 <= g[1] - g[0] <= 9.0 and body + (g[1] - g[0]) <= max_len:
            segs = [(g[0] - t0, g[1] - t0)] + segs; info["teaser"] = True
    return segs, info

def remap(words, t0, segs):
    """Words on the final timeline (teaser words appear twice: once in the teaser, once in place)."""
    out, pos = [], 0.0
    for a, b in segs:
        for w in words:
            s, e = w["start"] - t0, w["end"] - t0
            if a - 0.02 <= (s + e) / 2 <= b + 0.02:
                out.append({**w, "start": max(0.0, s - a) + pos, "end": min(b - a, e - a) + pos})
        pos += b - a
    return out

def dead_space(new_words, gap=0.4):
    """(pauses over `gap` s left in the final cut, filler words left)."""
    pauses = sum(1 for x, y in zip(new_words, new_words[1:]) if y["start"] - x["end"] > gap)
    fill = sum(1 for w in new_words if re.fullmatch(r"(um+|uh+|uhm|erm?|hmm+|mm+)[,.?!]*", w["word"].strip().lower()))
    return pauses, fill

def _ts(t):
    ms = int(round(t * 1000)); return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"

def srt(new_words, max_chars=42, max_s=3.5):
    """Readable cues: one line up to 42 characters, up to 3.5 s, broken at sentence/clause ends and pauses. Words exactly as transcribed."""
    cues, cur = [], []
    for i, w in enumerate(new_words):
        cur.append(w)
        text = " ".join(x["word"].strip() for x in cur)
        nxt = new_words[i + 1] if i + 1 < len(new_words) else None
        brk = nxt is None or re.search(r"[.?!,;:]$", w["word"].strip()) or (nxt["start"] - w["end"] > 0.5) \
              or len(text + " " + nxt["word"].strip()) > max_chars or nxt["end"] - cur[0]["start"] > max_s
        if brk: cues.append((cur[0]["start"], max(w["end"], cur[0]["start"] + 0.3), text)); cur = []
    out = []
    for k, (a, b, t) in enumerate(cues, 1):
        if k < len(cues): b = min(b, cues[k][0])
        out.append(f"{k}\n{_ts(a)} --> {_ts(b)}\n{t}\n")
    return "\n".join(out)
