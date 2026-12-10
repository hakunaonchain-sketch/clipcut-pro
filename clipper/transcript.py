"""Plain transcript of a final cut: exactly the words Whisper heard (nothing reworded, added or dropped), with only spacing, punctuation and capitals tidied
and a paragraph break at each long pause. No speaker labels: the bot has no diarization."""
import re

END = (".", "?", "!")

def kept_words(words, t0, t1, cuts=()):
    """Words of the final cut: inside [t0, t1] and not inside a removed interval (cuts are relative to t0)."""
    out = []
    for w in words:
        mid = (w["start"] + w["end"]) / 2
        if not (t0 - 0.04 <= mid <= t1 + 0.04): continue
        if any(a <= mid - t0 <= b for a, b in cuts): continue
        out.append(w)
    return out

def _tidy(par):
    s = " ".join(par)
    s = re.sub(r"\s+([,.;:!?%])", r"\1", s)
    s = re.sub(r"\.{2}(?!\.)", ".", s)                 # Whisper segment ends sometimes come out as '..'
    s = re.sub(r"([,;:])\1+", r"\1", s)
    s = re.sub(r"\bi\b(?=[ ',.?!]|$)", "I", s)
    s = re.sub(r"(^|[.?!]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), s)
    s = s.strip()
    if s and s[-1] not in ".?!…\"'": s = s.rstrip(",;:-") + "."
    return s

def format_transcript(words, para_gap=1.0, hard_gap=2.0):
    """words: dicts with word/start/end, in time order. A new paragraph starts after a sentence end followed by a pause of para_gap s or more, or after any pause of hard_gap s."""
    pars, cur = [], []
    for i, w in enumerate(words):
        t = w["word"].strip()
        if not t: continue
        cur.append(t)
        if i + 1 < len(words):
            gap = words[i + 1]["start"] - w["end"]
            if gap >= hard_gap or (gap >= para_gap and t.endswith(END)): pars.append(cur); cur = []
    if cur: pars.append(cur)
    return "\n\n".join(x for x in (_tidy(p) for p in pars) if x)
