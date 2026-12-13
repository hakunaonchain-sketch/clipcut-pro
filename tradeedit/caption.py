"""X caption in the @Yonann format: '<Streamer> says <concrete claim>' (no period, hashtags, emoji or CTA), then 2-4 EXACT quotes
from the transcript, each verified as a contiguous word run. Credit line 'ft. @handle' only with a handle Hakuna gave."""
import re
from . import ocr

def _norm(s): return re.sub(r"[^a-z0-9' ]", "", s.lower()).split()

def verbatim(q, words):
    toks = _norm(q); ws = [x for w in words for x in _norm(w["word"])]
    if len(toks) < 3: return False
    return any(ws[i:i + len(toks)] == toks for i in range(len(ws) - len(toks) + 1))

def _sentences(words):
    out, cur = [], []
    for w in words:
        cur.append(w["word"])
        if re.search(r"[.?!]$", w["word"]) or len(cur) >= 16: out.append(" ".join(cur)); cur = []
    if cur: out.append(" ".join(cur))
    return [s.strip() for s in out if len(s.split()) >= 4]

def make(words, pl, opts, ev):
    name = opts.get("streamer_name") or "The trader"
    s0, s1 = pl["window"]; ww = [w for w in words if s0 - 1 <= w["start"] <= s1 + 1] or words
    text = " ".join(w["word"] for w in ww); notes = []
    nums = {v["text"] for v in pl["numbers_used"].values()}
    tick = "\x24" + pl["coin"]
    g = ocr.gemini_json("Transcript of a crypto streamer during a live trade:\n" + text + "\n\nOn-screen numbers (the only numbers you may use): " + ", ".join(sorted(nums)) +
                        "\nCoin: " + pl["coin"] + ". Outcome: " + ("loss" if pl["loss"] else "profit") + ".\nWrite JSON {\"claim\":\"...\",\"quotes\":[\"...\"]}. claim completes the sentence '" + name +
                        " says ...' with one concrete, true claim from what he says (lowercase start, no period, no hashtags, no emoji, no call to action, "
                        "never invent numbers). quotes: 2-4 EXACT contiguous excerpts copied character for character from the transcript, the strongest lines.")
    quotes, claim = [], None
    if g:
        quotes = [q.strip().strip('"') for q in g.get("quotes", []) if verbatim(q, ww)][:4]
        claim = (g.get("claim") or "").strip().rstrip(".!").strip()
        bad = [n for n in re.findall(r"\x24?\d[\d.,]*%?", claim) if not any(n.strip("\x24") in x for x in nums)]
        if bad or re.search(r"#|https?://|\b(follow|like|subscribe|retweet)\b", claim, re.I): claim = None
    if len(quotes) < 2: quotes = _sentences(ww)[:3]; notes.append("quotes picked without the language model; all are exact transcript lines")
    if not claim:
        if pl["loss"]: claim = "he cut " + tick + " fast instead of letting the loss run"
        elif "pnl" in pl["numbers_used"]: claim = "he locked in " + pl["numbers_used"]["pnl"]["text"] + " on " + tick
        else: claim = "he rode " + tick + " to " + pl["numbers_used"].get("peak", {}).get("text", "a green position")
        notes.append("claim written from the on-screen numbers (no language model available)")
    claim = re.sub(r"\.+$", "", claim)
    cap = name + " says " + claim + "\n\n" + "\n\n".join('"' + q + '"' for q in quotes[:4])
    h = opts.get("streamer")
    credit = ("ft. @" + h.lstrip("@")) if h else None
    if not credit: notes.append("no credit line: send streamer=@handle (X handle) and I'll add 'ft. @handle'")
    return {"caption": cap, "credit": credit, "quotes": quotes, "notes": notes}
