"""Per-clip hook options. The model (when a key is available) writes several options per clip, each with the exact quote it is built from; the code verifies every
option against that clip's own transcript and scores it 0-100 (rubric in hook-research.md, round 2). Verbatim windows lifted from the transcript are the offline fallback.
Hard rejects: numbers/names not in the clip, evidence that is not a real quote from the clip, hedges or negations flipped into flat claims, AI/marketing words,
engagement bait, emoji, wrong length. Across one job the same structure / opening words are penalised so clips don't all sound alike."""
import re
from . import hooks as H

STOP = set("a an the and or but so to of in on at for with is are was were be been it its it's i i'm you your we they he she that this these those what which who as if then than not no do did does have has had my me our their them just like there here would will can could from by about into over also very really more most some any all out up down".split())
WEAK_EDGE = STOP | {"nobody", "anyone", "everyone", "one", "thing", "things", "way", "because", "when", "while", "where", "how", "why"}
OPENERS = set("why how what when who where this these those here inside most every nobody everyone anyone never stop most some many only still even after before another about behind could would should there their they them then than thats".split())
TYPES = ("number_reveal", "contrarian", "authority_reveal", "stakes", "curiosity_gap", "story_open", "plain_claim")
TYPE_PRIOR = {"contrarian": 3, "number_reveal": 3, "curiosity_gap": 2, "authority_reveal": 2, "stakes": 2, "story_open": 2, "plain_claim": 0}   # tiny nudge from the finance-hook data
# AI / marketing wording: rejected unless the speaker actually said it
HYPE = re.compile(r"\b(secret|secrets|ultimate|game[- ]?changer|mind[- ]?blowing|unlock\w*|revolutionary|shocking|insane|incredible|unbelievable|guaranteed|get rich|hacks?|delve|dive into|landscape|unleash|supercharge|elevate|journey|masterclass|explosive|jaw[- ]?dropping|life[- ]?changing|goldmine|blueprint|skyrocket\w*|crushing it|tapestry|testament|realm|navigate|leverage|paradigm|empower\w*|transformative|cutting[- ]?edge|here'?s why|what you need to know|everything you need|the truth about|real reason|nobody (is )?(talking|tells)|no one (is )?(talking|tells)|changes everything|must[- ]know)\b", re.I)
# engagement bait: always rejected
BAIT = re.compile(r"\b(wait for it|watch (this|till|until|to the end)|until the end|part \d|like and (follow|subscribe)|follow (for|me)|subscribe|comment (below|your)|link in (the )?bio|you won'?t believe|blow your mind|what happens next|stay tuned|don'?t (skip|scroll)|before it'?s (too late|deleted|banned)|they don'?t want you)\b", re.I)
GENERIC = re.compile(r"^(the (power|truth|secret|ultimate|hidden|art|science|key) (of|to|behind)|how (to|\w+ (built|changed|works|made))\b|why .* matters|inside |understanding |unlocking |lessons (from|on)|a (deep )?dive)", re.I)
HEDGE = re.compile(r"\b(could|might|may|maybe|probably|perhaps|possibly|i think|i guess|i believe|supposedly|allegedly|seems?|apparently|likely|sort of|kind of)\b", re.I)
NEG = re.compile(r"\b(not|never|no|none|nobody|without|can'?t|won'?t|don'?t|doesn'?t|didn'?t|isn'?t|wasn'?t|aren'?t|couldn'?t|wouldn'?t|shouldn'?t|cannot)\b", re.I)
LOSS = re.compile(r"\b(lose|lost|losing|loss|losses|wrong|mistake|mistakes|fail|failed|risk|cost|costs|broke|crash|crashed|debt|died|fired|bankrupt|scam|trap|never|stop|worst|dead|wiped|rug|ponzi|bubble|collapse|sold|bleed|burn|burned|zero|ruin\w*|owe|owed)\b", re.I)
CONTRAST = re.compile(r"\b(but|instead|still|without|after|before|until|only|even|yet|despite|than)\b", re.I)
GAP = re.compile(r"\b(how|why|what|which|who|this|that one|one thing|the reason|the catch|the problem|the trick|the rule|the mistake|the question)\b", re.I)
Q_START = re.compile(r"^(why|how|what|when|who|is|are|do|does|did|can|could|will|would|should|was|were)\b", re.I)

def _w(t): return re.findall(r"[A-Za-z0-9$%'’.,-]+", t)
def _lc(w): return re.sub(r"[^a-z0-9$%']", "", w.lower())
def content(t): return [x for x in (_lc(w) for w in _w(t)) if x and x not in STOP and len(x) >= 3]
def _stem(x):
    x = re.sub(r"['’]s?$", "", x)
    return x[:5] if len(x) >= 6 else x

def _toks(t): return [x for x in (re.sub(r"[^a-z0-9$%]", "", w.lower()) for w in t.replace("-", " ").split()) if x]

def structure(t):
    s = t.strip()
    if s.endswith("?") or Q_START.match(s): return "question"
    if re.match(r"^if you\b", s, re.I): return "if-you"
    if H.CONTRARIAN.search(s) or re.match(r"^(stop|never|don't|nobody|no one)\b", s, re.I): return "contrarian"
    if H.STORY.match(s) or re.match(r"^(in|back in|by) (19|20)\d\d\b", s, re.I): return "story"
    if H.NUMBER.search(s): return "number"
    if re.search(r"\b[A-Z][a-z]+", s[1:]) or H.NAMES.search(s): return "name"
    return "statement"

LETTER = dict(zip("abcdefghijklmnopqrstuvwxyz", "ay bee see dee ee eff gee aitch eye jay kay el em en oh pee cue ar ess tee you vee double-you ex why zee".split()))
def _spoken(text):
    """Speech-to-text writes the name 'See's' as "C's": read a lone letter + 's as the letter's name so a corrected name still matches the clip."""
    return re.sub(r"\b([A-Za-z])['’]s\b", lambda m: LETTER[m.group(1).lower()] + "'s", text)

def _grounded_numbers(title, clip_text):
    ct = clip_text.lower().replace(",", "")
    words = {"million": "million", "billion": "billion", "trillion": "trillion"}
    for x in re.findall(r"\d[\d,\.]*", title):
        x = x.replace(",", "").strip(".")
        if x and x not in ct: return False
    return True


def _grounded_numbers(title, clip_text):
    ct = clip_text.lower().replace(",", "")
    for x in re.findall(r"\d[\d,\.]*", title):
        x = x.replace(",", "").strip(".")
        if x and x not in ct: return False
    return True

def _evidence_ok(evidence, clip_text):
    """The quoted span must be (nearly) verbatim in the clip: its tokens appear in order as one contiguous run, >= 4 tokens."""
    ev = _toks(evidence or "")
    if len(ev) < 4: return False
    return " ".join(ev) in " ".join(_toks(clip_text))

def score_option(title, clip_text, tail_text="", evidence="", typ=None, used=(), others=()):
    """Returns (total, parts) or (None, reason) when rejected. evidence = exact quote the option is built from (extractive options are their own evidence)."""
    t = re.sub(r"\s+", " ", title).strip().strip("\"'")
    w = t.split()
    if not 4 <= len(w) <= 8: return None, "length"
    for rx in (HYPE,):
        m = rx.search(t)
        if m and not re.search(re.escape(m.group(0)), clip_text, re.I): return None, f"AI/marketing wording '{m.group(0)}' not said in the clip"
    if BAIT.search(t): return None, "engagement bait"
    if GENERIC.match(t): return None, "generic template"
    if not _grounded_numbers(t, clip_text): return None, "number not in clip"
    if re.search(r"[\U0001F300-\U0001FAFF\u2600-\u27BF#@]", t): return None, "emoji/hashtag"
    if re.search(r"!", t): return None, "exclamation mark"
    clip_n = clip_text + " " + _spoken(clip_text)
    ct_words = {_stem(x) for x in content(clip_n)}
    tw = content(t)
    frac = sum(1 for x in tw if _stem(x) in ct_words) / max(1, len(tw))
    caps = [x for x in re.findall(r"\b[A-Z][a-zA-Z'’]{2,}", " ".join(w[1:])) if x.lower() not in STOP]
    if any(c.lower().rstrip("'s’") not in clip_n.lower() for c in caps): return None, "name not in clip"
    w0 = re.sub(r"[^a-z]", "", re.sub(r"['’]s?$", "", re.sub(r"[^A-Za-z'’]", "", w[0])).lower())
    if len(w0) >= 4 and w[0][0].isupper() and w0 not in OPENERS and _stem(w0) not in {_stem(re.sub(r"[^a-z]", "", x)) for x in clip_n.lower().replace("’", "'").split() for x in [re.sub(r"['’]s?$", "", x)]}: return None, "name not in clip"
    if frac < 0.4: return None, f"only {frac:.0%} of key words come from the clip"
    ev = evidence or ""
    if not _evidence_ok(ev, clip_text): return None, "evidence quote is not in the clip"
    if not t.endswith("?") and not HEDGE.search(t):
        evt = _toks(ev); tset = set(content(t))
        for m in HEDGE.finditer(ev):   # only a hedge that sits on the claim the title makes counts
            k = len(_toks(ev[:m.start()]))
            near = {x for x in content(" ".join(evt[max(0, k - 3):k + 6]))}
            if len(near & tset) >= 2: return None, "hedged claim stated as fact"
    if len(_toks(ev)) <= 14 and bool(NEG.search(ev)) != bool(NEG.search(t)) and not t.endswith("?") and frac > 0.6: return None, "negation flipped"
    spec = 0
    if H.NUMBER.search(t): spec += 14
    if H.NAMES.search(t) or re.search(r"\b[A-Z][a-z]{2,}\b", " ".join(w[1:])): spec += 8
    if re.search(r"\$|%|\b(million|billion|trillion)\b", t): spec += 3
    spec = min(25, spec)
    st = structure(t)
    cur = 0
    if t.endswith("?"): cur += 10
    elif Q_START.match(t): cur += 8
    if GAP.search(t): cur += 5
    if CONTRAST.search(t): cur += 5
    if st == "if-you": cur += 5
    cur = min(20, cur)
    ten = min(20, 8 * len(LOSS.findall(t)) + (5 if H.CONTRARIAN.search(t) else 0) + (4 if re.search(r"\b(million|billion|trillion)\b", t) else 0))
    voice = 9
    if len(w) in (5, 6, 7): voice += 3
    if sum(len(x) for x in w) / len(w) <= 6.0: voice += 2
    if re.search(r"[;:—–]|,.*,", t): voice -= 3
    if sum(1 for x in w[1:] if x[:1].isupper() and _lc(x) not in ("i",)) > len(w) // 2 + 1 and not H.NAMES.search(t): voice -= 3   # Title Case Shouting
    if _lc(w[0]) in ("and", "but", "so", "because", "or", "when", "then", "well", "that", "which", "um") or _lc(w[-1]) in WEAK_EDGE: voice -= 6
    if re.search(r"\b(very|really|literally|actually|basically|absolutely)\b", t, re.I): voice -= 2
    voice = max(0, min(15, voice))
    tail = set(content(tail_text))
    truth = 14 * min(1.0, max(0.0, (frac - 0.3) / 0.6)) + (3 if (set(tw) & tail) else 0) + 3
    parts = {"specificity": spec, "curiosity": cur, "tension": ten, "voice": voice, "truth": round(min(20, truth))}
    total = spec + cur + ten + voice + round(min(20, truth)) + TYPE_PRIOR.get(typ or st, 0)
    if st in used: total -= 12
    tl = set(tw)
    for o in others:
        ow = set(content(o))
        if ow and len(tl & ow) / max(1, len(tl | ow)) > 0.5: total -= 15
        if len(o.split()) > 1 and _lc(o.split()[0]) == _lc(w[0]) and _lc(o.split()[1]) == _lc(w[1]): total -= 10
    return max(0, min(100, round(total))), dict(parts, structure=st)

def _smart_case(t):
    t = re.sub(r"(?<![.])\.\.(?![.])", ".", t).strip(" ,;:-")
    t = t.rstrip(".")
    return t[:1].upper() + t[1:]

def extractive_candidates(clip_text, opening=""):
    """Verbatim 5-8 word windows from the clip's own sentences. Truthful by construction; pick the ones that start and end on real words."""
    cands, seen = [], set()
    sents = re.split(r"(?<=[.?!])\s+", clip_text)
    for s in sents:
        ws = s.split()
        for n in (8, 7, 6, 5):
            for i in range(0, max(1, len(ws) - n + 1)):
                win = ws[i:i + n]
                if len(win) < n: continue
                if _lc(win[0]) in WEAK_EDGE or _lc(win[-1]) in WEAK_EDGE: continue
                if i + n < len(ws) and not win[-1].endswith((",", ";", ":")): continue   # a window must end where the sentence or clause ends, never mid-thought
                if win[0].endswith(",") or re.fullmatch(r"[\d$.,%]+", _lc(win[-1]) or "x") or re.fullmatch(r"\$?\d[\d,.]*", win[-1].strip(".,?!")): continue   # never cut a number off its unit
                t = _smart_case(" ".join(win))
                if t.lower() in seen: continue
                seen.add(t.lower()); cands.append(t + ("?" if s.rstrip().endswith("?") and i + n == len(ws) else ""))
    return cands


def choose(clip_text, tail_text, model_opts, used=(), others=(), opening=""):
    """All scored options for one clip, best first: [(score, text, source, parts, type)]. model_opts: list of dicts(text, type, evidence) or plain strings."""
    pool = []
    for o in model_opts or []:
        if isinstance(o, str): o = {"text": o}
        if not isinstance(o, dict) or not isinstance(o.get("text"), str): continue
        typ = o.get("type") if o.get("type") in TYPES else None
        pool.append((_cap1(_smart_case(o["text"])), "model", typ, o.get("evidence") or ""))
    for t in extractive_candidates(clip_text, opening): pool.append((t, "transcript", None, t.rstrip("?")))
    scored, rejected = [], []
    for t, src, typ, ev in pool:
        sc, parts = score_option(t, clip_text, tail_text, ev if src == "model" else t.rstrip("?."), typ, used, others)
        if sc is None: rejected.append((t, parts)); continue
        scored.append((sc + (6 if src == "model" else 0), t, src, parts, typ or parts["structure"]))
    n_model = sum(1 for x in scored if x[2] == "model")
    if n_model >= 2: scored = [x for x in scored if x[2] == "model"]          # the model's options are built to be hooks; transcript windows are only the offline fallback
    else: scored = [(x[0] - 6 if x[2] != "model" else x[0],) + x[1:] for x in scored]
    scored.sort(key=lambda x: -x[0])
    dedup, seen = [], set()
    for s_ in scored:
        k = frozenset(content(s_[1]))
        if k in seen: continue
        seen.add(k); dedup.append(s_)
    return dedup, rejected

def _cap1(t): return t[:1].upper() + t[1:]

def _clean(t): return re.sub(r"([?!,;:])\1+", r"\1", re.sub(r"\?!|!\?", "?", t))

def assign(clips, n_options=4):
    """clips: dicts with clip_text, tail_text, model_options (list of dict/str), opening. Greedy per job. Returns per clip dict(title, title_score, options=[{text, score, type}],
    runner_up, runner_score, structure, parts, source). Options are ranked and varied: a later option of an already-listed type only appears when nothing new is left."""
    used, others, out = [], [], []
    for c in clips:
        ranked, rej = choose(c["clip_text"], c["tail_text"], c.get("model_options", c.get("model_titles")), used, others, c.get("opening", ""))
        if ranked:
            best = ranked[0]
            opts, seen_t = [best], {best[4]}
            for r in ranked[1:]:
                if len(opts) >= n_options: break
                if r[4] not in seen_t: opts.append(r); seen_t.add(r[4])
            for r in ranked[1:]:
                if len(opts) >= n_options: break
                if r not in opts: opts.append(r)
            opts.sort(key=lambda r: -r[0])
            options = [{"text": _clean(r[1]), "score": min(100, r[0]), "type": r[4]} for r in opts]
            out.append({"title": options[0]["text"], "title_score": options[0]["score"], "structure": best[3]["structure"], "parts": best[3], "source": best[2], "options": options,
                        "runner_up": options[1]["text"] if len(options) > 1 else None, "runner_score": options[1]["score"] if len(options) > 1 else None})
            used.append(best[3]["structure"]); others.append(best[1])
        else:  # nothing passed the truth/quality gates: plain words from the opening line, flagged
            ws = (c.get("opening") or c["clip_text"]).split()[:8]
            t = _smart_case(" ".join(ws))
            out.append({"title": t, "title_score": 0, "structure": structure(t), "parts": {}, "source": "fallback", "options": [{"text": t, "score": 0, "type": "plain_claim"}], "runner_up": None, "runner_score": None})
            others.append(t)
    return out
