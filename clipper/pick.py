"""Pick 3-5 complete-message moments. LLM (Gemini free tier -> Groq free tier) picks line ranges only;
all timestamps and quotes come from the real transcript, never from the model. Heuristic fallback if no LLM works."""
import json, os, re, sys, time
import requests
from . import hooks as H, trim as TR

MAX_S, MIN_S = 58.0, 12.0
STORY_MAX_S = 154.0   # `story` option: long raw 16:9 story clips for X (60-150 s of speech), not limited to the 58 s short-form cap
# len=short|medium|long: final clip length in seconds AFTER pause removal (default: unchanged, 12-58 s). Source length is always capped at 58 s.
LENGTHS = {"short": (15.0, 30.0), "medium": (30.0, 45.0), "long": (45.0, 58.0), "story": (60.0, 150.0)}

def cap_for(length): return STORY_MAX_S if length == "story" else MAX_S
GEMINI_MODELS = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite,gemini-3.1-flash-lite,gemini-2.5-flash-lite").split(",")
HOOK_MODELS = os.environ.get("GEMINI_HOOK_MODEL", "gemini-3.5-flash,gemini-3.5-flash-lite,gemini-3.1-flash-lite").split(",")   # small call, so a stronger writer is affordable
GROQ_MODELS = os.environ.get("GROQ_LLM_MODEL", "openai/gpt-oss-120b,openai/gpt-oss-20b").split(",")

def log(*a): print(*a, file=sys.stderr, flush=True)
def mmss(t): t = int(t); return f"{t//3600}:{t%3600//60:02d}:{t%60:02d}" if t >= 3600 else f"{t//60}:{t%60:02d}"

PROMPT = """You are a short-form editor picking clips from a podcast/stream transcript for FINANCE viewers (stocks, crypto, business, money).
Each line is "[id] m:ss text". Return up to {n} candidate moments, best first. Rules:
- STORY FIRST, ALWAYS FINANCE. Prefer what stops the scroll on X and TikTok, as long as it carries a real money, market or business stake: market crashes and what it cost, wealth-building and wealth-loss stories (went broke, lost it all, built it from nothing, the deal that changed everything), candid founder, investor and billionaire confessions, and crypto, business or investing turning points, told in the speaker's own words. Emotional or vulnerable admissions count only when tied to money, career or a company. Skip celebrity gossip and personal drama with no financial stake. Pick a COMPLETE ARC: a cold open with real stakes or emotion, then tension or the story itself, then a payoff or a thought-provoking ending. A rawly honest moment beats a tidy lesson.
- NEVER pick generic advice ("you should diversify"), listicle tips, vague question openers ("Could this affect other sectors?", "What do you think about..."), or a setup that only pays off outside the moment.
- HOOK FIRST. "start_line" MUST be a line that opens with a strong, self-contained hook sentence a stranger understands with zero context: a specific number or money amount, a contrarian or surprising claim, a cold-open story ("I lost...", "In 1972..."), a direct challenge to "you", or a famous name or company. Skip any lead-in or setup lines before it.
- NEVER start on filler ("so", "yeah", "um", "and", "but", "because") or mid-thought, never on a line that needs the previous line to make sense. Never end mid-thought.
- A moment ends on its PAYOFF: the line that lands the point, punchline or answer. It must work with audio only (no "look at this chart").
- Length between {mn} and {mx} seconds of source time (use the timestamps). Never exceed {mx}.
- Categories: funny, educative, or controversial. Moments must not overlap.
- "hook": 1-2 sentences, dramatic but human (it opens an X post), naming the speaker ({speaker}) and the stakes, describing only what is actually said in the lines, with the money or business stake up front. Do not add any fact, number, or name that is not in the lines. No cliches (secret, shocking, insane, game-changer, "you won't believe"), no question, no hashtags, no engagement bait.
- "quote_lines": 2-4 line ids from inside the moment, in order: the strongest quotable lines, each a complete sentence that stands alone (the code copies them verbatim into the X post).
- "open_line": the id of the single most surprising or stakes-heavy line inside the moment (a famous name or a clear money stake, plain English). It may be the start line.
- "host_question": true if start_line is an interviewer/host asking a question rather than the main speaker making a point.
- "tangent_lines": ids of lines inside the moment that are an off-topic aside and can be removed without losing the thread (usually []). Never the first or last line.
- "topic": 1-3 words (e.g. "taxes", "Buffett", "housing", "crypto crash").
- Scores 1-10 also for: "stranger" (would a US/UK stranger care: known name or universal money stake), "curiosity" (open question or tension that only resolves at the end), "share" (useful, surprising or argument-starting enough to share or save).
- Scores 1-10: "hook_strength" (how hard the first 3 seconds grab a finance viewer), "payoff" (complete thought + clear payoff), "standalone" (works without visuals or earlier context), "finance" (relevance to money/markets/business).
Return ONLY JSON: {{"clips":[{{"start_line":int,"end_line":int,"category":"funny|educative|controversial","hook_strength":1-10,"payoff":1-10,"standalone":1-10,"finance":1-10,"stranger":1-10,"curiosity":1-10,"share":1-10,"open_line":int,"host_question":false,"tangent_lines":[],"topic":"...","hook":"...","quote_lines":[int,...]}}]}}

TRANSCRIPT:
{text}"""

def _json_from(text):
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    a, b = text.find("{"), text.rfind("}")
    return json.loads(text[a:b + 1])

def call_gemini(prompt, key, models=None, thinking=None):
    last = None
    for m in (models or GEMINI_MODELS):
        gc = {"responseMimeType": "application/json", "temperature": 0.3, "maxOutputTokens": 8192}
        if thinking: gc["thinkingConfig"] = thinking   # e.g. {"thinkingLevel": "minimal"}: the model answers in seconds instead of reasoning first
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{m.strip()}:generateContent"
        r = requests.post(url, params={"key": key}, json={"contents": [{"parts": [{"text": prompt}]}], "generationConfig": gc}, timeout=180)
        if r.status_code == 400 and thinking:   # this model doesn't take the thinking setting: ask again without it
            gc.pop("thinkingConfig"); r = requests.post(url, params={"key": key}, json={"contents": [{"parts": [{"text": prompt}]}], "generationConfig": gc}, timeout=180)
        if r.status_code == 200:
            try: return _json_from(r.json()["candidates"][0]["content"]["parts"][0]["text"]), f"gemini:{m.strip()}"
            except Exception as e: last = repr(e)
        else: last = f"{m}: HTTP {r.status_code}"
        log("gemini fail", last)
    raise RuntimeError(last)

def call_groq(prompt, key):
    last = None
    for m in GROQ_MODELS:
        r = requests.post("https://api.groq.com/openai/v1/chat/completions", headers={"Authorization": f"Bearer {key}"},
                          json={"model": m.strip(), "messages": [{"role": "user", "content": prompt}], "temperature": 0.3, "response_format": {"type": "json_object"}}, timeout=180)
        if r.status_code == 200:
            try: return _json_from(r.json()["choices"][0]["message"]["content"]), f"groq:{m.strip()}"
            except Exception as e: last = repr(e)
        else: last = f"{m}: HTTP {r.status_code}"
        log("groq fail", last)
    raise RuntimeError(last)

def _lines_text(lines):
    return "\n".join(f"[{l['id']}] {mmss(l['start'])} {l['text']}" for l in lines)

def llm_candidates(lines, n, speaker, lo=MIN_S, hi=MAX_S, cap=MAX_S):
    gk, qk = os.environ.get("GEMINI_API_KEY"), os.environ.get("GROQ_API_KEY")
    full = _lines_text(lines)
    cands, used = [], None
    plans = []
    if gk: plans.append(("gemini", gk))
    if qk: plans.append(("groq", qk))
    for kind, key in plans:
        try:
            # Gemini: one request. Groq free tier is 8K tokens/min: ~2500-token chunks, 62 s apart.
            limit = 400000 if kind == "gemini" else 7000
            chunks, cur = [], []
            for l in lines:
                cur.append(l)
                if len(_lines_text(cur)) > limit: chunks.append(cur); cur = []
            if cur: chunks.append(cur)
            out = []
            for ci, ch in enumerate(chunks):
                if ci and kind == "groq": time.sleep(62)
                per = min(12, n * 3) if len(chunks) == 1 else max(3, n * 2)
                j, used = (call_gemini if kind == "gemini" else call_groq)(PROMPT.format(n=per, mn=int(lo), mx=int(min(cap, hi + 4)), speaker=speaker, text=_lines_text(ch)), key)
                out += j.get("clips", [])
            if out: return out, used
        except Exception as e:
            log(f"{kind} failed:", repr(e)[:200])
    return [], None

STRONG = re.compile(r"\b(never|always|wrong|scam|secret|mistake|truth|rug|insane|crazy|million|billion|rich|broke|lost|won|stupid|best|worst|fuck|shit)\b", re.I)
FUNNY = re.compile(r"\b(lol|haha|joke|jokes|laugh|funny|kidding|bro)\b", re.I)
CONTRO = re.compile(r"\b(wrong|scam|never|overrated|rug|stupid|lying|fake|trash|dead)\b", re.I)

W_HOOK, W_PAYOFF, W_STAND, W_FIN = 0.40, 0.25, 0.15, 0.20   # hook in the first ~3 s weighs the most
MIN_HOOK = 35

def _num(c, k):
    try: v = float(c.get(k)); return max(0.0, min(100.0, v * 10)) if 0 < v <= 10 else None
    except Exception: return None

def _fit(lines, words, c, allow_mid=False, lo=MIN_S, hi=MAX_S, cap=MAX_S):
    """Validate a proposal against the real transcript, snap the start to a standalone hook sentence (word-level), end on a complete sentence."""
    try: a, b = int(c["start_line"]), int(c["end_line"])
    except Exception: return None
    if not (0 <= a <= b < len(lines)): return None
    eff = lambda t0, t1: TR.effective_duration(words, t0, t1)   # length after pause removal
    while b > a and (lines[b]["end"] - lines[a]["start"] > cap - 0.4 or eff(lines[a]["start"], lines[b]["end"]) > hi or not H.TERMINAL.search(lines[b]["text"].strip())): b -= 1
    best = None
    for s in range(max(0, a - 2), min(b, a + 4) + 1):   # skip lead-in lines, or pull back 1-2 lines when a clearly stronger hook sentence sits just before
        o = H.opener_info(words, lines, s)
        if o["mid_thought"] and not allow_mid: continue
        dur = eff(o["t0"], lines[b]["end"])
        if dur < lo or dur > hi or lines[b]["end"] - o["t0"] > cap - 0.4: continue
        hs, sent, why = H.hook_strength(words, o["i0"])
        opt = hs - 4 * abs(s - a) - (40 if o["mid_thought"] else 0)
        if best is None or opt > best[0]: best = (opt, s, o, hs, sent, why)
    if not best: return None
    _, s, o, hs, sent, why = best
    clip_text = " ".join(l["text"] for l in lines[s:b + 1])
    llm = {k: _num(c, k) for k in ("hook_strength", "payoff", "standalone", "finance")}
    hook = hs if llm["hook_strength"] is None else 0.5 * hs + 0.5 * llm["hook_strength"]
    payoff = llm["payoff"] if llm["payoff"] is not None else H.payoff_score([l["text"] for l in lines[s:b + 1]])
    stand = llm["standalone"] if llm["standalone"] is not None else H.standalone_score(clip_text, o["text"])
    fin = llm["finance"] if llm["finance"] is not None else H.finance_score(clip_text)
    if llm["hook_strength"] is not None: stand = 0.5 * stand + 0.5 * H.standalone_score(clip_text, o["text"])
    total = W_HOOK * hook + W_PAYOFF * payoff + W_STAND * stand + W_FIN * fin + (4 if llm["hook_strength"] is not None else 0) - (25 if o["mid_thought"] else 0)
    words_o = sent.split()
    opening = sent if len(words_o) <= 25 else " ".join(words_o[:25]) + "…"
    return {"a": s, "b": b, "i0": o["i0"], "t0": o["t0"], "score": total, "hook_score": int(round(hook)), "opening": H.tidy(opening), "why": why,
            "parts": {"hook": int(round(hook)), "payoff": int(round(payoff)), "standalone": int(round(stand)), "finance": int(round(fin))}, "total": int(round(max(0, min(100, total)))),
            "category": str(c.get("category", "highlight")).lower(), "hook": str(c.get("hook", "") or "").strip(),
            "quote_lines": [q for q in c.get("quote_lines", []) if isinstance(q, int) and s <= q <= b], "mid": o["mid_thought"],
            "llm": {k: _num(c, k) for k in ("stranger", "curiosity", "share")}, "host_question": bool(c.get("host_question")) if c.get("host_question") is not None else None,
            "open_line": c.get("open_line") if isinstance(c.get("open_line"), int) and s <= c.get("open_line") <= b else None,
            "tangent_lines": [x for x in (c.get("tangent_lines") or []) if isinstance(x, int) and s < x < b], "topic": str(c.get("topic") or "")[:40]}

def heuristic_candidates(lines, words, n, lo=MIN_S, hi=MAX_S, pref=(18, 48), cap=MAX_S):
    """Hook-first fallback/top-up: every line that opens cleanly on a strong sentence, ended on the last full sentence that fits."""
    out = []
    for i in range(len(lines)):
        o = H.opener_info(words, lines, i)
        if o["mid_thought"]: continue
        hs, _, _ = H.hook_strength(words, o["i0"])
        if hs < 50: continue
        j_best = None
        for j in range(i, len(lines)):
            d = TR.effective_duration(words, o["t0"], lines[j]["end"])
            if lines[j]["end"] - o["t0"] > cap - 0.4 or d > hi: break
            if d >= pref[0] and H.TERMINAL.search(lines[j]["text"].strip()) and d <= pref[1]: j_best = j
        if j_best is None:
            for j in range(i, len(lines)):
                d = TR.effective_duration(words, o["t0"], lines[j]["end"])
                if lines[j]["end"] - o["t0"] > cap - 0.4 or d > hi: break
                if d >= lo and H.TERMINAL.search(lines[j]["text"].strip()): j_best = j
        if j_best is None: continue
        t = " ".join(l["text"] for l in lines[i:j_best + 1])
        cat = "funny" if len(FUNNY.findall(t)) >= 2 else "controversial" if len(CONTRO.findall(t)) >= 2 else "educative"
        out.append((hs, {"start_line": i, "end_line": j_best, "category": cat}))
    out.sort(key=lambda x: -x[0])
    return [c for _, c in out[:max(12, n * 4)]]

def reason(parts, why, ti=None):
    """One line: the strongest and the weakest part of the score, plus what makes the hook work."""
    names = {"hook": "hook", "payoff": "payoff", "standalone": "stands alone", "finance": "finance fit"}
    hi_k = max(parts, key=parts.get); lo_k = min(parts, key=parts.get)
    bits = [f"strongest: {names[hi_k]} ({parts[hi_k]})"]
    if parts[lo_k] < 60 and lo_k != hi_k: bits.append(f"weakest: {names[lo_k]} ({parts[lo_k]})")
    if why: bits.append("hook has " + ", ".join(why[:2]))
    return "; ".join(bits)

def _pick_quotes(lines, f):
    ids = f["quote_lines"][:4]   # X storytelling caption: 2-4 verbatim quotes
    if len(ids) < 2:  # no (or one) AI quote: complete sentences (end in . ? !) of 6-35 words, spread across the clip, longest first, topped up to 3
        ok = [k for k in range(f["a"], f["b"] + 1) if re.search(r"[.?!]$", lines[k]["text"]) and 6 <= len(lines[k]["text"].split()) <= 35]
        ids = sorted(set(ids) | set(sorted(ok, key=lambda k: -len(lines[k]["text"]))[:max(0, 3 - len(ids))])) or [f["a"], f["b"]]
    return [lines[i]["text"] for i in sorted(set(ids))]

def _hook_ok(hook, clip_text):
    """Reject hooks that introduce numbers/$ amounts not present in the clip's own words."""
    if not hook or len(hook) > 300: return False
    nums = re.findall(r"\d[\d,\.]*", hook)
    ct = clip_text.lower().replace(",", "")
    return all(x.replace(",", "") in ct or x.strip(".") in ct for x in nums)

def _choose(lines, fitted, n):
    fitted = sorted(fitted, key=lambda f: -f["score"])
    strong = [f for f in fitted if f["hook_score"] >= MIN_HOOK]
    pool = strong if len(strong) >= min(n, 2) else fitted
    chosen = []
    for f in pool:
        t0, t1 = f["t0"], lines[f["b"]]["end"]
        if all(t1 < c["t0"] - 1 or t0 > lines[c["b"]]["end"] + 1 for c in chosen): chosen.append(f)
        if len(chosen) >= n: break
    return chosen

HOOK_PROMPT = """You write the on-screen hook title and the post line for short clips cut from a finance podcast. Speaker: {speaker}.
For EACH clip below write "options": 6 hook titles of 4-7 words, each a DIFFERENT type. Name the person or company whenever the clip says who. Short and punchy beats complete; a title may be a fragment but must be a real phrase a person could say:
- number_reveal: leads with a real number or amount ("$25 million for a candy company")
- contrarian: a claim most people would argue with, stated flat
- authority_reveal: a named person or company plus what they did or revealed
- stakes: what it cost, or what was at risk
- curiosity_gap: an open question or half-told fact that the clip then answers
- story_open: the cold-open line of a story told in the clip
- plain_claim: the clip's sharpest point in plain words
Hard rules:
- Use ONLY facts, numbers, names and companies that appear in that clip's text. Write numbers as digits and reuse the speaker's own words where you can.
- Every option has "evidence": 4-12 words copied EXACTLY from the clip that the option is built from.
- Never turn a hedge ("could", "might", "I think") into a certain claim, and never reverse what the speaker said.
- Sound like a person talking, not an ad: plain words, sentence case, no exclamation marks, no emoji, no hashtags. No cliches (secret, unlock, game-changer, insane, shocking, mind-blowing, "here's why", "nobody tells you", "the truth about"). No engagement bait (watch till the end, wait for it, part 1, follow for more).
- A question is only allowed if the clip answers it.
- Style examples only (other topics): "Buffett paid $25 million for a candy company" / "He was 20. The door was locked." / "Why Burry sold everything in 2007" / "$4 billion gone in one weekend" / "Most index funds hold this stock" / "Munger said never borrow to invest". Bad: "The secret behind Buffett's insane returns" / "Unlocking wealth lessons" / "You won't believe this".
- "post_line": the opening of an X post: 1-2 sentences (max 40 words), dramatic but human, that name {speaker} and the money or business stakes and say only what is said in the clip. No question, no cliches (secret, shocking, insane, game-changer), no hashtags, no engagement bait.
Return ONLY JSON: {{"clips":[{{"id":int,"post_line":"...","options":[{{"type":"...","text":"...","evidence":"..."}}]}}]}}

CLIPS:
{clips}"""

def hook_options(texts, speaker):
    """One request for all chosen clips -> {clip index: {"post_line": str, "options": [dict]}}. {} when no model is reachable (the code then uses transcript windows)."""
    gk, qk = os.environ.get("GEMINI_API_KEY"), os.environ.get("GROQ_API_KEY")
    prompt = HOOK_PROMPT.format(speaker=speaker, clips="\n\n".join(f"[clip {i}]\n{t}" for i, t in enumerate(texts)))
    for key, fn in ((gk, call_gemini), (gk, call_gemini), (qk, call_groq)):   # gemini gets a second try: 503 "busy" answers usually clear in seconds
        if not key: continue
        if fn is call_gemini and key is gk and getattr(hook_options, "_tried", False): time.sleep(4)
        hook_options._tried = True
        try:
            j, used = fn(prompt, key, HOOK_MODELS, {"thinkingLevel": "minimal"}) if fn is call_gemini else fn(prompt, key)
            out = {}
            for c in j.get("clips", []):
                try: out[int(c["id"])] = {"post_line": str(c.get("post_line") or "").strip(), "options": [o for o in c.get("options", []) if isinstance(o, dict)]}
                except Exception: continue
            if out: return out
        except Exception as e:
            log("hook options failed:", repr(e)[:200])
    return {}

def pick(lines, n, speaker, words=None, length=None, hooks=True):
    cap = cap_for(length)
    n = max(1, min(int(n), 5))
    lo, hi = LENGTHS.get(length, (MIN_S, MAX_S))
    pref = (lo, hi) if length in LENGTHS else (18, 48)
    if words is None:  # offline callers: rebuild a word list from the lines (even spacing inside each line)
        words = []
        for l in lines:
            toks = l["text"].split(); step = (l["end"] - l["start"]) / max(1, len(toks)); l["i0"] = len(words)
            for k, t in enumerate(toks): words.append({"word": t, "start": l["start"] + k * step, "end": l["start"] + (k + 1) * step})
            l["i1"] = len(words) - 1
    cands, used = llm_candidates(lines, n, speaker, lo, hi, cap)
    method = used or "heuristic (no AI quota available)"
    def build(allow_mid):
        fit = [f for f in (_fit(lines, words, c, allow_mid, lo, hi, cap) for c in cands) if f]
        seen = {(f["a"], f["b"]) for f in fit}
        for c in heuristic_candidates(lines, words, n, lo, hi, pref, cap):
            f = _fit(lines, words, c, allow_mid, lo, hi, cap)
            if f and (f["a"], f["b"]) not in seen: fit.append(f); seen.add((f["a"], f["b"]))
        return fit
    fitted = build(False)
    if not fitted: fitted = build(True)   # last resort: better a clip with a softer start than no clip
    chosen = _choose(lines, fitted, n)
    if not used: method = "hook-first heuristic (no AI quota available)"
    chosen.sort(key=lambda f: f["t0"])
    res = []
    from . import titles as TT
    ctexts = [" ".join(l["text"] for l in lines[f["a"]:f["b"] + 1]) for f in chosen]
    hk = hook_options(ctexts, speaker) if chosen and hooks else {}
    tinfo = TT.assign([{"clip_text": ctexts[i], "tail_text": " ".join(l["text"] for l in lines[max(f["a"], f["b"] - 1):f["b"] + 1]),
                        "model_options": hk.get(i, {}).get("options"), "opening": f["opening"]} for i, f in enumerate(chosen)])
    for ci, (f, ti) in enumerate(zip(chosen, tinfo)):
        quotes = _pick_quotes(lines, f)
        clip_text = " ".join(l["text"] for l in lines[f["a"]:f["b"] + 1])
        pl = hk.get(ci, {}).get("post_line") or ""
        hook, ai_hook = (pl if _hook_ok(pl, clip_text) and (speaker.replace("&", " ").split() or ["?"])[0].lower() in pl.lower() else f["hook"]), True
        if not _hook_ok(hook, clip_text):
            hook, ai_hook = f'{speaker} on stream: "{quotes[0].rstrip(".,")}"', False
            if len(quotes) > 1: quotes = quotes[1:]
        res.append({"t0": f["t0"], "t1": lines[f["b"]]["end"], "category": f["category"] if f["category"] in ("funny", "educative", "controversial") else "educative",
                    "hook": hook, "ai_hook": ai_hook, "quotes": quotes, "clip_text": clip_text, "i0": f["i0"], "i1": lines[f["b"]]["i1"],
                    "headline": ti["title"], "title_score": ti["title_score"], "options": ti["options"], "runner_up": ti["runner_up"], "runner_score": ti["runner_score"], "title_structure": ti["structure"], "title_source": ti["source"], "opening": f["opening"], "hook_score": f["hook_score"], "why": f["why"], "parts": f["parts"], "total": f["total"], "reason": reason(f["parts"], f["why"], ti),
                    "llm": f.get("llm", {}), "host_question": f.get("host_question"), "topic": f.get("topic", ""),
                    "open_span": (lines[f["open_line"]]["start"], lines[f["open_line"]]["end"]) if f.get("open_line") is not None else None,
                    "open_text": lines[f["open_line"]]["text"] if f.get("open_line") is not None else None,
                    "tangents": [(lines[x]["start"], lines[x]["end"]) for x in f.get("tangent_lines", [])]})
    return res, method
