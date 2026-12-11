"""ClipCut Pro quality control: the research rubric (weights.json) scored per clip, hard auto-rejects, verdict, written fixes,
recommended duration, music/edit-style suggestions, TikTok caption + 3-5 hashtags."""
import json, os, re
from pathlib import Path
from . import hooks as H

ROOT = Path(__file__).resolve().parent.parent
FAMOUS = re.compile(r"\b(Buffett|Munger|Berkshire|Burry|Huang|Jensen|Nvidia|Chamath|Musk|Tesla|Dalio|Saylor|Cuban|Bezos|Dimon|Ackman|Cathie|Kiyosaki|Ramsey|Caleb Hammer|Eisman|Soros|Icahn|Lynch|Graham|Bogle|Zuckerberg|Apple|Amazon|Google|Microsoft|Meta|OpenAI|Bitcoin|BlackRock|Goldman|JPMorgan|Wall Street|Fed|Powell|Trump|Galloway|Altman|Thiel|Simons|Griffin)\b", re.I)
STAKE = re.compile(r"\b(tax|taxes|debt|loan|mortgage|house|housing|rent|rich|wealthy|millionaire|billionaire|broke|bankrupt|lost everything|retire|retirement|salary|paycheck|inflation|crash|fraud|scam|savings|401k|fortune|net worth)\b", re.I)
JARGON = re.compile(r"\b(against the box|cost basis|delta|theta|gamma|contango|backwardation|ebitda|convexity|carry trade|basis points|duration risk|tranche|repo|vega|alpha|beta|yield curve control|mark to market|free cash flow yield|p/e multiple|rebalancing band)\b", re.I)
QUESTION_ANSWER = re.compile(r"^(yeah|yes|well|so|i think|look|i mean|great question|good question|no,|absolutely)\b", re.I)
TAGS = [(r"\b(bitcoin|btc|crypto|ethereum|solana|token)\b", "#crypto"), (r"\b(stock|stocks|shares|nasdaq|s&p|market)\b", "#stockmarket"),
        (r"\b(tax|taxes|irs)\b", "#taxes"), (r"\b(housing|mortgage|mortgages|rents|home prices|real estate)\b", "#realestate"),
        (r"\b(debt|loan|budget|savings|salary|paycheck|retire|retirement)\b", "#personalfinance"), (r"\b(startup|founder|company|business|revenue|profit)\w*", "#business"),
        (r"\b(invest|investor|investing|portfolio|fund)\w*", "#investing"), (r"\b(ai|nvidia|openai)\b", "#ai")]

def load_weights(store=None):
    """Active weights: an owner-approved version from the store if there is one, else the repo's weights.json, else built-in v1."""
    base = {"version": "v1", "criteria": {"topic": 15, "opening": 25, "keep_watching": 8, "dead_space": 10, "context_free": 12, "payoff": 15, "share_save": 10, "length": 5},
            "publish_at": 80, "rework_at": 70, "length_target_s": [20, 40], "length_cap_s": 58, "min_samples": 10}
    try: base.update(json.loads((ROOT / "weights.json").read_text()))
    except Exception: pass
    if store and isinstance(store.get("weights_active"), dict) and store["weights_active"].get("criteria"): base.update(store["weights_active"])
    return base

def _avg(h, llm):
    return h if llm is None else 0.5 * h + 0.5 * llm / 100.0

def length_frac(d, lo=20, hi=40):
    if lo <= d <= hi: return 1.0
    if 15 <= d < lo or hi < d <= 50: return 0.6
    if 50 < d <= 60: return 0.2
    return 0.0

def score(c, opening_text, opening_hs, clip_text, final_dur, pauses, fillers, teaser, W, story=False):
    """c: pick result (parts 0-100, llm 0-100 or None). story=True: raw 16:9 story clip for X (60-150 s is the target, natural pauses are the style, so no dead-space penalty). Returns dict(total, parts{name: points}, fracs, rejects[], verdict, fixes[])."""
    llm = c.get("llm") or {}
    first = clip_text[: max(80, len(clip_text) // 3)]
    topic_h = 1.0 if FAMOUS.search(clip_text) else 0.8 if (STAKE.search(clip_text) and H.NUMBER.search(clip_text)) else 0.6 if STAKE.search(clip_text) else 0.45 if H.FINANCE.search(clip_text) else 0.25
    open_h = opening_hs / 100.0
    named, stake = bool(FAMOUS.search(opening_text)), bool(H.NUMBER.search(opening_text) or STAKE.search(opening_text))
    open_h = 0.55 * open_h + 0.25 * named + 0.2 * stake + (0.1 if named and stake else 0)   # his data: famous name/event or money stake in line 1 wins
    if JARGON.search(opening_text): open_h -= 0.3
    vague_q = opening_text.strip().endswith("?") and not (named or stake)
    if vague_q: open_h -= 0.4   # "Could this affect other sectors?" -> 6.3 s avg, 4% full
    open_llm = (c["parts"]["hook"] / 100.0) if not teaser else None
    fr = {
        "topic": _avg(topic_h, llm.get("stranger")),
        "opening": max(0.0, open_h if open_llm is None else 0.5 * open_h + 0.5 * open_llm) + (0.1 if teaser else 0.0),
        "keep_watching": _avg(min(1.0, 0.3 + 0.25 * bool(re.search(r"\?", first)) + 0.25 * bool(H.CONTRARIAN.search(first)) + 0.2 * bool(re.search(r"\b(but|why|how|what|secret|turns out|until)\b", first, re.I))), llm.get("curiosity")),
        "dead_space": 1.0 if story else max(0.0, 1.0 - 0.15 * pauses - 0.1 * fillers),
        "context_free": max(0.0, c["parts"]["standalone"] / 100.0 - 0.2 * min(2, len(JARGON.findall(clip_text)))),
        "payoff": c["parts"]["payoff"] / 100.0,
        "share_save": _avg(min(1.0, 0.3 + 0.3 * bool(H.CONTRARIAN.search(clip_text)) + 0.2 * bool(H.NUMBER.search(clip_text)) + 0.2 * bool(re.search(r"\b(you should|the rule|how to|never|always|lesson)\b", clip_text, re.I))), llm.get("share")),
        "length": (1.0 if 60 <= final_dur <= 150 else 0.6 if 45 <= final_dur < 60 else 0.0) if story else length_frac(final_dur, *W.get("length_target_s", [20, 40])),
    }
    fr = {k: max(0.0, min(1.0, v)) for k, v in fr.items()}
    crit = W["criteria"]
    parts = {k: round(crit.get(k, 0) * fr[k]) for k in fr}
    total = int(max(0, min(100, sum(parts.values()))))
    rejects = []
    o = opening_text.strip()
    if c.get("host_question") and not teaser: rejects.append("opens on a host's question")
    if not teaser and o.endswith("?") and QUESTION_ANSWER.search(re.split(r"(?<=\?)\s+", clip_text, 1)[-1] if "?" in clip_text else ""): rejects.append("opens on a question that someone else answers")
    if H.MID_THOUGHT.search(o) or re.match(r"^(um|uh|yeah|so|like)\b", o, re.I): rejects.append("first 2 seconds are filler or mid-thought")
    if H.ANAPHORA.search(o) and not FAMOUS.search(o): rejects.append("needs an earlier part of the episode to make sense")
    if final_dur > (155 if story else 60): rejects.append("longer than 155 s (story mode)" if story else "longer than 60 s")
    if vague_q and not teaser: rejects.append("opens on a vague question with no name or money stake")
    verdict = "REJECT" if rejects or total < W["rework_at"] else "PUBLISH" if total >= W["publish_at"] else "REWORK"
    fixes = []
    tips = {"topic": "pick a moment with a known name or a clear money stake", "opening": "open on the boldest line (teaser) with a plain-English headline",
            "keep_watching": "make sure an open question or tension is set up in the first 5 s", "dead_space": "tighten remaining pauses/filler",
            "context_free": "explain or cut jargon; identify the speaker", "payoff": "end on the answer or punchline, not mid-thought",
            "share_save": "lead with the most useful/surprising claim", "length": f"cut to {W.get('length_target_s', [20, 40])[0]}-{W.get('length_target_s', [20, 40])[1]} s"}
    for k in sorted(fr, key=lambda k: fr[k]):
        if fr[k] < 0.7 and crit.get(k, 0): fixes.append(f"{k.replace('_', ' ')} {parts[k]}/{crit[k]}: {tips[k]}")
    return {"total": total, "parts": parts, "fracs": fr, "rejects": rejects, "verdict": verdict, "fixes": fixes[:3]}

def recommend_duration(final_dur, W):
    lo, hi = W.get("length_target_s", [20, 40])
    if lo <= final_dur <= hi: return f"{final_dur:.0f} s is inside the {lo}-{hi} s target: keep it."
    if final_dur > hi: return f"{final_dur:.0f} s: aim for about {hi} s. Trim the setup after the teaser, keep the payoff."
    return f"{final_dur:.0f} s: short. Fine if the payoff lands; {lo}-{hi} s is the target."

def music_edit(category, topic, teaser):
    mood = {"controversial": "low tension pulse (dark synth or cello), very quiet", "funny": "light, bouncy bed, very quiet",
            "educative": "calm lo-fi or soft piano bed, very quiet"}.get(category, "calm lo-fi bed, very quiet")
    music = f"{mood}, about 20 dB under the voice. No trending/off-topic sounds (research: keep a quiet music bed)."
    edit = ("Cold open on the bold line (already cut in), hard cut to the setup; " if teaser else "Open straight on the first line; ") + \
           "word-by-word captions with yellow key words, a 105-110% punch-in on the payoff line, no transitions, end on the payoff."
    return music, edit

def hashtags(text, speaker="", topic=""):
    tags = []
    sp = re.sub(r"[^A-Za-z0-9]", "", (speaker or "").split("&")[0])
    if sp and sp.lower() not in ("speaker", "host", "guest"): tags.append("#" + sp.lower())
    m = FAMOUS.search(text)
    if m: tags.append("#" + re.sub(r"[^a-z0-9]", "", m.group(0).lower()))
    for rx, t in TAGS:
        if re.search(rx, text + " " + topic, re.I): tags.append(t)
    tags.append("#finance")
    out = []
    for t in tags:
        if t not in out and len(t) > 2: out.append(t)
    return out[:5] if len(out) >= 3 else (out + ["#money", "#investing"])[:3]

def tiktok_caption(headline, speaker, clip_text, topic=""):
    sp = speaker if speaker and speaker.lower() != "speaker" else ""
    line = headline.rstrip(".") + "." + (f" {sp} explains." if sp else "")
    return f"{line}\n\n{' '.join(hashtags(clip_text, speaker, topic))}"
