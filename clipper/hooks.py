"""Hook-first scoring helpers. Everything here works on the REAL transcript (words/lines); nothing is invented.
Sources for the rules: OpusClip's score = Hook + Flow + Value + Trend (help.opus.pro/docs/article/virality-score);
top clips open on a complete, arresting sentence, never mid-thought (marcandrews.com/opusclip-virality-score-what-it-measures);
specific-number claims, contrarian claims and story cold-opens dominate 1M+ view openings, with personal finance best served by a
specific number (fluxnote.io/blog/short-form-hook-library-500-viral-videos); the first 3 s is what Instagram/YouTube measure as skip rate
(blog.redhub.ai/first-3-seconds-of-a-video); weak hooks lose over half the audience by second 5 (reelstck.com/blog/anatomy-of-a-3-second-viral-hook)."""
import re

TERMINAL = re.compile(r"[.?!][\"')\]]*$")
# Filler we can safely trim off the front of a sentence (the rest of the sentence still stands on its own).
TRIM_FILLER = ["you see", "you know", "i mean", "sort of", "kind of", "um", "uh", "er", "erm", "hmm", "yeah", "yes", "yep", "so", "well", "okay", "ok", "right", "like", "oh", "ah", "look", "basically", "honestly", "now", "alright", "all right", "anyway", "anyways"]
# Openers that mean the sentence continues a previous thought: never start a clip here.
MID_THOUGHT = re.compile(r"^(and|but|or|nor|because|cause|then|also|plus|yet|though|although|which|whereas|while|so that|that's why|which is why|as well|anyway|however|otherwise|instead|including|especially|first off|even if|for instance|for example|for me|in other words|in fact|that is|meaning|i mean|you know)\b", re.I)
LEADIN = re.compile(r"^(here's (how|what|why|the|a|an|buffett|he|she|they|some)|here is|let me|let's|so let's|i want to|i'm going to|i am going to|what i('d| would) like|we're going to|today we|welcome|in this (episode|video|show)|talk(ed|ing) about|moving on|next up|speaking of|maybe|perhaps|as i (said|mentioned)|like i said|all (of )?(that|this|those|these)|that (money|stuff|thing|company|deal))\b", re.I)
ANAPHORA = re.compile(r"^(he|she|they|them|his|her|hers|their|those|these|that|that's|which|him)\b", re.I)
WEAK_PRONOUN = re.compile(r"^(it|it's|that|that's|this|these|those|they|them|he|she|his|her|their|its|there)\b", re.I)
VISUAL = re.compile(r"\b(as you can see|look at this|look at that|on the screen|this chart|that chart|this candle|right here|over here|over there|as i show|you can see)\b", re.I)

NUMBER = re.compile(r"(\$\s?\d|\b\d[\d,\.]*\s?(?:%|percent|k|m|bn|x|million|billion|trillion|thousand|grand|dollars|bucks)\b|\b(?:a|one|two|three|four|five|ten|twenty|fifty|hundred|thousand)\s+(?:million|billion|trillion|thousand|hundred)\b|\b(?:million|billion|trillion)s?\b|\b(?:19|20)\d\d\b|\b\d{2,}\b)", re.I)
CONTRARIAN = re.compile(r"\b(wrong|lie|lies|myth|nobody|no one|never|stop|mistake|scam|secret|truth|overrated|dead|fake|lying|trash|crash|collapse|broke|bankrupt|lost|losing|wiped|rug|ponzi|bubble|nobody tells|doesn't work|don't|isn't|aren't|worst|biggest|insane|crazy|shocking|hidden)\b", re.I)
YOU = re.compile(r"\b(you|your|you're|you've|you'll)\b", re.I)
STORY = re.compile(r"^(i was|i lost|i made|i bought|i sold|i turned|i had|we were|we lost|back in|years ago|when i|the day|one day|in \d{4}|in (?:19|20)\d\d)\b", re.I)
NAMES = re.compile(r"\b(Buffett|Berkshire|Munger|Musk|Tesla|Nvidia|Apple|Amazon|Google|Microsoft|Meta|JPMorgan|Goldman|BlackRock|Vanguard|Fed|Federal Reserve|Powell|Dalio|Saylor|Bitcoin|Ethereum|Solana|Coinbase|Binance|S&P|Nasdaq|Dow|Trump|Biden|Soros|Burry|Ackman|Cathie|Wood|Robinhood|GameStop|FTX|Bezos|Gates|Geico|Coca-Cola|Disney|Walmart|OpenAI)\b")
FINANCE = re.compile(r"\b(money|cash|dollar|dollars|price|prices|stock|stocks|share|shares|market|markets|invest|investor|investing|investment|portfolio|fund|funds|etf|index|bond|bonds|yield|rate|rates|inflation|recession|debt|loan|mortgage|tax|taxes|income|salary|wealth|rich|profit|profits|loss|losses|revenue|earnings|valuation|bubble|crash|rally|bull|bear|trade|trading|trader|trades|leverage|margin|crypto|bitcoin|btc|ethereum|eth|solana|token|coin|coins|memecoin|airdrop|defi|bank|banks|fed|dividend|buyback|float|insurance|capital|acquisition|acquired|billion|million|trillion|retire|retirement|savings|budget|broke|bankrupt|hedge|short|long)\b", re.I)
WORD = re.compile(r"[A-Za-z0-9$%'’\-]+")

def clean(w): return re.sub(r"[^a-z0-9'’\s-]", "", w.lower()).strip()

def toks(text): return WORD.findall(text)

def strip_filler(words):
    """Return (n_words_to_skip) so the clip opens on the first real word. Only trims filler when >=4 words remain in the sentence."""
    i, n = 0, len(words)
    while i < min(n, 4):
        two = " ".join(clean(w) for w in words[i:i + 2])
        one = clean(words[i])
        if two in TRIM_FILLER: i += 2; continue
        if one in TRIM_FILLER: i += 1; continue
        break
    return i

def sentence_words(words, i):
    """Index range [i, j] of the sentence that starts at word index i (ends at terminal punctuation or after 40 words)."""
    j = i
    while j < len(words) - 1 and not TERMINAL.search(words[j]["word"]) and j - i < 40: j += 1
    return j

def opener_info(words, lines, k):
    """Best way to open a clip on line k. Returns dict(i0, t0, text, mid_thought, filler_skipped, reasons) using real word timestamps."""
    ln = lines[k]
    i0, i1 = ln["i0"], ln["i1"]
    raw = [w["word"] for w in words[i0:i1 + 1]]
    skip = strip_filler(raw)
    if len(raw) - skip < 4: skip = 0
    i0n = i0 + skip
    first = words[i0n]["word"]
    prev_term = True
    if k > 0:
        prev = lines[k - 1]
        prev_term = bool(TERMINAL.search(prev["text"].strip()))
        if ln["start"] - prev["end"] > 1.2: prev_term = True  # a real pause: treat as a new thought
    text = " ".join(w["word"] for w in words[i0n:i1 + 1])
    lower_start = first[:1].islower() and clean(first) not in ("i", "i'm", "i've", "i'll", "i'd", "iphone", "ipad")
    mid = (not prev_term) or bool(MID_THOUGHT.match(text)) or (lower_start and skip == 0 and k > 0 and not prev_term)
    if MID_THOUGHT.match(text) or ANAPHORA.match(text) or LEADIN.match(text): mid = True
    j = sentence_words(words, i0n)
    if j - i0n + 1 < 5: mid = True   # a 1-4 word fragment is not a hook sentence
    return {"i0": i0n, "t0": words[i0n]["start"], "text": text, "mid_thought": mid, "skipped": skip, "line": k}

def window_text(words, i0, secs=3.0):
    t0 = words[i0]["start"]; out = []
    for w in words[i0:]:
        if w["start"] - t0 > secs: break
        out.append(w["word"])
    return " ".join(out)

def hook_strength(words, i0):
    """0-100 heuristic for the opening ~3 s / first sentence. Heaviest signals: money/number, contrarian claim, direct 'you', story open, famous name."""
    first3 = window_text(words, i0, 3.0)
    j = sentence_words(words, i0)
    sent = " ".join(w["word"] for w in words[i0:j + 1])
    n = len(sent.split())
    s, why = 30.0, []
    if NUMBER.search(first3): s += 22; why.append("number/money in first 3s")
    elif NUMBER.search(sent): s += 10; why.append("number in opening line")
    if CONTRARIAN.search(first3): s += 14; why.append("bold/contrarian claim")
    elif CONTRARIAN.search(sent): s += 6
    if YOU.search(first3) or re.match(r"^(stop|don't|never|listen|imagine|think about|if you)\b", sent, re.I): s += 12; why.append("speaks to 'you'")
    if STORY.match(sent): s += 10; why.append("story cold-open")
    if NAMES.search(first3): s += 10; why.append("famous name/company")
    elif NAMES.search(sent): s += 4
    if sent.rstrip().endswith("?"): s += 6; why.append("question")
    if FINANCE.search(first3): s += 4
    if n <= 18: s += 6
    elif n > 30: s -= 12
    if WEAK_PRONOUN.match(sent): s -= 15; why.append("starts on a pronoun with no context")
    if len(first3.split()) < 4: s -= 10
    return max(0.0, min(100.0, s)), sent, why

def finance_score(text):
    hits = len(FINANCE.findall(text)); nums = len(NUMBER.findall(text))
    return min(100.0, 25 + 9 * min(hits, 6) + 5 * min(nums, 3))

def standalone_score(text, opener):
    s = 85.0
    if WEAK_PRONOUN.match(opener): s -= 25
    s -= 18 * len(VISUAL.findall(text))
    return max(0.0, s)

def payoff_score(lines_text):
    last = lines_text[-1].strip()
    s = 55.0
    if TERMINAL.search(last): s += 15
    if last.endswith("?"): s -= 20
    if len(last.split()) >= 6: s += 10
    tail = " ".join(lines_text[-2:])
    if NUMBER.search(tail): s += 8
    if CONTRARIAN.search(tail) or re.search(r"\b(that's|which is|so|means|why|because|lesson|point)\b", tail, re.I): s += 7
    return max(0.0, min(100.0, s))

def headline_from(opening, clip_text, proposed=None):
    """5-8 word on-screen hook. Use the model's if it passes checks, else build from the real opening line."""
    def ok(h):
        w = h.split()
        if not (5 <= len(w) <= 8): return False
        ct = clip_text.lower().replace(",", "")
        return all(x.replace(",", "").strip(".") in ct for x in re.findall(r"\d[\d,\.]*", h))
    if proposed:
        p = re.sub(r"\s+", " ", str(proposed)).strip().strip("\"'")
        if len(p.split()) > 8: p = " ".join(p.split()[:8]).rstrip(",;:-")
        if ok(p): return p[:1].upper() + p[1:]
    opening = tidy(opening)
    w = [x for x in opening.split()]
    w = w[: 8]
    while len(w) < 5 and len(opening.split()) > len(w): w = opening.split()[: len(w) + 1]
    h = " ".join(w).rstrip(",;:-")
    return h if h.endswith(("?", "!")) else h.rstrip(".") + ("…" if len(opening.split()) > 8 else "")

def tidy(t):
    """Display clean-up only: collapse '..' left by punctuation merging and capitalise the first letter."""
    t = re.sub(r"(?<![.])\.\.(?![.])", ".", t.strip())
    t = re.sub(r"([?!])\1+", r"\1", t)
    return t[:1].upper() + t[1:]
