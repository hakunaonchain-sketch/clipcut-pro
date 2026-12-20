"""Shared deterministic post-validator for X caption engines.

Enforces strictly:
- Every quoted string inside quotation marks MUST be an exact verbatim substring of the clip's
  verbatim transcript (never rewritten, never invented).
- Bans generic AI-sounding cliché hooks.
- Strips unnecessary emojis and excessive hashtags (zero hashtags by default).
- Prevents unsupported dramatic exaggeration.
"""
from __future__ import annotations

import re
from typing import List, Tuple


class CaptionValidationError(ValueError):
    """Raised when a generated caption violates verbatim or editorial rules."""


BANNED_CLICHE_PATTERNS: List[re.Pattern] = [
    re.compile(r"\byou won['’]t believe\b", re.IGNORECASE),
    re.compile(r"\bthis changes everything\b", re.IGNORECASE),
    re.compile(r"\bin this clip\b", re.IGNORECASE),
    re.compile(r"\bhere['’]s why\b", re.IGNORECASE),
    re.compile(r"\bwait until the end\b", re.IGNORECASE),
    re.compile(r"\bwatch till the end\b", re.IGNORECASE),
    re.compile(r"\bmind[- ]?blowing\b", re.IGNORECASE),
    re.compile(r"\bgame[- ]?changer\b", re.IGNORECASE),
    re.compile(r"\bbreaking the internet\b", re.IGNORECASE),
    re.compile(r"\bshocking truth\b", re.IGNORECASE),
    re.compile(r"\bnobody is talking about\b", re.IGNORECASE),
    re.compile(r"\bstop scrolling\b", re.IGNORECASE),
]

EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001FAFF"
    "\U00002600-\U000027BF"
    "\U0001F1E0-\U0001F1FF"
    "\u200d"
    "\ufe0f"
    "]+",
    flags=re.UNICODE,
)

HASHTAG_RE = re.compile(r"(?<!\w)#([A-Za-z0-9_]+)")

# Matches double-quoted excerpts in either smart quotes or straight quotes
QUOTE_RE = re.compile(r'[“"]([^”"]+)[”"]')


def normalize_for_verbatim_match(text: str) -> str:
    """Normalize curly quotes/dashes and collapse whitespace WITHOUT changing any words."""
    t = text.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    t = t.replace("\u2014", "-").replace("\u2013", "-")
    t = re.sub(r"\s+", " ", t).strip()
    return t


def extract_quoted_strings(caption: str) -> List[str]:
    return [m.group(1).strip() for m in QUOTE_RE.finditer(caption or "") if m.group(1).strip()]


def verify_verbatim_quotes(caption: str, verbatim_transcript: str) -> Tuple[bool, List[str]]:
    norm_tx = normalize_for_verbatim_match(verbatim_transcript)
    quotes = extract_quoted_strings(caption)
    if not quotes:
        return False, ["Caption contains no verbatim transcript quotes."]

    errors: List[str] = []
    for q in quotes:
        parts = [p.strip(" ,;:-") for p in re.split(r"\.\.\.|…", q) if p.strip(" ,;:-")]
        if not parts:
            errors.append(f"Empty quote found: {q!r}")
            continue
        for part in parts:
            norm_part = normalize_for_verbatim_match(part)
            if not norm_part:
                continue
            if norm_part not in norm_tx:
                errors.append(f"Quote is NOT an exact verbatim substring of transcript: {part!r}")
    return (len(errors) == 0), errors


def find_banned_cliches(text: str) -> List[str]:
    hits: List[str] = []
    for pat in BANNED_CLICHE_PATTERNS:
        m = pat.search(text or "")
        if m:
            hits.append(m.group(0))
    return hits


def strip_emojis_and_hashtags(text: str, allow_hashtags: int = 0) -> str:
    cleaned = EMOJI_RE.sub("", text or "")
    if allow_hashtags <= 0:
        cleaned = HASHTAG_RE.sub("", cleaned)
    else:
        seen = 0

        def _keep(m: re.Match) -> str:
            nonlocal seen
            seen += 1
            return m.group(0) if seen <= allow_hashtags else ""

        cleaned = HASHTAG_RE.sub(_keep, cleaned)
    lines = [re.sub(r"[ \t]{2,}", " ", ln).strip() for ln in cleaned.splitlines()]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def validate_x_caption(
    caption: str,
    verbatim_transcript: str,
    max_hashtags: int = 0,
    enforce_scroll_stopping: bool = False,
) -> None:
    if not (caption or "").strip():
        raise CaptionValidationError("Caption is empty.")

    cliches = find_banned_cliches(caption)
    if cliches:
        raise CaptionValidationError(f"Caption contains banned AI cliché(s): {', '.join(cliches)}")

    if EMOJI_RE.search(caption):
        raise CaptionValidationError("Caption contains unnecessary emojis.")

    hashtags = HASHTAG_RE.findall(caption)
    if len(hashtags) > max_hashtags:
        raise CaptionValidationError(f"Caption contains {len(hashtags)} hashtag(s); max allowed is {max_hashtags}.")

    fluff = find_spam_fluff(QUOTE_RE.sub(" ", caption))
    if fluff:
        raise CaptionValidationError(f"Caption contains spam/fluff or links: {', '.join(fluff)}")

    ok, quote_errors = verify_verbatim_quotes(caption, verbatim_transcript)
    if not ok:
        raise CaptionValidationError("; ".join(quote_errors))

    if enforce_scroll_stopping:
        _validate_scroll_stopping(caption, verbatim_transcript)


def split_verbatim_sentences(verbatim_transcript: str) -> List[str]:
    tx = verbatim_transcript.strip()
    if not tx:
        return []
    parts = [p.strip() for p in re.split(r"(?<=[.?!])\s+", tx) if p.strip()]
    return parts if parts else [tx]


def select_verbatim_excerpts(
    verbatim_transcript: str,
    max_excerpts: int = 3,
    min_chars: int = 25,
) -> List[str]:
    """Select 1-3 punchline verbatim excerpts (scroll-stopping X caption rules).

    Delegates to select_punchline_excerpts (1-3 punchlines, no filler, no slurs).
    Signature kept for compatibility.
    """
    # Never falls back to positional selection: that could quote slurs/profanity or filler.
    return select_punchline_excerpts(verbatim_transcript, max_excerpts=max_excerpts)


def _legacy_select_verbatim_excerpts(
    verbatim_transcript: str,
    max_excerpts: int = 3,
    min_chars: int = 25,
) -> List[str]:
    sents = split_verbatim_sentences(verbatim_transcript)
    if not sents:
        return []
    if len(sents) <= max_excerpts:
        return sents

    grouped: List[str] = []
    buf = ""
    for s in sents:
        candidate = f"{buf} {s}".strip() if buf else s
        if len(candidate) < min_chars:
            buf = candidate
        else:
            grouped.append(candidate)
            buf = ""
    if buf:
        if grouped:
            grouped[-1] = f"{grouped[-1]} {buf}".strip()
        else:
            grouped.append(buf)

    if len(grouped) <= max_excerpts:
        return grouped

    if max_excerpts == 2:
        return [grouped[0], grouped[-1]]
    idxs = sorted({0, len(grouped) // 2, len(grouped) - 1})
    while len(idxs) < max_excerpts and len(idxs) < len(grouped):
        for i in range(1, len(grouped) - 1):
            if i not in idxs:
                idxs.append(i)
                if len(idxs) == max_excerpts:
                    break
        idxs.sort()
    return [grouped[i] for i in idxs]


def clean_speaker_name(speaker: str) -> str:
    s = (speaker or "").strip()
    if not s or re.fullmatch(r"speaker\s*\d+", s, re.IGNORECASE) or s.lower() in ("unknown", "none", "n/a", "guest", "host"):
        return ""
    return s



# ---------------------------------------------------------------------------
# Scroll-stopping X caption rules (opener strength, punchline quotes, safety)
# ---------------------------------------------------------------------------

GENERIC_OPENER_PATTERNS: List[re.Pattern] = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r"\bshares? (?:his |her |their |some |an? )?(?:insights?|thoughts?|views?|perspective)\b",
        r"\btalks? about\b",
        r"\bexplains? how\b",
        r"\bbreaks? (?:it |this |that )?down\b",
        r"\bbreakdown of\b",
        r"\bdiscuss(?:es|ing)?\b",
        r"\bwalks? (?:us |you )?through\b",
        r"\bopens? up (?:on|about)\b",
        r"\bgives? (?:his|her|their) take\b",
        r"\bshares? (?:his|her|their) take\b",
        r"\bweighs? in on\b",
    )
]

SPAM_FLUFF_PATTERNS: List[re.Pattern] = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r"\blisten closely\b",
        r"\bwatch (?:till|until|to) the end\b",
        r"\bthread\b",
        r"\bfollow for more\b",
        r"\bmust watch\b",
        r"https?://",
        r"\bwww\.",
    )
]

# Meta / classroom / host filler that should never be quoted when real substance exists.
FILLER_PATTERNS: List[re.Pattern] = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r"\bthat(?:'|\u2019)?s (?:the )?(?:whole |entire )?lesson\b",
        r"\bthat(?:'|\u2019)?s how you (?:determine|do|find|figure)\b",
        r"\bany questions\b",
        r"\blet(?:'|\u2019)?s (?:dive|jump|get) (?:in|into|right in)\b",
        r"\bthanks? (?:you )?for having me\b",
        r"\bthank you for having me\b",
        r"\bthat(?:'|\u2019)?s a (?:great|good) question\b",
        r"\bgreat question\b",
        r"\byou know what i mean\b",
        r"\bdoes that make sense\b",
        r"\bwelcome (?:back|to the)\b",
        r"\bthanks? for watching\b",
        r"\bmake sure to (?:like|subscribe)\b",
        r"^\W*(?:right|okay|ok|yeah|yes|no|sure|exactly|mm+|uh+|um+|so)\W*$",
    )
]

# Slurs and reach-throttling profanity: a sentence containing any of these is never quoted.
UNSAFE_LANGUAGE_PATTERNS: List[re.Pattern] = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r"\bretard(?:ed|s)?\b",
        r"\bnigg(?:a|as|er|ers|ah|uh)\b",
        r"\bfagg?(?:ot|ots)?\b",
        r"\btrann(?:y|ies)\b",
        r"\bkikes?\b",
        r"\bspics?\b",
        r"\bchinks?\b",
        r"\bwetbacks?\b",
        r"\bfuck\w*\b",
        r"\bsh[i1]t\w*\b",
        r"\bbitch(?:es|y)?\b",
        r"\bcunts?\b",
        r"\bassholes?\b",
        r"\bdick(?:head)?s?\b",
        r"\bpuss(?:y|ies)\b",
        r"\bcock(?:sucker)?s?\b",
        r"\bbastards?\b",
        r"\bwhore\b",
        r"\bslut\b",
    )
]

_BOLD_CLAIM_RE = re.compile(
    r"\b(?:not|never|no|nothing|none|nobody|doesn(?:'|\u2019)t|does not|don(?:'|\u2019)t|do not|"
    r"isn(?:'|\u2019)t|is not|won(?:'|\u2019)t|can(?:'|\u2019)t|cannot|wrong|useless|myth|lie|"
    r"lying|fake|backwards|mistake|stop|quit|lost|lose|losing|worst|biggest|only)\b",
    re.IGNORECASE,
)
_CONTRAST_RE = re.compile(r"\b(?:but|instead|actually|except|unless|however|rather)\b", re.IGNORECASE)
_MONEY_RE = re.compile(r"(?:\$|\b\d|\bmillion\b|\bbillion\b|\bthousand\b|\bdollars?\b|\bpercent\b|%)", re.IGNORECASE)
_MECHANISM_RE = re.compile(
    r"\b(?:what you do|what i do|the way|because|the reason|means|then you|you create|you build|the key|the secret)\b",
    re.IGNORECASE,
)
_CONFESSION_RE = re.compile(r"\b(?:i lost|i made|i was wrong|i failed|we lost|we made|i regret)\b", re.IGNORECASE)


def contains_unsafe_language(text: str) -> bool:
    t = normalize_for_verbatim_match(text or "")
    return any(p.search(t) for p in UNSAFE_LANGUAGE_PATTERNS)


def is_filler_sentence(text: str) -> bool:
    t = normalize_for_verbatim_match(text or "")
    return any(p.search(t) for p in FILLER_PATTERNS)


def find_generic_openers(text: str) -> List[str]:
    hits: List[str] = []
    for pat in GENERIC_OPENER_PATTERNS:
        m = pat.search(text or "")
        if m:
            hits.append(m.group(0))
    return hits


def find_spam_fluff(text: str) -> List[str]:
    hits: List[str] = []
    for pat in SPAM_FLUFF_PATTERNS:
        m = pat.search(text or "")
        if m:
            hits.append(m.group(0))
    return hits


def caption_opener(caption: str) -> str:
    """The first non-empty line of a caption (the scroll-stopping hook)."""
    for ln in (caption or "").splitlines():
        if ln.strip():
            return ln.strip()
    return ""


def punchline_score(sentence: str) -> float:
    """Higher = sharper, more debate-triggering, more worth quoting."""
    s = sentence or ""
    low = s.lower()
    score = 0.0
    if is_filler_sentence(s):
        score -= 10.0
    if _BOLD_CLAIM_RE.search(low):
        score += 4.0
    if _CONTRAST_RE.search(low):
        score += 1.5
    if _MONEY_RE.search(s):
        score += 2.5
    if _MECHANISM_RE.search(low):
        score += 1.5
    if _CONFESSION_RE.search(low):
        score += 2.0
    n = len(re.findall(r"[A-Za-z0-9$'\u2019]+", s))
    if 6 <= n <= 45:
        score += 2.0
    elif n < 4:
        score -= 2.0
    if s.strip().endswith("?"):
        score -= 1.5
    return score


def select_punchline_excerpts(
    verbatim_transcript: str,
    max_excerpts: int = 3,
) -> List[str]:
    """Pick 1-3 punchline verbatim sentences.

    - Never returns a sentence containing a slur / reach-throttling profanity (skipped, never rewritten).
    - Drops meta/classroom/host filler whenever substantive sentences exist.
    - Ranks by punchline strength, keeps only lines close to the best, returns them in transcript order.
    - Every returned excerpt is an exact sentence from the transcript.
    """
    max_excerpts = max(1, min(int(max_excerpts or 3), 3))
    sents = split_verbatim_sentences(verbatim_transcript)
    safe = [s for s in sents if not contains_unsafe_language(s)]
    if not safe:
        # Whisper often leaves long stretches without sentence punctuation, so one slur or
        # swear word can make the whole moment look like a single unsafe "sentence".
        # Salvage the clean verbatim stretches on either side of the unsafe words.
        safe = salvage_safe_spans(verbatim_transcript)
    if not safe:
        return []
    substantive = [s for s in safe if not is_filler_sentence(s)]
    pool = substantive if substantive else safe
    if len(pool) <= 2 and pool is substantive:
        return pool

    scored = [(punchline_score(s), i, s) for i, s in enumerate(pool)]
    best = max(sc for sc, _, _ in scored)
    threshold = max(1.5, best - 3.0)
    chosen = [t for t in scored if t[0] >= threshold]
    if not chosen:
        chosen = [max(scored, key=lambda t: (t[0], -t[1]))]
    chosen.sort(key=lambda t: (-t[0], t[1]))
    chosen = chosen[:max_excerpts]
    chosen.sort(key=lambda t: t[1])
    return [s for _, _, s in chosen]


def salvage_safe_spans(verbatim_transcript: str, min_words: int = 6) -> List[str]:
    """Clean verbatim stretches cut out of text whose every sentence contains unsafe language.

    Splits around each slur / profanity match and returns the contiguous pieces (exact substrings of
    the transcript) that carry at least `min_words` words. Never rewrites or reorders words.
    """
    text = verbatim_transcript or ""
    spans: List[tuple[int, int]] = []
    for pat in UNSAFE_LANGUAGE_PATTERNS:
        for m in pat.finditer(text):
            spans.append((m.start(), m.end()))
    if not spans:
        return [text.strip()] if text.strip() else []
    spans.sort()
    merged: List[List[int]] = []
    for a, b in spans:
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    pieces: List[str] = []
    prev = 0
    for a, b in merged:
        pieces.append(text[prev:a])
        prev = b
    pieces.append(text[prev:])
    out: List[str] = []
    for idx, piece in enumerate(pieces):
        t = piece.strip().strip(",;:-–— ").strip()
        if idx > 0:
            t = _drop_dangling_lead(t)
        t = _cut_before_trailing_filler(t, min_words)
        if len(re.findall(r"[A-Za-z0-9$']+", t)) >= min_words and not contains_unsafe_language(t):
            out.append(t)
    return out


_FILLER_CUT_RES: List[re.Pattern] = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r"\bthat(?:'|\u2019)?s (?:the )?(?:whole |entire )?lesson\b",
        r"\bany questions\b",
        r"\bthank you\b",
        r"\bthanks for watching\b",
    )
]


def _cut_before_trailing_filler(piece: str, min_words: int) -> str:
    """Trim an unpunctuated salvaged stretch at the first classroom/outro filler phrase, if what
    remains before it is still a substantial quote. Result is still an exact substring."""
    cut = len(piece)
    for pat in _FILLER_CUT_RES:
        m = pat.search(piece)
        if m and m.start() < cut:
            cut = m.start()
    head = piece[:cut].strip().strip(",;:- ").strip()
    if cut < len(piece) and len(re.findall(r"[A-Za-z0-9$']+", head)) >= min_words:
        return head
    return piece


_CLAUSE_STARTERS = {
    "what", "why", "how", "when", "where", "because", "if", "you", "i", "we", "they", "he", "she",
    "the", "this", "that", "there", "it", "so", "but", "and", "people", "most",
}


def _drop_dangling_lead(piece: str, max_drop: int = 3) -> str:
    """Drop up to max_drop leftover words right after a removed unsafe word (e.g. 'thing' in
    'retarded thing what you do ...') until a word that can start a clause. Result is still an exact substring."""
    words = piece.split()
    strip_chars = ",.;:!?\"'()"
    k = 0
    while k < min(max_drop, len(words)) and words[k].strip(strip_chars).lower() not in _CLAUSE_STARTERS:
        k += 1
    if k == 0 or k >= len(words) or words[k].strip(strip_chars).lower() not in _CLAUSE_STARTERS:
        return piece
    pos = 0
    for n in range(k):
        pos = piece.index(words[n], pos) + len(words[n])
    return piece[pos:].strip()


def best_punchline(excerpts: List[str]) -> str:
    if not excerpts:
        return ""
    return max(excerpts, key=lambda s: (punchline_score(s), -len(s)))


def opener_issues(opener: str) -> List[str]:
    """Problems that make an opener weak, generic, unsafe or spammy."""
    issues: List[str] = []
    o = (opener or "").strip()
    if not o:
        return ["empty opener"]
    issues += [f"generic opener: {g}" for g in find_generic_openers(o)]
    issues += [f"banned cliche: {c}" for c in find_banned_cliches(o)]
    issues += [f"spam fluff: {f}" for f in find_spam_fluff(o)]
    if contains_unsafe_language(o):
        issues.append("unsafe language")
    return issues


def _statement_form(sentence: str) -> str:
    """Turn a verbatim punchline into an unquoted statement for the opener (words unchanged)."""
    t = (sentence or "").strip().rstrip(".?! ")
    if len(t) > 110:
        t = t[:107].rsplit(" ", 1)[0]
    if len(t) >= 2 and t[0].isupper() and t[1].islower() and not t.startswith(("I ", "I'")):
        t = t[0].lower() + t[1:]
    return t


def build_scroll_stopping_hooks(speaker: str, excerpts: List[str], why_interesting: str = "") -> List[str]:
    """Deterministic fallback openers: name the speaker and lead with the sharpest punchline, stated plainly."""
    punch = _statement_form(best_punchline(excerpts))
    if punch and contains_unsafe_language(punch):
        punch = ""
    core = (why_interesting or "").strip().rstrip(".")
    if len(core) >= 2 and core[0].isupper() and core[1].islower() and not core.startswith(("I ", "I'")):
        core = core[0].lower() + core[1:]
    who = (speaker or "").strip()
    hooks: List[str] = []
    if who and punch:
        hooks = [
            f"{who} says {punch}",
            f"{who} puts it plainly: {punch}",
            f"{who} says it outright: {punch}",
        ]
    elif punch:
        hooks = [
            f"Said outright: {punch}",
            f"Put plainly: {punch}",
            f"On the record: {punch}",
        ]
    if core and not contains_unsafe_language(core):
        hooks.append(f"{who} says {core}" if who else f"The part most people miss: {core}")
    hooks += [
        f"{who} makes a claim worth hearing in full".strip(),
        "A claim worth hearing in full",
        "One line that reframes everything",
    ]
    out: List[str] = []
    for h in hooks:
        h = strip_emojis_and_hashtags(h, allow_hashtags=0).strip().rstrip(".")
        if h and not opener_issues(h) and h.lower() not in {o.lower() for o in out}:
            out.append(h)
    return out


SCROLL_STOPPING_PROMPT_RULES = (
    "SCROLL-STOPPING OPENER (mandatory):\n"
    "- Write ONE tight, plain-English sentence that names the speaker or @handle (only if provided) and leads with the "
    "sharpest tension in the clip: the counterintuitive/contrarian claim, the candid confession, or the money stakes.\n"
    "- Frame it like a news-style reveal that makes the reader need to watch the clip for the tone, chart or full delivery. "
    "Target energy example: '@DumbMoneyHunter says \"market bias\" doesn't even exist, and most traders are doing it completely backwards.'\n"
    "- FORBIDDEN weak/generic openers: 'shares insights', 'talks about', 'explains how', 'breaks down', 'discusses', "
    "'walks through', 'opens up on', 'shares his take'.\n"
    "- NEVER exaggerate, NEVER invent facts, numbers, names or outcomes that are not in the transcript.\n"
    "- NEVER put slurs or profanity in the opener, even if the speaker used them.\n"
    "- If you put words in quotation marks, they must be copied EXACTLY from the transcript.\n"
    "QUOTE CHOICE: the verbatim quotes under the opener must be the punchlines only: the bold claim and the core "
    "mechanism/reveal. NEVER quote meta, classroom or host filler such as 'That's the whole lesson', "
    "'Any questions on that?', 'Let's dive in', 'Thanks for having me', 'That's a great question', 'Right?', "
    "'You know what I mean'. NEVER quote a sentence containing a slur or profanity; use the clean surrounding sentences.\n"
    "- No hashtags, no emojis, no links, no 'watch till the end', no 'thread', no 'listen closely'.\n"
)


def _validate_scroll_stopping(caption: str, verbatim_transcript: str) -> None:
    """Generated-caption checks: strong opener, punchline-only quotes, platform-safe quotes."""
    opener = caption_opener(caption)
    generic = find_generic_openers(opener)
    if generic:
        raise CaptionValidationError(f"Opener is weak/generic: {', '.join(generic)}")
    if contains_unsafe_language(opener):
        raise CaptionValidationError("Opener contains a slur or reach-throttling profanity.")

    all_quotes = extract_quoted_strings(caption)
    body = "\n".join((caption or "").splitlines()[1:])
    quotes = extract_quoted_strings(body)
    if len(quotes) > 3:
        raise CaptionValidationError(f"Caption has {len(quotes)} quote blocks; maximum is 3 punchline quotes.")
    for q in all_quotes:
        if contains_unsafe_language(q):
            raise CaptionValidationError(f"Quote contains a slur or reach-throttling profanity: {q!r}")

    sents = split_verbatim_sentences(verbatim_transcript)
    substantive_safe = [x for x in sents if not contains_unsafe_language(x) and not is_filler_sentence(x)]
    if substantive_safe:
        filler_quotes = [
            q for q in all_quotes
            if is_filler_sentence(q) or all(is_filler_sentence(part) for part in split_verbatim_sentences(q))
        ]
        if filler_quotes:
            raise CaptionValidationError(
                "Caption quotes filler line(s) while substantive verbatim lines exist: "
                + "; ".join(repr(q) for q in filler_quotes)
            )

