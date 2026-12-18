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
QUOTE_RE = re.compile(r'[“"]([^”"]{4,})[”"]')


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
            if len(norm_part) < 3:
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


def validate_x_caption(caption: str, verbatim_transcript: str, max_hashtags: int = 0) -> None:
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

    ok, quote_errors = verify_verbatim_quotes(caption, verbatim_transcript)
    if not ok:
        raise CaptionValidationError("; ".join(quote_errors))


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
