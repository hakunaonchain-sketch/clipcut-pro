"""Automatic pre-send X hook quality gate.

Runs on every generated X caption (initial generation and "Regenerate caption") before it is
sent to Telegram. Defects are detected deterministically; when any are found a targeted LLM
repair pass (normal Groq model rotation via call_llm_json) rewrites the hook in Hakuna's
emotional Twitter storyteller voice without inventing facts. If the repair fails, is rejected,
or the LLM is rate-limited, a safe deterministic cleanup fixes the defects instead.

Clean captions are returned byte-for-byte unchanged.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

GENERIC_NAMES = {
    "", "speaker", "speaker 1", "speaker 2", "unknown", "host", "guest", "none", "n/a", "narrator",
    "interviewer", "the speaker", "this speaker",
}

BANNED_PHRASES: Tuple[Tuple[str, str], ...] = (
    ("template_phrase", r"\bhere(?:'|’)?s\s+the\s+extraordinary\s+part\b"),
    ("template_phrase", r"\bhere\s+is\s+the\s+extraordinary\s+part\b"),
    ("template_phrase", r"\bhere(?:'|’)?s\s+the\s+crazy\s+part\b"),
    ("template_phrase", r"\bhere\s+is\s+the\s+crazy\s+part\b"),
    ("template_phrase", r"\blet\s+that\s+sink\s+in\b"),
    ("template_phrase", r"\bthis\s+passive\s+income\s+expert\b"),
    ("hedge_reportedly", r"\b(?:reportedly|allegedly)\b"),
    ("generic_cta", r"\bwhat\s+do\s+you\s+think\s*\??"),
    ("generic_cta", r"(?:^|(?<=[.!?\n\"”]))\s*thoughts\s*\?"),
    ("generic_cta", r"\bcomment\s+below\b"),
    ("generic_cta", r"\bfollow\s+for\s+more\b"),
    ("generic_cta", r"\bdrop\s+a\s+comment\b"),
)
_BANNED_COMPILED = [(kind, re.compile(pat, re.IGNORECASE)) for kind, pat in BANNED_PHRASES]

NEWS_TONE_RE = re.compile(
    r"\b(?:explains\s+why|breaks\s+down|discusses\s+how|discusses\s+the|shares\s+(?:his|her|their)\s+thoughts|"
    r"talks\s+about|speaks\s+on|in\s+a\s+recent\s+interview|during\s+a\s+recent\s+podcast|"
    r"in\s+a\s+new\s+interview|opened\s+up\s+in\s+an\s+interview|according\s+to)\b",
    re.IGNORECASE,
)

MAX_HOOK_WORDS = 38
MAX_HOOK_CHARS = 240

_GENERIC_LEAD_RE = re.compile(
    r"^(?:this|the)\s+(?:speaker|guest|man|woman|guy|trader|investor|entrepreneur|podcaster|creator)\b",
    re.IGNORECASE,
)


@dataclass
class HookDefect:
    kind: str
    detail: str

    def to_dict(self) -> dict:
        return {"kind": self.kind, "detail": self.detail}


@dataclass
class HookGateResult:
    caption: str
    defects: List[HookDefect] = field(default_factory=list)
    action: str = "unchanged"  # unchanged | llm_repair | deterministic_cleanup | unrepaired
    remaining_defects: List[HookDefect] = field(default_factory=list)

    @property
    def changed(self) -> bool:
        return self.action in ("llm_repair", "deterministic_cleanup")


def _first_line(caption: str) -> str:
    for line in (caption or "").splitlines():
        if line.strip():
            return line.strip()
    return ""


def _recognizable(name: str) -> bool:
    n = (name or "").strip()
    if n.lower() in GENERIC_NAMES or n.startswith("@"):
        return False
    return bool(re.match(r"^[A-Z]", n)) and len(n) >= 2


def _name_in_line(line: str, name: str) -> bool:
    parts = [p for p in re.split(r"\s+", name.strip()) if p]
    if not parts:
        return True
    low = line.lower()
    if name.lower() in low:
        return True
    # A recognisable first name or surname alone still names the person ("Togi", "Colbert").
    cands = {parts[0].lower(), parts[-1].lower()}
    return any(len(c) >= 3 and re.search(rf"\b{re.escape(c)}\b", low) for c in cands)


def audit_x_caption(caption: str, speaker: str = "") -> List[HookDefect]:
    """Deterministically detect hook defects in an X caption."""
    defects: List[HookDefect] = []
    text = caption or ""
    line1 = _first_line(text)
    if not line1:
        return [HookDefect("empty", "caption is empty")]

    first_alpha = next((ch for ch in line1 if ch.isalpha()), "")
    if first_alpha and first_alpha.islower():
        defects.append(HookDefect("lowercase_opener", f"line 1 starts lowercase: {line1[:40]!r}"))
    elif line1.startswith("@"):
        defects.append(HookDefect("lowercase_opener", "line 1 opens with an @handle"))

    if _recognizable(speaker) and not _name_in_line(line1, speaker):
        defects.append(HookDefect("missing_name", f"line 1 does not name {speaker}"))

    for kind, rx in _BANNED_COMPILED:
        m = rx.search(text)
        if m:
            defects.append(HookDefect(kind, f"banned phrase {m.group(0).strip()!r}"))

    m_news = NEWS_TONE_RE.search(line1)
    if m_news:
        defects.append(HookDefect("news_headline_tone", f"news/headline phrasing {m_news.group(0)!r}"))

    words = line1.split()
    if len(words) > MAX_HOOK_WORDS or len(line1) > MAX_HOOK_CHARS:
        defects.append(HookDefect("bloated_opening", f"line 1 is {len(words)} words / {len(line1)} chars"))
    return defects


def _numbers(text: str) -> set:
    return set(re.findall(r"\d+(?:[.,]\d+)*", text or ""))


def _split_blocks(caption: str) -> Tuple[str, List[str]]:
    blocks = [b.strip() for b in re.split(r"\n\s*\n+", (caption or "").strip()) if b.strip()]
    if not blocks:
        return "", []
    return blocks[0], blocks[1:]


def _join_blocks(hook: str, rest: Sequence[str]) -> str:
    return "\n\n".join([hook.strip()] + [r.strip() for r in rest if r.strip()]).strip()


def _remove_banned(text: str) -> str:
    out = text
    for kind, rx in _BANNED_COMPILED:
        if kind == "hedge_reportedly":
            out = rx.sub("", out)
        else:
            # Drop the whole sentence/clause that carries the banned phrase when it is a short tag,
            # otherwise drop just the phrase.
            out = rx.sub("", out)
    out = re.sub(r"[ \t]{2,}", " ", out)
    out = re.sub(r"\s+([,.!?])", r"\1", out)
    out = re.sub(r"(^|\n)\s*[:\-–—,]\s*", r"\1", out)
    out = re.sub(r"[:\-–—]\s*([.!?])", r"\1", out)
    return out


_NEWS_VERB_REWRITES = (
    (r"\bexplains\s+why\b", "admits why"),
    (r"\bbreaks\s+down\b", "lays out"),
    (r"\bdiscusses\s+(?:how|the)\b", "gets honest about"),
    (r"\bshares\s+(?:his|her|their)\s+thoughts(?:\s+on)?\b", "opens up about"),
    (r"\btalks\s+about\b", "opens up about"),
    (r"\bspeaks\s+on\b", "opens up about"),
    (r"\s+(?:in|during)\s+a\s+(?:recent|new)\s+(?:interview|podcast)\b", ""),
    (r"\bopened\s+up\s+in\s+an\s+interview\b", "opened up"),
    (r"\baccording\s+to\b", ""),
)


def _soften_news_tone(hook: str) -> str:
    out = hook
    for pat, repl in _NEWS_VERB_REWRITES:
        out = re.sub(pat, repl, out, flags=re.IGNORECASE)
    return re.sub(r"\s{2,}", " ", out).strip()


def deterministic_cleanup(caption: str, speaker: str = "") -> str:
    """Safe, fact-preserving cleanup of hook defects. Never invents details."""
    hook, rest = _split_blocks(caption)
    rest = [_remove_banned(r).strip() for r in rest]
    rest = [r for r in rest if r and re.search(r"[A-Za-z0-9]", r)]
    hook = _remove_banned(hook).strip()

    # If the hook vanished with the banned phrase, promote the first sentence of the body.
    if not re.search(r"[A-Za-z]", hook) and rest:
        first = rest[0].strip(" \"“”")
        hook = first
        rest = rest[1:]

    hook = hook.strip(" :;-–—,.")
    hook = re.sub(r"^[.!?]+\s*", "", hook)
    hook = re.sub(r"\s{2,}", " ", hook)
    hook = _soften_news_tone(hook)

    name = (speaker or "").strip()
    if _recognizable(name) and hook and not _name_in_line(hook, name):
        m = _GENERIC_LEAD_RE.match(hook)
        if m:
            hook = name + hook[m.end():]
        elif re.match(r"^(?:he|she|they)\b", hook, re.IGNORECASE):
            hook = re.sub(r"^(?:he|she|they)\b", name, hook, count=1, flags=re.IGNORECASE)
        else:
            body = hook
            # Keep proper nouns / "I" capitalised after the inserted name.
            fw = body.split()[0].strip(",.;:!?\"“”") if body.split() else ""
            if body and body[0].isupper() and fw not in ("I",) and not fw.isupper() and not _is_proper_in(fw, caption):
                body = body[0].lower() + body[1:]
            hook = f"{name} said it plainly: {body}" if not body.lower().startswith(name.lower()) else body

    # Bloated opening: cut at a natural clause boundary inside the limit.
    if len(hook.split()) > MAX_HOOK_WORDS or len(hook) > MAX_HOOK_CHARS:
        cut = None
        for m in re.finditer(r"[,;:—–]|\s+(?:but|and|because|when|while)\s+", hook):
            prefix = hook[: m.start()]
            if 6 <= len(prefix.split()) <= MAX_HOOK_WORDS and len(prefix) <= MAX_HOOK_CHARS:
                cut = prefix
        if cut is None:
            cut = " ".join(hook.split()[:MAX_HOOK_WORDS])
        hook = cut.rstrip(" ,;:—–-")
        while len(hook) > MAX_HOOK_CHARS and len(hook.split()) > 6:
            hook = " ".join(hook.split()[:-1]).rstrip(" ,;:—–-")
    if hook and hook[-1] not in ".?!\"”'’":
        hook += "."

    # Capitalize first letter of every paragraph.
    def _cap(s: str) -> str:
        for i, ch in enumerate(s):
            if ch.isalpha():
                return s[:i] + ch.upper() + s[i + 1:]
            if ch in "\"“'‘":
                continue
        return s

    if _recognizable(name):
        for part in name.split():
            if len(part) >= 3:
                hook = re.sub(rf"\b{re.escape(part.lower())}\b", part, hook)
    hook = _cap(hook)
    rest = [_cap(r) for r in rest]
    return _join_blocks(hook, rest)


def _is_proper_in(word: str, text: str) -> bool:
    if not word or not word[0].isupper():
        return False
    return bool(re.search(rf"(?<![.!?]\s)(?<!^)\b{re.escape(word)}\b", text or ""))


_REPAIR_SYSTEM = (
    "You are an emotional Twitter storyteller who writes X hooks for podcast clips. "
    "You repair a flawed X caption. Rewrite ONLY what is needed so the caption passes every check, "
    "in a natural, human, emotional storytelling voice.\n"
    "RULES:\n"
    "- Line 1 must start with a capital letter and, when a speaker name is given, must include that recognisable name.\n"
    "- Line 1 must be punchy (under 35 words), open on the most emotionally loaded or surprising moment, "
    "and never sound like a news headline.\n"
    "- Never use: 'Here's the extraordinary part', 'Here is the extraordinary part', 'Here's the crazy part', "
    "'Let that sink in', 'This passive income expert', 'reportedly', 'allegedly', 'What do you think?', "
    "'Thoughts?', 'Comment below', 'Follow for more', hashtags, emojis, labels.\n"
    "- NEVER invent names, numbers, quotes or facts. Use only what is in the caption and transcript.\n"
    "- Keep the sub-hook paragraphs unless they contain a banned phrase.\n"
    "Return STRICT JSON ONLY: {\"hook\": string, \"sub_hook\": array of strings}"
)


def _llm_repair(
    caption: str,
    defects: Sequence[HookDefect],
    *,
    speaker: str,
    transcript: str,
    llm_fn: Callable[[str, str], dict],
) -> Optional[str]:
    import json

    user = json.dumps(
        {
            "speaker": speaker or "(not named — do not invent a name)",
            "defects": [d.to_dict() for d in defects],
            "caption": caption,
            "transcript": transcript,
        },
        ensure_ascii=False,
    )
    try:
        raw = llm_fn(_REPAIR_SYSTEM, user) or {}
    except Exception:
        return None
    if not isinstance(raw, dict):
        return None
    hook = str(raw.get("hook") or "").strip()
    sub = raw.get("sub_hook")
    if isinstance(sub, str):
        paras = [p.strip() for p in re.split(r"\n\s*\n+", sub) if p.strip()]
    elif isinstance(sub, list):
        paras = [str(p).strip() for p in sub if str(p).strip()]
    else:
        paras = []
    if not hook:
        return None
    if not paras:
        _, paras = _split_blocks(caption)
    return _join_blocks(hook, paras)


def gate_x_caption(
    caption: str,
    *,
    speaker: str = "",
    transcript: str = "",
    llm_fn: Optional[Callable[[str, str], dict]] = None,
    use_llm: bool = True,
) -> HookGateResult:
    """Audit a caption and repair it if needed. Clean captions are returned unchanged."""
    defects = audit_x_caption(caption, speaker)
    if not defects:
        return HookGateResult(caption=caption, defects=[], action="unchanged")

    caller = llm_fn
    if caller is None and use_llm:
        has_keys = bool((os.environ.get("GROQ_API_KEY") or "").strip() or (os.environ.get("GEMINI_API_KEY") or "").strip())
        if has_keys:
            from clipengine.llm import call_llm_json

            caller = call_llm_json

    if caller is not None:
        # Normal LLM operation runs first; deterministic cleanup only if it fails or is rejected.
        repaired = _llm_repair(caption, defects, speaker=speaker, transcript=transcript, llm_fn=caller)
        if repaired:
            remaining = audit_x_caption(repaired, speaker)
            source = (transcript or "") + " " + (caption or "")
            invented = [n for n in _numbers(repaired) if n not in _numbers(source)]
            if not remaining and not invented and "#" not in repaired:
                return HookGateResult(caption=repaired, defects=list(defects), action="llm_repair")

    cleaned = deterministic_cleanup(caption, speaker)
    remaining = audit_x_caption(cleaned, speaker)
    if cleaned and len(remaining) < len(defects):
        return HookGateResult(caption=cleaned, defects=list(defects), action="deterministic_cleanup", remaining_defects=remaining)
    if cleaned and not remaining:
        return HookGateResult(caption=cleaned, defects=list(defects), action="deterministic_cleanup")
    return HookGateResult(caption=caption, defects=list(defects), action="unrepaired", remaining_defects=remaining)
