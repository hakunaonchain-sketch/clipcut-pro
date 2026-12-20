"""Dedicated @yonann-inspired X Caption Engine."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Callable, List, Optional

from clipengine.llm import call_llm_json

from .caption_rules import (
    SCROLL_STOPPING_PROMPT_RULES,
    CaptionValidationError,
    build_scroll_stopping_hooks,
    clean_speaker_name,
    contains_unsafe_language,
    extract_quoted_strings,
    is_filler_sentence,
    opener_issues,
    split_verbatim_sentences,
    verify_verbatim_quotes,
    select_verbatim_excerpts,
    strip_emojis_and_hashtags,
    validate_x_caption,
)
from .moments import Moment


@dataclass
class YonannCaptionResult:
    style: str = "yonann"
    hooks: List[str] = field(default_factory=list)
    selected_hook_index: int = 0
    verbatim_excerpts: List[str] = field(default_factory=list)
    credit_line: str = ""
    caption: str = ""

    def render(self, hook_index: Optional[int] = None) -> str:
        idx = self.selected_hook_index if hook_index is None else max(0, min(len(self.hooks) - 1, hook_index))
        hook = self.hooks[idx].strip().rstrip(".")
        quote_blocks = [f"“{q}”" for q in self.verbatim_excerpts]
        return "\n\n".join([hook, *quote_blocks]).strip()

    def to_dict(self) -> dict:
        return {
            "style": self.style,
            "hooks": self.hooks,
            "selected_hook_index": self.selected_hook_index,
            "verbatim_excerpts": self.verbatim_excerpts,
            "credit_line": self.credit_line,
            "caption": self.caption,
        }


def _fallback_three_hooks(moment: Moment, speaker: str) -> List[str]:
    excerpts = select_verbatim_excerpts(moment.verbatim_transcript, max_excerpts=3)
    return build_scroll_stopping_hooks(speaker, excerpts, moment.why_interesting)


def _hook_quotes_ok(hook: str, transcript: str) -> bool:
    if not extract_quoted_strings(hook):
        return True
    ok, _ = verify_verbatim_quotes(hook, transcript)
    if not ok:
        return False
    sents = split_verbatim_sentences(transcript)
    substantive = [x for x in sents if not contains_unsafe_language(x) and not is_filler_sentence(x)]
    for q in extract_quoted_strings(hook):
        if contains_unsafe_language(q):
            return False
        if substantive and (is_filler_sentence(q) or all(is_filler_sentence(x) for x in split_verbatim_sentences(q))):
            return False
    return True


def _call_groq_yonann(
    moment: Moment,
    speaker: str,
    excerpts: List[str],
    model: str = "",
) -> List[str]:
    if not ((os.environ.get("GROQ_API_KEY") or "").strip() or (os.environ.get("GEMINI_API_KEY") or "").strip()):
        return []
    system = (
        "You write scroll-stopping X clip opening hooks for finance/trading/business clips, inspired by @yonann.\n"
        + SCROLL_STOPPING_PROMPT_RULES
        + "Rules:\n"
        "- Produce 3 DISTINCT alternative single-sentence hooks for the same clip.\n"
        "- Vary sentence structure naturally (do NOT repeat the exact same template 3 times).\n"
        "- Use concrete facts, numbers, and names actually present in the transcript.\n"
        "- Include the speaker's name ONLY if provided; never guess or invent a speaker.\n"
        "- NEVER exaggerate, NEVER invent facts, NEVER use emojis, NEVER use hashtags.\n"
        "- NEVER use AI clichés ('You won't believe', 'This changes everything', 'In this clip', 'Here's why').\n"
        "- No trailing period on the hook line.\n"
        'Return strict JSON: {"hooks": [str, str, str]}'
    )
    user = (
        f"Speaker: {speaker or 'Not identified (do not invent a name)'}\n"
        f"Why this moment matters: {moment.why_interesting}\n"
        f"Verbatim transcript:\n{moment.verbatim_transcript}\n\n"
        "Locked punchline verbatim excerpts that will appear below the hook:\n" + "\n".join(f"- {e}" for e in excerpts)
        + "\n\nLead the hook with the sharpest tension these lines create, without spoiling the full delivery."
    )
    try:
        data = call_llm_json(system, user, model=model or None, temperature=0.4, timeout=60)
    except Exception:
        return []
    return [str(h).strip() for h in (data.get("hooks") or []) if str(h).strip()]


def generate_yonann_caption(
    moment: Moment,
    source_channel: str = "",
    source_handle: str = "",
    hook_generator: Optional[Callable[[Moment, str, List[str]], List[str]]] = None,
) -> YonannCaptionResult:
    speaker = clean_speaker_name(moment.speaker)
    excerpts = select_verbatim_excerpts(moment.verbatim_transcript, max_excerpts=3)
    if not excerpts:
        raise CaptionValidationError("Moment has an empty verbatim transcript.")

    raw_hooks: List[str] = []
    if hook_generator is not None:
        raw_hooks = hook_generator(moment, speaker, excerpts)
    else:
        try:
            raw_hooks = _call_groq_yonann(moment, speaker, excerpts)
        except Exception:
            raw_hooks = []

    fallback_hooks = _fallback_three_hooks(moment, speaker)
    clean_hooks: List[str] = []
    seen_lower: set[str] = set()
    for candidate in [*raw_hooks, *fallback_hooks]:
        h = strip_emojis_and_hashtags(candidate, allow_hashtags=0).strip().rstrip(".")
        if not h or opener_issues(h) or not _hook_quotes_ok(h, moment.verbatim_transcript):
            continue
        if h.lower() in seen_lower:
            continue
        seen_lower.add(h.lower())
        clean_hooks.append(h)
        if len(clean_hooks) == 3:
            break

    i = 0
    while len(clean_hooks) < 3 and fallback_hooks:
        cand = fallback_hooks[i % len(fallback_hooks)]
        if i >= len(fallback_hooks):
            cand = f"{cand} ({len(clean_hooks) + 1})" if cand not in clean_hooks else cand
        if cand not in clean_hooks:
            clean_hooks.append(cand)
        i += 1
        if i > 20:
            break
    while len(clean_hooks) < 3:
        clean_hooks.append(clean_hooks[-1] if clean_hooks else "A claim worth hearing in full")

    credit = ""
    if source_handle:
        credit = f"ft. {source_handle}" if source_handle.startswith("@") else f"ft. @{source_handle}"
    elif source_channel:
        credit = f"via. {source_channel}"

    res = YonannCaptionResult(
        style="yonann",
        hooks=clean_hooks[:3],
        selected_hook_index=0,
        verbatim_excerpts=excerpts,
        credit_line=credit,
    )
    res.caption = res.render(0)

    for i in range(len(res.hooks)):
        validate_x_caption(res.render(i), moment.verbatim_transcript, max_hashtags=0, enforce_scroll_stopping=True)

    return res
