"""Dedicated @katsuxbt-inspired X Caption Engine."""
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
    find_banned_cliches,
    opener_issues,
    select_verbatim_excerpts,
    strip_emojis_and_hashtags,
    validate_x_caption,
)
from .moments import Moment


@dataclass
class KatsuCaptionResult:
    style: str = "katsuxbt"
    headline: str = ""
    context_line: str = ""
    verbatim_excerpts: List[str] = field(default_factory=list)
    attribution: str = ""
    caption: str = ""

    def render(self) -> str:
        parts = [self.headline.strip().rstrip(".")]
        if self.context_line.strip():
            parts.append(self.context_line.strip())
        for q in self.verbatim_excerpts:
            parts.append(f"“{q}”")
        if self.attribution.strip():
            parts.append(self.attribution.strip())
        return "\n\n".join(parts).strip()

    def to_dict(self) -> dict:
        return {
            "style": self.style,
            "headline": self.headline,
            "context_line": self.context_line,
            "verbatim_excerpts": self.verbatim_excerpts,
            "attribution": self.attribution,
            "caption": self.caption,
        }


def _fallback_katsu_framing(moment: Moment, speaker: str, source_channel: str) -> tuple[str, str]:
    excerpts = select_verbatim_excerpts(moment.verbatim_transcript, max_excerpts=3)
    hooks = build_scroll_stopping_hooks(speaker, excerpts, moment.why_interesting)
    headline = hooks[0] if hooks else (f"{speaker} makes a claim worth hearing in full" if speaker else "A claim worth hearing in full")
    # No generic filler context line: keep the curiosity gap between the opener and the punchline quotes.
    return headline, ""


def _call_groq_katsu(
    moment: Moment,
    speaker: str,
    source_channel: str,
    model: str = "",
) -> tuple[str, str]:
    if not ((os.environ.get("GROQ_API_KEY") or "").strip() or (os.environ.get("GEMINI_API_KEY") or "").strip()):
        return "", ""
    system = (
        "You write scroll-stopping storytelling X clip captions for finance/trading/business clips, inspired by @katsuxbt.\n"
        "Your goal: make skipping the video feel impossible while the viewer still needs to press play for the tone and full delivery.\n"
        + SCROLL_STOPPING_PROMPT_RULES
        + "Rules:\n"
        "- Return a 'headline': the single scroll-stopping opener sentence described above (no trailing period).\n"
        "- Return 'context_line': usually an empty string. Only add ONE short factual sentence if a cold viewer truly cannot "
        "grasp the stakes otherwise, and never reveal the payoff of the quotes.\n"
        "- Stay 100% faithful to the transcript. NEVER invent statements, NEVER exaggerate, NEVER change meaning.\n"
        "- Zero emojis, zero hashtags, zero links, zero generic AI clichés ('You won't believe', 'This changes everything', 'In this clip', 'Here's why').\n"
        'Return strict JSON: {"headline": str, "context_line": str}'
    )
    user = (
        f"Speaker: {speaker or 'Not identified'}\n"
        f"Source channel/show: {source_channel or 'Not provided'}\n"
        f"Why interesting: {moment.why_interesting}\n"
        f"Verbatim transcript:\n{moment.verbatim_transcript}"
    )
    try:
        data = call_llm_json(system, user, model=model or None, temperature=0.25, timeout=60)
    except Exception:
        return "", ""
    return str(data.get("headline") or "").strip(), str(data.get("context_line") or "").strip()


def generate_katsuxbt_caption(
    moment: Moment,
    source_channel: str = "",
    source_handle: str = "",
    framing_generator: Optional[Callable[[Moment, str, str], tuple[str, str]]] = None,
) -> KatsuCaptionResult:
    speaker = clean_speaker_name(moment.speaker)
    excerpts = select_verbatim_excerpts(moment.verbatim_transcript, max_excerpts=3, min_chars=20)
    if not excerpts:
        raise CaptionValidationError("Moment has an empty verbatim transcript.")

    headline, context_line = "", ""
    if framing_generator is not None:
        headline, context_line = framing_generator(moment, speaker, source_channel)
    else:
        try:
            headline, context_line = _call_groq_katsu(moment, speaker, source_channel)
        except Exception:
            headline, context_line = "", ""

    fb_head, fb_ctx = _fallback_katsu_framing(moment, speaker, source_channel)
    headline = strip_emojis_and_hashtags(headline, allow_hashtags=0).rstrip(".")
    context_line = strip_emojis_and_hashtags(context_line, allow_hashtags=0)

    if not headline or opener_issues(headline):
        headline = fb_head
    if (
        not context_line
        or find_banned_cliches(context_line)
        or opener_issues(context_line)
        or contains_unsafe_language(context_line)
    ):
        context_line = fb_ctx

    attribution = ""
    if source_channel and source_handle:
        handle = source_handle if source_handle.startswith("@") else f"@{source_handle}"
        attribution = f"Source: {source_channel} ({handle})"
    elif source_channel:
        attribution = f"Source: {source_channel}"
    elif source_handle:
        handle = source_handle if source_handle.startswith("@") else f"@{source_handle}"
        attribution = f"Source: {handle}"

    res = KatsuCaptionResult(
        style="katsuxbt",
        headline=headline,
        context_line=context_line,
        verbatim_excerpts=excerpts,
        attribution=attribution,
    )
    res.caption = res.render()
    validate_x_caption(res.caption, moment.verbatim_transcript, max_hashtags=0, enforce_scroll_stopping=True)
    return res
