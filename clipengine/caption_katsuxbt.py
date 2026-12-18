"""Dedicated @katsuxbt-inspired X Caption Engine."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Callable, List, Optional

import requests

from .caption_rules import (
    CaptionValidationError,
    clean_speaker_name,
    find_banned_cliches,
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
    core = moment.why_interesting.strip().rstrip(".")

    def _lower_lead(s: str) -> str:
        if len(s) >= 2 and s[0].isupper() and s[1].islower() and not s.startswith(("I ", "I'")):
            return s[0].lower() + s[1:]
        return s

    if speaker:
        headline = f"{speaker} walks through how {_lower_lead(core)}"
    else:
        headline = f"The full story behind how {_lower_lead(core)}"

    if source_channel:
        context = f"Speaking on {source_channel}, the conversation lays out the exact sequence of events and what was actually at stake."
    else:
        context = "The exchange lays out the full context behind the decision and why the outcome mattered."
    return headline, context


def _call_groq_katsu(
    moment: Moment,
    speaker: str,
    source_channel: str,
    model: str = "",
) -> tuple[str, str]:
    api_key = (os.environ.get("GROQ_API_KEY") or "").strip()
    if not api_key:
        return "", ""
    system = (
        "You write context-first storytelling X clip captions inspired by @katsuxbt.\n"
        "Your goal: make the viewer understand WHY the moment matters before pressing play.\n"
        "Rules:\n"
        "- Return a natural, concrete storytelling 'headline' (1 rich sentence setting up the conflict/stakes/outcome, no trailing period).\n"
        "- Return an optional 1-sentence factual 'context_line' only if extra framing helps a cold viewer understand the stakes.\n"
        "- Stay 100% faithful to the transcript. NEVER invent statements, NEVER exaggerate, NEVER change meaning.\n"
        "- Zero emojis, zero hashtags, zero generic AI clichés ('You won't believe', 'This changes everything', 'In this clip', 'Here's why').\n"
        'Return strict JSON: {"headline": str, "context_line": str}'
    )
    user = (
        f"Speaker: {speaker or 'Not identified'}\n"
        f"Source channel/show: {source_channel or 'Not provided'}\n"
        f"Why interesting: {moment.why_interesting}\n"
        f"Verbatim transcript:\n{moment.verbatim_transcript}"
    )
    resp = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={
            "model": model or os.environ.get("GROQ_LLM_MODEL", "openai/gpt-oss-120b"),
            "temperature": 0.25,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        },
        timeout=60,
    )
    if resp.status_code >= 400:
        return "", ""
    data = json.loads(resp.json()["choices"][0]["message"]["content"])
    return str(data.get("headline") or "").strip(), str(data.get("context_line") or "").strip()


def generate_katsuxbt_caption(
    moment: Moment,
    source_channel: str = "",
    source_handle: str = "",
    framing_generator: Optional[Callable[[Moment, str, str], tuple[str, str]]] = None,
) -> KatsuCaptionResult:
    speaker = clean_speaker_name(moment.speaker)
    excerpts = select_verbatim_excerpts(moment.verbatim_transcript, max_excerpts=6, min_chars=20)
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

    if not headline or find_banned_cliches(headline):
        headline = fb_head
    if find_banned_cliches(context_line) or not context_line:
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
    validate_x_caption(res.caption, moment.verbatim_transcript, max_hashtags=0)
    return res
