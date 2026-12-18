"""Independent Original Hybrid X Caption Engine."""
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
class HybridCaptionResult:
    style: str = "hybrid"
    headline: str = ""
    why_it_matters: str = ""
    verbatim_excerpts: List[str] = field(default_factory=list)
    speaker_label: str = ""
    attribution: str = ""
    caption: str = ""

    def render(self) -> str:
        parts = [self.headline.strip().rstrip(".")]
        if self.why_it_matters.strip():
            parts.append(f"Context: {self.why_it_matters.strip()}")
        for idx, q in enumerate(self.verbatim_excerpts):
            if idx == 0 and self.speaker_label:
                parts.append(f"{self.speaker_label}: “{q}”")
            else:
                parts.append(f"“{q}”")
        if self.attribution.strip():
            parts.append(self.attribution.strip())
        return "\n\n".join(parts).strip()

    def to_dict(self) -> dict:
        return {
            "style": self.style,
            "headline": self.headline,
            "why_it_matters": self.why_it_matters,
            "verbatim_excerpts": self.verbatim_excerpts,
            "speaker_label": self.speaker_label,
            "attribution": self.attribution,
            "caption": self.caption,
        }


def _fallback_hybrid(moment: Moment, speaker: str, source_channel: str) -> tuple[str, str]:
    core = moment.why_interesting.strip().rstrip(".")
    first = core[0].upper() + core[1:] if core else "A candid moment worth hearing in full"
    headline = f"{speaker} on {core[0].lower() + core[1:]}" if speaker and len(core) > 1 else first
    criteria_tag = ", ".join(moment.matched_criteria[:2]) if moment.matched_criteria else "firsthand perspective"
    if source_channel:
        why = f"Recorded on {source_channel}; stands out for its {criteria_tag.lower()}."
    else:
        why = f"Stands out as a standalone moment for its {criteria_tag.lower()}."
    return headline, why


def _call_groq_hybrid(
    moment: Moment,
    speaker: str,
    source_channel: str,
    model: str = "",
) -> tuple[str, str]:
    api_key = (os.environ.get("GROQ_API_KEY") or "").strip()
    if not api_key:
        return "", ""
    system = (
        "You write original, high-signal X clip captions in a crisp hybrid editorial format.\n"
        'Return strict JSON: {"headline": str, "why_it_matters": str}\n'
        "Rules:\n"
        "- 'headline': 1 tight, natural curiosity-driven line (10-20 words, no trailing period).\n"
        "- 'why_it_matters': 1 short factual sentence giving cold viewers the exact stakes before reading the quotes.\n"
        "- Strictly grounded in the transcript. Zero exaggeration, zero clichés, zero emojis, zero hashtags."
    )
    user = (
        f"Speaker: {speaker or 'Not identified'}\n"
        f"Source: {source_channel or 'Not provided'}\n"
        f"Why interesting: {moment.why_interesting}\n"
        f"Verbatim transcript:\n{moment.verbatim_transcript}"
    )
    resp = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={
            "model": model or os.environ.get("GROQ_LLM_MODEL", "openai/gpt-oss-120b"),
            "temperature": 0.3,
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
    return str(data.get("headline") or "").strip(), str(data.get("why_it_matters") or "").strip()


def generate_hybrid_caption(
    moment: Moment,
    source_channel: str = "",
    source_handle: str = "",
    framing_generator: Optional[Callable[[Moment, str, str], tuple[str, str]]] = None,
) -> HybridCaptionResult:
    speaker = clean_speaker_name(moment.speaker)
    excerpts = select_verbatim_excerpts(moment.verbatim_transcript, max_excerpts=3, min_chars=25)
    if not excerpts:
        raise CaptionValidationError("Moment has an empty verbatim transcript.")

    headline, why = "", ""
    if framing_generator is not None:
        headline, why = framing_generator(moment, speaker, source_channel)
    else:
        try:
            headline, why = _call_groq_hybrid(moment, speaker, source_channel)
        except Exception:
            headline, why = "", ""

    fb_head, fb_why = _fallback_hybrid(moment, speaker, source_channel)
    headline = strip_emojis_and_hashtags(headline, allow_hashtags=0).rstrip(".")
    why = strip_emojis_and_hashtags(why, allow_hashtags=0)
    if not headline or find_banned_cliches(headline):
        headline = fb_head
    if not why or find_banned_cliches(why):
        why = fb_why

    attribution = ""
    if source_channel:
        attribution = f"Clip via {source_channel}" + (f" ({source_handle})" if source_handle else "")
    elif source_handle:
        attribution = f"Clip via {source_handle}"

    res = HybridCaptionResult(
        style="hybrid",
        headline=headline,
        why_it_matters=why,
        verbatim_excerpts=excerpts,
        speaker_label=speaker,
        attribution=attribution,
    )
    res.caption = res.render()
    validate_x_caption(res.caption, moment.verbatim_transcript, max_hashtags=0)
    return res
