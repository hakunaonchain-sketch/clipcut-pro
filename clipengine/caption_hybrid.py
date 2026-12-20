"""Independent Original Hybrid X Caption Engine."""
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
    excerpts = select_verbatim_excerpts(moment.verbatim_transcript, max_excerpts=3)
    hooks = build_scroll_stopping_hooks(speaker, excerpts, moment.why_interesting)
    headline = hooks[1] if len(hooks) > 1 else (hooks[0] if hooks else "A claim worth hearing in full")
    criteria_tag = ", ".join(moment.matched_criteria[:2]) if moment.matched_criteria else "firsthand perspective"
    if contains_unsafe_language(criteria_tag):
        criteria_tag = "firsthand perspective"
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
    if not ((os.environ.get("GROQ_API_KEY") or "").strip() or (os.environ.get("GEMINI_API_KEY") or "").strip()):
        return "", ""
    system = (
        "You write original, scroll-stopping X clip captions for finance/trading/business clips in a crisp hybrid editorial format.\n"
        'Return strict JSON: {"headline": str, "why_it_matters": str}\n'
        + SCROLL_STOPPING_PROMPT_RULES
        + "Rules:\n"
        "- 'headline': the single scroll-stopping opener sentence described above (10-20 words, no trailing period).\n"
        "- 'why_it_matters': 1 short factual sentence that raises the stakes for cold viewers WITHOUT giving away the payoff "
        "in the quotes, so they still need to watch.\n"
        "- Strictly grounded in the transcript. Zero exaggeration, zero clichés, zero emojis, zero hashtags, zero links."
    )
    user = (
        f"Speaker: {speaker or 'Not identified'}\n"
        f"Source: {source_channel or 'Not provided'}\n"
        f"Why interesting: {moment.why_interesting}\n"
        f"Verbatim transcript:\n{moment.verbatim_transcript}"
    )
    try:
        data = call_llm_json(system, user, model=model or None, temperature=0.3, timeout=60)
    except Exception:
        return "", ""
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
    if not headline or opener_issues(headline):
        headline = fb_head
    if not why or find_banned_cliches(why) or contains_unsafe_language(why) or opener_issues(why):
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
    validate_x_caption(res.caption, moment.verbatim_transcript, max_hashtags=0, enforce_scroll_stopping=True)
    return res
