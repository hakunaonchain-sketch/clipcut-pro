"""Dedicated @yonann-inspired X Caption Engine."""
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
    core = moment.why_interesting.strip().rstrip(".")
    opening = moment.opening_sentence.strip().rstrip(".?!")
    short_open = opening if len(opening) <= 125 else opening[:122].rsplit(" ", 1)[0]
    short_core = core if len(core) <= 145 else core[:142].rsplit(" ", 1)[0]

    def _lower_lead(s: str) -> str:
        if len(s) >= 2 and s[0].isupper() and s[1].islower() and not s.startswith(("I ", "I'")):
            return s[0].lower() + s[1:]
        return s

    if speaker:
        h1 = f"{speaker} says {_lower_lead(short_core)}"
        h2 = f"{speaker} opens up on {_lower_lead(short_core)}"
        h3 = f"{speaker} breaks down a candid take: “{short_open}”"
    else:
        h1 = f"A candid breakdown of {_lower_lead(short_core)}"
        h2 = f"Why {_lower_lead(short_core)}"
        h3 = f"On the record: “{short_open}”"

    return [strip_emojis_and_hashtags(h, allow_hashtags=0).rstrip(".") for h in (h1, h2, h3)]


def _call_groq_yonann(
    moment: Moment,
    speaker: str,
    excerpts: List[str],
    model: str = "",
) -> List[str]:
    api_key = (os.environ.get("GROQ_API_KEY") or "").strip()
    if not api_key:
        return []
    system = (
        "You write natural, punchy X clip opening hooks inspired by @yonann.\n"
        "Rules:\n"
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
        "Locked verbatim excerpts that will appear below the hook:\n" + "\n".join(f"- {e}" for e in excerpts)
    )
    resp = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={
            "model": model or os.environ.get("GROQ_LLM_MODEL", "openai/gpt-oss-120b"),
            "temperature": 0.4,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        },
        timeout=60,
    )
    if resp.status_code >= 400:
        return []
    data = json.loads(resp.json()["choices"][0]["message"]["content"])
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
        if not h or find_banned_cliches(h):
            continue
        if h.lower() in seen_lower:
            continue
        seen_lower.add(h.lower())
        clean_hooks.append(h)
        if len(clean_hooks) == 3:
            break

    while len(clean_hooks) < 3:
        clean_hooks.append(fallback_hooks[len(clean_hooks) % len(fallback_hooks)])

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
        validate_x_caption(res.render(i), moment.verbatim_transcript, max_hashtags=0)

    return res
