"""Platform-Specific Caption Generator for TikTok & YouTube Shorts."""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import requests

from .caption_rules import clean_speaker_name, find_banned_cliches
from .moments import Moment


STOPWORDS = {
    "the", "and", "that", "this", "with", "from", "have", "they", "what", "when", "where",
    "were", "been", "just", "like", "about", "into", "your", "their", "there", "would",
    "could", "should", "because", "really", "actually", "going", "think", "know", "people",
    "something", "things", "said", "says", "then", "than", "them", "very", "more", "some",
    "most", "only", "also", "over", "after", "before", "being", "make", "made", "much",
}


@dataclass
class TikTokCopy:
    opening_display_text: str
    short_caption: str
    searchable_keywords: List[str] = field(default_factory=list)
    optional_hashtags: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "opening_display_text": self.opening_display_text,
            "short_caption": self.short_caption,
            "searchable_keywords": self.searchable_keywords,
            "optional_hashtags": self.optional_hashtags,
        }


@dataclass
class YouTubeShortsCopy:
    searchable_title: str
    short_description: str
    searchable_keywords: List[str] = field(default_factory=list)
    optional_hashtags: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "searchable_title": self.searchable_title,
            "short_description": self.short_description,
            "searchable_keywords": self.searchable_keywords,
            "optional_hashtags": self.optional_hashtags,
        }


@dataclass
class ShortformPackage:
    tiktok: TikTokCopy
    youtube_shorts: YouTubeShortsCopy
    alternative_opening_hooks: List[str]
    suggested_video_title: str
    suggested_thumbnail_text: str

    def to_dict(self) -> dict:
        return {
            "tiktok": self.tiktok.to_dict(),
            "youtube_shorts": self.youtube_shorts.to_dict(),
            "alternative_opening_hooks": self.alternative_opening_hooks,
            "suggested_video_title": self.suggested_video_title,
            "suggested_thumbnail_text": self.suggested_thumbnail_text,
        }


def _strip_x_formatting(text: str) -> str:
    t = (text or "").replace("“", "").replace("”", "").replace('"', "").strip()
    t = re.sub(r"^[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?\s+says\s+", "", t)
    t = re.sub(r"\b(?:ft\.|via\.)\s*@\w+", "", t, flags=re.IGNORECASE)
    t = re.sub(r"\s{2,}", " ", t).strip()
    return t


def _extract_keywords(moment: Moment, niche: str = "", speaker: str = "", limit: int = 6) -> List[str]:
    source = f"{moment.why_interesting} {moment.verbatim_transcript}"
    tokens = re.findall(r"\b[A-Za-z][A-Za-z0-9]{2,}\b", source)
    freq: Dict[str, int] = {}
    for tok in tokens:
        low = tok.lower()
        if low in STOPWORDS:
            continue
        freq[low] = freq.get(low, 0) + 1
    ranked = sorted(freq.keys(), key=lambda k: (-freq[k], k))
    keywords: List[str] = []
    if speaker:
        keywords.append(speaker.lower())
    if niche:
        keywords.append(niche.lower())
    for k in ranked:
        if k not in keywords:
            keywords.append(k)
        if len(keywords) >= limit:
            break
    return keywords[:limit]


def _make_thumbnail_text(why: str, keywords: List[str]) -> str:
    words = [w for w in re.findall(r"[A-Za-z0-9$%]+", why) if w.lower() not in STOPWORDS]
    pick = words[:4] if len(words) >= 2 else (keywords[:3] or ["THE", "REAL", "STORY"])
    return " ".join(pick[:4]).upper()


def _fallback_shortform(moment: Moment, niche: str = "", source_channel: str = "") -> ShortformPackage:
    speaker = clean_speaker_name(moment.speaker)
    keywords = _extract_keywords(moment, niche=niche, speaker=speaker, limit=6)
    clean_why = _strip_x_formatting(moment.why_interesting).rstrip(".")
    why_words = clean_why.split()

    display_text = " ".join(why_words[:8]) if len(why_words) >= 4 else (clean_why or "How the decision actually played out")
    if len(display_text.split()) > 9:
        display_text = " ".join(display_text.split()[:9])

    tiktok_caption = f"{clean_why}." if clean_why else "A candid moment worth hearing."
    if len(tiktok_caption) > 160:
        tiktok_caption = tiktok_caption[:157].rsplit(" ", 1)[0] + "."

    niche_tags = [f"#{re.sub(r'[^a-z0-9]', '', k)}" for k in keywords[:4] if re.sub(r"[^a-z0-9]", "", k)]
    tt_hashtags = list(dict.fromkeys([*niche_tags, "#podcastclips"]))[:5]

    yt_title_base = f"{speaker}: {clean_why}" if speaker else clean_why
    yt_title = yt_title_base if len(yt_title_base) <= 88 else yt_title_base[:85].rsplit(" ", 1)[0]

    yt_desc = f"{clean_why}."
    if source_channel:
        yt_desc += f" Clip from {source_channel}."
    yt_hashtags = list(dict.fromkeys(["#shorts", *niche_tags[:3]]))[:4]

    alt_hooks = [
        display_text,
        f"Why {clean_why[0].lower() + clean_why[1:]}" if len(clean_why) > 1 else "Why this decision mattered",
        f"The real reason behind {keywords[0]}" if keywords else "What actually happened behind the scenes",
    ]
    deduped_hooks: List[str] = []
    for h in alt_hooks:
        hc = _strip_x_formatting(h)
        if hc and hc.lower() not in {x.lower() for x in deduped_hooks}:
            deduped_hooks.append(hc)
    while len(deduped_hooks) < 3:
        deduped_hooks.append(f"Key lesson #{len(deduped_hooks) + 1} from this conversation")

    thumb = _make_thumbnail_text(clean_why, keywords)
    return ShortformPackage(
        tiktok=TikTokCopy(
            opening_display_text=display_text,
            short_caption=tiktok_caption,
            searchable_keywords=keywords,
            optional_hashtags=tt_hashtags,
        ),
        youtube_shorts=YouTubeShortsCopy(
            searchable_title=yt_title,
            short_description=yt_desc,
            searchable_keywords=keywords,
            optional_hashtags=yt_hashtags,
        ),
        alternative_opening_hooks=deduped_hooks[:3],
        suggested_video_title=yt_title,
        suggested_thumbnail_text=thumb,
    )


def _call_groq_shortform(moment: Moment, niche: str, source_channel: str) -> Optional[dict]:
    api_key = (os.environ.get("GROQ_API_KEY") or "").strip()
    if not api_key:
        return None
    system = (
        "You create platform-native TikTok and YouTube Shorts copy for video clips.\n"
        "CRITICAL: NEVER use X formatting (no quote blocks, no '<Speaker> says ...' news headlines).\n"
        "Stay 100% grounded in the transcript. Zero generic AI clichés.\n"
        "Return strict JSON with keys: tiktok (opening_display_text, short_caption, searchable_keywords, optional_hashtags), "
        "youtube_shorts (searchable_title, short_description, searchable_keywords, optional_hashtags), "
        "alternative_opening_hooks (3 strings), suggested_video_title, suggested_thumbnail_text (2-5 words)."
    )
    user = (
        f"Niche: {niche or 'general'}\n"
        f"Source channel: {source_channel or 'Unknown'}\n"
        f"Speaker: {clean_speaker_name(moment.speaker) or 'Not identified'}\n"
        f"Why interesting: {moment.why_interesting}\n"
        f"Transcript:\n{moment.verbatim_transcript}"
    )
    resp = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={
            "model": "llama-3.3-70b-versatile",
            "temperature": 0.35,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        },
        timeout=60,
    )
    if resp.status_code >= 400:
        return None
    return json.loads(resp.json()["choices"][0]["message"]["content"])


def generate_shortform_copy(
    moment: Moment,
    niche: str = "",
    source_channel: str = "",
    llm_generator: Optional[Callable[[Moment, str, str], Optional[dict]]] = None,
) -> ShortformPackage:
    fallback = _fallback_shortform(moment, niche=niche, source_channel=source_channel)
    raw: Optional[dict] = None
    if llm_generator is not None:
        raw = llm_generator(moment, niche, source_channel)
    else:
        try:
            raw = _call_groq_shortform(moment, niche, source_channel)
        except Exception:
            raw = None

    if not isinstance(raw, dict):
        return fallback

    tt = raw.get("tiktok") or {}
    yt = raw.get("youtube_shorts") or {}

    def _safe(val: object, fb: str, max_len: int = 300) -> str:
        s = _strip_x_formatting(str(val or ""))
        if not s or find_banned_cliches(s):
            return fb
        return s[:max_len].strip()

    tt_copy = TikTokCopy(
        opening_display_text=_safe(tt.get("opening_display_text"), fallback.tiktok.opening_display_text, 90),
        short_caption=_safe(tt.get("short_caption"), fallback.tiktok.short_caption, 220),
        searchable_keywords=[str(k).strip() for k in (tt.get("searchable_keywords") or fallback.tiktok.searchable_keywords) if str(k).strip()][:8],
        optional_hashtags=[str(h).strip() for h in (tt.get("optional_hashtags") or fallback.tiktok.optional_hashtags) if str(h).strip()][:6],
    )
    yt_copy = YouTubeShortsCopy(
        searchable_title=_safe(yt.get("searchable_title"), fallback.youtube_shorts.searchable_title, 95),
        short_description=_safe(yt.get("short_description"), fallback.youtube_shorts.short_description, 300),
        searchable_keywords=[str(k).strip() for k in (yt.get("searchable_keywords") or fallback.youtube_shorts.searchable_keywords) if str(k).strip()][:8],
        optional_hashtags=[str(h).strip() for h in (yt.get("optional_hashtags") or fallback.youtube_shorts.optional_hashtags) if str(h).strip()][:5],
    )

    hooks_in = [_safe(h, "", 100) for h in (raw.get("alternative_opening_hooks") or [])]
    hooks: List[str] = []
    for h in [*hooks_in, *fallback.alternative_opening_hooks]:
        if h and h.lower() not in {x.lower() for x in hooks}:
            hooks.append(h)
        if len(hooks) == 3:
            break

    vid_title = _safe(raw.get("suggested_video_title"), fallback.suggested_video_title, 95)
    thumb = _safe(raw.get("suggested_thumbnail_text"), fallback.suggested_thumbnail_text, 40)
    if len(thumb.split()) > 5:
        thumb = " ".join(thumb.split()[:5])

    return ShortformPackage(
        tiktok=tt_copy,
        youtube_shorts=yt_copy,
        alternative_opening_hooks=hooks[:3],
        suggested_video_title=vid_title,
        suggested_thumbnail_text=thumb,
    )
