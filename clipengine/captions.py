"""X Caption Router, Premium X Caption Engine, Caption Intelligence Pack, Style Switcher, Hook Picker, and Editor."""
from __future__ import annotations

from typing import Any, Dict, Optional

from .caption_hybrid import generate_hybrid_caption
from .caption_intelligence import (
    CaptionPack,
    detect_niche,
    format_caption_pack_message,
    generate_caption_pack,
)
from .caption_katsuxbt import generate_katsuxbt_caption
from .caption_rules import CaptionValidationError, validate_x_caption
from .caption_x_premium import (
    CaptionQCResult,
    CategoryDetection,
    PremiumXCaption,
    detect_clip_category,
    evaluate_caption_quality,
    format_premium_x_caption,
    generate_premium_x_caption,
    regenerate_premium_x_hook,
    segment_original_transcript,
    verify_exact_transcript_preservation,
)
from .caption_yonann import generate_yonann_caption
from .moments import Moment


CAPTION_STYLES = ("yonann", "katsuxbt", "hybrid")


def generate_caption(
    moment: Moment,
    style: str = "yonann",
    source_channel: str = "",
    source_handle: str = "",
) -> Dict[str, Any]:
    st = (style or "yonann").strip().lower()
    if st not in CAPTION_STYLES:
        raise ValueError(f"Unsupported caption style {style!r}. Choose from {CAPTION_STYLES}.")

    if st == "yonann":
        return generate_yonann_caption(moment, source_channel=source_channel, source_handle=source_handle).to_dict()
    if st == "katsuxbt":
        return generate_katsuxbt_caption(moment, source_channel=source_channel, source_handle=source_handle).to_dict()
    return generate_hybrid_caption(moment, source_channel=source_channel, source_handle=source_handle).to_dict()


def generate_all_caption_styles(
    moment: Moment,
    source_channel: str = "",
    source_handle: str = "",
) -> Dict[str, Dict[str, Any]]:
    return {
        style: generate_caption(moment, style=style, source_channel=source_channel, source_handle=source_handle)
        for style in CAPTION_STYLES
    }


def switch_caption_style(
    moment: Moment,
    style: str,
    cached_styles: Optional[Dict[str, Dict[str, Any]]] = None,
    source_channel: str = "",
    source_handle: str = "",
) -> Dict[str, Any]:
    st = (style or "yonann").strip().lower()
    if st not in CAPTION_STYLES:
        raise ValueError(f"Unsupported caption style {style!r}.")
    if cached_styles and st in cached_styles:
        return cached_styles[st]
    return generate_caption(moment, style=st, source_channel=source_channel, source_handle=source_handle)


def select_yonann_hook(yonann_payload: Dict[str, Any], hook_index: int) -> Dict[str, Any]:
    hooks = yonann_payload.get("hooks") or []
    excerpts = yonann_payload.get("verbatim_excerpts") or []
    if not hooks:
        raise ValueError("No hooks available in yonann caption payload.")
    idx = max(0, min(len(hooks) - 1, int(hook_index)))
    updated = dict(yonann_payload)
    updated["selected_hook_index"] = idx
    updated["caption"] = "\n\n".join([hooks[idx].strip().rstrip("."), *[f"\u201c{q}\u201d" for q in excerpts]]).strip()
    return updated


def apply_manual_caption_edit(
    caption_payload: Dict[str, Any],
    edited_text: str,
    verbatim_transcript: Optional[str] = None,
    enforce_verbatim: bool = True,
) -> Dict[str, Any]:
    text = (edited_text or "").strip()
    if not text:
        raise CaptionValidationError("Edited caption cannot be empty.")
    if enforce_verbatim and verbatim_transcript:
        validate_x_caption(text, verbatim_transcript, max_hashtags=0)
    updated = dict(caption_payload)
    updated["caption"] = text
    updated["edited_by_user"] = True
    return updated


__all__ = [
    "CAPTION_STYLES",
    "CaptionPack",
    "CaptionQCResult",
    "CategoryDetection",
    "PremiumXCaption",
    "apply_manual_caption_edit",
    "detect_clip_category",
    "detect_niche",
    "evaluate_caption_quality",
    "format_caption_pack_message",
    "format_premium_x_caption",
    "generate_all_caption_styles",
    "generate_caption",
    "generate_caption_pack",
    "generate_premium_x_caption",
    "regenerate_premium_x_hook",
    "segment_original_transcript",
    "select_yonann_hook",
    "switch_caption_style",
    "verify_exact_transcript_preservation",
]
