"""ClipCut Pro — Automated Moment Detection, 16:9 Video Clipping, Captions, Monitor & Digest."""

__version__ = "1.0.0"

from .ingest import MediaInfo, ingest_source, probe_media, extract_audio, chunk_audio_silence_aware
from .transcribe import transcribe_media, format_timestamp
from .moments import CRITERIA, Moment, detect_moments, validate_and_build_moment
from .ranking import EDITORIAL_DISCLAIMER, EditorialRankingResult, score_moment_editorial, rank_top_moments
from .subtitles import build_clip_words, generate_srt, generate_ass, edit_subtitles, parse_srt
from .cutter import compute_safe_boundaries, cut_clip, render_preview, render_final_export
from .captions import (
    CAPTION_STYLES,
    generate_caption,
    generate_all_caption_styles,
    switch_caption_style,
    select_yonann_hook,
    apply_manual_caption_edit,
)
from .caption_shortform import ShortformPackage, generate_shortform_copy
from .queue_manager import ClipJobQueue, JobStatus
from .monitor import SourceMonitor, DiscoveredVideo, parse_atom_feed, is_likely_longform
from .digest import DigestSettingsStore, DigestRecommendation, format_digest_messages, run_daily_digest

__all__ = [
    "__version__",
    "MediaInfo",
    "ingest_source",
    "probe_media",
    "extract_audio",
    "chunk_audio_silence_aware",
    "transcribe_media",
    "format_timestamp",
    "CRITERIA",
    "Moment",
    "detect_moments",
    "validate_and_build_moment",
    "EDITORIAL_DISCLAIMER",
    "EditorialRankingResult",
    "score_moment_editorial",
    "rank_top_moments",
    "build_clip_words",
    "generate_srt",
    "generate_ass",
    "edit_subtitles",
    "parse_srt",
    "compute_safe_boundaries",
    "cut_clip",
    "render_preview",
    "render_final_export",
    "CAPTION_STYLES",
    "generate_caption",
    "generate_all_caption_styles",
    "switch_caption_style",
    "select_yonann_hook",
    "apply_manual_caption_edit",
    "ShortformPackage",
    "generate_shortform_copy",
    "ClipJobQueue",
    "JobStatus",
    "SourceMonitor",
    "DiscoveredVideo",
    "parse_atom_feed",
    "is_likely_longform",
    "DigestSettingsStore",
    "DigestRecommendation",
    "format_digest_messages",
    "run_daily_digest",
]
