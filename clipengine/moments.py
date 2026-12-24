"""12-Criterion Intelligent Moment-Detection Engine with Zero-Hallucination Validator
and 0-100 Editorial Ranking Integration."""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import json
import os
import re
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import requests

from .ranking import EDITORIAL_DISCLAIMER, rank_top_moments, score_moment_editorial
from .transcribe import Segment, TranscriptResult, WordToken, format_timestamp


CRITERIA: List[str] = [
    "Strong opinions",
    "Controversial statements",
    "Surprising revelations",
    "Personal stories",
    "Unusual experiences",
    "Financial insights",
    "Business lessons",
    "Predictions",
    "Emotional moments",
    "Interesting disagreements",
    "Funny or unexpected statements",
    "Highly relatable experiences",
]


class MomentValidationError(ValueError):
    """Raised when a candidate moment fails strict zero-hallucination validation."""


@dataclass
class Moment:
    start_ts: str
    end_ts: str
    start_s: float
    end_s: float
    duration_s: float
    verbatim_transcript: str
    speaker: str
    opening_sentence: str
    why_interesting: str
    standalone_score: float
    hook_score: float
    shareability_score: float
    overall_ranking: int
    composite_score: float
    editorial_score: float = 0.0
    score_breakdown: Dict[str, float] = field(default_factory=dict)
    penalties_applied: List[dict] = field(default_factory=list)
    score_explanation: str = ""
    score_disclaimer: str = EDITORIAL_DISCLAIMER
    matched_criteria: List[str] = field(default_factory=list)
    word_start_id: int = 0
    word_end_id: int = 0
    segment_start_id: int = 0
    segment_end_id: int = 0

    def to_dict(self) -> dict:
        return {
            "start_ts": self.start_ts,
            "end_ts": self.end_ts,
            "start_s": round(self.start_s, 3),
            "end_s": round(self.end_s, 3),
            "duration_s": round(self.duration_s, 3),
            "verbatim_transcript": self.verbatim_transcript,
            "speaker": self.speaker,
            "opening_sentence": self.opening_sentence,
            "why_interesting": self.why_interesting,
            "standalone_score": round(self.standalone_score, 2),
            "hook_score": round(self.hook_score, 2),
            "shareability_score": round(self.shareability_score, 2),
            "overall_ranking": self.overall_ranking,
            "composite_score": round(self.composite_score, 2),
            "editorial_score": round(self.editorial_score, 2),
            "score_breakdown": self.score_breakdown,
            "penalties_applied": self.penalties_applied,
            "score_explanation": self.score_explanation,
            "score_disclaimer": self.score_disclaimer,
            "matched_criteria": self.matched_criteria,
            "word_start_id": self.word_start_id,
            "word_end_id": self.word_end_id,
            "segment_start_id": self.segment_start_id,
            "segment_end_id": self.segment_end_id,
        }


def _extract_opening_sentence(text: str) -> str:
    clean = text.strip()
    if not clean:
        return ""
    m = re.search(r"^(.+?[.?!])(?:\s|$)", clean)
    if m:
        return m.group(1).strip()
    return " ".join(clean.split()[:20]).strip()


def _clamp_score(val: object, field_name: str) -> float:
    try:
        num = float(val)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise MomentValidationError(f"Invalid score for {field_name}: {val!r}") from exc
    if num < 0.0 or num > 10.0:
        raise MomentValidationError(f"Score {field_name}={num} out of 0..10 range")
    return round(num, 2)


def validate_and_build_moment(
    candidate: dict,
    transcript: TranscriptResult,
    min_duration_s: float = 15.0,
    max_duration_s: float = 180.0,
    min_standalone_score: float = 7.0,
    min_composite_score: float = 7.0,
    default_speaker: str = "Speaker 1",
) -> Moment:
    if not isinstance(candidate, dict):
        raise MomentValidationError("Candidate must be a JSON object.")
    if not transcript.words or not transcript.segments:
        raise MomentValidationError("Transcript is empty.")

    seg_by_id = {s.id: s for s in transcript.segments}
    word_by_id = {w.id: w for w in transcript.words}

    if "segment_start_id" in candidate and "segment_end_id" in candidate:
        try:
            s_id = int(candidate["segment_start_id"])
            e_id = int(candidate["segment_end_id"])
        except (TypeError, ValueError) as exc:
            raise MomentValidationError("segment_start_id / segment_end_id must be integers") from exc
        if s_id not in seg_by_id or e_id not in seg_by_id or e_id < s_id:
            raise MomentValidationError(f"Segment IDs out of range: {s_id}..{e_id}")
        w_start_id = seg_by_id[s_id].word_start_id
        w_end_id = seg_by_id[e_id].word_end_id
    elif "word_start_id" in candidate and "word_end_id" in candidate:
        try:
            w_start_id = int(candidate["word_start_id"])
            w_end_id = int(candidate["word_end_id"])
        except (TypeError, ValueError) as exc:
            raise MomentValidationError("word_start_id / word_end_id must be integers") from exc
        if w_start_id not in word_by_id or w_end_id not in word_by_id or w_end_id < w_start_id:
            raise MomentValidationError(f"Word IDs out of range: {w_start_id}..{w_end_id}")
        s_id = next((s.id for s in transcript.segments if s.word_start_id <= w_start_id <= s.word_end_id), 0)
        e_id = next((s.id for s in transcript.segments if s.word_start_id <= w_end_id <= s.word_end_id), s_id)
    else:
        raise MomentValidationError(
            "Arbitrary timestamps are forbidden: candidate must specify segment_start_id/segment_end_id "
            "or word_start_id/word_end_id."
        )

    span_words = [w for w in transcript.words if w_start_id <= w.id <= w_end_id]
    if not span_words:
        raise MomentValidationError(f"No words found in range {w_start_id}..{w_end_id}")

    start_s = span_words[0].start
    end_s = span_words[-1].end
    duration_s = round(end_s - start_s, 3)

    if duration_s < min_duration_s or duration_s > max_duration_s:
        raise MomentValidationError(
            f"Moment duration {duration_s:.1f}s outside allowed [{min_duration_s}s, {max_duration_s}s]"
        )

    standalone = _clamp_score(candidate.get("standalone_score"), "standalone_score")
    hook = _clamp_score(candidate.get("hook_score"), "hook_score")
    shareability = _clamp_score(candidate.get("shareability_score"), "shareability_score")

    if standalone < min_standalone_score:
        raise MomentValidationError(
            f"Failed Standalone Context Gate: standalone_score={standalone} < {min_standalone_score}"
        )

    composite = round(standalone * 0.40 + hook * 0.30 + shareability * 0.30, 2)
    if composite < min_composite_score:
        raise MomentValidationError(
            f"Below quality threshold: composite_score={composite} < {min_composite_score}"
        )

    verbatim = " ".join(w.word for w in span_words).strip()
    if not verbatim:
        # Segment IDs pointed at words with no spoken text (e.g. blank tokens): unusable for captions.
        raise MomentValidationError(f"Moment {w_start_id}..{w_end_id} has no spoken text")
    opening = _extract_opening_sentence(verbatim)

    raw_speaker = str(candidate.get("speaker") or "").strip()
    speaker = raw_speaker if raw_speaker and raw_speaker.lower() not in ("unknown", "none", "n/a") else (
        span_words[0].speaker or default_speaker
    )

    why = str(candidate.get("why_interesting") or "").strip()
    if not why:
        raise MomentValidationError("Candidate missing why_interesting explanation")

    raw_criteria = candidate.get("matched_criteria") or []
    valid_criteria_lower = {c.lower(): c for c in CRITERIA}
    matched = [
        valid_criteria_lower[str(c).strip().lower()]
        for c in raw_criteria
        if str(c).strip().lower() in valid_criteria_lower
    ]

    ed = score_moment_editorial(
        verbatim_transcript=verbatim,
        opening_sentence=opening,
        standalone_score=standalone,
        hook_score=hook,
        shareability_score=shareability,
        clip_words=span_words,
        dimension_overrides=candidate.get("dimensions"),
        semantic_penalties=candidate.get("penalties"),
        matched_criteria=matched,
    )

    return Moment(
        start_ts=format_timestamp(start_s),
        end_ts=format_timestamp(end_s),
        start_s=start_s,
        end_s=end_s,
        duration_s=duration_s,
        verbatim_transcript=verbatim,
        speaker=speaker,
        opening_sentence=opening,
        why_interesting=why,
        standalone_score=standalone,
        hook_score=hook,
        shareability_score=shareability,
        overall_ranking=0,
        composite_score=composite,
        editorial_score=ed.editorial_score,
        score_breakdown=ed.score_breakdown,
        penalties_applied=[p.to_dict() for p in ed.penalties_applied],
        score_explanation=ed.score_explanation,
        score_disclaimer=ed.score_disclaimer,
        matched_criteria=matched,
        word_start_id=w_start_id,
        word_end_id=w_end_id,
        segment_start_id=s_id,
        segment_end_id=e_id,
    )



# ---------------------------------------------------------------------------
# Clip opening trim + under-60s ceiling (sentence-boundary safe)
# ---------------------------------------------------------------------------

# Moment length ceiling: exports add up to ~0.24 s padding after the last word, so 58.5 s keeps every clip < 60 s.
CLIP_MAX_MOMENT_S = 58.5
CLIP_MIN_MOMENT_S = 15.0
_MAX_LEADING_TRIM_S = 12.0
_MAX_TRAILING_TRIM_S = 10.0

_FILLER_WORDS = {
    "um", "uh", "yeah", "yes", "right", "okay", "ok", "so", "well", "sure", "exactly", "mm", "hmm", "mhm",
    "like", "you", "know", "i", "mean", "and", "but", "no", "oh", "wow", "alright", "totally", "absolutely",
}
_HOST_PROMPT_RE = re.compile(
    r"^(?:so\s+|and\s+|well\s+|okay\s+|ok\s+)?(?:let me ask|let's talk|lets talk|i want to ask|i wanted to ask|"
    r"can you (?:tell|explain|talk|walk)|could you (?:tell|explain|talk|walk)|tell (?:us|me)|walk (?:us|me) through|"
    r"what do you (?:think|make)|how do you (?:think|feel)|what's your take|whats your take|welcome|thanks for|"
    r"thank you for|my (?:first )?question|next question|talk to (?:us|me) about|explain to (?:us|me))",
    re.IGNORECASE,
)
_DANGLING_START_RE = re.compile(
    r"^(?:and|but|so|because|which|that|or|then|also|anyway)\b",
    re.IGNORECASE,
)


def _norm_word(w: str) -> str:
    return re.sub(r"[^a-z0-9']", "", (w or "").lower().replace("’", "'"))


def _sentence_groups(words: Sequence[WordToken]) -> List[List[WordToken]]:
    groups: List[List[WordToken]] = []
    buf: List[WordToken] = []
    for w in words:
        buf.append(w)
        if w.word.rstrip(chr(34) + chr(39) + chr(0x201d)).endswith((chr(46), chr(63), chr(33))):
            groups.append(buf)
            buf = []
    if buf:
        groups.append(buf)
    return groups


def _is_weak_opening_sentence(sent: Sequence[WordToken], main_speaker: str) -> bool:
    text = " ".join(w.word for w in sent).strip()
    toks = [_norm_word(w.word) for w in sent if _norm_word(w.word)]
    if not toks:
        return True
    if all(t in _FILLER_WORDS for t in toks) and len(toks) <= 6:
        return True
    if _HOST_PROMPT_RE.search(text):
        return True
    speakers = {w.speaker for w in sent if w.speaker}
    if main_speaker and speakers and main_speaker not in speakers and text.endswith("?"):
        return True
    if len(toks) <= 3 and text.endswith("?"):
        return True
    return False


_TRAILING_FILLER_WORDS = _FILLER_WORDS | {
    "interesting", "makes", "sense", "good", "point", "fair", "enough", "true", "crazy", "wild",
    "100", "percent", "definitely", "indeed", "agreed", "agree", "great", "awesome", "cool", "gotcha",
}
_TRAILING_TRANSITION_RE = re.compile(
    r"^(?:(?:yeah|yes|right|okay|ok|well|so|interesting|totally|makes sense|good point|fair enough)[,.!\s]+)*"
    r"(?:let['’]?s\s+(?:move on|talk about|go to|switch|jump to|wrap)|"
    r"moving on|next question|on that note|speaking of|shifting gears|"
    r"makes sense|good point|fair enough|that['’]?s (?:interesting|crazy|wild|true|fair)|"
    r"so interesting|very interesting|super interesting|really interesting)\b",
    re.IGNORECASE,
)


def _is_weak_trailing_sentence(sent: Sequence[WordToken], main_speaker: str) -> bool:
    """True for trailing host acknowledgements or topic transitions that dilute the punchline."""
    text = " ".join(w.word for w in sent).strip()
    toks = [_norm_word(w.word) for w in sent if _norm_word(w.word)]
    if not toks:
        return True
    if all(t in _TRAILING_FILLER_WORDS for t in toks) and len(toks) <= 6:
        return True
    if _TRAILING_TRANSITION_RE.search(text):
        return True
    speakers = {w.speaker for w in sent if w.speaker}
    if main_speaker and speakers and main_speaker not in speakers and len(toks) <= 6:
        return True
    return False


def tighten_moment_opening(
    moment: "Moment",
    transcript: TranscriptResult,
    *,
    max_moment_s: float = CLIP_MAX_MOMENT_S,
    min_moment_s: float = CLIP_MIN_MOMENT_S,
) -> "Moment":
    """Open the clip on the bold claim instead of slow host buildup/filler, and keep it under 60 s.

    Only moves boundaries to complete sentence boundaries (word tokens ending in . ? !), never
    below min_moment_s, and rebuilds the verbatim transcript from the exact word tokens.
    """
    words = [w for w in transcript.words if moment.word_start_id <= w.id <= moment.word_end_id]
    if len(words) < 4:
        return moment
    groups = _sentence_groups(words)
    if len(groups) < 2:
        return moment

    counts: Dict[str, int] = {}
    for w in words:
        if w.speaker:
            counts[w.speaker] = counts.get(w.speaker, 0) + 1
    main_speaker = max(counts, key=counts.get) if counts else ""

    start_g = 0
    trimmed_s = 0.0
    while start_g < len(groups) - 1 and _is_weak_opening_sentence(groups[start_g], main_speaker):
        cand_groups = groups[start_g + 1:]
        cand_dur = cand_groups[-1][-1].end - cand_groups[0][0].start
        add = groups[start_g][-1].end - groups[start_g][0].start
        if cand_dur < min_moment_s or trimmed_s + add > _MAX_LEADING_TRIM_S:
            break
        # Don't open on a dangling conjunction fragment if the sentence before was substantive.
        trimmed_s += add
        start_g += 1

    kept = groups[start_g:]
    # Under-60s ceiling: end earlier on the last complete sentence that fits.
    end_g = len(kept) - 1
    while end_g > 0 and (kept[end_g][-1].end - kept[0][0].start) > max_moment_s:
        if (kept[end_g - 1][-1].end - kept[0][0].start) < min_moment_s:
            break
        end_g -= 1
    # Strip trailing host acknowledgements ("Yeah.", "Right.", "Interesting.", "Makes sense.") and
    # topic transitions ("Interesting, so let's move on...") so the clip lands cleanly on the punchline.
    trimmed_tail_s = 0.0
    while end_g > 0 and _is_weak_trailing_sentence(kept[end_g], main_speaker):
        cand_dur = kept[end_g - 1][-1].end - kept[0][0].start
        tail_s = kept[end_g][-1].end - kept[end_g][0].start
        if cand_dur < min_moment_s or trimmed_tail_s + tail_s > _MAX_TRAILING_TRIM_S:
            break
        trimmed_tail_s += tail_s
        end_g -= 1
    kept = kept[: end_g + 1]

    new_words = [w for g in kept for w in g]
    if not new_words or (new_words[0].id == moment.word_start_id and new_words[-1].id == moment.word_end_id):
        return moment

    w_start_id, w_end_id = new_words[0].id, new_words[-1].id
    s_id = next((sg.id for sg in transcript.segments if sg.word_start_id <= w_start_id <= sg.word_end_id), moment.segment_start_id)
    e_id = next((sg.id for sg in transcript.segments if sg.word_start_id <= w_end_id <= sg.word_end_id), moment.segment_end_id)
    start_s = new_words[0].start
    end_s = new_words[-1].end
    verbatim = " ".join(w.word for w in new_words).strip()

    moment.start_s = start_s
    moment.end_s = end_s
    moment.duration_s = round(end_s - start_s, 3)
    moment.start_ts = format_timestamp(start_s)
    moment.end_ts = format_timestamp(end_s)
    moment.word_start_id = w_start_id
    moment.word_end_id = w_end_id
    moment.segment_start_id = s_id
    moment.segment_end_id = e_id
    moment.verbatim_transcript = verbatim
    moment.opening_sentence = _extract_opening_sentence(verbatim)
    return moment

from clipengine.llm import DEFAULT_GROQ_MODELS as DEFAULT_GROQ_LLM_MODELS, call_llm_json


def _call_groq_json(system_prompt: str, user_prompt: str, model: Optional[str] = None) -> dict:
    parsed = call_llm_json(system_prompt, user_prompt, model=model, temperature=0.1, timeout=120)
    return parsed if isinstance(parsed, dict) else {"moments": []}


def _build_detection_prompts(
    segments: Sequence[Segment],
    title: str = "",
    channel: str = "",
    max_candidates: int = 10,
) -> tuple[str, str]:
    criteria_list = "\n".join(f"{i + 1}. {c}" for i, c in enumerate(CRITERIA))
    system = (
        "You are a senior podcast and interview clipping editor. Find ONLY genuinely exceptional "
        "standalone moments from a numbered transcript.\n\n"
        "Evaluate every candidate against these 12 criteria:\n"
        f"{criteria_list}\n\n"
        "STRICT RULES:\n"
        "- NEVER select a moment simply because someone speaks loudly or acts emotional.\n"
        "- Every moment MUST make complete sense to a cold viewer without watching the full video.\n"
        "- Prioritize quality over quantity. If nothing is strong, return [].\n"
        "- NEVER invent timestamps or rewrite quotes. Return ONLY exact integer segment_start_id and segment_end_id.\n"
        '- Identify speaker ONLY if clearly named in metadata/transcript; otherwise return "Speaker 1".\n'
        "- Target clip length: 25 to 58 seconds (strictly under 60s preferred; hard bounds 15 to 180 seconds).\n"
        "- STRONGLY REWARD X-native viral triggers (what drives replies, quote-tweets, and link shares):\n"
        "  1. Concrete numbers or dollar stakes (e.g. '$895 billion', '$1,000 to $66M').\n"
        "  2. Named companies, billionaires, public figures, or institutions.\n"
        "  3. Bold definitive predictions, confessions, accusations, or contrarian takes.\n"
        "  4. Self-contained mini-story (cold viewer needs zero prior podcast context).\n"
        "  5. Strong first-3-seconds opening line (starts immediately on tension/claim, zero throat-clearing).\n"
        "  6. Clean punchline/payoff ending (stop right on the speaker's punchline; NEVER include trailing host acknowledgements or transitions like 'Interesting, so let's move on...').\n\n"
        'Return strict JSON: {"moments": [{"segment_start_id": int, "segment_end_id": int, '
        '"speaker": str, "matched_criteria": [str], "why_interesting": str, '
        '"standalone_score": 0-10, "hook_score": 0-10, "shareability_score": 0-10}]}'
    )
    lines = [
        f"[{s.id}] ({format_timestamp(s.start)} -> {format_timestamp(s.end)}) {s.text}"
        for s in segments
    ]
    user = (
        f"Source title: {title or 'Unknown'}\n"
        f"Channel/Creator: {channel or 'Unknown'}\n"
        f"Max moments to return: {max_candidates}\n\n"
        "Numbered transcript segments:\n" + "\n".join(lines)
    )
    return system, user


def _dedupe_overlapping(moments: List[Moment], max_overlap_ratio: float = 0.35) -> List[Moment]:
    ranked = sorted(moments, key=lambda m: (m.editorial_score, m.standalone_score, m.hook_score), reverse=True)
    kept: List[Moment] = []
    for cand in ranked:
        overlaps = False
        for existing in kept:
            inter = max(0.0, min(cand.end_s, existing.end_s) - max(cand.start_s, existing.start_s))
            shorter = max(min(cand.duration_s, existing.duration_s), 0.1)
            if inter / shorter > max_overlap_ratio:
                overlaps = True
                break
        if not overlaps:
            kept.append(cand)
    return kept


def detect_moments(
    transcript: TranscriptResult,
    title: str = "",
    channel: str = "",
    max_moments: int = 10,
    min_duration_s: float = 15.0,
    max_duration_s: float = 180.0,
    min_standalone_score: float = 7.0,
    min_composite_score: float = 7.0,
    llm_caller: Optional[Callable[[str, str], dict]] = None,
) -> List[Moment]:
    if not transcript.segments:
        return []

    caller = llm_caller or _call_groq_json
    window_size = 180
    stride = 150
    segs = transcript.segments
    raw_candidates: List[dict] = []

    def _extract_moments_list(res_obj: object) -> List[dict]:
        if not isinstance(res_obj, dict):
            return []
        items = res_obj.get("moments")
        return items if isinstance(items, list) else []

    # Respect Groq's 7,000 ITPM limit on smaller/fallback models by capping each
    # prompt chunk to ~11,000 transcript characters (~3,200 tokens + ~800 system tokens).
    max_chunk_chars = 9000
    chunks: List[List[Segment]] = []
    idx = 0
    while idx < len(segs):
        chunk: List[Segment] = []
        chars = 0
        j = idx
        while j < len(segs) and len(chunk) < window_size:
            seg_line_len = len(segs[j].text) + 32
            if chunk and (chars + seg_line_len > max_chunk_chars):
                break
            chunk.append(segs[j])
            chars += seg_line_len
            j += 1
        if not chunk:
            chunk = [segs[idx]]
            j = idx + 1
        chunks.append(chunk)
        if j >= len(segs):
            break
        # Overlap by ~15% of the chunk (min 1 segment, max 10) so boundary moments aren't split
        overlap = min(10, max(1, len(chunk) // 6)) if len(chunk) > 2 else 0
        idx = max(idx + 1, j - overlap)

    if len(chunks) == 1:
        sys_p, usr_p = _build_detection_prompts(chunks[0], title=title, channel=channel, max_candidates=max_moments)
        raw_candidates.extend(_extract_moments_list(caller(sys_p, usr_p)))
    else:
        chunk_errors: List[Exception] = []
        succeeded_chunks = 0
        def _one(chunk: List[Segment]):
            sys_p, usr_p = _build_detection_prompts(chunk, title=title, channel=channel, max_candidates=5)
            try:
                return _extract_moments_list(caller(sys_p, usr_p)), None
            except Exception as exc:
                return [], exc

        # ClipCut's fast path: transcript parts are analysed at the same time, results joined in order.
        workers = max(1, min(len(chunks), int(os.environ.get("MOMENT_WORKERS", "4") or 4)))
        if workers > 1:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                outcomes = list(ex.map(_one, chunks))
        else:
            outcomes = [_one(c) for c in chunks]
        for items, exc in outcomes:
            if exc is None:
                raw_candidates.extend(items)
                succeeded_chunks += 1
            else:
                chunk_errors.append(exc)
        if succeeded_chunks == 0 and chunk_errors:
            raise chunk_errors[-1]

    validated: List[Moment] = []
    for cand in raw_candidates:
        try:
            m = validate_and_build_moment(
                cand,
                transcript,
                min_duration_s=min_duration_s,
                max_duration_s=max_duration_s,
                min_standalone_score=min_standalone_score,
                min_composite_score=min_composite_score,
            )
            validated.append(m)
        except MomentValidationError:
            continue

    # Never hand a moment without spoken text to captioning.
    validated = [m for m in validated if (m.verbatim_transcript or "").strip()]
    # Open on the bold claim (skip slow host buildup/filler) and keep clips under 60 s, on sentence boundaries.
    tightened: List[Moment] = []
    for m in validated:
        try:
            tightened.append(tighten_moment_opening(m, transcript, min_moment_s=min(min_moment_s, CLIP_MIN_MOMENT_S)))
        except Exception:
            tightened.append(m)
    validated = [m for m in tightened if (m.verbatim_transcript or "").strip()]
    deduped = _dedupe_overlapping(validated)
    return rank_top_moments(deduped, top_n=min(10, max_moments))
