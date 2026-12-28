"""12-Criterion Intelligent Moment-Detection Engine with Zero-Hallucination Validator
and 0-100 Editorial Ranking Integration."""
from __future__ import annotations

import os
import threading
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
    if _THROAT_CLEARING_RE.search(text):
        return True
    return False


# Throat-clearing / rambling lead-ins that waste the first 3 seconds of a clip.
_THROAT_CLEARING_RE = re.compile(
    r"^(?:(?:um+|uh+)[,.\s]+)*(?:so\s+basically|basically|i mean|you know what|you know,|let me tell you|"
    r"let me say this|i'll say this|i will say this|here's the thing|here is the thing|to be honest|"
    r"honestly speaking|i guess what i|what i would say is|i would say that|it's like,|okay so|ok so|"
    r"alright so|well,? i think|so,? yeah)\b",
    re.IGNORECASE,
)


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


def detection_response_is_valid(parsed: object) -> bool:
    """A usable detection answer is {"moments": [...]} (possibly empty) or a bare list of moment objects.

    An empty object {} or a list of bare segment ids is a malformed answer from a fallback model.
    """
    if isinstance(parsed, list):
        return all(isinstance(x, dict) for x in parsed)
    if not isinstance(parsed, dict) or "moments" not in parsed:
        return False
    items = parsed.get("moments")
    if not isinstance(items, list):
        return False
    return not (items and not any(isinstance(x, dict) for x in items))


def _call_groq_json(system_prompt: str, user_prompt: str, model: Optional[str] = None) -> dict:
    parsed = call_llm_json(
        system_prompt,
        user_prompt,
        model=model,
        temperature=0.1,
        timeout=120,
        validator=detection_response_is_valid,
    )
    return parsed if isinstance(parsed, (dict, list)) else {"moments": []}


def _build_detection_prompts(
    segments: Sequence[Segment],
    title: str = "",
    channel: str = "",
    max_candidates: int = 10,
) -> tuple[str, str]:
    criteria_list = "\n".join(f"{i + 1}. {c}" for i, c in enumerate(CRITERIA))
    system = (
        "You are an elite Emotional Twitter Storyteller clipping editor for podcasts and interviews. "
        "Find ONLY genuinely stop-scrolling, deeply human standalone story moments from a numbered transcript.\n\n"
        "Evaluate every candidate against these 12 criteria:\n"
        f"{criteria_list}\n\n"
        "HIGHEST PRIORITY — HUNT FOR EMOTIONAL TWITTER STORYTELLER ARCS:\n"
        "- Deeply human emotional stories: hidden grief, heartbreak, loyalty, personal sacrifice, quiet kindness, "
        "vulnerability, regret, family tension, or raw candid confessions that make viewers on X genuinely feel something.\n"
        "- Surprising, shocking, ironic, or hilariously unbelievable behind-the-scenes Hollywood, celebrity, founder, "
        "or interview moments where a real human story unfolds with tension and payoff.\n"
        "- Complete narrative arc: clean curiosity-creating opening (never mid-sentence or boring host setup) -> "
        "rising human tension, conflict, or vivid detail -> emotional punchline, reveal, or mic-drop ending "
        "(NEVER cut off right before the payoff!).\n\n"
        "PERFORMANCE CALIBRATION (from real @pengs_love results):\n"
        "- SCORE HIGHEST (standalone/hook/shareability 9-10, so the clip lands 85-100): raw, unfiltered personal, human, or financial "
        "confessions where the speaker admits something that cost them — addiction, shame, regret, feeling worthless, losing money, "
        "a breakdown, a sacrifice, hidden grief — with a real stake or cost on screen (e.g. admitting heavy Adderall use and that "
        "everything built feels worthless).\n"
        "- SCORE BELOW 8.0 (so it falls under the 80/100 bar): dry explainers or lectures, generic 'I made $XM' / 'I kept $XM' money flexes "
        "with no vulnerability or personal cost, and moments that start with weak rambling, throat-clearing, or host setup.\n"
        "- FIRST 3 SECONDS: every selected clip must open directly on a curiosity-creating or emotionally loaded statement. "
        "Start segment_start_id on that statement itself — no throat-clearing, no 'so basically', no intro filler, no question setup.\n\n"
        "REJECT / DEMOTE (skip or score below 7.0):\n"
        "- Generic self-help, motivational clichés, or business-bro advice ('work hard', 'wake up at 5am', 'consistency is key', 'here are 3 tips').\n"
        "- Dry news summaries, surface-level small talk, promo/sponsor plugs, or flat informational explanations with no human stakes, emotion, irony, or surprise.\n\n"
        "STRICT RULES:\n"
        "- NEVER select a moment simply because someone speaks loudly or acts performative without a real story.\n"
        "- Every moment MUST make complete sense to a cold viewer without watching the full video.\n"
        "- Prioritize quality over quantity. If nothing is strong, return [].\n"
        "- NEVER invent timestamps or rewrite quotes. Return ONLY exact integer segment_start_id and segment_end_id.\n"
        '- Identify speaker ONLY if clearly named in metadata/transcript; otherwise return "Speaker 1".\n'
        "- Target clip length: 25 to 58 seconds (strictly under 60s preferred; hard bounds 15 to 180 seconds).\n"
        "- STRONGLY REWARD X-native viral triggers (what drives replies, quote-tweets, and link shares):\n"
        "  1. Emotional pull, human stakes, vulnerability, irony, or unbelievable real-life twists.\n"
        "  2. Concrete numbers or dollar stakes (e.g. '$895 billion', '$1,000 to $66M') when tied to real stakes.\n"
        "  3. Named public figures, companies, billionaires, or institutions.\n"
        "  4. Bold definitive confessions, predictions, accusations, or contrarian takes.\n"
        "  5. Self-contained mini-story (cold viewer needs zero prior podcast context) with a strong first-3-seconds opening line (zero throat-clearing).\n"
        "  6. Clean punchline/payoff ending (stop right on the speaker's punchline or emotional reveal; NEVER include trailing host acknowledgements or transitions like 'Interesting, so let's move on...').\n\n"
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


_HEURISTIC_NUMBER_RE = re.compile(
    r"\$\s?\d+(?:,\d{3})*(?:\.\d+)?(?:\s*(?:billion|million|trillion|thousand))?|"
    r"\b\d+(?:\.\d+)?\s*(?:%|percent|billion|million|trillion|x)\b|\b\d{2,}\b",
    re.IGNORECASE,
)
_HEURISTIC_TENSION_RE = re.compile(
    r"\b(?:bankrupt|bankruptcy|recession|bail\s*(?:them\s*)?out|bailout|collapse|crash|never|"
    r"ruined|tanked|lost|million|billion|admit|admits|secret|truth|wrong|lie|lied|hate|hates|"
    r"broke|broken|fired|dictated|resentment|limits?|proofs?|wiped out|out of business|"
    r"commitments|scam|debt|default|warning|warns|regret|mistake|forever|stopped)\b",
    re.IGNORECASE,
)
_HEURISTIC_ENTITY_RE = re.compile(r"(?<!^)(?<![.!?]\s)\b[A-Z][a-zA-Z0-9&'.-]{2,}\b")
_HEURISTIC_EMOTION_STORY_RE = re.compile(
    r"\b(?:died|death|grief|cried|crying|tears|heartbreak|heartbroken|sacrificed|sacrifice|"
    r"loyal|loyalty|forgive|forgave|regret|guilt|ashamed|lonely|homeless|paralyzed|"
    r"hospital|funeral|goodbye|promised|brother|mother|father|daughter|son|wife|husband|family|"
    r"divorce|addiction|sober|prison|cancer|saved my life|laughed|ironic|hilarious|unbelievable|"
    r"embarrassed|confession|confessed|vulnerable|scared|terrified|bleak|darkest|broke down|"
    r"miss him|miss her|miss you|never forgot|kindness|helped me|resentment|hate you)\b",
    re.IGNORECASE,
)
_HEURISTIC_STORY_ARC_RE = re.compile(
    r"\b(?:remember when|years later|months later|that day|one day|walked into|told me|said to me|"
    r"wrote to|called me|turned out|realized|for the first time|ever since|back then|when i was|"
    r"in 19\d\d|in 20\d\d)\b",
    re.IGNORECASE,
)
_HEURISTIC_GENERIC_ADVICE_RE = re.compile(
    r"\b(?:wake up at (?:4|5|five)\s*a\.?m\.?|work hard(?:er)?|hustle hard(?:er)?|"
    r"grind every day|consistency is key|believe in yourself|never give up|"
    r"here are (?:three|3|five|5|ten|10) tips|mindset is everything|stay focused and|"
    r"morning routine|invest in yourself|success takes time|take action today|"
    r"according to a new report|in this episode we|brought to you by|sponsored by|like and subscribe)\b",
    re.IGNORECASE,
)


def _heuristic_window_scores(
    window_groups: Sequence[Sequence[WordToken]],
    main_speaker: str,
) -> Tuple[float, float, float, str, List[str]]:
    """Score a sentence-aligned candidate window on emotional storyteller + X-native viral triggers (0-10)."""
    words = [w for g in window_groups for w in g]
    text = " ".join(w.word for w in words).strip()
    if not text:
        return 0.0, 0.0, 0.0, "", []

    nums = _HEURISTIC_NUMBER_RE.findall(text)
    tensions = set(m.lower() for m in _HEURISTIC_TENSION_RE.findall(text))
    entities = set(_HEURISTIC_ENTITY_RE.findall(text))
    emotions = set(m.lower() for m in _HEURISTIC_EMOTION_STORY_RE.findall(text))
    story_arcs = set(m.lower() for m in _HEURISTIC_STORY_ARC_RE.findall(text))
    generic_hits = set(m.lower() for m in _HEURISTIC_GENERIC_ADVICE_RE.findall(text))

    clean_open = not _is_weak_opening_sentence(window_groups[0], main_speaker)
    clean_end = not _is_weak_trailing_sentence(window_groups[-1], main_speaker)
    complete_end = text.endswith((".", "?", "!", '"', "”"))

    # Calibrate 0-10 sub-scores so emotional storyteller arcs and concrete bangers hit ~80-92
    # editorial_score while bland filler or generic advice lands < 75 and gets filtered cleanly.
    hook = 6.2
    hook += min(1.8, 0.75 * len(tensions))
    hook += min(1.8, 0.75 * len(emotions))
    hook += min(0.7, 0.45 * len(story_arcs))
    hook += min(1.0, 0.65 * len(nums))
    hook += 0.55 if len(entities) >= 2 else (0.3 if entities else 0.0)
    if clean_open:
        hook += 0.45
    else:
        hook -= 1.0

    standalone = 6.4
    if clean_open and clean_end and complete_end:
        standalone += 1.4
    elif complete_end:
        standalone += 0.6
    if len(words) >= 35:
        standalone += 0.6
    if entities or nums or emotions:
        standalone += 0.5
    if story_arcs and emotions:
        standalone += 0.4

    share = 6.0
    share += min(1.7, 0.65 * len(tensions))
    share += min(1.8, 0.70 * len(emotions))
    share += min(0.6, 0.40 * len(story_arcs))
    share += min(1.0, 0.6 * len(nums))
    share += min(0.7, 0.35 * len(entities))
    if clean_end:
        share += 0.3

    first_sent_text = " ".join(w.word for w in window_groups[0]).strip()
    opens_on_generic = bool(_HEURISTIC_GENERIC_ADVICE_RE.search(first_sent_text))
    if opens_on_generic or (generic_hits and not (emotions and story_arcs)):
        penalty = min(2.8, 1.4 * max(1, len(generic_hits)))
        hook -= penalty
        share -= penalty
        standalone -= min(1.4, 0.7 * max(1, len(generic_hits)))

    standalone = round(max(0.0, min(9.5, standalone)), 2)
    hook = round(max(0.0, min(9.5, hook)), 2)
    share = round(max(0.0, min(9.5, share)), 2)

    matched: List[str] = []
    if emotions:
        matched.append("Emotional moments")
    if story_arcs or len(words) >= 45:
        matched.append("Personal stories")
    if nums:
        matched.append("Financial insights")
    if len(tensions) >= 2:
        matched.append("Strong opinions")
    if entities:
        matched.append("Surprising revelations")

    why_bits: List[str] = []
    if emotions:
        why_bits.append("emotional human story (" + ", ".join(sorted(emotions)[:2]) + ")")
    if nums:
        why_bits.append(f"concrete stakes ({nums[0]})")
    if entities:
        why_bits.append("named entities (" + ", ".join(sorted(entities)[:2]) + ")")
    if tensions:
        why_bits.append("high-tension claim (" + ", ".join(sorted(tensions)[:2]) + ")")
    why = "Local heuristic pick: " + (", ".join(why_bits) if why_bits else "standalone spoken segment")
    return standalone, hook, share, why, matched


def _heuristic_detect_moments(
    transcript: TranscriptResult,
    *,
    max_moments: int = 10,
    min_duration_s: float = 15.0,
    max_duration_s: float = 180.0,
    min_standalone_score: float = 7.0,
    min_composite_score: float = 7.0,
) -> List[Moment]:
    """Local deterministic moment finder used automatically when all LLM providers fail/rate-limit.

    Scans 25-55s sentence-aligned windows (falling back to min_duration_s..58.5s on shorter clips),
    scores concrete X-native signals, trims both ends, and returns validated ranked moments.
    """
    words = list(transcript.words or [])
    if len(words) < 6:
        return []
    groups = _sentence_groups(words)
    if not groups:
        return []

    counts: Dict[str, int] = {}
    for w in words:
        if w.speaker:
            counts[w.speaker] = counts.get(w.speaker, 0) + 1
    main_speaker = max(counts, key=counts.get) if counts else "Speaker 1"

    total_dur = words[-1].end - words[0].start
    target_min_s = 25.0 if total_dur >= 30.0 else min(min_duration_s, max(5.0, total_dur * 0.7))
    target_max_s = min(55.0, max_duration_s, CLIP_MAX_MOMENT_S)

    raw_candidates: List[Tuple[float, dict]] = []
    n_g = len(groups)
    for i in range(n_g):
        if _is_weak_opening_sentence(groups[i], main_speaker) and i + 1 < n_g:
            continue
        start_t = groups[i][0].start
        best_j = None
        best_rank = -1.0
        best_cand = None
        for j in range(i, n_g):
            dur = groups[j][-1].end - start_t
            if dur < target_min_s:
                continue
            if dur > target_max_s:
                break
            win = groups[i : j + 1]
            st, hk, sh, why, matched = _heuristic_window_scores(win, main_speaker)
            rank_val = st * 0.4 + hk * 0.35 + sh * 0.25
            if rank_val > best_rank:
                best_rank = rank_val
                best_j = j
                best_cand = {
                    "word_start_id": win[0][0].id,
                    "word_end_id": win[-1][-1].id,
                    "speaker": win[0][0].speaker or main_speaker,
                    "matched_criteria": matched,
                    "why_interesting": why,
                    "standalone_score": st,
                    "hook_score": hk,
                    "shareability_score": sh,
                }
        if best_cand is not None:
            raw_candidates.append((best_rank, best_cand))

    # If the whole transcript is shorter than target_min_s (e.g. a 20s clip), evaluate the full span.
    if not raw_candidates and total_dur >= min_duration_s and total_dur <= max_duration_s:
        st, hk, sh, why, matched = _heuristic_window_scores(groups, main_speaker)
        raw_candidates.append((
            st * 0.4 + hk * 0.35 + sh * 0.25,
            {
                "word_start_id": words[0].id,
                "word_end_id": words[-1].id,
                "speaker": words[0].speaker or main_speaker,
                "matched_criteria": matched,
                "why_interesting": why,
                "standalone_score": st,
                "hook_score": hk,
                "shareability_score": sh,
            },
        ))

    raw_candidates.sort(key=lambda t: t[0], reverse=True)
    validated: List[Moment] = []
    for _, cand in raw_candidates[: max(20, max_moments * 3)]:
        try:
            m = validate_and_build_moment(
                cand,
                transcript,
                min_duration_s=min_duration_s,
                max_duration_s=max_duration_s,
                min_standalone_score=min_standalone_score,
                min_composite_score=min_composite_score,
            )
            m = tighten_moment_opening(m, transcript, min_moment_s=min(min_duration_s, CLIP_MIN_MOMENT_S))
            if (m.verbatim_transcript or "").strip():
                validated.append(m)
        except MomentValidationError:
            continue

    deduped = _dedupe_overlapping(validated)
    return rank_top_moments(deduped, top_n=min(10, max_moments))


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


_DETECTION_STATS = threading.local()


def get_last_detection_stats() -> Dict[str, object]:
    """Detection stats for the most recent detect_moments() call on this thread."""
    return dict(getattr(_DETECTION_STATS, "value", {}) or {})


def _set_detection_stats(**kw) -> None:
    _DETECTION_STATS.value = kw


_SECRET_PATTERNS = (
    re.compile(r'(key=)[^\s&]+', re.I),
    re.compile(r'(bearer\s+)\S+', re.I),
    re.compile(r"\b(gsk_|AIza)[A-Za-z0-9_\-]{8,}"),
)


def _safe_reason(exc: object, limit: int = 140) -> str:
    """Short, single-line failure reason with anything that looks like a key removed."""
    txt = " ".join(str(exc).split())
    for pat in _SECRET_PATTERNS:
        txt = pat.sub(lambda m: (m.group(1) if m.lastindex else "") + "[redacted]", txt)
    return txt[:limit]


def _log_detection_summary(
    total: int,
    failed_n: int,
    recovered: int,
    partial_failed: List[tuple],
    chunk_errors: List[Exception],
    all_llm_failed: Optional[Exception],
    ranked: List[Moment],
) -> None:
    """Two short job-log lines: per-part detection outcome, and each candidate's score."""
    try:
        if all_llm_failed is not None:
            errs = chunk_errors if chunk_errors else [all_llm_failed]
            reasons = "; ".join(dict.fromkeys(_safe_reason(e) for e in errs))
            parts = f"all {total} part(s) failed AI detection (backup scorer used): {reasons}"
        elif partial_failed:
            reasons = "; ".join(f"part {n}: {_safe_reason(e)}" for n, e in partial_failed)
            parts = (
                f"{failed_n}/{total} part(s) not analysed by the AI after a retry"
                f" ({recovered} recovered on retry): {reasons}"
            )
        else:
            parts = f"all {total} part(s) analysed by the AI" + (f" ({recovered} recovered on retry)" if recovered else "")
        print(f"[moments] detection: {parts}", flush=True)
        scores = ", ".join(
            f"{m.start_ts}-{m.end_ts} {float(getattr(m, 'editorial_score', 0.0) or 0.0):.1f}" for m in ranked
        )
        print(f"[moments] candidate scores ({len(ranked)}): {scores or 'none'}", flush=True)
    except Exception:
        pass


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
    _set_detection_stats(chunks_total=0, chunks_failed=0, rate_limited=False, heuristic_used=False, chunks_recovered=0)
    if not transcript.segments:
        return []

    caller = llm_caller or _call_groq_json
    window_size = 180
    stride = 150
    segs = transcript.segments
    raw_candidates: List[dict] = []

    def _extract_moments_list(res_obj: object) -> List[dict]:
        if isinstance(res_obj, list) and all(isinstance(x, dict) for x in res_obj):
            return list(res_obj)
        if not isinstance(res_obj, dict):
            raise ValueError("moment detection returned a non-object response")
        if "moments" not in res_obj:
            # An empty object ({}) is a malformed answer, not "no moments here".
            # Treat it as a failed chunk so it can be recovered instead of silently skipped.
            raise ValueError("moment detection response has no 'moments' key")
        items = res_obj.get("moments")
        if not isinstance(items, list):
            raise ValueError("moment detection 'moments' is not a list")
        dicts = [x for x in items if isinstance(x, dict)]
        if items and not dicts:
            raise ValueError("moment detection returned segment ids instead of moment objects")
        return dicts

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

    all_llm_failed: Optional[Exception] = None
    partial_failed: List[tuple] = []  # (chunk_number, last error) for parts no model could analyse
    chunk_errors: List[Exception] = []
    recovered_chunks = 0
    if len(chunks) == 1:
        sys_p, usr_p = _build_detection_prompts(chunks[0], title=title, channel=channel, max_candidates=max_moments)
        try:
            raw_candidates.extend(_extract_moments_list(caller(sys_p, usr_p)))
        except Exception as exc:
            all_llm_failed = exc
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
        failed: List[tuple] = []
        for n, (chunk, (items, exc)) in enumerate(zip(chunks, outcomes), start=1):
            if exc is None:
                raw_candidates.extend(items)
                succeeded_chunks += 1
            else:
                chunk_errors.append(exc)
                failed.append((n, chunk, exc))
        if succeeded_chunks == 0 and chunk_errors:
            all_llm_failed = chunk_errors[-1]
        elif failed:
            # Some transcript parts were not analysed (rate limit / malformed answer).
            # Recovery: ask again, so the full model chain (every Groq model, then Gemini) is tried
            # once more for just those parts. Parts that still fail are skipped and counted in the
            # "parts not analysed" message. The local heuristic is NOT used for partial failures,
            # because its scores can push plain banter over the qualifying bar.
            still_failed: List[tuple] = []
            for n, chunk, exc in failed:
                items, exc2 = _one(chunk)
                if exc2 is None:
                    raw_candidates.extend(items)
                    succeeded_chunks += 1
                    recovered_chunks += 1
                else:
                    still_failed.append((n, exc2))
            partial_failed = still_failed

    def _rate_limited(errs) -> bool:
        txt = " ".join(str(e) for e in errs).lower()
        return any(k in txt for k in ("429", "rate limit", "rate-limit", "cooldown", "invalid response", "no 'moments' key", "non-object response"))

    if all_llm_failed is not None:
        print(
            f"[moments] All LLM providers failed/rate-limited ({str(all_llm_failed)[:180]}); "
            "falling back to local heuristic moment finder.",
            flush=True,
        )
        _errs = chunk_errors if len(chunks) > 1 else [all_llm_failed]
        _set_detection_stats(
            chunks_total=len(chunks),
            chunks_failed=len(chunks),
            rate_limited=_rate_limited(_errs),
            heuristic_used=True,
        )
        fallback = _heuristic_detect_moments(
            transcript,
            max_moments=max_moments,
            min_duration_s=min_duration_s,
            max_duration_s=max_duration_s,
            min_standalone_score=min_standalone_score,
            min_composite_score=min_composite_score,
        )
        _log_detection_summary(len(chunks), len(chunks), 0, [], _errs, all_llm_failed, fallback)
        return fallback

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
    failed_n = len(chunks) if all_llm_failed is not None else len(partial_failed)
    errs = []
    if len(chunks) > 1:
        errs = list(chunk_errors)
    elif all_llm_failed is not None:
        errs = [all_llm_failed]
    _set_detection_stats(
        chunks_total=len(chunks),
        chunks_failed=failed_n,
        rate_limited=_rate_limited(errs) if failed_n else False,
        heuristic_used=all_llm_failed is not None,
        chunks_recovered=recovered_chunks,
    )
    deduped = _dedupe_overlapping(validated)
    ranked = rank_top_moments(deduped, top_n=min(10, max_moments))
    _log_detection_summary(len(chunks), failed_n, recovered_chunks, partial_failed, chunk_errors, all_llm_failed, ranked)
    return ranked
