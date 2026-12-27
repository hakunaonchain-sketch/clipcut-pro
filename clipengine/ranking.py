"""Sophisticated 0-100 Editorial Clip-Ranking System."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .transcribe import WordToken


EDITORIAL_DISCLAIMER = (
    "This 0-100 score measures editorial potential (clarity, hook, standalone context, and narrative craft), "
    "not guaranteed views, engagement, or virality."
)

DIMENSION_WEIGHTS: Dict[str, float] = {
    "hook_strength": 1.3,
    "standalone_context": 1.3,
    "emotional_engagement": 1.2,
    "information_value": 0.9,
    "originality": 0.9,
    "storytelling": 1.3,
    "audience_relevance": 0.8,
    "shareability": 0.9,
    "opening_strength": 0.7,
    "ending_satisfaction": 0.7,
}

PENALTY_NAMES: Tuple[str, ...] = (
    "incomplete_sentences",
    "missing_context",
    "long_pauses",
    "repetitive_statements",
    "weak_openings",
    "unnecessary_introductions",
    "depends_on_previous_footage",
    "misleading_or_sensational_framing",
    "trailing_host_transition",
    "generic_advice_or_cliche",
    "flat_dry_summary",
    "money_flex_without_vulnerability",
    "dry_explainer",
)

WEAK_OPENING_RE = re.compile(
    r"^(?:um+|uh+|ah+|er+|so+|yeah|yep|well|anyway|anyways|basically|literally|"
    r"welcome back|hey guys|what['’]s up|alright so|okay so|like i said|so basically|i mean|let me tell you|here's the thing|here is the thing|to be honest)\b",
    re.IGNORECASE,
)

UNNECESSARY_INTRO_RE = re.compile(
    r"^(?:today we['’]re joined by|welcome to the|thanks for having me|thank you for coming on|"
    r"before we get started|let me introduce|in this episode)\b",
    re.IGNORECASE,
)

PREVIOUS_FOOTAGE_RE = re.compile(
    r"\b(?:as i said earlier|like i mentioned earlier|going back to that|back to that chart|"
    r"earlier in this video|as you saw earlier|on the screen right here|look at this slide|"
    r"referring back to what we just watched)\b",
    re.IGNORECASE,
)

SENSATIONAL_RE = re.compile(
    r"\b(?:guaranteed 100x|100% guaranteed|you will definitely get rich|secret they don['’]t want you to know)\b",
    re.IGNORECASE,
)

TRAILING_TRANSITION_PENALTY_RE = re.compile(
    r"(?:^|[.!?]\s+)(?:(?:yeah|yes|right|okay|ok|so|well|interesting|totally|makes sense|good point)[,.!\s]+)*"
    r"(?:let['’]?s\s+(?:move on|talk about|switch|jump to|wrap)|moving on|next question|on that note|"
    r"interesting[,!.]?\s*$|makes sense[.!]?\s*$|good point[.!]?\s*$|totally[.!]?\s*$)",
    re.IGNORECASE,
)

BOLD_CLAIM_RE = re.compile(
    r"\b(?:bankrupt|recession|bail\s*(?:them\s*)?out|collapse|crash|ruined|tanked|fired|lied|scam|"
    r"never|always|would\s+go|will\s+go|out of business|wiped out|hates?\s+(?:you|them)\s+forever|"
    r"dictated|resentment|commitments|billion|million)\b",
    re.IGNORECASE,
)

EMOTIONAL_STORY_RE = re.compile(
    r"\b(?:died|death|grief|cried|crying|tears|heartbreak|heartbroken|sacrificed|sacrifice|"
    r"loyal|loyalty|forgive|forgave|regret|regretful|guilt|ashamed|lonely|homeless|paralyzed|"
    r"hospital|funeral|goodbye|promised|brother|mother|father|daughter|son|wife|husband|family|"
    r"divorce|addiction|sober|prison|cancer|saved my life|laughed|ironic|hilarious|unbelievable|"
    r"embarrassed|confession|confessed|vulnerable|scared|terrified|bleak|darkest|broke down|"
    r"miss him|miss her|miss you|never forgot|kindness|helped me|resentment|hate you|tanked)\b",
    re.IGNORECASE,
)

STORY_ARC_RE = re.compile(
    r"\b(?:remember when|years later|months later|that day|one day|walked into|told me|said to me|"
    r"wrote to|called me|turned out|realized|for the first time|ever since|back then|when i was|"
    r"in 19\d\d|in 20\d\d)\b",
    re.IGNORECASE,
)

GENERIC_ADVICE_RE = re.compile(
    r"\b(?:wake up at (?:4|5|five)\s*a\.?m\.?|work hard(?:er)?|hustle hard(?:er)?|"
    r"grind every day|consistency is key|believe in yourself|never give up|"
    r"here are (?:three|3|five|5|ten|10) tips|mindset is everything|stay focused and|"
    r"morning routine|invest in yourself|success takes time|take action today|"
    r"discipline equals freedom|key takeaways?|secret to success is|you just have to work)\b",
    re.IGNORECASE,
)

DRY_SUMMARY_RE = re.compile(
    r"\b(?:according to a new report|in other news|in this episode we (?:cover|discuss)|"
    r"today we are going to discuss|as previously reported|quarterly earnings report|"
    r"market analysts say|to summarize the data|check the link in the description|"
    r"brought to you by|sponsored by|like and subscribe|subscribe to the channel)\b",
    re.IGNORECASE,
)


# Raw confession with a real personal/financial cost (what actually broke out on @pengs_love).
RAW_CONFESSION_RE = re.compile(
    r"\b(?:adderall|addict(?:ed|ion)?|worthless|hated (?:myself|who i)|ashamed|shame|embarrass(?:ed|ing)|"
    r"regret(?:ted)?|broke down|breakdown|depress(?:ed|ion)|suicid\w*|couldn['’]t stop|could not stop|"
    r"hit rock bottom|rock bottom|lost everything|i was broke|went broke|confess(?:ed|ion)?|admit(?:ted)?|"
    r"vulnerable|i cried|crying|felt like a failure|failure|empty inside|numb|alone|lonely|anxiety|panic attacks?|"
    r"rehab|sober|overdos\w*|i hated|miserable|destroyed me|ruined my)\b",
    re.IGNORECASE,
)

MONEY_FLEX_RE = re.compile(
    r"\b(?:i|we)(?:['’]ve| have| had)?\s+(?:made|make|earned|kept|netted|profited|pulled in|brought in)\s+"
    r"(?:over\s+|about\s+|like\s+|almost\s+)?(?:\$\s?\d|\d+(?:\.\d+)?\s*(?:million|billion|k\b|m\b))|"
    r"\b(?:my|our)\s+(?:net worth|portfolio)\s+(?:is|was)\s+(?:worth\s+)?(?:over\s+)?\$\s?\d|"
    r"\b(?:i|we)\s+(?:bought|own)\s+(?:\w+\s+){0,3}(?:lamborghini|lambo|ferrari|rolls royce|yacht|mansion|houses)",
    re.IGNORECASE,
)

DRY_EXPLAINER_RE = re.compile(
    r"\b(?:the way (?:\w+\s+){1,3}works is|how (?:\w+\s+){1,3}works is|let me explain how|"
    r"basically,? the way|is defined as|refers to the|in simple terms|to put it simply|"
    r"there are (?:three|3|four|4|two|2) (?:types|kinds|ways|steps)|step one|first step is)",
    re.IGNORECASE,
)


@dataclass
class PenaltyItem:
    name: str
    points: float
    reason: str

    def to_dict(self) -> dict:
        return {"name": self.name, "points": round(self.points, 2), "reason": self.reason}


@dataclass
class EditorialRankingResult:
    editorial_score: float
    base_score: float
    total_penalty: float
    score_breakdown: Dict[str, float]
    penalties_applied: List[PenaltyItem] = field(default_factory=list)
    score_explanation: str = ""
    score_disclaimer: str = EDITORIAL_DISCLAIMER

    def to_dict(self) -> dict:
        return {
            "editorial_score": round(self.editorial_score, 2),
            "base_score": round(self.base_score, 2),
            "total_penalty": round(self.total_penalty, 2),
            "score_breakdown": {k: round(v, 2) for k, v in self.score_breakdown.items()},
            "penalties_applied": [p.to_dict() for p in self.penalties_applied],
            "score_explanation": self.score_explanation,
            "score_disclaimer": self.score_disclaimer,
        }


def _clamp10(val: float) -> float:
    return round(max(0.0, min(10.0, float(val))), 2)


def _check_deterministic_penalties(
    verbatim_transcript: str,
    opening_sentence: str,
    clip_words: Sequence[WordToken],
    standalone_score: float,
    semantic_flags: Optional[Dict[str, bool]] = None,
) -> List[PenaltyItem]:
    flags = semantic_flags or {}
    penalties: List[PenaltyItem] = []
    text = (verbatim_transcript or "").strip()
    opening = (opening_sentence or text).strip()

    incomplete_reasons = []
    if text:
        if text[0].islower():
            incomplete_reasons.append("starts mid-sentence (lowercase start)")
        if not text.endswith((".", "?", "!", '"', "”", "'", "’")):
            incomplete_reasons.append("ends without closing sentence punctuation")
    if flags.get("incomplete_sentences"):
        incomplete_reasons.append("flagged as incomplete thought")
    if incomplete_reasons:
        pts = 8.0 if len(incomplete_reasons) >= 2 else 5.0
        penalties.append(PenaltyItem("incomplete_sentences", pts, "; ".join(incomplete_reasons)))

    if standalone_score < 6.5 or flags.get("missing_context"):
        pts = 10.0 if standalone_score < 5.0 else 6.0
        penalties.append(
            PenaltyItem(
                "missing_context",
                pts,
                f"standalone context score ({standalone_score:.1f}/10) indicates missing background",
            )
        )

    if len(clip_words) >= 2:
        gaps = [
            round(clip_words[i + 1].start - clip_words[i].end, 2)
            for i in range(len(clip_words) - 1)
            if (clip_words[i + 1].start - clip_words[i].end) >= 1.5
        ]
        if gaps:
            max_gap = max(gaps)
            pts = 8.0 if max_gap >= 2.5 or len(gaps) >= 3 else 4.0
            penalties.append(
                PenaltyItem(
                    "long_pauses",
                    pts,
                    f"detected {len(gaps)} long pause(s) up to {max_gap:.2f}s between spoken words",
                )
            )
    elif flags.get("long_pauses"):
        penalties.append(PenaltyItem("long_pauses", 4.0, "flagged for dead-air pauses"))

    tokens = re.findall(r"[a-z0-9']+", text.lower())
    rep_detected = False
    rep_reason = ""
    if len(tokens) >= 16:
        ngrams = [tuple(tokens[i : i + 4]) for i in range(len(tokens) - 3)]
        unique_ratio = len(set(ngrams)) / max(1, len(ngrams))
        if unique_ratio < 0.72:
            rep_detected = True
            rep_reason = f"high phrase repetition (unique 4-gram ratio {unique_ratio:.2f})"
    if flags.get("repetitive_statements") and not rep_detected:
        rep_detected = True
        rep_reason = "flagged for repetitive statements"
    if rep_detected:
        penalties.append(PenaltyItem("repetitive_statements", 6.0, rep_reason))

    m_weak = WEAK_OPENING_RE.search(opening)
    if m_weak or flags.get("weak_openings"):
        reason = f"opens with filler '{m_weak.group(0)}'" if m_weak else "weak opening line"
        penalties.append(PenaltyItem("weak_openings", 5.0, reason))

    m_intro = UNNECESSARY_INTRO_RE.search(opening)
    if m_intro or flags.get("unnecessary_introductions"):
        reason = f"starts with unnecessary intro ('{m_intro.group(0)}')" if m_intro else "unnecessary introduction"
        penalties.append(PenaltyItem("unnecessary_introductions", 6.0, reason))

    m_prev = PREVIOUS_FOOTAGE_RE.search(text)
    if m_prev or flags.get("depends_on_previous_footage"):
        reason = f"unresolved back-reference ('{m_prev.group(0)}')" if m_prev else "depends on earlier footage"
        penalties.append(PenaltyItem("depends_on_previous_footage", 9.0, reason))

    m_sens = SENSATIONAL_RE.search(text)
    if m_sens or flags.get("misleading_or_sensational_framing"):
        reason = f"sensational claim ('{m_sens.group(0)}')" if m_sens else "misleading or sensational framing"
        penalties.append(PenaltyItem("misleading_or_sensational_framing", 8.0, reason))

    m_trail = TRAILING_TRANSITION_PENALTY_RE.search(text[-120:] if len(text) > 120 else text)
    if m_trail or flags.get("trailing_host_transition"):
        reason = f"ends on trailing host transition/filler ('{m_trail.group(0).strip()}')" if m_trail else "trailing host transition"
        penalties.append(PenaltyItem("trailing_host_transition", 6.0, reason))

    has_real_story = bool(EMOTIONAL_STORY_RE.search(text)) and bool(STORY_ARC_RE.search(text))
    m_advice = GENERIC_ADVICE_RE.search(text)
    if (m_advice and not has_real_story) or flags.get("generic_advice_or_cliche"):
        reason = f"generic self-help/business cliché ('{m_advice.group(0)}')" if m_advice else "generic advice or cliché"
        penalties.append(PenaltyItem("generic_advice_or_cliche", 12.0, reason))

    m_dry = DRY_SUMMARY_RE.search(text)
    if (m_dry and not has_real_story) or flags.get("flat_dry_summary"):
        reason = f"dry news/promo summary ('{m_dry.group(0)}')" if m_dry else "flat dry summary"
        penalties.append(PenaltyItem("flat_dry_summary", 10.0, reason))

    has_confession = bool(RAW_CONFESSION_RE.search(text)) or bool(EMOTIONAL_STORY_RE.search(text))
    m_flex = MONEY_FLEX_RE.search(text)
    if (m_flex and not has_confession) or flags.get("money_flex_without_vulnerability"):
        reason = (
            f"money flex with no vulnerability or personal cost ('{m_flex.group(0)}')"
            if m_flex else "money flex without vulnerability"
        )
        penalties.append(PenaltyItem("money_flex_without_vulnerability", 8.0, reason))

    m_expl = DRY_EXPLAINER_RE.search(text)
    if (m_expl and not has_confession and not has_real_story) or flags.get("dry_explainer"):
        reason = f"dry explainer with no human stakes ('{m_expl.group(0)}')" if m_expl else "dry explainer"
        penalties.append(PenaltyItem("dry_explainer", 8.0, reason))

    return penalties


def score_moment_editorial(
    verbatim_transcript: str,
    opening_sentence: str,
    standalone_score: float,
    hook_score: float,
    shareability_score: float,
    clip_words: Sequence[WordToken] = (),
    dimension_overrides: Optional[Dict[str, float]] = None,
    semantic_penalties: Optional[Dict[str, bool]] = None,
    matched_criteria: Sequence[str] = (),
) -> EditorialRankingResult:
    ov = dimension_overrides or {}
    crit_lower = {c.lower() for c in matched_criteria}
    text = (verbatim_transcript or "").strip()
    opening = (opening_sentence or text).strip()

    has_numbers = bool(re.search(r"\$\s?\d|\d+%|\b\d+(?:,\d{3})+\b|\b\d+(?:\.\d+)?\s*(?:billion|million|thousand)\b|\b\d{2,}\b", text, re.IGNORECASE))
    has_named_entity = len(re.findall(r"(?<!^)\b[A-Z][a-zA-Z0-9&'.-]{2,}\b", text)) >= 1
    has_bold_claim = bool(BOLD_CLAIM_RE.search(text))
    has_emotional_story = bool(EMOTIONAL_STORY_RE.search(text))
    has_story_arc = bool(STORY_ARC_RE.search(text))
    ends_cleanly = text.endswith((".", "?", "!", '"', "”")) and not bool(TRAILING_TRANSITION_PENALTY_RE.search(text[-120:] if len(text) > 120 else text))
    starts_strong = bool(opening) and not WEAK_OPENING_RE.search(opening)
    raw_confession = bool(RAW_CONFESSION_RE.search(text))

    emo_crit = "emotional moments" in crit_lower or "personal stories" in crit_lower
    # Reward raw confessions only when the model's own scores are already strong (>= 8.5), so the
    # calibrated 7/7/7 and 8/8/8 scale (which must stay under the 80 bar) is unchanged.
    confession_boost = 0.9 if (raw_confession and min(standalone_score, hook_score) >= 8.5) else 0.0
    emo_boost = confession_boost + (0.45 if has_emotional_story else 0.0) + (0.35 if emo_crit else 0.0) + (0.2 if (has_emotional_story and has_story_arc) else 0.0)
    story_boost = confession_boost * 0.6 + (0.45 if has_story_arc else 0.0) + (0.35 if ("personal stories" in crit_lower or "emotional moments" in crit_lower) else 0.0) + (0.35 if len(text.split()) >= 45 else 0.0)

    breakdown: Dict[str, float] = {
        "hook_strength": _clamp10(ov.get("hook_strength", hook_score)),
        "standalone_context": _clamp10(ov.get("standalone_context", standalone_score)),
        "emotional_engagement": _clamp10(
            ov.get("emotional_engagement", min(10.0, hook_score * 0.87 + emo_boost))
        ),
        "information_value": _clamp10(
            ov.get("information_value", 8.5 if (has_numbers or "financial insights" in crit_lower or "business lessons" in crit_lower) else (standalone_score * 0.9))
        ),
        "originality": _clamp10(
            ov.get(
                "originality",
                8.2
                if ("surprising revelations" in crit_lower or "unusual experiences" in crit_lower or "strong opinions" in crit_lower or "funny or unexpected statements" in crit_lower)
                else min(10.0, shareability_score * 0.88 + (0.35 if (has_bold_claim and has_named_entity) else 0.0)),
            )
        ),
        "storytelling": _clamp10(
            ov.get("storytelling", min(10.0, standalone_score * 0.90 + story_boost))
        ),
        "audience_relevance": _clamp10(ov.get("audience_relevance", (standalone_score + shareability_score) / 2.0)),
        "shareability": _clamp10(ov.get("shareability", shareability_score)),
        "opening_strength": _clamp10(ov.get("opening_strength", hook_score if starts_strong else max(3.0, hook_score - 2.5))),
        "ending_satisfaction": _clamp10(ov.get("ending_satisfaction", standalone_score if ends_cleanly else max(3.0, standalone_score - 2.5))),
    }

    base_score = round(sum(breakdown[k] * DIMENSION_WEIGHTS[k] for k in DIMENSION_WEIGHTS), 2)
    penalties = _check_deterministic_penalties(
        verbatim_transcript=text,
        opening_sentence=opening,
        clip_words=clip_words,
        standalone_score=standalone_score,
        semantic_flags=semantic_penalties,
    )
    total_penalty = round(sum(p.points for p in penalties), 2)
    final_score = round(max(0.0, min(100.0, base_score - total_penalty)), 2)

    top_dims = sorted(breakdown.items(), key=lambda kv: kv[1], reverse=True)[:3]
    strengths_str = ", ".join(f"{k.replace('_', ' ')} ({v:.1f}/10)" for k, v in top_dims)
    if penalties:
        pen_str = "; ".join(f"-{p.points:.0f} {p.name.replace('_', ' ')} ({p.reason})" for p in penalties)
        explanation = (
            f"Editorial score {final_score:.1f}/100 (base {base_score:.1f} minus {total_penalty:.1f} in penalties). "
            f"Strongest dimensions: {strengths_str}. Deductions: {pen_str}."
        )
    else:
        explanation = (
            f"Editorial score {final_score:.1f}/100 (base {base_score:.1f}, no penalties). "
            f"Strongest dimensions: {strengths_str}."
        )

    return EditorialRankingResult(
        editorial_score=final_score,
        base_score=base_score,
        total_penalty=total_penalty,
        score_breakdown=breakdown,
        penalties_applied=penalties,
        score_explanation=explanation,
        score_disclaimer=EDITORIAL_DISCLAIMER,
    )


def rank_top_moments(moments: Sequence, top_n: int = 10) -> List:
    ordered = sorted(
        moments,
        key=lambda m: (getattr(m, "editorial_score", 0.0), getattr(m, "standalone_score", 0.0), getattr(m, "hook_score", 0.0)),
        reverse=True,
    )[: max(1, min(10, int(top_n)))]
    for idx, m in enumerate(ordered, start=1):
        m.overall_ranking = idx
    return ordered


# ---------------------------------------------------------------------------
# Qualifying-score filter (strict): only clips whose 0-100 editorial_score meets the bar
# are captioned and sent. Default 80/100 = roughly "strong on every 0-10 dimension"
# (8/8/8 scores ~78, 8.5/8.5/8 scores ~81 on the repo's real transcripts). Override with
# the MIN_QUALIFYING_SCORE env var (0-100).
# ---------------------------------------------------------------------------

DEFAULT_MIN_QUALIFYING_SCORE = 80.0
MAX_SENT_CLIPS = 10  # existing cap from detect_moments(max_moments=10)


def min_qualifying_score() -> float:
    raw = (os.environ.get("MIN_QUALIFYING_SCORE") or "").strip()
    if not raw:
        return DEFAULT_MIN_QUALIFYING_SCORE
    try:
        val = float(raw)
    except ValueError:
        return DEFAULT_MIN_QUALIFYING_SCORE
    if val != val:  # NaN
        return DEFAULT_MIN_QUALIFYING_SCORE
    return max(0.0, min(100.0, val))


def filter_qualifying_moments(
    moments: Sequence,
    threshold: Optional[float] = None,
    max_clips: int = MAX_SENT_CLIPS,
) -> Tuple[List, List]:
    """Split moments into (qualifying, dropped).

    Qualifying = editorial_score >= threshold, sorted highest score first, capped at max_clips.
    Ranking numbers (overall_ranking) are reassigned 1..N in that order.
    """
    bar = min_qualifying_score() if threshold is None else float(threshold)
    ordered = sorted(
        moments,
        key=lambda m: (getattr(m, "editorial_score", 0.0), getattr(m, "standalone_score", 0.0), getattr(m, "hook_score", 0.0)),
        reverse=True,
    )
    qualifying = [m for m in ordered if float(getattr(m, "editorial_score", 0.0) or 0.0) >= bar]
    dropped = [m for m in ordered if float(getattr(m, "editorial_score", 0.0) or 0.0) < bar]
    if max_clips and max_clips > 0:
        dropped = qualifying[max_clips:] + dropped
        qualifying = qualifying[:max_clips]
    for idx, m in enumerate(qualifying, start=1):
        m.overall_ranking = idx
    return qualifying, dropped


def format_no_qualifying_message(threshold: float, best_score: Optional[float], found: int) -> str:
    bar = f"{threshold:g}"
    if not found or best_score is None:
        return f"No clips passed the {bar}/100 bar (no scored clips were found)."
    return f"No clips passed the {bar}/100 bar (best found: {best_score:.0f}/100)."
