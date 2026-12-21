"""Premium X Clip Caption Generator — Editorial Hook + Exact Verbatim Spoken Captions.

Core architecture:
1. Context & Category Intelligence across 5 clip categories:
   - Business & Entrepreneurship
   - AI & Technology
   - Crypto & Web3
   - Finance & Investing
   - Sports & Entertainment
2. Editorial Opening Hook Engine implementing 4 headline patterns (A: Speaker says,
   B: Speaker shows a chart/visual, C: Strong revelation, D: Interesting observation)
   and 10 strict human-editor rules, using the existing LLM integration with a
   context-aware deterministic fallback.
3. Strict Programmatic Original Caption Preservation:
   The LLM NEVER rewrites or outputs the transcript. Python deterministically formats
   and appends the untouched original spoken caption segments in exact word-for-word
   sequence, verified by an automated token-identity check.
4. Internal Caption Quality Control (QC) + Auto-Retry:
   Evaluates every candidate hook on all 7 editorial & preservation checks before
   returning. Weak, generic, ungrounded, or repetitive hooks are rejected and
   internally regenerated with specific critique feedback.
5. Hook Regeneration:
   Generates a fresh, stronger opening hook (avoiding previous hooks and rotating
   pattern/angle) while keeping the original spoken captions 100% unchanged.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from clipengine.llm import call_llm_json

from .caption_intelligence import (
    _pengs_capitalize_name,
    build_pengs_self_reply,
    collect_verified_handles,
)
from .caption_rules import (
    EMOJI_RE,
    HASHTAG_RE,
    CaptionValidationError,
    clean_speaker_name,
    find_banned_cliches,
    strip_emojis_and_hashtags,
)
from .moments import Moment


# ---------------------------------------------------------------------------
# 1. Category Intelligence (5 Clip Categories)
# ---------------------------------------------------------------------------

HOOK_PATTERNS = (
    "speaker_says",             # Pattern A — Speaker says
    "speaker_shows_chart",      # Pattern B — Speaker shows a chart / visual
    "strong_revelation",        # Pattern C — Strong revelation
    "interesting_observation",  # Pattern D — Interesting observation
)

CLIP_CATEGORIES: Dict[str, Dict[str, Any]] = {
    "business_entrepreneurship": {
        "label": "Business & Entrepreneurship",
        "focus": [
            "money",
            "business models",
            "decisions",
            "strategy",
            "lessons",
        ],
        "editorial_guidance": (
            "Focus on money, business models, high-stakes operating decisions, strategy, "
            "and hard-earned founder lessons. Highlight the concrete business mechanism or decision."
        ),
        "preferred_patterns": [
            "interesting_observation",
            "speaker_says",
            "strong_revelation",
            "speaker_shows_chart",
        ],
        "verbs": ["breaks down", "explains", "reveals", "admits", "says"],
        "keywords": {
            "founder": 2.6, "founders": 2.6, "startup": 3.0, "startups": 3.0, "ceo": 2.4,
            "business model": 3.4, "business": 2.0, "entrepreneur": 3.2, "entrepreneurship": 3.2,
            "bootstrap": 2.8, "bootstrapped": 2.8, "revenue": 2.5, "arr": 2.6, "mrr": 2.6,
            "profit margin": 3.0, "margins": 2.4, "customer acquisition": 3.0, "customers": 2.0,
            "distribution": 2.4, "pricing": 2.4, "churn": 2.6, "hiring": 2.2, "firing": 2.2,
            "scaling": 2.5, "acquisition": 2.5, "venture capital": 2.6, "company": 1.6,
            "companies": 1.6, "moat": 2.6, "bankrupt": 2.6, "bankruptcy": 2.6, "sales": 2.0,
            "marketing": 2.0, "product market fit": 3.2, "ecommerce": 2.6, "e-commerce": 2.6,
            "franchise": 2.4, "supply chain": 2.4, "competitors": 2.0, "brand": 1.8,
            "strategy": 2.0, "employees": 1.6, "deal": 1.6, "orders": 1.6, "fulfilling": 1.8,
        },
    },
    "ai_tech": {
        "label": "AI & Technology",
        "focus": [
            "breakthroughs",
            "capabilities",
            "research",
            "disruption",
            "implications",
        ],
        "editorial_guidance": (
            "Focus on concrete breakthroughs, measurable AI capabilities, research findings, "
            "technological disruption, and real-world implications without sci-fi hype."
        ),
        "preferred_patterns": [
            "speaker_shows_chart",
            "speaker_says",
            "strong_revelation",
            "interesting_observation",
        ],
        "verbs": ["reveals", "shows a chart revealing", "explains", "breaks down", "says"],
        "keywords": {
            "artificial intelligence": 3.6, "ai": 2.8, "llm": 3.2, "llms": 3.2,
            "openai": 3.2, "anthropic": 3.4, "claude": 2.8, "chatgpt": 3.2, "gpt": 2.6,
            "deepseek": 3.2, "grok": 2.6, "gemini": 2.2, "nvidia": 3.2, "gpu": 2.8, "gpus": 2.8,
            "semiconductor": 2.8, "chips": 2.2, "agi": 3.2, "robotics": 3.2, "robot": 2.6,
            "autonomous": 2.2, "neural network": 3.2, "machine learning": 3.2,
            "foundation model": 3.2, "inference": 2.8, "compute": 2.4, "training data": 2.8,
            "ai agent": 3.2, "ai agents": 3.2, "agents": 2.0, "automation": 2.2,
            "software": 2.0, "developer": 2.0, "developers": 2.0, "coding": 2.2,
            "silicon valley": 2.0, "saas": 2.2, "algorithm": 2.2, "transformer": 2.8,
            "open source": 2.2, "technology": 1.6, "tech": 1.4, "data center": 2.8,
            "replicated": 2.0, "workload": 2.2, "model": 1.6, "models": 1.6,
        },
    },
    "crypto_web3": {
        "label": "Crypto & Web3",
        "focus": [
            "market movements",
            "trading decisions",
            "on-chain activity",
            "strong opinions",
        ],
        "editorial_guidance": (
            "Focus on market movements, sharp trading decisions, on-chain activity, token dynamics, "
            "and strong, grounded opinions from operators and traders."
        ),
        "preferred_patterns": [
            "strong_revelation",
            "speaker_says",
            "interesting_observation",
            "speaker_shows_chart",
        ],
        "verbs": ["says", "breaks down", "reveals", "admits", "explains"],
        "keywords": {
            "bitcoin": 3.4, "btc": 3.4, "ethereum": 3.4, "eth": 2.8, "solana": 3.4, "sol": 2.0,
            "crypto": 3.4, "cryptocurrency": 3.4, "web3": 3.4, "onchain": 3.4, "on-chain": 3.4,
            "blockchain": 3.4, "defi": 3.4, "tokenomics": 3.2, "token": 2.4, "tokens": 2.4,
            "memecoin": 3.4, "memecoins": 3.4, "meme coin": 3.4, "altcoin": 3.2, "altcoins": 3.2,
            "airdrop": 2.8, "liquidation": 2.8, "liquidated": 2.8, "perps": 2.8, "perpetuals": 2.8,
            "binance": 2.8, "coinbase": 2.8, "hyperliquid": 3.4, "polymarket": 2.8,
            "stablecoin": 3.4, "stablecoins": 3.4, "smart contract": 3.2, "wallet": 2.2,
            "halving": 2.8, "satoshi": 2.8, "vitalik": 2.8, "nft": 2.8, "dao": 2.2,
            "protocol": 2.0, "validator": 2.8, "staking": 2.4, "dex": 2.8, "cex": 2.8,
            "rug pull": 3.2, "layer 2": 2.8, "rollup": 2.8, "whale": 2.2, "whales": 2.2,
        },
    },
    "finance_investing": {
        "label": "Finance & Investing",
        "focus": [
            "numbers",
            "returns",
            "mistakes",
            "strategies",
            "financial revelations",
        ],
        "editorial_guidance": (
            "Focus on specific numbers, returns, costly mistakes, trading or investing strategies, "
            "and clear financial revelations. Lead with the concrete financial contrast or outcome."
        ),
        "preferred_patterns": [
            "strong_revelation",
            "speaker_shows_chart",
            "speaker_says",
            "interesting_observation",
        ],
        "verbs": ["reveals", "explains", "compares", "admits", "breaks down"],
        "keywords": {
            "investing": 3.2, "invest": 2.4, "investor": 2.8, "investors": 2.8,
            "stock market": 3.4, "stocks": 2.8, "equities": 2.8, "s&p 500": 3.4, "nasdaq": 2.8,
            "bond": 2.4, "bonds": 2.6, "yield": 2.2, "treasury": 2.8, "treasuries": 2.8,
            "interest rate": 3.0, "interest rates": 3.0, "federal reserve": 3.2, "fed": 2.2,
            "inflation": 3.0, "recession": 3.0, "macro": 2.4, "macroeconomic": 3.0,
            "portfolio": 3.2, "compounding": 3.0, "compound interest": 3.2, "dividend": 2.8,
            "index fund": 3.2, "etf": 2.8, "hedge fund": 3.2, "wall street": 2.8,
            "valuation": 2.8, "balance sheet": 3.0, "cash flow": 2.8, "net worth": 2.8,
            "retirement": 2.8, "taxes": 2.4, "wealth": 2.4, "profitability": 3.0,
            "trading": 2.8, "trader": 2.8, "traders": 2.8, "trades": 2.8, "trade": 2.2,
            "forex": 3.2, "futures": 2.8, "risk management": 3.2, "drawdown": 2.8,
            "stop loss": 3.0, "personal finance": 3.2, "debt": 2.4, "real estate": 2.8,
            "mortgage": 2.8, "savings": 2.4, "economy": 2.4, "profits": 2.4, "losses": 2.4,
            "buffett": 3.0, "berkshire": 3.0, "returns": 2.6, "holding": 1.6,
        },
    },
    "sports_entertainment": {
        "label": "Sports & Entertainment",
        "focus": [
            "memorable stories",
            "opinions",
            "surprising experiences",
            "behind-the-scenes moments",
        ],
        "editorial_guidance": (
            "Focus on memorable stories, candid opinions, surprising personal experiences, "
            "and behind-the-scenes moments. Keep the human tension and specific detail front and center."
        ),
        "preferred_patterns": [
            "interesting_observation",
            "speaker_says",
            "strong_revelation",
            "speaker_shows_chart",
        ],
        "verbs": ["recalls", "admits", "reveals", "says", "explains"],
        "keywords": {
            "nba": 3.4, "nfl": 3.4, "mlb": 3.2, "nhl": 3.2, "ufc": 3.2, "mma": 3.0,
            "basketball": 3.2, "football": 3.0, "soccer": 3.0, "tennis": 3.0, "boxing": 3.0,
            "teammate": 3.4, "teammates": 3.4, "locker room": 3.4, "coach": 2.8, "championship": 3.0,
            "playoffs": 3.0, "finals": 2.8, "draft": 2.4, "rookie": 3.0, "athlete": 3.0,
            "athletes": 3.0, "league": 2.4, "season": 2.2, "stadium": 2.8, "arena": 2.6,
            "movie": 3.0, "movies": 3.0, "film": 2.8, "hollywood": 3.2, "actor": 3.2, "actress": 3.2,
            "director": 2.8, "box office": 3.2, "oscar": 3.0, "oscars": 3.0, "grammy": 3.0,
            "album": 3.0, "concert": 3.0, "tour": 2.4, "music": 2.6, "rapper": 3.0, "singer": 3.0,
            "comedy": 2.8, "comedian": 3.0, "celebrity": 2.8, "fame": 2.6, "backstage": 3.0,
            "behind the scenes": 3.0, "contract": 2.0, "louis vuitton": 2.4, "belt": 1.6,
            "jeff teague": 3.4, "club shay shay": 3.0, "interview": 1.6, "podcast": 1.2,
        },
    },
}

VISUAL_CHART_CUE_RE = re.compile(
    r"\b(?:chart|graph|diagram|slide|table|spreadsheet|visual format|on screen|on the screen|"
    r"look at this|looking at this|showing here|plot|dashboard|heatmap|curve)\b",
    re.IGNORECASE,
)

# Extra AI-slop / generic hook patterns beyond caption_rules.BANNED_CLICHE_PATTERNS
EXTRA_BANNED_HOOK_PATTERNS: List[re.Pattern] = [
    re.compile(r"\bthe future is here\b", re.IGNORECASE),
    re.compile(r"\blet that sink in\b", re.IGNORECASE),
    re.compile(r"\bmust[- ]?watch\b", re.IGNORECASE),
    re.compile(r"\bread that again\b", re.IGNORECASE),
    re.compile(r"\bwatch this\b", re.IGNORECASE),
    re.compile(r"\bunbelievable\b", re.IGNORECASE),
    re.compile(r"\binsane\b", re.IGNORECASE),
    re.compile(r"\bwildest\b", re.IGNORECASE),
    re.compile(r"\bgame[- ]?changing\b", re.IGNORECASE),
    re.compile(r"\beveryone needs to hear\b", re.IGNORECASE),
    re.compile(r"\bneed to see this\b", re.IGNORECASE),
    re.compile(r"^\s*pov\s*:", re.IGNORECASE),
    re.compile(r"^\s*context\s*:", re.IGNORECASE),
    re.compile(r"^\s*thread\b", re.IGNORECASE),
    re.compile(r"^\s*1/\b", re.IGNORECASE),
]

BLAND_HOOK_RE = re.compile(
    r"\b(?:talks about|discusses|shares (?:his|her|their) thoughts on|speaks on|opens up about|"
    r"gives (?:his|her|their) take on|has a conversation about)\b",
    re.IGNORECASE,
)

GENERIC_SPEAKER_RE = re.compile(
    r"^(?:unknown|speaker(?:\s*\d+)?|host|guest|interviewer|interviewee|narrator|person(?:\s*\d+)?|"
    r"man|woman|guy|trader|investor|founder|ceo|analyst)$",
    re.IGNORECASE,
)

# Matches numbers/currency/percentages for grounding checks (e.g. $1.1M, 5,300, 3.8, 31, 40%)
NUMBER_TOKEN_RE = re.compile(r"(?:\$?\d+(?:,\d{3})*(?:\.\d+)?%?)")

# Protect abbreviations and decimals during sentence splitting
_ABBREV_RE = re.compile(
    r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc|Inc|Ltd|Co|U\.S|U\.K|e\.g|i\.e)\.",
    re.IGNORECASE,
)


@dataclass
class CategoryDetection:
    category: str
    label: str
    focus_points: List[str] = field(default_factory=list)
    editorial_guidance: str = ""
    preferred_patterns: List[str] = field(default_factory=list)
    confidence: float = 0.5
    matched_signals: List[str] = field(default_factory=list)
    has_visual_cue: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "category": self.category,
            "label": self.label,
            "focus_points": list(self.focus_points),
            "editorial_guidance": self.editorial_guidance,
            "preferred_patterns": list(self.preferred_patterns),
            "confidence": round(self.confidence, 3),
            "matched_signals": list(self.matched_signals),
            "has_visual_cue": self.has_visual_cue,
        }


@dataclass
class CaptionQCResult:
    passed: bool
    score: int
    checks: Dict[str, bool] = field(default_factory=dict)
    issues: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "passed": self.passed,
            "score": self.score,
            "checks": dict(self.checks),
            "issues": list(self.issues),
        }


@dataclass
class PremiumXCaption:
    clip_number: int
    hook: str
    hook_pattern: str
    original_captions: List[str]
    caption: str
    post_body: str
    speaker: str
    category: str
    category_label: str
    qc: CaptionQCResult
    attempts: int = 1
    engine: str = "deterministic"
    previous_hooks: List[str] = field(default_factory=list)
    attribution_reply: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "clip_number": self.clip_number,
            "hook": self.hook,
            "hook_pattern": self.hook_pattern,
            "original_captions": list(self.original_captions),
            "caption": self.caption,
            "post_body": self.post_body,
            "speaker": self.speaker,
            "category": self.category,
            "category_label": self.category_label,
            "qc": self.qc.to_dict(),
            "attempts": self.attempts,
            "engine": self.engine,
            "previous_hooks": list(self.previous_hooks),
            "attribution_reply": self.attribution_reply,
        }

    def to_caption_entry(self) -> Dict[str, Any]:
        return {
            "style": "premium_x",
            "label": "Premium X",
            "caption": self.caption,
            "post_body": self.post_body,
            "hook": self.hook,
            "hook_pattern": self.hook_pattern,
            "original_captions": list(self.original_captions),
            "category": self.category,
            "category_label": self.category_label,
            "qc_passed": self.qc.passed,
            "qc_score": self.qc.score,
            "engine": self.engine,
            "attribution_reply": self.attribution_reply,
        }


def _score_keywords(text: str, keywords: Dict[str, float], weight: float) -> Tuple[float, List[str]]:
    if not text:
        return 0.0, []
    lower = f" {text.lower()} "
    score = 0.0
    hits: List[str] = []
    for kw, kw_w in keywords.items():
        if re.search(rf"(?<![a-z0-9]){re.escape(kw)}(?![a-z0-9])", lower):
            score += kw_w * weight
            hits.append(kw)
    return score, hits


def detect_clip_category(
    transcript: str,
    *,
    title: str = "",
    channel: str = "",
    clip_context: str = "",
    speaker: str = "",
    metadata: Optional[Dict[str, Any]] = None,
) -> CategoryDetection:
    """Classify a clip into one of the 5 editorial categories with visual-cue detection."""
    meta = metadata or {}
    meta_text = " ".join(str(v) for v in meta.values() if isinstance(v, (str, int, float)))
    combined = f"{transcript} {title} {channel} {clip_context} {speaker} {meta_text}"
    has_visual_cue = bool(VISUAL_CHART_CUE_RE.search(combined))

    scores: Dict[str, float] = {}
    signals: Dict[str, List[str]] = {}
    for cat_key, profile in CLIP_CATEGORIES.items():
        kws = profile["keywords"]
        s_tx, h_tx = _score_keywords(transcript, kws, 1.0)
        s_ti, h_ti = _score_keywords(title, kws, 1.35)
        s_ch, h_ch = _score_keywords(channel, kws, 1.15)
        s_cx, h_cx = _score_keywords(f"{clip_context} {speaker} {meta_text}", kws, 1.1)
        scores[cat_key] = s_tx + s_ti + s_ch + s_cx
        seen: set[str] = set()
        merged: List[str] = []
        for h in h_tx + h_ti + h_ch + h_cx:
            if h not in seen:
                seen.add(h)
                merged.append(h)
        signals[cat_key] = merged

    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    best_key, best_score = ranked[0]
    second_score = ranked[1][1] if len(ranked) > 1 else 0.0

    if best_score < 1.5:
        best_key = "business_entrepreneurship"
        confidence = 0.45
    else:
        margin = max(0.0, best_score - second_score)
        confidence = min(0.98, 0.55 + (best_score / (best_score + 6.0)) * 0.30 + (margin / (best_score + 1.0)) * 0.15)

    profile = CLIP_CATEGORIES[best_key]
    preferred = list(profile["preferred_patterns"])
    if has_visual_cue:
        preferred = ["speaker_shows_chart"] + [p for p in preferred if p != "speaker_shows_chart"]

    return CategoryDetection(
        category=best_key,
        label=profile["label"],
        focus_points=list(profile["focus"]),
        editorial_guidance=profile["editorial_guidance"],
        preferred_patterns=preferred,
        confidence=confidence,
        matched_signals=signals[best_key][:8],
        has_visual_cue=has_visual_cue,
    )


# ---------------------------------------------------------------------------
# 2. Speaker Name Extraction
# ---------------------------------------------------------------------------

def extract_speaker_name(
    moment: Moment,
    *,
    source_title: str = "",
    source_channel: str = "",
    metadata: Optional[Dict[str, Any]] = None,
) -> str:
    """Extract a clean, properly capitalized speaker name when available, else ''."""
    candidates = [
        moment.speaker,
        str((metadata or {}).get("speaker") or ""),
    ]
    for raw in candidates:
        cleaned = clean_speaker_name(raw or "")
        if cleaned and not GENERIC_SPEAKER_RE.match(cleaned) and not cleaned.startswith("@"):
            return _pengs_capitalize_name(cleaned)

    # Try extracting a leading person name from source_title (e.g. "Jeff Teague on ..." or "Chamath Palihapitiya: ...")
    title = (source_title or "").strip()
    if title:
        m = re.match(
            r"^([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,2})\s*(?::|\||—|-|\bon\b|\bsays\b|\bexplains\b|\breveals\b|\bbreaks down\b|\brecalls\b|\badmits\b)",
            title,
        )
        if m:
            cand = m.group(1).strip()
            if not GENERIC_SPEAKER_RE.match(cand):
                return _pengs_capitalize_name(cand)

    return ""


# ---------------------------------------------------------------------------
# 3. Strict Original Spoken Caption Preservation
# ---------------------------------------------------------------------------

def _word_tokens(text: str) -> List[str]:
    """Extract spoken word tokens in sequence, ignoring punctuation and quote style."""
    normalized = (text or "").replace("\u2019", "'").replace("\u2018", "'")
    return re.findall(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?", normalized.lower())


def _clean_segment_surface(seg: str) -> str:
    """Clean only outer whitespace and outer quotation marks without changing a single word."""
    s = re.sub(r"\s+", " ", (seg or "").strip())
    s = s.strip('"\'\u201c\u201d ')
    return s


def segment_original_transcript(
    verbatim_transcript: str,
    segments: Optional[Sequence[str]] = None,
) -> List[str]:
    """Split the original transcript into clean spoken caption paragraphs WITHOUT altering,
    adding, removing, or reordering any spoken words.

    If segments are supplied from the transcription system and match the transcript's exact
    word sequence, preserves those original segments in order.
    """
    tx = re.sub(r"\s+", " ", (verbatim_transcript or "").strip())
    if not tx:
        raise CaptionValidationError("Moment has an empty verbatim transcript.")

    if segments:
        cleaned_segs = [_clean_segment_surface(s) for s in segments if _clean_segment_surface(s)]
        if cleaned_segs:
            ok, _ = verify_exact_transcript_preservation(tx, cleaned_segs)
            if ok:
                return cleaned_segs

    # Protect abbreviations and decimals before splitting on sentence boundaries
    sentinel_map: Dict[str, str] = {}
    protected = tx

    def _protect_abbrev(m: re.Match) -> str:
        key = f"__ABBR{len(sentinel_map)}__"
        sentinel_map[key] = m.group(0)
        return key

    protected = _ABBREV_RE.sub(_protect_abbrev, protected)
    protected = re.sub(r"(\d)\.(\d)", r"\1__DEC__\2", protected)

    # Split on terminal punctuation (. ? !) followed by whitespace
    raw_parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", protected) if p.strip()]

    restored: List[str] = []
    for part in raw_parts:
        s = part.replace("__DEC__", ".")
        for key, orig in sentinel_map.items():
            s = s.replace(key, orig)
        s = _clean_segment_surface(s)
        if s:
            restored.append(s)

    # If the transcript had no sentence punctuation and is one long block, split cleanly
    # into readable ~14-20 word caption lines without dropping or changing any word.
    if len(restored) == 1 and len(restored[0]) > 180:
        words = restored[0].split(" ")
        chunk_size = 16
        chunks: List[str] = []
        i = 0
        while i < len(words):
            end = min(len(words), i + chunk_size)
            # Prefer breaking right after a comma/semicolon within a small window
            if end < len(words):
                for j in range(min(len(words) - 1, end + 4), max(i + 8, end - 5), -1):
                    if words[j].endswith((",", ";", ":")):
                        end = j + 1
                        break
            chunks.append(" ".join(words[i:end]).strip())
            i = end
        restored = [c for c in chunks if c]

    if not restored:
        restored = [_clean_segment_surface(tx)]

    ok, err = verify_exact_transcript_preservation(tx, restored)
    if not ok:
        # Ultra-safe fallback: single untouched segment
        restored = [_clean_segment_surface(tx)]
        ok2, err2 = verify_exact_transcript_preservation(tx, restored)
        if not ok2:
            raise CaptionValidationError(f"Original transcript preservation failed: {err2}")

    return restored


def verify_exact_transcript_preservation(
    original_transcript: str,
    caption_segments: Sequence[str],
) -> Tuple[bool, str]:
    """Programmatically assert 100% word-for-word, sequence-for-sequence preservation."""
    if not caption_segments:
        return False, "No original caption segments present."
    orig_tokens = _word_tokens(original_transcript)
    seg_tokens = _word_tokens(" ".join(caption_segments))
    if not orig_tokens:
        return False, "Original transcript contains no spoken words."
    if orig_tokens != seg_tokens:
        return (
            False,
            f"Transcript words were altered (expected {len(orig_tokens)} tokens, got {len(seg_tokens)}).",
        )
    return True, ""


def format_premium_x_caption(
    hook: str,
    original_captions: Sequence[str],
    *,
    clip_number: int = 1,
) -> Tuple[str, str]:
    """Format the exact required output:

    CLIP <N> · X CAPTION

    [Strong natural opening hook]

    “Original spoken caption one.”

    “Original spoken caption two.”

    Returns (formatted_with_header, post_body_without_header).
    """
    clean_hook = re.sub(r"\s+", " ", (hook or "").strip())
    quote_blocks: List[str] = []
    for seg in original_captions:
        s = _clean_segment_surface(seg)
        if not s:
            continue
        # Only add terminal period for readability if segment has no terminal punctuation
        if s[-1] not in ".?!":
            s = s + "."
        quote_blocks.append(f"\u201c{s}\u201d")

    post_body = "\n\n".join([clean_hook, *quote_blocks]).strip()
    header = f"CLIP {max(1, int(clip_number))} \u00b7 X CAPTION"
    formatted = f"{header}\n\n{post_body}"
    return formatted, post_body


# ---------------------------------------------------------------------------
# 4. Caption Quality Control System (7 Criteria)
# ---------------------------------------------------------------------------

def _content_word_set(text: str) -> set[str]:
    stop = {
        "the", "and", "that", "this", "with", "from", "they", "them", "their", "have", "has",
        "had", "were", "was", "are", "for", "you", "your", "about", "into", "just", "like",
        "what", "when", "where", "which", "would", "could", "should", "been", "being", "there",
        "here", "then", "than", "also", "very", "more", "most", "some", "such", "only", "over",
        "says", "explains", "reveals", "shows", "admits", "recalls", "compares", "breaks", "down",
        "chart", "revealing",
    }
    return {w for w in _word_tokens(text) if len(w) >= 3 and w not in stop}


def _extract_numeric_signatures(text: str) -> List[str]:
    """Normalize numeric tokens for grounding verification (e.g. '$5,300' -> '5300')."""
    out: List[str] = []
    for raw in NUMBER_TOKEN_RE.findall(text or ""):
        norm = raw.replace("$", "").replace(",", "").replace("%", "").strip()
        if norm:
            out.append(norm)
    return out


def _hook_too_similar_to_any(hook: str, others: Sequence[str], threshold: float = 0.72) -> bool:
    h_toks = _content_word_set(hook)
    if not h_toks:
        return False
    h_norm = " ".join(_word_tokens(hook))
    for other in others:
        if not other:
            continue
        o_norm = " ".join(_word_tokens(other))
        if h_norm == o_norm:
            return True
        o_toks = _content_word_set(other)
        if not o_toks:
            continue
        overlap = len(h_toks & o_toks) / max(1, min(len(h_toks), len(o_toks)))
        jaccard = len(h_toks & o_toks) / max(1, len(h_toks | o_toks))
        if jaccard >= threshold or overlap >= 0.85:
            return True
    return False


def _hook_repeats_segment_verbatim(hook: str, segments: Sequence[str]) -> bool:
    h_norm = " ".join(_word_tokens(hook))
    if not h_norm:
        return True
    h_toks = _content_word_set(hook)
    for seg in segments:
        s_norm = " ".join(_word_tokens(seg))
        if not s_norm:
            continue
        if len(s_norm) >= 20 and (s_norm in h_norm or h_norm in s_norm):
            return True
        s_toks = _content_word_set(seg)
        if s_toks and h_toks:
            jaccard = len(h_toks & s_toks) / max(1, len(h_toks | s_toks))
            if jaccard >= 0.78:
                return True
    return False


def evaluate_caption_quality(
    hook: str,
    original_captions: Sequence[str],
    full_transcript: str,
    *,
    speaker: str = "",
    category: Optional[CategoryDetection] = None,
    clip_context: str = "",
    clip_number: int = 1,
    previous_hooks: Sequence[str] = (),
) -> CaptionQCResult:
    """Evaluate a candidate X caption against all 7 editorial & preservation criteria."""
    issues: List[str] = []
    h = re.sub(r"\s+", " ", (hook or "").strip())

    # 1. Human-sounding check
    human_ok = True
    if not h:
        human_ok = False
        issues.append("Hook is empty.")
    else:
        cliches = find_banned_cliches(h)
        for pat in EXTRA_BANNED_HOOK_PATTERNS:
            m = pat.search(h)
            if m:
                cliches.append(m.group(0))
        if cliches:
            human_ok = False
            issues.append(f"Generic AI cliche detected: {', '.join(dict.fromkeys(cliches))}.")
        if h.startswith("@"):
            human_ok = False
            issues.append("Hook must not start with a raw @handle.")
        if h[0].islower():
            human_ok = False
            issues.append("Hook must start with a capital letter.")
        if HASHTAG_RE.search(h) or EMOJI_RE.search(h):
            human_ok = False
            issues.append("Hook must not contain hashtags or emojis.")
        if re.search(r"https?://|www\.", h, re.IGNORECASE):
            human_ok = False
            issues.append("Hook must not contain URLs.")
        if re.search(r"(?<![A-Za-z0-9_])@[A-Za-z0-9_]{1,15}", h):
            human_ok = False
            issues.append("Hook must not contain @handles.")
        if h.endswith(":"):
            human_ok = False
            issues.append("Hook should be a complete standalone sentence, not a colon label.")
        words = h.split()
        if len(words) < 6 or len(words) > 40 or len(h) < 30 or len(h) > 250:
            human_ok = False
            issues.append(f"Hook length out of crisp X opening range ({len(words)} words, {len(h)} chars).")

    # 2. Interesting check
    interesting_ok = True
    if not h or BLAND_HOOK_RE.search(h):
        interesting_ok = False
        issues.append("Hook sounds generic/bland instead of editorial and compelling.")

    # 3. Accuracy / Grounding check
    accurate_ok = True
    ground_text = f"{full_transcript} {clip_context} {speaker}"
    h_content = _content_word_set(h)
    g_content = _content_word_set(ground_text)
    if h_content and g_content:
        overlap_count = len(h_content & g_content)
        if overlap_count < 2:
            accurate_ok = False
            issues.append("Hook has too little grounding in the actual clip transcript/context.")
    # Every numeric value in hook must appear in the transcript or context (no fabricated stats)
    ground_nums = set(_extract_numeric_signatures(ground_text))
    word_to_digit = {
        "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
        "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
        "twelve": "12", "twenty": "20", "thirty": "30", "hundred": "100",
        "thousand": "1000", "million": "1000000", "billion": "1000000000",
    }
    lower_ground = ground_text.lower()
    for w_num, dig in word_to_digit.items():
        if re.search(rf"\b{w_num}\b", lower_ground):
            ground_nums.add(dig)
    for num in _extract_numeric_signatures(h):
        if num not in ground_nums:
            accurate_ok = False
            issues.append(f"Hook introduces ungrounded number '{num}' not found in transcript.")

    # 4. Specificity check
    specific_ok = True
    has_num = bool(NUMBER_TOKEN_RE.search(h))
    has_proper = bool(re.search(r"(?<!^)\b[A-Z][a-zA-Z0-9&'.-]{2,}\b", h))
    has_speaker = bool(speaker and speaker.lower() in h.lower())
    if not (has_num or has_proper or has_speaker or len(h_content & g_content) >= 4):
        specific_ok = False
        issues.append("Hook is too vague — include specific numbers, names, companies, or claims.")

    # 5. Strongest angle / non-duplication check
    angle_ok = True
    if _hook_repeats_segment_verbatim(h, original_captions):
        angle_ok = False
        issues.append("Hook repeats an original transcript line instead of framing the strongest angle.")
    if previous_hooks and _hook_too_similar_to_any(h, previous_hooks):
        angle_ok = False
        issues.append("Hook is too similar to a previously generated hook.")

    # 6. Original transcript preservation check
    preserved_ok, pres_err = verify_exact_transcript_preservation(full_transcript, original_captions)
    if not preserved_ok:
        issues.append(pres_err)

    # 7. Ready-to-publish format check
    formatted, _ = format_premium_x_caption(h, original_captions, clip_number=clip_number)
    ready_ok = (
        formatted.startswith(f"CLIP {max(1, int(clip_number))} \u00b7 X CAPTION\n\n")
        and "\u201c" in formatted
        and "\u201d" in formatted
        and not HASHTAG_RE.search(formatted)
        and not EMOJI_RE.search(formatted)
    )
    if not ready_ok:
        issues.append("Formatted output does not match the required publish-ready X caption format.")

    checks = {
        "interesting": interesting_ok,
        "accurate": accurate_ok,
        "human_sounding": human_ok,
        "specific": specific_ok,
        "strongest_angle": angle_ok,
        "transcript_preserved": preserved_ok,
        "ready_to_publish": ready_ok,
    }

    score = 100
    weights = {
        "interesting": 14,
        "accurate": 22,
        "human_sounding": 20,
        "specific": 12,
        "strongest_angle": 14,
        "transcript_preserved": 25,
        "ready_to_publish": 15,
    }
    for k, ok in checks.items():
        if not ok:
            score -= weights[k]
    score = max(0, score)
    passed = all(checks.values()) and score >= 75
    return CaptionQCResult(passed=passed, score=score, checks=checks, issues=issues)


# ---------------------------------------------------------------------------
# 5. Editorial Hook Generation (LLM + Context-Aware Deterministic Engine)
# ---------------------------------------------------------------------------

def _score_sentence_editorial_strength(sentence: str, idx: int, total: int) -> float:
    """Rank sentences by editorial hook value so we pick the strongest angle,
    not blindly the first sentence."""
    s = sentence.strip()
    if not s:
        return -10.0
    score = 0.0
    words = s.split()
    if len(words) < 5:
        score -= 4.0
    nums = NUMBER_TOKEN_RE.findall(s)
    score += min(3, len(nums)) * 3.5
    if "$" in s or re.search(r"\b(?:million|billion|thousand|percent|%)\b", s, re.IGNORECASE):
        score += 3.0
    if re.search(r"\b(?:but|yet|instead|only|nothing|never|actually|realized|changed|replicated|lost|losses|profit|profits|mistake|secret)\b", s, re.IGNORECASE):
        score += 2.5
    entities = re.findall(r"(?<!^)\b[A-Z][a-zA-Z0-9&'-]{2,}\b", s)
    score += min(3, len(entities)) * 1.5
    if total >= 3 and idx == 0 and len(nums) == 0:
        score -= 1.5
    if total >= 3 and idx >= total // 2:
        score += 1.0
    return score


def _clean_clause_for_hook(text: str, max_words: int = 20) -> str:
    """Condense a transcript clause into natural third-person editorial framing."""
    s = _clean_segment_surface(text).rstrip(".?!")
    s = re.sub(
        r"^(?:well|so|look|listen|honestly|basically|actually|you know|i mean|yeah|right|and|but|really\??|because)\s*,?\s*",
        "",
        s,
        flags=re.IGNORECASE,
    )
    s = re.sub(r"^like\s+", "", s, flags=re.IGNORECASE).strip()
    words = s.split()
    if len(words) > max_words:
        words = words[:max_words]
        while words and words[-1].lower().rstrip(",;:") in {
            "and", "or", "but", "the", "a", "an", "to", "of", "in", "on", "for", "with", "that", "which", "so",
        }:
            words.pop()
    return " ".join(words).rstrip(",;: ")


def _third_person_shift(clause: str) -> str:
    """Lightly shift first-person pronouns in a summarized clause so the editorial hook
    reads naturally in third person (never alters the original transcript!)."""
    s = clause
    replacements = [
        (r"\bI'm\b", "he is"),
        (r"\bI've\b", "he has"),
        (r"\bI'd\b", "he would"),
        (r"\bI\b", "he"),
        (r"\bmy\b", "his"),
        (r"\bme\b", "him"),
        (r"\bwe're\b", "they are"),
        (r"\bwe\b", "they"),
        (r"\bour\b", "their"),
    ]
    for pat, rep in replacements:
        s = re.sub(pat, rep, s, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", s).strip()


def _detect_hook_pattern(hook: str) -> str:
    low = (hook or "").lower()
    if re.search(r"\bshows?\s+(?:a\s+)?(?:chart|graph|data|visual|screen|breakdown)\b", low):
        return "speaker_shows_chart"
    if re.search(r"\b(?:recalls|explains|breaks down|admits|compares|describes|recounts)\b", low):
        return "interesting_observation"
    if re.search(r"\b(?:says|warns|argues|claims|reveals)\b", low):
        return "speaker_says"
    return "strong_revelation"


def _extract_key_entities_and_numbers(text: str) -> Tuple[List[str], List[str]]:
    nums = NUMBER_TOKEN_RE.findall(text or "")
    entities = []
    seen: set[str] = set()
    for m in re.finditer(r"\b[A-Z][a-zA-Z0-9&'-]{2,}(?:\s+[A-Z][a-zA-Z0-9&'-]{2,})?\b", text or ""):
        ent = m.group(0).strip()
        if ent.lower() in {"this", "that", "they", "there", "these", "those", "when", "what", "where", "here", "really", "because", "every", "after", "before", "while", "most", "some"}:
            continue
        if ent.lower() not in seen:
            seen.add(ent.lower())
            entities.append(ent)
    return nums, entities


def _generate_deterministic_hook(
    moment: Moment,
    original_captions: Sequence[str],
    category: CategoryDetection,
    *,
    speaker: str = "",
    clip_context: str = "",
    avoid_patterns: Sequence[str] = (),
    avoid_hooks: Sequence[str] = (),
) -> Tuple[str, str]:
    """Context-aware, category-sensitive deterministic editorial hook generator.

    Produces original, non-templated hooks across all 4 patterns (A/B/C/D) using the
    strongest editorial angle in the clip (not blindly sentence 1).
    """
    scored = sorted(
        [(i, s, _score_sentence_editorial_strength(s, i, len(original_captions))) for i, s in enumerate(original_captions)],
        key=lambda item: item[2],
        reverse=True,
    )
    strongest_sent = scored[0][1] if scored else moment.verbatim_transcript
    second_sent = scored[1][1] if len(scored) > 1 else ""

    why = re.sub(r"\s+", " ", (moment.why_interesting or "").strip()).rstrip(".?!")
    why_ok = (
        bool(why)
        and len(why.split()) >= 5
        and not find_banned_cliches(why)
        and not BLAND_HOOK_RE.search(why)
        and not _hook_repeats_segment_verbatim(why, original_captions)
    )

    core_clause = _third_person_shift(_clean_clause_for_hook(strongest_sent, max_words=18))
    if core_clause and core_clause[0].isupper() and not re.match(r"^[A-Z][a-z]+(?:\s+[A-Z])|^[A-Z]{2,}", core_clause):
        core_clause = core_clause[0].lower() + core_clause[1:]

    alt_clause = _third_person_shift(_clean_clause_for_hook(second_sent, max_words=15)) if second_sent else ""
    if alt_clause and alt_clause[0].isupper() and not re.match(r"^[A-Z][a-z]+(?:\s+[A-Z])|^[A-Z]{2,}", alt_clause):
        alt_clause = alt_clause[0].lower() + alt_clause[1:]

    why_clause = why
    if why_clause and why_clause[0].isupper() and not re.match(r"^[A-Z][a-z]+(?:\s+[A-Z])|^[A-Z]{2,}", why_clause):
        why_clause = why_clause[0].lower() + why_clause[1:]

    subj = speaker if speaker else "The speaker"
    cat_verbs = CLIP_CATEGORIES[category.category]["verbs"]

    pattern_order = [p for p in category.preferred_patterns if p not in avoid_patterns] + [
        p for p in category.preferred_patterns if p in avoid_patterns
    ]
    if not category.has_visual_cue:
        pattern_order = [p for p in pattern_order if p != "speaker_shows_chart"]

    full_tx = " ".join(original_captions)
    nums, entities = _extract_key_entities_and_numbers(full_tx)
    nums_hint = nums[0] if nums else ""
    ent_hint = next((e for e in entities if e.lower() not in (speaker or "").lower()), "")

    candidates: List[Tuple[str, str]] = []
    for pat in pattern_order:
        if pat == "speaker_shows_chart":
            detail = why_clause if why_ok else core_clause
            if not detail.startswith(("how ", "why ", "what ", "that ")):
                detail = f"how {detail}"
            candidates.append((pat, f"{subj} shows a chart revealing {detail}."))
        elif pat == "speaker_says":
            detail = why_clause if (why_ok and not _hook_too_similar_to_any(why_clause, avoid_hooks)) else core_clause
            detail = re.sub(r"^(?:that|how|why)\s+", "", detail, flags=re.IGNORECASE)
            candidates.append((pat, f"{subj} says {detail}."))
        elif pat == "strong_revelation":
            if why_ok and (nums_hint or ent_hint):
                rev = why[0].upper() + why[1:]
                if not rev.endswith("."):
                    rev += "."
                candidates.append((pat, rev))
            if speaker and core_clause:
                verb = "reveals" if category.category in ("finance_investing", "ai_tech") else "admits"
                detail = core_clause if core_clause.startswith(("how ", "why ", "what ")) else f"why {core_clause}"
                candidates.append((pat, f"{speaker} {verb} {detail}."))
            elif core_clause:
                rev = core_clause[0].upper() + core_clause[1:] + "."
                candidates.append((pat, rev))
        elif pat == "interesting_observation":
            verb = cat_verbs[0] if cat_verbs[0] != "shows a chart revealing" else "breaks down"
            if category.category == "sports_entertainment":
                verb = "recalls"
            elif category.category == "business_entrepreneurship":
                verb = "breaks down"
            elif category.category == "crypto_web3":
                verb = "explains"
            elif category.category == "finance_investing":
                verb = "compares" if alt_clause else "explains"
            detail = why_clause if (why_ok and not _hook_too_similar_to_any(why_clause, avoid_hooks)) else (core_clause or alt_clause)
            if verb == "recalls":
                if detail.startswith(("one ", "a ")):
                    detail = f"how {detail}"
                elif not detail.startswith(("the ", "how ", "when ")):
                    detail = f"the moment {detail}"
            elif verb == "compares":
                if not detail.startswith(("how ", "the ")):
                    detail = f"how {detail}"
            elif not detail.startswith(("how ", "why ", "what ", "the ")):
                detail = f"how {detail}" if detail.startswith(("cutting ", "firing ", "holding ", "raising ", "building ", "scaling ")) else f"why {detail}"
            candidates.append((pat, f"{subj} {verb} {detail}."))

    extra_angles: List[Tuple[str, str]] = []
    if speaker and ent_hint and nums_hint:
        extra_angles.append(("strong_revelation", f"{speaker} breaks down the {nums_hint} reality behind {ent_hint}."))
    if speaker and core_clause:
        for verb in ("explains", "reveals", "admits", "breaks down"):
            lead = "how " if verb in ("explains", "breaks down") else "why "
            if core_clause.startswith(("how ", "why ", "what ", "that ")):
                lead = ""
            extra_angles.append(("interesting_observation", f"{speaker} {verb} {lead}{core_clause}."))
    candidates.extend(extra_angles)

    best_cand: Optional[Tuple[str, str, int]] = None
    for pat, hook_text in candidates:
        hook_text = re.sub(r"\s+", " ", hook_text).strip()
        if hook_text and hook_text[0].islower():
            hook_text = hook_text[0].upper() + hook_text[1:]
        qc = evaluate_caption_quality(
            hook_text,
            original_captions,
            full_tx,
            speaker=speaker,
            category=category,
            clip_context=f"{clip_context} {moment.why_interesting}",
            previous_hooks=avoid_hooks,
        )
        if qc.passed:
            return hook_text, pat
        if best_cand is None or qc.score > best_cand[2]:
            best_cand = (hook_text, pat, qc.score)

    if best_cand:
        return best_cand[0], best_cand[1]

    fallback_hook = f"{subj} explains {core_clause or 'the key takeaway from this clip'}."
    return fallback_hook[0].upper() + fallback_hook[1:], "interesting_observation"


def _build_hook_llm_prompts(
    *,
    speaker: str,
    category: CategoryDetection,
    original_captions: Sequence[str],
    source_title: str = "",
    source_channel: str = "",
    clip_context: str = "",
    avoid_patterns: Sequence[str] = (),
    avoid_hooks: Sequence[str] = (),
    previous_attempt: str = "",
    qc_feedback: Sequence[str] = (),
) -> Tuple[str, str]:
    """Build prompts asking the LLM ONLY for the editorial opening hook (never the transcript)."""
    preferred_str = ", ".join(category.preferred_patterns)
    avoid_pat_note = (
        f"Avoid these recently used patterns if possible: {', '.join(avoid_patterns)}."
        if avoid_patterns
        else "Choose the pattern that best fits this clip's strongest editorial angle."
    )
    avoid_hooks_note = (
        "Do NOT repeat or closely paraphrase any of these previous hooks:\n- " + "\n- ".join(avoid_hooks)
        if avoid_hooks
        else ""
    )
    retry_note = ""
    if previous_attempt and qc_feedback:
        retry_note = (
            f"\nPREVIOUS HOOK REJECTED BY QUALITY CONTROL:\n\"{previous_attempt}\"\n"
            f"FIX THESE EXACT ISSUES:\n- " + "\n- ".join(qc_feedback) + "\n"
        )

    system_prompt = (
        "You are an experienced human media editor writing the opening X (Twitter) headline hook for a premium "
        "international clipping account.\n\n"
        "IMPORTANT: You ONLY generate the ONE opening editorial hook. Python will automatically append the speaker's "
        "exact untouched original spoken captions underneath. NEVER rewrite or include the transcript.\n\n"
        "HEADLINE PATTERNS (use as editorial instincts, NOT rigid templates — write an original headline):\n"
        "- speaker_says (Pattern A): Lead with speaker + 'says' + the sharpest specific claim, number, or revelation.\n"
        "- speaker_shows_chart (Pattern B): When the speaker references a chart, graph, visual, or data on screen, "
        "open with '<Speaker> shows a chart revealing ...'.\n"
        "- strong_revelation (Pattern C): Lead directly with the most surprising contrast, number, or revelation "
        "(do not force starting with 'X says').\n"
        "- interesting_observation (Pattern D): Lead with speaker + an action verb ('recalls', 'explains', "
        "'breaks down', 'admits', 'compares') + the memorable moment or insight.\n\n"
        "10 STRICT HOOK RULES:\n"
        "1. Start with the speaker's name whenever it naturally fits (capitalized; never start with @handle or lowercase).\n"
        "2. Use sharp action-based verbs when appropriate: shows a chart, reveals, explains, breaks down, admits, recalls, compares.\n"
        "3. Be specific: use actual numbers, dollar amounts, names, companies, and claims from the transcript.\n"
        "4. Keep it conversational, concise, and natural — like a human media editor.\n"
        "5. NEVER use generic AI hooks ('This changes everything', 'You won't believe this', 'The future is here', "
        "'Mind-blowing', 'Game-changer', 'Wait until the end', 'Let that sink in', 'Here's why', 'Wild', 'Insane').\n"
        "6. Never exaggerate what the speaker actually said or invent numbers/facts not in the transcript.\n"
        "7. Never manufacture controversy or unsupported claims.\n"
        "8. Do not force every headline to start with 'X says'.\n"
        "9. Pick the STRONGEST angle in the clip — not necessarily the first sentence of the transcript.\n"
        "10. Output a standalone X post opening (1-2 crisp sentences, no hashtags, no emojis, no @handles, no quotes, no trailing colon).\n\n"
        f"DETECTED CATEGORY: {category.label}\n"
        f"CATEGORY FOCUS: {', '.join(category.focus_points)}\n"
        f"CATEGORY EDITORIAL GUIDANCE: {category.editorial_guidance}\n"
        f"PREFERRED PATTERNS FOR THIS CATEGORY: {preferred_str}\n"
        f"VISUAL/CHART CUE PRESENT: {category.has_visual_cue}\n"
        f"{avoid_pat_note}\n"
        f"{avoid_hooks_note}\n"
        f"{retry_note}\n"
        "Return STRICT JSON ONLY with keys:\n"
        "- hook: string (the single editorial opening headline)\n"
        "- pattern: one of 'speaker_says', 'speaker_shows_chart', 'strong_revelation', 'interesting_observation'\n"
        "- angle: string (short note on why this is the strongest angle)"
    )

    user_prompt = json.dumps(
        {
            "speaker": speaker or "(not named — do not invent a name)",
            "source_title": source_title,
            "source_channel": source_channel,
            "clip_context": clip_context,
            "original_spoken_captions": list(original_captions),
        },
        ensure_ascii=False,
    )
    return system_prompt, user_prompt


def generate_premium_x_caption(
    moment: Moment,
    *,
    clip_number: int = 1,
    source_title: str = "",
    source_channel: str = "",
    source_handle: str = "",
    speaker_handle: str = "",
    clip_context: str = "",
    original_segments: Optional[Sequence[str]] = None,
    metadata: Optional[Dict[str, Any]] = None,
    used_patterns: Optional[Sequence[str]] = None,
    avoid_hooks: Optional[Sequence[str]] = None,
    llm_fn: Optional[Callable[[str, str], dict]] = None,
    use_llm: bool = True,
    max_retries: int = 3,
) -> PremiumXCaption:
    """Generate a publish-ready Premium X Clip Caption with QC and auto-retry.

    Guarantees:
    - Exact CLIP <N> · X CAPTION format with editorial hook + curly-quoted original spoken captions.
    - 100% programmatic preservation of every word in the original transcript.
    - Automatic QC evaluation and internal retry when a hook is weak/generic/ungrounded.
    """
    tx = (moment.verbatim_transcript or "").strip()
    if not tx:
        raise CaptionValidationError("Moment has an empty verbatim transcript.")

    original_captions = segment_original_transcript(tx, segments=original_segments)
    speaker = extract_speaker_name(
        moment,
        source_title=source_title,
        source_channel=source_channel,
        metadata=metadata,
    )
    full_context = " ".join(p for p in [clip_context, moment.why_interesting, source_title] if p).strip()
    category = detect_clip_category(
        tx,
        title=source_title,
        channel=source_channel,
        clip_context=full_context,
        speaker=speaker,
        metadata=metadata,
    )

    verified_handles = collect_verified_handles(
        speaker_handle=speaker_handle,
        podcast_handle=source_handle,
        speaker=speaker or moment.speaker,
        source_handle=source_handle,
        metadata=metadata,
    )
    attribution_reply = build_pengs_self_reply(source_channel, verified_handles)

    avoid_pat_list = list(used_patterns or [])
    avoid_hook_list = [h for h in (avoid_hooks or []) if (h or "").strip()]

    has_keys = bool(
        (os.environ.get("GROQ_API_KEY") or "").strip()
        or (os.environ.get("GEMINI_API_KEY") or "").strip()
    )
    caller = llm_fn if llm_fn is not None else (call_llm_json if (use_llm and has_keys) else None)

    best_hook = ""
    best_pattern = category.preferred_patterns[0]
    best_qc: Optional[CaptionQCResult] = None
    engine = "deterministic"
    attempts = 0

    if caller is not None:
        prev_attempt = ""
        prev_issues: List[str] = []
        max_attempts = max(1, int(max_retries))
        for attempt_idx in range(1, max_attempts + 1):
            attempts = attempt_idx
            sys_p, usr_p = _build_hook_llm_prompts(
                speaker=speaker,
                category=category,
                original_captions=original_captions,
                source_title=source_title,
                source_channel=source_channel,
                clip_context=full_context,
                avoid_patterns=avoid_pat_list,
                avoid_hooks=avoid_hook_list,
                previous_attempt=prev_attempt,
                qc_feedback=prev_issues,
            )
            try:
                raw = caller(sys_p, usr_p) or {}
            except Exception:
                break

            if not isinstance(raw, dict):
                prev_attempt = ""
                prev_issues = ["LLM did not return a JSON object with a 'hook' field."]
                continue

            cand_hook = strip_emojis_and_hashtags(str(raw.get("hook") or ""), allow_hashtags=0).strip('"\'\u201c\u201d ')
            cand_hook = re.sub(r"\s+", " ", cand_hook).strip()
            cand_pat = str(raw.get("pattern") or "").strip()
            if cand_pat not in HOOK_PATTERNS:
                cand_pat = _detect_hook_pattern(cand_hook)

            qc = evaluate_caption_quality(
                cand_hook,
                original_captions,
                tx,
                speaker=speaker,
                category=category,
                clip_context=full_context,
                clip_number=clip_number,
                previous_hooks=avoid_hook_list,
            )

            if best_qc is None or qc.score > best_qc.score:
                best_hook = cand_hook
                best_pattern = cand_pat
                best_qc = qc

            if qc.passed:
                engine = "llm"
                break

            prev_attempt = cand_hook
            prev_issues = list(qc.issues)

    # If LLM was unavailable or all LLM attempts failed QC, use deterministic editorial hook
    if best_qc is None or not best_qc.passed:
        det_hook, det_pat = _generate_deterministic_hook(
            moment,
            original_captions,
            category,
            speaker=speaker,
            clip_context=full_context,
            avoid_patterns=avoid_pat_list,
            avoid_hooks=avoid_hook_list,
        )
        det_qc = evaluate_caption_quality(
            det_hook,
            original_captions,
            tx,
            speaker=speaker,
            category=category,
            clip_context=full_context,
            clip_number=clip_number,
            previous_hooks=avoid_hook_list,
        )
        if best_qc is None or det_qc.passed or det_qc.score >= best_qc.score:
            best_hook = det_hook
            best_pattern = det_pat
            best_qc = det_qc
            engine = "deterministic"
        else:
            engine = "llm"
        attempts = max(attempts, 1)

    ok_pres, pres_err = verify_exact_transcript_preservation(tx, original_captions)
    if not ok_pres:
        raise CaptionValidationError(f"Original transcript preservation check failed: {pres_err}")

    formatted, post_body = format_premium_x_caption(
        best_hook,
        original_captions,
        clip_number=clip_number,
    )
    history = list(avoid_hook_list)
    if best_hook and best_hook not in history:
        history.append(best_hook)

    return PremiumXCaption(
        clip_number=max(1, int(clip_number)),
        hook=best_hook,
        hook_pattern=best_pattern,
        original_captions=list(original_captions),
        caption=formatted,
        post_body=post_body,
        speaker=speaker,
        category=category.category,
        category_label=category.label,
        qc=best_qc,
        attempts=attempts,
        engine=engine,
        previous_hooks=history,
        attribution_reply=attribution_reply,
    )


def regenerate_premium_x_hook(
    existing_payload: Dict[str, Any],
    moment: Moment,
    *,
    source_title: str = "",
    source_channel: str = "",
    source_handle: str = "",
    speaker_handle: str = "",
    clip_context: str = "",
    metadata: Optional[Dict[str, Any]] = None,
    llm_fn: Optional[Callable[[str, str], dict]] = None,
    use_llm: bool = True,
    max_retries: int = 3,
) -> PremiumXCaption:
    """Regenerate a fresh, stronger opening hook while keeping original spoken captions 100% unchanged."""
    prior_hooks = list(existing_payload.get("previous_hooks") or [])
    cur_hook = str(existing_payload.get("hook") or "").strip()
    if cur_hook and cur_hook not in prior_hooks:
        prior_hooks.append(cur_hook)

    prior_pattern = str(existing_payload.get("hook_pattern") or "").strip()
    locked_captions = list(existing_payload.get("original_captions") or [])
    clip_number = int(existing_payload.get("clip_number") or moment.overall_ranking or 1)

    regenerated = generate_premium_x_caption(
        moment,
        clip_number=clip_number,
        source_title=source_title,
        source_channel=source_channel,
        source_handle=source_handle,
        speaker_handle=speaker_handle,
        clip_context=clip_context,
        original_segments=locked_captions or None,
        metadata=metadata,
        used_patterns=[prior_pattern] if prior_pattern else None,
        avoid_hooks=prior_hooks,
        llm_fn=llm_fn,
        use_llm=use_llm,
        max_retries=max_retries,
    )

    if locked_captions and regenerated.original_captions != locked_captions:
        ok, _ = verify_exact_transcript_preservation(moment.verbatim_transcript, locked_captions)
        if ok:
            formatted, post_body = format_premium_x_caption(
                regenerated.hook,
                locked_captions,
                clip_number=clip_number,
            )
            regenerated.original_captions = list(locked_captions)
            regenerated.caption = formatted
            regenerated.post_body = post_body

    return regenerated


__all__ = [
    "CLIP_CATEGORIES",
    "HOOK_PATTERNS",
    "CaptionQCResult",
    "CategoryDetection",
    "PremiumXCaption",
    "detect_clip_category",
    "evaluate_caption_quality",
    "extract_speaker_name",
    "format_premium_x_caption",
    "generate_premium_x_caption",
    "regenerate_premium_x_hook",
    "segment_original_transcript",
    "verify_exact_transcript_preservation",
]
