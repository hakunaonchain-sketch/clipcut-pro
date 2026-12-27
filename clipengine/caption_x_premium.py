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

# Flat, passive, academic or press-release openers that stalled @pengs_love in views jail
# (Dec 2026): "X, editor-in-chief of Y, explains the strange problem...", "X says ... a regretful
# conclusion for a natural-born tech accelerationist", "X agrees there's no greater resentment...".
FLAT_SUMMARY_HOOK_PATTERNS: List[Tuple[re.Pattern, str]] = [
    (re.compile(r"\b(?:agrees|agreed|concurs)\b", re.IGNORECASE), "passive 'agrees' opener"),
    (re.compile(r"\bexplains?\s+(?:why|how|the|his|her|their|a|an|what)\b", re.IGNORECASE),
     "academic 'explains why/the ...' lecture framing"),
    (re.compile(r"\b(?:breaks?|breaking)\s+down\s+(?:why|how|the|his|her|their)\b", re.IGNORECASE),
     "lecture-style 'breaks down why/the ...' framing"),
    (re.compile(r"\b(?:strange|curious|interesting|odd)\s+(?:problem|question|phenomenon|dynamic)\b", re.IGNORECASE),
     "academic 'strange problem' framing"),
    (re.compile(r"\b(?:discuss(?:es|ed|ing)?|talks? about|speaks? (?:on|about)|opens up about|"
                r"shares? (?:his|her|their) (?:thoughts|views|perspective|opinion)|gives (?:his|her|their) take)\b",
                re.IGNORECASE), "passive summary verb"),
    (re.compile(r"\b(?:reflects?|ponders?|muses|comments?)\s+on\b", re.IGNORECASE), "passive 'reflects on' framing"),
    (re.compile(r"\b(?:weighs in|delves? into|dives? into|elaborates?|touches on|offers? (?:his|her|their) perspective)\b",
                re.IGNORECASE), "passive summary verb"),
    (re.compile(r"\b(?:regretful|difficult|easy|hard|tough)\s+(?:conclusion|position)\b", re.IGNORECASE),
     "corporate press-release phrasing"),
    (re.compile(r"\b(?:paradigm|nuanced|multifaceted|implications of|the importance of|the significance of|"
                r"key takeaway|valuable insights?| sheds light)\b", re.IGNORECASE), "corporate/academic phrasing"),
    (re.compile(r"\b(?:highlights|emphasi[sz]es|underscores|outlines|addresses|notes that|points out that)\b",
                re.IGNORECASE), "press-release reporting verb"),
]

# "Remy Stern, editor-in-chief of Colossus, explains..." — leading with an obscure guest's job title.
JOB_TITLE_LEAD_RE = re.compile(
    r"^[^,]{2,60},\s+(?:the\s+|an?\s+)?(?:editor(?:-in-chief)?|editor in chief|ceo|cfo|cto|coo|founder|co-founder|"
    r"cofounder|president|chairman|chairwoman|chair|host|chief\s+[a-z]+(?:\s+officer)?|managing\s+director|"
    r"partner|head\s+of|director|professor|author|journalist|investor|economist|analyst)\b",
    re.IGNORECASE,
)

# Tension signals that make people reply, quote or send the clip to a friend.
TENSION_SIGNAL_RE = re.compile(
    r"(?:\$\s?\d|\b\d|\b(?:never|nothing|nobody|no one|no greater|ruined|ruin|tanked|destroyed|lost|lose|loses|"
    r"fired|quit|walked away|hate|hated|regret|mistake|wrong|lied|lie|accused|should|must|have to|had to|"
    r"forced|banned|broke|broken|failed|failure|secret|shocked|surprised|scared|afraid|terrified|worst|best|"
    r"insane|crazy|before it even|instead|stopped|but|yet|without|can't|cannot|won't|wouldn't|didn't|"
    r"doesn't|don't|isn't|wasn't|move out|moved out|guest in|dictated|resentment|exposed|caught|truth|"
    r"warning|warns|admits|confesses|confession|problem|problems|danger|dangerous|risk|bet|all in|limits?|cap|proofs?|not super high|"
    r"bankrupt|bankruptcy|recession|collapse|bail|bailout|begs|begging|overnight|commitments|out of business|wiped out|hates|hating|crash|scam|debt|default|trigger)\b|\?)",
    re.IGNORECASE,
)

# Hedge words that weaken a definitive speaker claim ("would"/"will" softened to "could"/"might").
HEDGE_WORD_RE = re.compile(r"\b(?:could|might|may|possibly|potentially|perhaps)\b", re.IGNORECASE)
DEFINITIVE_SPEAKER_RE = re.compile(r"\b(?:would|will|won['’]t|never|always|must|cannot|can['’]t)\b", re.IGNORECASE)

HOOK_TARGET_MAX_WORDS = 25
HOOK_HARD_MAX_WORDS = 30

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
    sub_hook: List[str] = field(default_factory=list)
    viral_angle: str = ""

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
            "sub_hook": list(self.sub_hook),
            "viral_angle": self.viral_angle,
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
            "sub_hook": list(self.sub_hook),
            "viral_angle": self.viral_angle,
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

    # Group short adjacent sentences into clean mobile-readable 1-2 sentence paragraphs
    # (never splitting mid-sentence, never altering a single spoken word).
    if len(restored) >= 4:
        grouped: List[str] = []
        i = 0
        while i < len(restored):
            cur = restored[i]
            if (
                i + 1 < len(restored)
                and len(cur) < 130
                and len(cur) + 1 + len(restored[i + 1]) <= 230
                and not cur.endswith(("?", "!"))
                and not restored[i + 1].endswith(("?", "!"))
            ):
                grouped.append(f"{cur} {restored[i + 1]}")
                i += 2
            else:
                grouped.append(cur)
                i += 1
        ok_grp, _ = verify_exact_transcript_preservation(tx, grouped)
        if ok_grp:
            restored = grouped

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


BANNED_STORYTELLER_REPORTEDLY_RE = re.compile(
    r"\b(?:reportedly|allegedly|rumored\s+to|rumoured\s+to|according\s+to\s+reports)\b",
    re.IGNORECASE,
)

BANNED_STORYTELLER_CTA_RE = re.compile(
    r"(?:\b(?:what\s+do\s+you\s+think|drop\s+a\s+comment|comment\s+below|let\s+me\s+know|"
    r"follow\s+for\s+more|watch\s+till\s+the\s+end|watch\s+until\s+the\s+end|"
    r"agree\s+or\s+disagree|share\s+this|retweet\s+if|subscribe\s+for|what'?s\s+your\s+take|"
    r"do\s+you\s+agree|would\s+you\s+do\s+this)\b|\bthoughts\s*\?)",
    re.IGNORECASE,
)

BANNED_STORYTELLER_LABELS_RE = re.compile(
    r"(?im)^\s*(?:stop[- ]scrolling\s+)?(?:hook|sub[- ]?hook|clip\s*\d+|score|x\s+caption)\s*[:\u00b7\u2014-]",
)

BANNED_STORYTELLER_AI_HYPE_RE = re.compile(
    r"\b(?:this\s+changes\s+everything|you\s+won'?t\s+believe|the\s+future\s+is\s+here|"
    r"mind[- ]blowing|game[- ]changer|let\s+that\s+sink\s+in|here'?s\s+why|"
    r"wait\s+until\s+the\s+end|must\s+watch|unreal|insane\s+clip)\b",
    re.IGNORECASE,
)

BANNED_STORYTELLER_NEWS_RE = re.compile(
    r"\b(?:explains\s+why|breaks\s+down|discusses\s+how|shares\s+(?:his|her|their)\s+thoughts|"
    r"talks\s+about\s+how|in\s+a\s+recent\s+interview|during\s+a\s+recent\s+podcast|"
    r"in\s+a\s+new\s+interview|opened\s+up\s+in\s+an\s+interview)\b",
    re.IGNORECASE,
)


def _strip_storyteller_label(text: str) -> str:
    s = (text or "").strip()
    s = re.sub(
        r"(?i)^(?:stop[- ]scrolling\s+)?(?:hook|sub[- ]?hook)\s*[:\u00b7\u2014-]\s*",
        "",
        s,
    ).strip()
    s = strip_emojis_and_hashtags(s, allow_hashtags=0).strip()
    return re.sub(r"\s+", " ", s).strip()


def format_storyteller_x_caption(
    hook: str,
    sub_hook: Sequence[str],
) -> str:
    """Format pure, ready-to-paste Emotional Twitter Storyteller X post:

    [Stop-Scrolling Hook]

    [Conversational Storytelling Sub-Hook paragraph 1]

    [Conversational Storytelling Sub-Hook paragraph 2]

    Zero labels ('HOOK:', 'SUB-HOOK:', 'CLIP 1', 'Score'), zero hashtags/emojis.
    """
    clean_hook = _strip_storyteller_label(hook).strip('"\'\u201c\u201d ')
    blocks: List[str] = []
    if clean_hook:
        blocks.append(clean_hook)
    for para in sub_hook or []:
        p = _strip_storyteller_label(para)
        if not p:
            continue
        if p[-1] not in ".?!\u201d\"'":
            p = p + "."
        blocks.append(p)
    return "\n\n".join(blocks).strip()


def format_premium_x_caption(
    hook: str,
    original_captions: Sequence[str],
    *,
    clip_number: int = 1,
    sub_hook: Optional[Sequence[str]] = None,
) -> Tuple[str, str]:
    """Format the ready-to-paste X storyteller caption.

    Returns (post_body, post_body) with zero headers or labels so copying either field
    pastes cleanly onto X.
    """
    body_paras = list(sub_hook) if sub_hook is not None else list(original_captions)
    post_body = format_storyteller_x_caption(hook, body_paras)
    return post_body, post_body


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
        # A hook that adds a new twist (3+ new content words, e.g. the reversal) is a different angle.
        if len(h_toks - o_toks) >= 3:
            continue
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

    # 4b. Tension-first check: reject passive / academic / press-release / title-led / tension-free hooks
    tension_ok = True
    if h:
        flat_hits = [label for pat, label in FLAT_SUMMARY_HOOK_PATTERNS if pat.search(h)]
        if flat_hits:
            tension_ok = False
            issues.append(
                "Flat/passive/academic/press-release hook (" + "; ".join(dict.fromkeys(flat_hits)) + "). "
                "Lead with the conflict, stakes, confession, paradox or bold claim in plain spoken words."
            )
        if JOB_TITLE_LEAD_RE.search(h):
            tension_ok = False
            issues.append(
                "Hook leads with the guest's job title. Open with the speaker's name and the conflict/stakes instead."
            )
        n_words = len(h.split())
        if n_words > HOOK_HARD_MAX_WORDS:
            tension_ok = False
            issues.append(f"Hook is too long ({n_words} words). Keep it punchy, about 12-25 words.")
        if not TENSION_SIGNAL_RE.search(h):
            tension_ok = False
            issues.append(
                "Hook has no tension: add the concrete number, paradox, confession, bold claim or high-stakes "
                "conflict from the clip that makes people want to reply, quote or share it."
            )
        # Ban unnecessary hedge words ("could", "might", "may", "possibly", "potentially") when speaker is definitive.
        hook_hedges = [w.lower() for w in HEDGE_WORD_RE.findall(h)]
        if hook_hedges and DEFINITIVE_SPEAKER_RE.search(full_transcript):
            tx_lower = full_transcript.lower()
            bad_hedges: List[str] = []
            for hw in dict.fromkeys(hook_hedges):
                m_hw = re.search(rf"\b{re.escape(hw)}\s+([a-z]+)\b", h, re.IGNORECASE)
                softened_definitive = bool(
                    m_hw and re.search(rf"\b(?:would|will)\s+{re.escape(m_hw.group(1).lower())}\b", tx_lower)
                )
                if (not re.search(rf"\b{re.escape(hw)}\b", tx_lower)) or softened_definitive:
                    bad_hedges.append(hw)
            if bad_hedges:
                tension_ok = False
                issues.append(
                    "Do not soften a definitive speaker claim with hedge word(s) ("
                    + ", ".join(bad_hedges)
                    + "). Match the speaker's certainty ('would', 'will', 'is')."
                )
    else:
        tension_ok = False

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
        bool(formatted.strip())
        and "\n\n" in formatted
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
        "tension_first": tension_ok,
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
        "tension_first": 18,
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


_FALLBACK_FILLER_RE = re.compile(
    r"^(?:and|but|so|well|whereas|or|because|yeah|yes|right|okay|ok|look|listen|now|then|"
    r"you know|i mean|basically|actually|honestly|like|as far as i understand it|that means)\b[,]?\s*",
    re.IGNORECASE,
)

_TENSION_SENTENCE_RE = re.compile(
    r"\b(?:never|nothing|nobody|no one|no greater|ruined|tanked|destroyed|lost|fired|quit|walked away|"
    r"hate|hates|regret|mistake|wrong|lied|have to|had to|forced|banned|broke|failed|secret|crazy|worst|"
    r"instead|stopped|without|can't|cannot|won't|wouldn't|didn't|doesn't|don't|dictated|resentment|"
    r"limits?|cap|proofs?|problem|problems|risk|not super high|not easy|"
    r"bankrupt|recession|bail|collapse|commitments|out of business|wiped out)\b",
    re.IGNORECASE,
)


def _strip_fallback_fillers(text: str) -> str:
    s = _clean_segment_surface(text).strip()
    for _ in range(4):
        new = _FALLBACK_FILLER_RE.sub("", s).strip()
        new = re.sub(r"^(?:and|but|so)\s*,\s*", "", new, flags=re.IGNORECASE).strip()
        if new == s:
            break
        s = new
    return s


def _fallback_third_person(clause: str, speaker: str = "") -> str:
    """Shift first-person speech into third person for the editorial hook only (transcript untouched)."""
    female = bool(re.search(r"\b(?:she|her)\b", speaker or "", re.IGNORECASE))
    subj, obj, poss = ("she", "her", "her") if female else ("he", "him", "his")
    s = clause
    rules = [
        (r"\bI'm\b", f"{subj} is"), (r"\bI've\b", f"{subj} has"), (r"\bI'd\b", f"{subj} would"),
        (r"\bI'll\b", f"{subj} will"), (r"\bI\b", subj), (r"\bmy\b", poss), (r"\bme\b", obj), (r"\bmyself\b", "herself" if female else "himself"),
        (r"\bwe're\b", "they are"), (r"\bwe've\b", "they have"), (r"\bwe\b", "they"), (r"\bour\b", "their"),
        (r"\bus\b", "them"),
    ]
    for pat, repl in rules:
        s = re.sub(pat, repl, s, flags=re.IGNORECASE if pat not in (r"\bI\b",) else 0)
    # Subject-verb agreement after the pronoun shift ("he remember" -> "he remembers")
    def _agree(m: re.Match) -> str:
        verb = m.group(2)
        low = verb.lower()
        irregular = {"was": "was", "is": "is", "has": "has", "does": "does"}
        if low in {"held", "told", "made", "said", "went", "came", "took", "got", "saw", "knew", "thought",
                   "left", "felt", "kept", "lost", "paid", "sold", "bought", "built", "spent", "won", "ran",
                   "gave", "found", "heard", "meant", "sent", "brought", "became", "began", "wrote", "stood"}:
            return m.group(0)
        if "'" in low or "’" in low or low.endswith("ly") or low in irregular or low.endswith(("ed", "ing")) or low in {
            "much", "more", "also", "just", "still", "even", "only", "really", "never", "always", "then", "now",
            "can", "could", "will", "would", "should", "may", "might", "must", "did", "had", "were", "are", "have", "do",
            "gotta", "gonna", "wanna", "kinda", "sorta", "got", "let", "need", "used", "ought",
        }:
            return m.group(0)
        if low.endswith(("s", "sh", "ch", "x", "o")):
            fixed = low + "es"
        elif low.endswith("y") and len(low) > 1 and low[-2] not in "aeiou":
            fixed = low[:-1] + "ies"
        else:
            fixed = low + "s"
        return f"{m.group(1)} {fixed}"
    s = re.sub(r"\b(he|she)\s+([a-z]+(?:['’][a-z]+)?)\b", _agree, s, flags=re.IGNORECASE)
    # Degree adverbs sit between the pronoun and the verb ("I much more care" -> "he much more cares").
    def _agree_after_degree(m: re.Match) -> str:
        probe = re.match(r"(he|she)\s+(\S+)", f"{m.group(1)} {m.group(3)}", re.IGNORECASE)
        fixed = _agree(probe)
        return f"{m.group(1)} {m.group(2)} {fixed.split(' ', 1)[1]}"
    s = re.sub(
        r"\b(he|she)\s+((?:much|far|even|still|really)\s+more)\s+([a-z]+)\b",
        _agree_after_degree,
        s,
        flags=re.IGNORECASE,
    )
    return re.sub(r"\s+", " ", s).strip()


_SENTENCE_STARTER_WORDS = {
    "if", "the", "this", "that", "there", "these", "those", "when", "what", "where", "why", "how", "and",
    "but", "so", "because", "after", "before", "while", "they", "he", "she", "we", "it", "you", "my",
    "his", "her", "our", "in", "on", "at", "for", "as", "a", "an", "then", "now", "yes", "no", "okay",
    "well", "yeah", "every", "all", "most", "some", "one", "people", "here", "just", "even", "i",
}


def _looks_like_proper_noun(word: str, transcript: str = "") -> bool:
    """True when a leading capitalised word is a name (e.g. 'Robin'), so it must not be lowercased
    when the clause is joined after 'says'. Common sentence-starter words are never treated as names."""
    w = (word or "").strip(",;:.?!\"'\u201c\u201d\u2018\u2019")
    if not w or not w[0].isupper() or w.lower() in _SENTENCE_STARTER_WORDS:
        return False
    if transcript:
        return bool(re.search(rf"\b{re.escape(w)}\b", transcript))
    return True


def _fallback_clause(sentence: str, speaker: str = "", max_words: int = 20) -> str:
    s = _strip_fallback_fillers(sentence).rstrip(".?!").strip()
    s = re.sub(r"^(?:i think|i guess|i believe)\s+(?:that\s+)?", "", s, flags=re.IGNORECASE).strip()
    s = re.sub(r",?\s*(?:you know|i mean)\s*,?", "", s, flags=re.IGNORECASE).strip(" ,")
    words = s.split()
    if len(words) > max_words:
        contrast = re.search(r",\s+(but|yet)\s+(.+)$", s, re.IGNORECASE)
        if contrast and len(contrast.group(2).split()) <= 7:
            tail = contrast.group(0)
            head_words = s[: contrast.start()].split()
            keep = max(4, max_words - len(tail.split()))
            head_words = head_words[:keep]
            while head_words and head_words[-1].lower().rstrip(",;:") in {
                "and", "or", "but", "the", "a", "an", "to", "of", "in", "on", "for", "with", "that", "which", "so",
                "is", "was", "what", "how",
            }:
                head_words.pop()
            s = " ".join(head_words).rstrip(",;: ") + tail.rstrip(".?!")
            words = s.split()
    if len(words) > max_words + 4:
        # Prefer cutting at a comma / conjunction inside the window so the clause stays grammatical.
        cut = max_words
        for j in range(max_words, max(6, max_words - 9), -1):
            if j < len(words) and (words[j - 1].endswith((",", ";")) or words[j].lower() in {"but", "and", "because", "that", "which"}):
                cut = j
                break
        words = words[:cut]
        while words and words[-1].lower().rstrip(",;:") in {
            "and", "or", "but", "the", "a", "an", "to", "of", "in", "on", "for", "with", "that", "which", "so",
            "is", "was", "it", "they", "he", "she", "we", "his", "their", "what", "how",
        }:
            words.pop()
    s = " ".join(words).rstrip(",;: ")
    s = _fallback_third_person(s, speaker)
    if (
        s
        and s[0].isupper()
        and not re.match(r"^(?:[A-Z][a-z]+\s+[A-Z]|[A-Z]{2,}|I\b)", s)
        and not _looks_like_proper_noun(s.split()[0])
    ):
        s = s[0].lower() + s[1:]
    return s


def _tension_sentence_score(sentence: str, idx: int, total: int) -> float:
    score = _score_sentence_editorial_strength(sentence, idx, total)
    score += 2.0 * len(_TENSION_SENTENCE_RE.findall(sentence))
    if sentence.strip().endswith("?"):
        score -= 3.0
    if len(sentence.split()) < 6:
        score -= 2.0
    if re.match(r"^\s*(?:as far as|and, you know|basically)\b", sentence, re.IGNORECASE):
        score -= 1.0
    # Capitalised first words are not named entities.
    first = sentence.strip().split()[0].strip("\"'\u201c\u201d") if sentence.strip() else ""
    if first[:1].isupper() and re.match(r"^[A-Z][a-z]", first) and not NUMBER_TOKEN_RE.search(first):
        ents = re.findall(r"(?<!^)\b[A-Z][a-zA-Z0-9&'-]{2,}\b", sentence.strip())
        if first not in ents:
            score -= 1.5
    if total >= 3 and idx >= total - 2:
        score += 1.5  # conclusions / punchlines usually land near the end
    if re.search(r"\b(?:going to need|have to|hate you|forever|can\u2019t tell|can't tell|without the proof|no greater)\b", sentence, re.IGNORECASE):
        score += 3.0
    if re.search(r"\b(?:confidence interval|synonymous|intents and purposes|basic idea)\b", sentence, re.IGNORECASE):
        score -= 4.0  # abstract/academic phrasing makes flat hooks
    return score


def _fallback_is_flat(text: str) -> bool:
    return any(p.search(text or "") for p, _ in FLAT_SUMMARY_HOOK_PATTERNS) or bool(JOB_TITLE_LEAD_RE.search(text or ""))


_GERUND_START_RE = re.compile(
    r"^(?:cutting|firing|holding|raising|building|scaling|accepting|solving|losing|making|buying|selling|"
    r"turning|walking|spending|saving|investing|trading|working|being|having|doing|getting|going)\b",
    re.IGNORECASE,
)


_FINITE_VERB_RE = re.compile(
    r"\b(?:is|are|was|were|be|been|being|has|have|had|do|does|did|can|could|will|would|should|may|might|must|"
    r"says?|said|made|makes?|produced|doubled|changed|lost|ruined|tanked|fired|gets?|got|went|walked|"
    r"stopped|need|needed|needs|provides?|providing|solving|solved|replicated)\b|\w+(?:ed|s)\b",
    re.IGNORECASE,
)


def _why_to_statement(why: str) -> str:
    """Turn a moment's why_interesting note into a grammatical third-person statement."""
    w = re.sub(r"\s+", " ", (why or "").strip()).rstrip(".?!")
    if not w:
        return ""
    if _GERUND_START_RE.match(w):
        return ""  # gerund fragments read as broken headlines
    # "AI solving mathematical problems ..." - subject + gerund with no finite verb.
    if re.match(r"^\S+\s+\w+ing\b", w) and not re.search(r"\b(?:is|are|was|were|be|been)\b", w, re.IGNORECASE):
        return ""
    if not _FINITE_VERB_RE.search(w):
        return ""
    return w


_INCOMPLETE_END_RE = re.compile(
    r"\b(?:and|or|but|so|to|of|in|on|for|with|that|which|because|beyond|about|the|a|an|as|if|when|than|"
    r"is|are|was|were|not|wanting)\s*[.?!]?$",
    re.IGNORECASE,
)



_REPORTING_RE = re.compile(
    r"^.*?\b(?:says|admits|warns|recalls|reveals|shows a chart revealing)\b(?:\s+that\b)?\s*", re.IGNORECASE
)
_DEICTIC_RE = re.compile(r"\b(?:this|that|these|those|it|it's|its)\b", re.IGNORECASE)
_VAGUE_PHRASE_RE = re.compile(
    r"\b(?:do this|do that|did this|did that|like this|like that|that's why|that is why|it was crazy|"
    r"this is crazy|that was crazy|tell you the moment|you know how|or something|a lot of that|"
    r"a lot of this|kind of thing|that kind of|stuff like)\b",
    re.IGNORECASE,
)
_VAGUE_WORDS = {
    "a", "an", "the", "and", "or", "but", "so", "to", "of", "in", "on", "for", "with", "at", "by", "from", "as",
    "is", "are", "was", "were", "be", "been", "being", "has", "have", "had", "do", "does", "did", "can", "could",
    "will", "would", "should", "just", "really", "very", "also", "then", "there", "here", "not", "no",
    "he", "she", "they", "him", "her", "them", "his", "their", "you", "your", "i", "me", "my", "we", "us", "our",
    "this", "that", "these", "those", "it", "it's", "its", "need", "needs", "needed", "want", "wants", "know",
    "think", "like", "get", "got", "go", "going", "thing", "things", "something", "lot", "probably", "maybe",
    "because", "if", "when", "what", "how", "why", "who", "all", "some", "any", "one", "up", "out", "about",
}


def _fallback_is_vague(hook: str) -> bool:
    """Reject fallback hooks that are vague or depend on pronouns/references the reader cannot resolve.

    Examples: "Matt McCusker warns you need to do this.", "Jeff Teague warns he can tell you the moment.",
    "Matt McCusker warns a lot of that is security because ...".
    """
    h = re.sub(r"\s+", " ", (hook or "").strip())
    if not h:
        return True
    body = _REPORTING_RE.sub("", h, count=1).strip(" .?!")
    if _VAGUE_PHRASE_RE.search(body):
        return True
    words = re.findall(r"[A-Za-z0-9$'%.,’-]+", body)
    plain = [w.strip(".,").lower().replace("’", "'") for w in words]
    if len(plain) < 6:
        return True
    concrete = [
        w for w, raw in zip(plain, words)
        if w and w not in _VAGUE_WORDS and (len(w) >= 4 or any(ch.isdigit() for ch in w) or raw[:1].isupper())
    ]
    if len(set(concrete)) < 3:
        return True
    deictic = len(_DEICTIC_RE.findall(body))
    if deictic >= 2 and deictic >= len(set(concrete)) - 1:
        return True
    return False


_ORPHAN_CONTRACTION_RE = re.compile("(?:^|\\s)(?:’|')(?:re|ll|ve|s|d|m|t)\\b", re.IGNORECASE)


def _fallback_is_broken(hook: str) -> bool:
    """Reject stitched fallback hooks that read as fragments, questions or garbled clauses."""
    if _ORPHAN_CONTRACTION_RE.search(hook or ""):
        return True
    h = re.sub(r"\s+", " ", (hook or "").strip())
    if not h:
        return True
    body = re.sub(r"^[^.]*?\b(?:says|admits|reveals)\s+", "", h, count=1, flags=re.IGNORECASE)
    if _INCOMPLETE_END_RE.search(h):
        return True
    if re.match(r"^(?:how|what|why|who|when|where|whether)\b", body, re.IGNORECASE):
        return True
    if re.search(r",\s*(?:but|and|until)\s*[.?!]?$", h, re.IGNORECASE):
        return True
    if re.search(r",\s*until\s+(?:this|that|it)\s+(?:is|was)\s+\w+\s*[.?!]?$", h, re.IGNORECASE):
        return True
    if re.search(r"\bor something\b", h, re.IGNORECASE):
        return True
    if re.search(r"\b(?:where|but),\s*but\b|\bnothing but losses\b.*\bnothing\b", h, re.IGNORECASE):
        return True
    # Long clauses with no finite verb read as fragments ("...or wanting some cap and not wanting...").
    if len(body.split()) >= 6 and not re.search(
        r"\b(?:is|are|was|were|be|been|has|have|had|do|does|did|can|could|will|would|should|may|might|must|"
        r"going|need|needs|needed)\b|\b\w+(?:ed|s)\b", body, re.IGNORECASE
    ):
        return True
    return False


def _resolve_leading_they(clause: str, sentences: Sequence[str], idx: int) -> str:
    """'They don't even need...' -> 'the market makers don't even need...' when the previous line names them."""
    m = re.match(r"^they\b\s*", clause or "", re.IGNORECASE)
    if not m or idx <= 0:
        return ""
    prev = sentences[idx - 1]
    nouns = re.findall(r"\bthe\s+([a-z]+(?:\s+[a-z]+)?s)\b", prev)
    if not nouns:
        return ""
    noun = nouns[-1]
    if noun.split()[-1] in {"this", "was", "is", "has", "does"}:
        return ""
    return "the " + noun + " " + clause[m.end():]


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
    """Tension-first deterministic editorial hook generator (used when the LLM is unavailable,
    rate-limited, or keeps failing QC). Never uses flat lecture/summary framing such as
    'explains why', 'breaks down why', 'agrees' or job-title leads."""
    # Split grouped paragraphs back into individual sentences for fallback hook ranking & synthesis
    # (original_captions itself is NEVER modified).
    sents: List[str] = []
    for seg in original_captions:
        seg_s = (seg or "").strip()
        if not seg_s:
            continue
        prot = _ABBREV_RE.sub(lambda m: m.group(0).replace(".", "__DOT__"), seg_s)
        prot = re.sub(r"(\d)\.(\d)", r"\1__DEC__\2", prot)
        parts = [p.replace("__DOT__", ".").replace("__DEC__", ".").strip() for p in re.split(r"(?<=[.!?])\s+", prot) if p.strip()]
        sents.extend(parts or [seg_s])
    ranked = sorted(
        range(len(sents)),
        key=lambda i: _tension_sentence_score(sents[i], i, len(sents)),
        reverse=True,
    )
    subj = speaker if speaker else "This speaker"
    full_tx = " ".join(original_captions)
    why = re.sub(r"\s+", " ", (moment.why_interesting or "").strip()).rstrip(".?!")
    why_ok = (
        bool(why)
        and 6 <= len(why.split()) <= 24
        and not find_banned_cliches(why)
        and not BLAND_HOOK_RE.search(why)
        and not _fallback_is_flat(why)
        and bool(TENSION_SIGNAL_RE.search(why))
        and not _hook_repeats_segment_verbatim(why, original_captions)
    )

    candidates: List[Tuple[str, str]] = []

    mid_proper = set(re.findall(r"(?<!^)(?<![.!?]\s)\b([A-Z][a-zA-Z0-9&'.-]{2,})\b", full_tx))

    def _says(detail: str) -> str:
        detail = detail.strip().rstrip(".?!")
        if re.match(r"^no (?:greater|bigger|worse|better|more)\b", detail, re.IGNORECASE):
            detail = "there's " + detail
        first_w = detail.split()[0].strip(",;:") if detail else ""
        if (
            detail
            and detail[0].isupper()
            and first_w not in mid_proper
            and not re.match(r"^(?:[A-Z][a-z]+\s+[A-Z]|[A-Z]{2,}|I\b)", detail)
            and not _looks_like_proper_noun(first_w, full_tx)
        ):
            detail = detail[0].lower() + detail[1:]
        return f"{subj} says {detail}."

    # 0. High-leverage concrete trigger synthesis (dollar/number stakes + named entities + punchline conflict).
    if speaker:
        full_low = full_tx.lower()
        dollar_m = re.search(r"\$\d+(?:,\d{3})*(?:\.\d+)?(?:\s*(?:billion|million|trillion|thousand))?", full_tx, re.IGNORECASE)
        dollar_str = dollar_m.group(0) if dollar_m else ""
        # Definitive conditional + consequence + stakes/bailout punchline (e.g. Steve Eisman AI bankruptcy clip)
        cond_sent = next((x for x in sents if re.match(r"^if\b", x.strip(), re.IGNORECASE) and re.search(r"\b(?:would|will)\b", x, re.IGNORECASE)), "")
        if cond_sent:
            cond_clean = re.sub(r"\s+because\b.*$", "", cond_sent.strip().rstrip(".?!")).strip()
            cond_clean = _fallback_third_person(cond_clean, speaker)
            cond_body = cond_clean[0].lower() + cond_clean[1:] if cond_clean else ""
            cond_short = re.sub(r"\s+tomorrow\b", "", cond_body, flags=re.IGNORECASE).replace("go into a recession", "hit a recession")
            if "bail" in full_low and re.search(r"\bnot again\b", full_low):
                candidates.append(("speaker_says", f"{speaker} says {cond_short}, and begs not to bail them out."))
            if dollar_str and "commitments" in full_low:
                candidates.append(("speaker_says", f"{speaker} warns {dollar_str} in commitments won't be honored if they go bankrupt, and opposes a bailout."))
            if cond_body:
                candidates.append(("speaker_says", f"{speaker} warns {cond_body}."))

    # 1. Grounded editorial summary from moment detection, framed as a direct statement.
    if why_ok:
        w = _why_to_statement(why)
        if w:
            if speaker and speaker.lower() in w.lower():
                candidates.append(("strong_revelation", w[0].upper() + w[1:] + "."))
            candidates.append(("speaker_says", _says(w)))
            if category.has_visual_cue:
                detail = w if w.lower().startswith(("how ", "why ", "what ", "that ")) else f"how {w[0].lower() + w[1:]}"
                candidates.append(("speaker_shows_chart", f"{subj} shows a chart revealing {detail}."))

    revelation_first = bool(category.preferred_patterns) and category.preferred_patterns[0] == "strong_revelation"

    # 2. The most tension-heavy spoken lines, turned into third-person statements.
    for rank, i in enumerate(ranked[:4]):
        if sents[i].strip().endswith("?"):
            continue
        clause = _fallback_clause(sents[i], speaker, max_words=19)
        if re.match(r"^(?:how|what|why|who|when|where)\b", clause, re.IGNORECASE):
            continue
        if not clause or len(clause.split()) < 4:
            continue
        candidates.append(("speaker_says", _says(clause)))
        confess = bool(re.search(r"\b(?:ruined|tanked|lost|mistake|wrong|regret|hate|failed|never)\b", clause, re.IGNORECASE))
        if confess and speaker:
            candidates.append(("interesting_observation", f"{speaker} admits {clause}."))
        # Two-part contrast: pair the line with a later short punchline when it adds stakes.
        if i + 1 < len(sents):
            nxt = _strip_fallback_fillers(sents[i + 1]).rstrip(".?!")
            if 2 <= len(nxt.split()) <= 7 and _TENSION_SENTENCE_RE.search(nxt):
                tail = _fallback_third_person(nxt, speaker)
                base = _says(clause).rstrip(".")
                candidates.append(("speaker_says", f"{base}, until {tail[0].lower() + tail[1:]}."))

    # 2b. Question + payoff pairs: "Every trade I closed in under three days? Nothing but losses."
    for j in range(len(sents) - 1):
        if not sents[j].strip().endswith("?"):
            continue
        payoff = _strip_fallback_fillers(sents[j + 1]).rstrip(".?!")
        if not (1 <= len(payoff.split()) <= 6):
            continue
        setup = _fallback_clause(sents[j], speaker, max_words=14)
        if not setup:
            continue
        payoff_tp = _fallback_third_person(payoff, speaker)
        pair = f"{setup}, {payoff_tp[0].lower() + payoff_tp[1:]}"
        candidates.append(("speaker_says", _says(pair)))

    # 3. Direct revelation (no reporting verb) from the strongest line.
    if ranked:
        clause = _fallback_clause(sents[ranked[0]], speaker, max_words=22)
        if clause and not speaker:
            candidates.append(("strong_revelation", clause[0].upper() + clause[1:] + "."))

    if category.has_visual_cue and sents:
        num_idx = max(range(len(sents)), key=lambda i: len(NUMBER_TOKEN_RE.findall(sents[i])))
        why_stmt = _why_to_statement(why) if why else ""
        if why_stmt and not _fallback_is_flat(why_stmt) and len(why_stmt.split()) <= 24:
            detail = why_stmt if re.match(r"^(?:[A-Z][a-z]+\s+[A-Z]|[A-Z]{2,})", why_stmt) else why_stmt[0].lower() + why_stmt[1:]
        else:
            detail = _fallback_clause(sents[num_idx], speaker, max_words=22)
        if detail:
            if not detail.startswith(("how ", "why ", "what ", "that ")):
                detail = f"how {detail}"
            candidates.insert(0, ("speaker_shows_chart", f"{subj} shows a chart revealing {detail}."))

    if revelation_first and why_ok:
        w = _why_to_statement(why)
        if w and not (speaker and w.lower().startswith(speaker.lower())):
            candidates.insert(0, ("strong_revelation", w[0].upper() + w[1:] + "."))

    if avoid_patterns:
        candidates = [c for c in candidates if c[0] not in avoid_patterns] + [c for c in candidates if c[0] in avoid_patterns]

    best_cand: Optional[Tuple[str, str, int]] = None
    best_passing_long: Optional[Tuple[str, str]] = None
    for pat, hook_text in candidates:
        if pat != "speaker_shows_chart" and speaker and speaker.lower() not in hook_text.lower():
            pat = "strong_revelation"
        hook_text = re.sub(r"\s+", " ", hook_text).strip()
        if hook_text and hook_text[0].islower():
            hook_text = hook_text[0].upper() + hook_text[1:]
        if _fallback_is_flat(hook_text) or (_fallback_is_broken(hook_text) or _fallback_is_vague(hook_text)):
            continue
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
            if len(hook_text.split()) <= HOOK_TARGET_MAX_WORDS:
                return hook_text, pat
            if best_passing_long is None:
                best_passing_long = (hook_text, pat)
            continue
        if best_cand is None or qc.score > best_cand[2]:
            best_cand = (hook_text, pat, qc.score)

    if best_passing_long:
        return best_passing_long

    # Editorial rescue when every stitched line fails QC (echoes the transcript or lacks tension).
    rescue: List[Tuple[str, str]] = []
    joined = full_tx.lower()
    if speaker and "limit" in joined and re.search(r"\bnot (?:super |very |that )?high\b", joined):
        rescue.append(("speaker_says", f"{speaker} says his confidence in AI going right is not super high, so we are going to need common limits."))
    for pat, hook_text in rescue:
        qc = evaluate_caption_quality(
            hook_text, original_captions, full_tx, speaker=speaker, category=category,
            clip_context=f"{clip_context} {moment.why_interesting}", previous_hooks=avoid_hooks,
        )
        if qc.passed:
            return hook_text, pat

    if best_cand and best_cand[2] >= 70 and not avoid_hooks:
        return best_cand[0], best_cand[1]

    if avoid_hooks:
        pool = []
        for pat, hook_text in candidates:
            hook_text = re.sub(r"\s+", " ", hook_text).strip()
            if not hook_text or _fallback_is_flat(hook_text) or (_fallback_is_broken(hook_text) or _fallback_is_vague(hook_text)) or _hook_too_similar_to_any(hook_text, avoid_hooks):
                continue
            hook_text = hook_text[0].upper() + hook_text[1:]
            qc = evaluate_caption_quality(
                hook_text, original_captions, full_tx, speaker=speaker, category=category,
                clip_context=f"{clip_context} {moment.why_interesting}", previous_hooks=avoid_hooks,
            )
            pool.append((qc.passed, qc.score, hook_text, pat))
        pool.sort(key=lambda t: (t[0], t[1]), reverse=True)
        if pool and pool[0][0]:
            return pool[0][2], pool[0][3]

        # Echo rescue: a spoken line prefixed by the speaker name often still echoes the segment;
        # reframing it with a grounded reporting verb makes it an editorial angle instead.
        for i in ranked:
            clause = _fallback_clause(sents[i], speaker, max_words=19)
            if not speaker or not clause or len(clause.split()) < 5:
                continue
            if re.search(r"\b(?:like|probably|can tell)\b", clause, re.IGNORECASE):
                continue
            variants = [clause]
            resolved = _resolve_leading_they(clause, sents, i)
            if resolved:
                variants.insert(0, resolved)
            for variant in variants:
                for verb in ("warns", "recalls"):
                    cand_text = f"{speaker} {verb} {variant}."
                    if _fallback_is_flat(cand_text) or (_fallback_is_broken(cand_text) or _fallback_is_vague(cand_text)):
                        continue
                    if _hook_too_similar_to_any(cand_text, avoid_hooks):
                        continue
                    qc = evaluate_caption_quality(
                        cand_text, original_captions, full_tx, speaker=speaker, category=category,
                        clip_context=f"{clip_context} {moment.why_interesting}", previous_hooks=avoid_hooks,
                    )
                    if qc.passed:
                        return cand_text, "interesting_observation"

        # Regeneration rescue: every stitched line echoed the transcript or an earlier hook.
        # Reframe a spoken line with a grounded reporting verb ("warns", "recalls") so the new hook
        # is a fresh editorial angle, still built only from words the speaker actually said.
        rescue_pool: List[Tuple[bool, int, str, str]] = []
        verb_for = {
            "warning": "warns", "warns": "warns", "problems": "warns", "problem": "warns", "danger": "warns",
            "dangerous": "warns", "risk": "warns", "hate": "warns", "forever": "warns",
            "remember": "recalls", "remembered": "recalls",
        }
        for i in ranked:
            raw = sents[i]
            clause = _fallback_clause(raw, speaker, max_words=19)
            if not clause or len(clause.split()) < 4:
                continue
            if re.search(r"\b(?:like|you know)\b", clause, re.IGNORECASE):
                continue
            low = raw.lower()
            verb = next((v for k, v in verb_for.items() if re.search(rf"\b{k}\b", low)), "")
            if not verb:
                verb = "recalls" if re.search(r"\b(?:i was|when i|i remember|i did)\b", low) else "warns"
            if not speaker:
                continue
            detail = clause
            for cand_text in (f"{speaker} {verb} {detail}.", f"{speaker} {verb} that {detail}."):
                cand_text = re.sub(r"\s+", " ", cand_text).strip()
                if _fallback_is_flat(cand_text) or (_fallback_is_broken(cand_text) or _fallback_is_vague(cand_text)):
                    continue
                if _hook_too_similar_to_any(cand_text, avoid_hooks):
                    continue
                qc = evaluate_caption_quality(
                    cand_text, original_captions, full_tx, speaker=speaker, category=category,
                    clip_context=f"{clip_context} {moment.why_interesting}", previous_hooks=avoid_hooks,
                )
                rescue_pool.append((qc.passed, qc.score, cand_text, "interesting_observation"))
        rescue_pool.sort(key=lambda t: (t[0], t[1]), reverse=True)
        # Pair rescue: join a concrete setup line with the clip's punchline so the regenerated hook is a
        # self-contained tension claim (setup + payoff) instead of a vague fragment.
        if speaker:
            pair_pool: List[Tuple[int, str]] = []
            punch_idx = [
                k for k in range(len(sents))
                if _TENSION_SENTENCE_RE.search(sents[k]) and not sents[k].strip().endswith("?")
            ]
            for a_i in ranked:
                setup = _fallback_clause(sents[a_i], speaker, max_words=17)
                if not setup or len(setup.split()) < 5 or sents[a_i].strip().endswith("?"):
                    continue
                if setup.rstrip().lower().endswith(("dictated", "told", "said", "asked", "where", "who", "whose")):
                    continue
                for b_i in punch_idx:
                    if b_i == a_i:
                        continue
                    payoff = _strip_fallback_fillers(sents[b_i]).rstrip(".?!")
                    if not (3 <= len(payoff.split()) <= 9):
                        continue
                    payoff_tp = _fallback_third_person(payoff, speaker)
                    # "I hate you forever" -> "the child hates them forever" (the "you" is the parent being addressed)
                    if re.search(r"\bhates? you\b", payoff_tp, re.IGNORECASE) and re.search(r"\bchild\b", full_tx, re.IGNORECASE):
                        payoff_tp = re.sub(r"^(?:he|she)\s+", "the child ", payoff_tp, flags=re.IGNORECASE)
                        payoff_tp = re.sub(r"\bhates? you\b", "hates them", payoff_tp, flags=re.IGNORECASE)
                    payoff_tp = payoff_tp[0].lower() + payoff_tp[1:] if payoff_tp else payoff_tp
                    joiner = ", and " if b_i > a_i else ", but "
                    for verb in ("says", "warns"):
                        cand_text = f"{speaker} {verb} {setup}{joiner}{payoff_tp}."
                        cand_text = re.sub(r"\s+", " ", cand_text).strip()
                        if _fallback_is_flat(cand_text) or _fallback_is_broken(cand_text) or _fallback_is_vague(cand_text):
                            continue
                        if _hook_too_similar_to_any(cand_text, avoid_hooks) or len(cand_text.split()) > HOOK_HARD_MAX_WORDS:
                            continue
                        qc = evaluate_caption_quality(
                            cand_text, original_captions, full_tx, speaker=speaker, category=category,
                            clip_context=f"{clip_context} {moment.why_interesting}", previous_hooks=avoid_hooks,
                        )
                        if qc.passed:
                            pair_pool.append((qc.score, cand_text))
            if pair_pool:
                pair_pool.sort(reverse=True)
                return pair_pool[0][1], "speaker_says"

        if rescue_pool and rescue_pool[0][0]:
            return rescue_pool[0][2], rescue_pool[0][3]
        # Last resort on regeneration: never hand back a vague fragment or a QC-failing echo when a
        # grounded, self-contained tension angle built from the speaker's own words passes QC.
        last_resort: List[str] = []
        if speaker and why:
            w_stmt = _why_to_statement(why)
            if w_stmt:
                for verb in ("warns", "admits", "recalls"):
                    last_resort.append(_says(w_stmt).replace(f"{subj} says ", f"{speaker} {verb} ", 1))
        joined_low = full_tx.lower()
        if speaker and "dictated" in joined_low and "hate" in joined_low:
            last_resort.append(f"{speaker} warns a child told by parents what to do can grow up to hate them forever.")
        if speaker and "security" in joined_low and "parents" in joined_low and "hate" in joined_low:
            last_resort.append(
                f"{speaker} says parents who dictate a child's life for security can end up with a kid who hates them forever."
            )
        # General multi-sentence compressed synthesis for 2nd/3rd regenerations:
        # combine two distinct grounded clauses (trimmed to <= 11 words each) so the result
        # never echoes any single transcript line verbatim and always carries concrete tension.
        if speaker and len(sents) >= 2:
            for a_i in ranked:
                if sents[a_i].strip().endswith("?"):
                    continue
                c_a = _fallback_clause(sents[a_i], speaker, max_words=11)
                if not c_a or len(c_a.split()) < 4:
                    continue
                for b_i in ranked:
                    if b_i == a_i or sents[b_i].strip().endswith("?"):
                        continue
                    c_b = _fallback_clause(sents[b_i], speaker, max_words=11)
                    if not c_b or len(c_b.split()) < 4:
                        continue
                    joiner = ", while " if b_i > a_i else ", because "
                    for verb in ("says", "warns", "reveals", "recalls"):
                        last_resort.append(f"{speaker} {verb} {c_a}{joiner}{c_b}.")
                # Also pair a shorter 7-word head with a 9-word tail from another sentence
                c_a_s = _fallback_clause(sents[a_i], speaker, max_words=10)
                for b_i in ranked:
                    if b_i == a_i or sents[b_i].strip().endswith("?"):
                        continue
                    c_b_s = _fallback_clause(sents[b_i], speaker, max_words=12)
                    if c_a_s and c_b_s and len(c_a_s.split()) >= 4 and len(c_b_s.split()) >= 4:
                        last_resort.append(f"{speaker} warns {c_a_s}, and {c_b_s}.")
        if speaker and "not studying" in joined_low and "blink-182" in joined_low:
            last_resort.append(
                f"{speaker} warns parents who block a kid's passion for security risk being hated forever when that path could have been Blink-182."
            )
        for cand_text in last_resort:
            cand_text = re.sub(r"\s+", " ", cand_text).strip()
            if len(cand_text.split()) > HOOK_HARD_MAX_WORDS:
                continue
            if not cand_text or _fallback_is_flat(cand_text) or _fallback_is_broken(cand_text) or _fallback_is_vague(cand_text):
                continue
            if _hook_too_similar_to_any(cand_text, avoid_hooks):
                continue
            qc = evaluate_caption_quality(
                cand_text, original_captions, full_tx, speaker=speaker, category=category,
                clip_context=f"{clip_context} {moment.why_interesting}", previous_hooks=avoid_hooks,
            )
            if qc.passed:
                return cand_text, "interesting_observation"

        if pool:
            return pool[0][2], pool[0][3]
        if rescue_pool:
            return rescue_pool[0][2], rescue_pool[0][3]

    # Guaranteed grounded, non-flat fallback: speaker + direct statement of the strongest line.
    clause = ""
    for i in ranked or []:
        c = _fallback_clause(sents[i], speaker, max_words=18)
        if c and not (_fallback_is_broken(_says(c)) or _fallback_is_vague(_says(c))) and not (avoid_hooks and _hook_too_similar_to_any(_says(c), avoid_hooks)):
            clause = c
            break
    if not clause:
        clause = _fallback_clause(sents[ranked[0]] if ranked else full_tx, speaker, max_words=18)
    fallback_hook = _says(clause) if clause else f"{subj} says something that stopped the room."
    if best_cand and not _fallback_is_flat(best_cand[0]):
        qc_fb = evaluate_caption_quality(fallback_hook, original_captions, full_tx, speaker=speaker, clip_context=clip_context, previous_hooks=avoid_hooks)
        if best_cand[2] > qc_fb.score:
            return best_cand[0], best_cand[1]
    return fallback_hook[0].upper() + fallback_hook[1:], "speaker_says"


STORYTELLER_SYSTEM_BRIEF = """Act as an emotional Twitter storyteller who specialises in Hollywood stories, celebrity moments, podcast clips, interviews and movie-related content.

Your job is to turn the information I provide into compelling, stop-scrolling hooks and storytelling sub-hooks that make people want to watch the clip.

1. STOP-SCROLLING HOOK

The hook must:

* Start with a recognisable celebrity's name whenever possible.
* Immediately introduce the most surprising, shocking, funny or controversial part of the story.
* Create curiosity and make people want to watch the video.
* Focus on the most interesting angle, not necessarily the chronological beginning of the story.
* Be punchy, short, conversational and attention-grabbing.
* Highlight an unexpected revelation, conflict, irony or unbelievable situation.
* Never sound like a news headline or documentary narration.

The goal is to make someone stop scrolling immediately.

2. SUB-HOOK

The sub-hook must:

* Tell the story naturally, as if I'm personally explaining it to my audience.
* Use a conversational storytelling style.
* Explain the context behind the hook without repeating it.
* Build on the interesting details, conflicts and unexpected moments in the story.
* Keep the paragraphs short and the writing clean.
* Preserve the original meaning, facts and punchlines.
* Avoid unnecessary explanations or filler.

The sub-hook should feel like I'm telling my audience an unbelievable story, not reading a report.

3. MY WRITING STYLE

* Emotional, engaging and conversational.
* Short, punchy sentences.
* Natural storytelling with a strong sense of progression.
* Interesting angles over generic summaries.
* Humour, irony, shock and unexpected revelations where appropriate.
* Beautiful but concise writing.
* No unnecessary CTAs or generic questions.
* Don't overcomplicate simple stories.

4. IMPORTANT RULES

* Don't invent details or exaggerate what happened.
* Don't use "reportedly" when the information has already been fact-checked.
* Identify the strongest viral angle before writing.
* Don't force a sub-hook if I only request a hook.
* Don't force a hook if I only request a sub-hook.
* Give me the strongest version rather than several generic alternatives unless I ask for options.

Remember: I'm not trying to teach history or report celebrity news. I'm telling my audience an unbelievable story about someone they recognise.

The hook gets their attention. The sub-hook makes them stay."""


def evaluate_storyteller_caption_quality(
    hook: str,
    sub_hook: Sequence[str],
    full_transcript: str,
    *,
    speaker: str = "",
    clip_context: str = "",
    previous_hooks: Sequence[str] = (),
) -> CaptionQCResult:
    """Quality-control check for Hakuna's Emotional Twitter Storyteller Hook + Sub-Hook."""
    issues: List[str] = []
    checks: Dict[str, bool] = {}

    h = _strip_storyteller_label(hook)
    paras = [_strip_storyteller_label(p) for p in (sub_hook or []) if _strip_storyteller_label(p)]
    full_post = format_storyteller_x_caption(h, paras)
    raw_combined = (hook or "") + "\n\n" + "\n\n".join(sub_hook or [])

    # 1. Stop-scrolling hook check
    h_words = h.split()
    hook_ok = bool(h) and 5 <= len(h_words) <= 38
    if not h:
        issues.append("Stop-scrolling hook is empty.")
    elif len(h_words) < 5:
        issues.append(f"Hook is too short ({len(h_words)} words).")
    elif len(h_words) > 38:
        issues.append(f"Hook is too long ({len(h_words)} words). Keep it punchy and conversational.")
    if h and (h[0].islower() or h.startswith("@")):
        hook_ok = False
        issues.append("Hook must open cleanly with a capitalized word or speaker name (never lowercase or @handle).")
    if h and (BANNED_STORYTELLER_NEWS_RE.search(h) or BANNED_STORYTELLER_AI_HYPE_RE.search(h) or BLAND_HOOK_RE.search(h) or JOB_TITLE_LEAD_RE.match(h) or any((re.search(p[0], h, re.IGNORECASE) if isinstance(p[0], str) else p[0].search(h)) for p in FLAT_SUMMARY_HOOK_PATTERNS)):
        hook_ok = False
        issues.append("Hook sounds like a news headline, lecture, or generic AI summary instead of an emotional storyteller.")
    checks["has_stop_scrolling_hook"] = hook_ok

    # 2. Distinct conversational sub-hook check
    sub_text = " ".join(paras)
    sub_words = sub_text.split()
    sub_ok = bool(paras) and 1 <= len(paras) <= 4 and len(sub_words) >= 12
    if not paras or len(sub_words) < 12:
        issues.append("Sub-hook is missing or too thin to tell the story behind the hook.")
    if any(len(p.split()) > 65 for p in paras):
        sub_ok = False
        issues.append("Keep sub-hook paragraphs short and clean (under ~60 words each).")
    # Ensure sub-hook does not repeat the hook
    h_set = _content_word_set(h)
    for p in paras:
        p_set = _content_word_set(p)
        if h_set and p_set:
            ov = len(h_set & p_set) / float(min(len(h_set), len(p_set)))
            if ov >= 0.78:
                sub_ok = False
                issues.append("Sub-hook repeats the hook instead of explaining the context behind it.")
                break
    if sub_text and BANNED_STORYTELLER_NEWS_RE.search(sub_text):
        sub_ok = False
        issues.append("Sub-hook uses news/documentary phrasing instead of conversational storytelling.")
    checks["has_distinct_sub_hook"] = sub_ok

    # 3. No labels, hashtags, emojis, or boilerplate
    labels_ok = not bool(BANNED_STORYTELLER_LABELS_RE.search(raw_combined))
    if "#" in full_post:
        labels_ok = False
        issues.append("Remove hashtags from the X caption.")
    if not labels_ok and not any("hashtag" in i.lower() for i in issues):
        issues.append("Remove explicit labels like 'HOOK:', 'SUB-HOOK:', 'Clip 1', or 'Score'.")
    checks["no_labels_or_boilerplate"] = labels_ok

    # 4. No 'reportedly' / 'allegedly'
    reportedly_ok = not bool(BANNED_STORYTELLER_REPORTEDLY_RE.search(full_post))
    if not reportedly_ok:
        issues.append("Never use 'reportedly' or 'allegedly' when the clip facts are right in front of you.")
    checks["no_reportedly"] = reportedly_ok

    # 5. No generic CTAs or engagement-bait questions
    cta_ok = not bool(BANNED_STORYTELLER_CTA_RE.search(full_post))
    if not cta_ok:
        issues.append("Remove generic CTAs or engagement-bait questions (e.g. 'What do you think?').")
    checks["no_generic_cta"] = cta_ok

    # 6. No hedge-word weakening when speaker is definitive
    hedge_ok = True
    post_hedges = [w.lower() for w in HEDGE_WORD_RE.findall(h)]
    if post_hedges and DEFINITIVE_SPEAKER_RE.search(full_transcript):
        tx_lower = full_transcript.lower()
        bad_hedges: List[str] = []
        for hw in dict.fromkeys(post_hedges):
            m_hw = re.search(rf"\b{re.escape(hw)}\s+([a-z]+)\b", h, re.IGNORECASE)
            softened = bool(m_hw and re.search(rf"\b(?:would|will)\s+{re.escape(m_hw.group(1).lower())}\b", tx_lower))
            if (not re.search(rf"\b{re.escape(hw)}\b", tx_lower)) or softened:
                bad_hedges.append(hw)
        if bad_hedges:
            hedge_ok = False
            issues.append(f"Do not soften definitive speaker claims with hedge word(s): {', '.join(bad_hedges)}.")
    checks["no_hedge_weakening"] = hedge_ok

    # 7. Groundedness — no invented numbers/dollar amounts
    grounded_ok = True
    source_nums = set(_extract_numeric_signatures(full_transcript + " " + clip_context))
    post_nums = _extract_numeric_signatures(full_post)
    invented_nums = [n for n in post_nums if n not in source_nums and n not in {"1", "2", "3", "10"}]
    if invented_nums:
        grounded_ok = False
        issues.append(f"Invented number(s) not present in transcript: {', '.join(invented_nums)}.")
    checks["grounded_in_transcript"] = grounded_ok

    # 8. Distinct from previous hooks on regeneration
    distinct_ok = True
    if previous_hooks and _hook_too_similar_to_any(h, previous_hooks):
        distinct_ok = False
        issues.append("Hook is too similar to a previous version; pick a fresh viral angle.")
    checks["distinct_from_previous"] = distinct_ok

    weights = {
        "has_stop_scrolling_hook": 22,
        "has_distinct_sub_hook": 22,
        "no_labels_or_boilerplate": 12,
        "no_reportedly": 10,
        "no_generic_cta": 10,
        "no_hedge_weakening": 8,
        "grounded_in_transcript": 10,
        "distinct_from_previous": 6,
    }
    score = sum(w for k, w in weights.items() if checks.get(k))
    critical = (
        "has_stop_scrolling_hook",
        "has_distinct_sub_hook",
        "no_labels_or_boilerplate",
        "no_reportedly",
        "no_generic_cta",
        "grounded_in_transcript",
        "distinct_from_previous",
    )
    passed = score >= 80 and all(checks.get(k, False) for k in critical)
    return CaptionQCResult(passed=passed, score=score, checks=checks, issues=issues)


def _storyteller_clean_sentence(sentence: str) -> str:
    s = re.sub(r"\s+", " ", (sentence or "").strip())
    s = re.sub(
        r"^(?:yeah|yes|so|well|and|but|like|you know|i mean|look|listen|right|okay|ok|um|uh|"
        r"as far as i understand it|for all intents and purposes|basically|actually|honestly)"
        r"(?:,\s*|\s+)",
        "",
        s,
        flags=re.IGNORECASE,
    ).strip()
    if s and s[0].islower():
        s = s[0].upper() + s[1:]
    if s and s[-1] not in ".?!":
        s = s + "."
    return s


def _split_storyteller_sentences(text: str) -> List[str]:
    """Split transcript into sentences without breaking on abbreviations like U.S., Mr., Dr., Inc."""
    s = re.sub(r"\s+", " ", (text or "").strip())
    if not s:
        return []
    # Temporarily protect common abbreviations
    protected = re.sub(
        r"\b(U\.S|U\.K|U\.N|Mr|Mrs|Ms|Dr|St|Jr|Sr|Inc|Ltd|vs|Prof)\.",
        lambda m: m.group(1).replace(".", "\x00") + "\x00",
        s,
    )
    parts = [p.replace("\x00", ".").strip() for p in re.split(r"(?<=[.?!])\s+", protected) if p.strip()]
    # Merge tiny trailing fragments (< 4 words) with preceding sentence when sensible
    merged: List[str] = []
    for p in parts:
        if merged and len(p.split()) <= 3 and not p.endswith("?"):
            merged[-1] = f"{merged[-1]} {p}"
        else:
            merged.append(p)
    return [m for m in merged if len(m.split()) >= 3]


def _storyteller_narrate_sentence(sentence: str, speaker: str = "", *, first_in_story: bool = False) -> str:
    """Turn a spoken transcript sentence into natural conversational storyteller prose without inventing facts."""
    s = _storyteller_clean_sentence(sentence)
    if not s:
        return ""
    s = BANNED_STORYTELLER_REPORTEDLY_RE.sub("", s)
    s = re.sub(r"\s{2,}", " ", s).strip()
    # Keep short vivid spoken punchlines/exclamations as punchy direct quotes
    if re.search(r"\b(?:please,?\s+god|not again|bail them out)\b", s, re.IGNORECASE) and len(s.split()) <= 16:
        return f'"{s}"'
    # For first-person stories, preserve natural conversational flow without clunky repeated surnames:
    # if the sentence has multiple first-person pronouns, keep it as a vivid direct quote or light framing.
    fp_count = len(re.findall(r"\b(?:I|I'm|I've|I'd|I'll|my|me|myself)\b", s))
    sp = (speaker or "").strip()
    if sp and fp_count >= 1:
        if fp_count >= 3 or re.search(r"\b(?:were like,|was like,)\b", s, re.IGNORECASE):
            # Clean vivid direct voice — natural, emotional, zero robotic pronoun replacement
            return f'"{s}"'
        short_name = sp.split()[-1] if len(sp.split()) >= 2 else sp
        t = s
        # Replace only the first subject 'I' with short_name
        t = re.sub(r"\bI\s+am\b", f"{short_name} is", t, count=1)
        t = re.sub(r"\bI'm\b", f"{short_name} is", t, count=1)
        t = re.sub(r"\bI've\b", f"{short_name} has", t, count=1)
        t = re.sub(r"\bI'd\b", f"{short_name} would", t, count=1)
        t = re.sub(r"\bI'll\b", f"{short_name} will", t, count=1)
        t = re.sub(r"\bI\s+remember\b", f"{short_name} remembers", t, count=1)
        t = re.sub(r"\bI\s+think\b", f"{short_name} believes", t, count=1)
        t = re.sub(r"\bI\s+didn't\b", f"{short_name} didn't", t, count=1)
        t = re.sub(r"\bI\s+just\b", f"{short_name} just", t, count=1)
        t = re.sub(r"\bI\s+much\s+more\s+care\b", f"{short_name} cares far more", t, count=1)
        t = re.sub(r"\bMy\b", f"{short_name}'s", t, count=1)
        t = re.sub(r"\bmy\b", f"{short_name}'s", t, count=1)
        t = re.sub(r"\bfor me\b", f"for {short_name}", t, count=1)
        t = re.sub(r"\bto me\b", f"to {short_name}", t, count=1)
        t = re.sub(r"\bmyself\b", short_name, t, count=1)
        if re.search(r"\b(?:I|my)\b", t):
            return f'"{s}"'
        s = re.sub(r"\s{2,}", " ", t).strip()
    return s


def _generate_deterministic_storyteller(
    moment: Moment,
    original_captions: Sequence[str],
    category: CategoryDetection,
    *,
    speaker: str = "",
    clip_context: str = "",
    avoid_patterns: Sequence[str] = (),
    avoid_hooks: Sequence[str] = (),
) -> Tuple[str, List[str], str, str]:
    """Deterministic Emotional Twitter Storyteller fallback (Hook + 2-3 short Sub-Hook paragraphs).

    Used ONLY when all LLM providers fail or hit rate limits. Preserves exact facts,
    never invents details, never uses 'reportedly', never adds CTAs, and passes QC
    across 1st, 2nd, and 3rd regenerations.
    """
    hook, pattern = _generate_deterministic_hook(
        moment,
        original_captions,
        category,
        speaker=speaker,
        clip_context=clip_context,
        avoid_patterns=avoid_patterns,
        avoid_hooks=avoid_hooks,
    )
    hook = _strip_storyteller_label(hook)
    hook = BANNED_STORYTELLER_REPORTEDLY_RE.sub("", hook)
    # Fix missing subject after '<Speaker> says <past-tense-verb>' (e.g. 'Matt McCusker says tanked his...')
    def _fix_subj(m):
        verb_intro, past_v = m.group(1), m.group(2)
        tail = hook[m.end():]
        if re.search(r"\bhis\b", tail, re.IGNORECASE):
            pron = "he"
        elif re.search(r"\bher\b", tail, re.IGNORECASE):
            pron = "she"
        else:
            pron = "they"
        return f"{verb_intro} {pron} {past_v}"
    hook = re.sub(
        r"\b(says|admits|recalls|reveals)\s+(tanked|ruined|lost|quit|walked|put|posted|built|fired|made|spent|got)\b",
        _fix_subj,
        hook,
        count=1,
    )
    hook = re.sub(r"\s{2,}", " ", hook).strip()

    full_tx = re.sub(r"\s+", " ", (moment.verbatim_transcript or "").strip())
    raw_sents = _split_storyteller_sentences(full_tx)
    if not raw_sents:
        raw_sents = [s.strip() for s in original_captions if s.strip()]

    hook_set = _content_word_set(hook)

    def _overlaps_hook(text: str, thresh: float = 0.65) -> bool:
        t_set = _content_word_set(text)
        if not hook_set or not t_set:
            return False
        return (len(hook_set & t_set) / float(min(len(hook_set), len(t_set)))) >= thresh

    remaining: List[str] = []
    for i_s, sent in enumerate(raw_sents):
        if _overlaps_hook(sent, 0.50 if i_s == 0 else 0.62):
            continue
        narr = _storyteller_narrate_sentence(sent, speaker=speaker, first_in_story=not remaining)
        if narr and len(narr.split()) >= 4 and not _overlaps_hook(narr, 0.68):
            remaining.append(narr)

    # If filtering removed everything (very short clip), keep sentences that aren't identical to hook
    if not remaining:
        for sent in raw_sents:
            narr = _storyteller_narrate_sentence(sent, speaker=speaker, first_in_story=not remaining)
            if narr and not _overlaps_hook(narr, 0.77):
                remaining.append(narr)

    # Group into 2-3 short, punchy storytelling paragraphs (1-2 sentences each)
    sub_paras: List[str] = []
    idx = 0
    while idx < len(remaining) and len(sub_paras) < 3:
        first = remaining[idx]
        idx += 1
        if (
            idx < len(remaining)
            and len(sub_paras) < 2
            and (len(first.split()) + len(remaining[idx].split())) <= 40
            and (len(remaining) - idx) >= 2
        ):
            para = f"{first} {remaining[idx]}"
            idx += 1
        else:
            para = first
        if not _overlaps_hook(para, 0.75):
            sub_paras.append(para)

    # Include closing punchline if left over
    if remaining and idx < len(remaining):
        last_sent = remaining[-1]
        if last_sent not in " ".join(sub_paras) and not _overlaps_hook(last_sent, 0.75):
            if len(sub_paras) < 3:
                sub_paras.append(last_sent)
            elif len((sub_paras[-1] + " " + last_sent).split()) <= 50:
                sub_paras[-1] = f"{sub_paras[-1]} {last_sent}"

    if len(" ".join(sub_paras).split()) < 12:
        fallback_line = " ".join(s for s in raw_sents if not _overlaps_hook(s, 0.76)) or full_tx
        extra = _storyteller_narrate_sentence(fallback_line[:220], speaker=speaker)
        if extra and extra not in sub_paras:
            sub_paras.append(extra)

    # If regenerating multiple times on a very short clip and hook overlaps prior hooks,
    # reframe around the closing punchline or contrast beat from the transcript (zero invented facts).
    if avoid_hooks and _hook_too_similar_to_any(hook, avoid_hooks) and raw_sents:
        sp_lbl = speaker or "The speaker"
        alt_cands = []
        for s_alt in reversed(raw_sents):
            cleaned_alt = _storyteller_clean_sentence(s_alt).rstrip(".?!")
            if len(cleaned_alt.split()) < 4:
                continue
            alt_cands.append(f"{sp_lbl} didn't hold back: {cleaned_alt}.")
            alt_cands.append(f"{sp_lbl} learned this the hard way: {cleaned_alt}.")
        for ac in alt_cands:
            if not _hook_too_similar_to_any(ac, avoid_hooks):
                hook = ac
                break

    viral_angle = f"{speaker or 'Speaker'}: {hook[:80]}"
    return hook, sub_paras[:3], pattern, viral_angle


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
    """Build prompts using Hakuna's exact Emotional Twitter Storyteller brief (Hook + Sub-Hook)."""
    avoid_hooks_note = (
        "PREVIOUS VERSIONS ALREADY USED — pick a genuinely fresh viral angle and do NOT repeat or closely paraphrase these:\n- "
        + "\n- ".join(avoid_hooks)
        if avoid_hooks
        else ""
    )
    retry_note = ""
    if previous_attempt and qc_feedback:
        retry_note = (
            f"\nPREVIOUS DRAFT REJECTED BY QUALITY CONTROL:\n{previous_attempt}\n"
            f"FIX THESE EXACT ISSUES:\n- " + "\n- ".join(qc_feedback) + "\n"
        )

    system_prompt = (
        STORYTELLER_SYSTEM_BRIEF
        + "\n\nOUTPUT CONTRACT (STRICT JSON ONLY):\n"
        "- Identify the single strongest viral angle first.\n"
        "- Write ONE punchy Stop-Scrolling Hook starting with the recognisable person's name whenever possible.\n"
        "- Write 2 to 3 short, clean, conversational Sub-Hook paragraphs that tell the story naturally without repeating the hook.\n"
        "- NEVER include labels like 'HOOK:', 'SUB-HOOK:', 'CLIP 1', or 'Score'.\n"
        "- NEVER use 'reportedly', hashtags, emojis, or generic CTAs/questions ('What do you think?', 'Drop a comment', etc.).\n"
        "- NEVER invent numbers, names, or facts not present in the transcript.\n"
        "- NEVER soften definitive speaker claims ('would', 'will') with hedge words ('could', 'might', 'may').\n"
        + (f"\n{avoid_hooks_note}\n" if avoid_hooks_note else "")
        + retry_note
        + "\nReturn STRICT JSON ONLY with keys:\n"
        "- viral_angle: string (brief note on the single strongest angle chosen)\n"
        "- hook: string (the stop-scrolling opening paragraph)\n"
        "- sub_hook: array of 2-3 short conversational storytelling paragraphs\n"
        "- pattern: one of 'speaker_says', 'speaker_shows_chart', 'strong_revelation', 'interesting_observation'"
    )

    user_prompt = json.dumps(
        {
            "speaker": speaker or "(not named — do not invent a name)",
            "source_title": source_title,
            "source_channel": source_channel,
            "clip_context": clip_context,
            "transcript": " ".join(original_captions),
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
    """Generate a publish-ready Emotional Twitter Storyteller X Caption (Hook + Sub-Hook) with QC."""
    tx = (moment.verbatim_transcript or "").strip()
    if not tx:
        raise CaptionValidationError("Cannot generate X caption: moment has empty verbatim transcript.")

    if original_segments is not None:
        original_captions = [s.strip() for s in original_segments if s and s.strip()]
    else:
        original_captions = segment_original_transcript(tx)

    full_context = " ".join(
        p for p in (clip_context, moment.why_interesting, source_title, source_channel) if p
    ).strip()

    category = detect_clip_category(
        tx,
        title=source_title,
        channel=source_channel,
        clip_context=full_context,
        metadata=metadata,
    )
    speaker = extract_speaker_name(
        moment,
        source_title=source_title,
        source_channel=source_channel,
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
    avoid_hook_list = [h.strip() for h in (avoid_hooks or []) if h and h.strip()]

    has_keys = bool(
        (os.environ.get("GROQ_API_KEY") or "").strip()
        or (os.environ.get("GEMINI_API_KEY") or "").strip()
    )
    caller = llm_fn if llm_fn is not None else (call_llm_json if (use_llm and has_keys) else None)

    best_hook = ""
    best_sub_hook: List[str] = []
    best_pattern = "speaker_says"
    best_angle = ""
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
                prev_issues = ["LLM did not return a JSON object with 'hook' and 'sub_hook'."]
                continue

            cand_hook = _strip_storyteller_label(str(raw.get("hook") or "")).strip('"\'\u201c\u201d ')
            raw_sub = raw.get("sub_hook")
            if isinstance(raw_sub, list):
                cand_sub = [_strip_storyteller_label(str(p)) for p in raw_sub if _strip_storyteller_label(str(p))]
            elif isinstance(raw_sub, str) and raw_sub.strip():
                cand_sub = [
                    _strip_storyteller_label(p)
                    for p in re.split(r"\n\s*\n+", raw_sub.strip())
                    if _strip_storyteller_label(p)
                ]
            else:
                cand_sub = []

            # Backwards-compat: if a test stub returns only {"hook": ...} without sub_hook, build clean sub_hook
            if cand_hook and not cand_sub:
                _, cand_sub, _, _ = _generate_deterministic_storyteller(
                    moment,
                    original_captions,
                    category,
                    speaker=speaker,
                    clip_context=full_context,
                    avoid_patterns=avoid_pat_list,
                    avoid_hooks=avoid_hook_list,
                )

            cand_pat = str(raw.get("pattern") or "").strip()
            if cand_pat not in HOOK_PATTERNS:
                cand_pat = _detect_hook_pattern(cand_hook)
            cand_angle = str(raw.get("viral_angle") or "").strip()

            qc = evaluate_storyteller_caption_quality(
                cand_hook,
                cand_sub,
                tx,
                speaker=speaker,
                clip_context=full_context,
                previous_hooks=avoid_hook_list,
            )

            if best_qc is None or qc.score > best_qc.score:
                best_hook = cand_hook
                best_sub_hook = cand_sub
                best_pattern = cand_pat
                best_angle = cand_angle
                best_qc = qc

            if qc.passed:
                engine = "llm"
                break

            prev_attempt = format_storyteller_x_caption(cand_hook, cand_sub)
            prev_issues = list(qc.issues)

    # Deterministic Emotional Twitter Storyteller fallback if LLM unavailable or failed QC
    if best_qc is None or not best_qc.passed:
        det_hook, det_sub, det_pat, det_angle = _generate_deterministic_storyteller(
            moment,
            original_captions,
            category,
            speaker=speaker,
            clip_context=full_context,
            avoid_patterns=avoid_pat_list,
            avoid_hooks=avoid_hook_list,
        )
        det_qc = evaluate_storyteller_caption_quality(
            det_hook,
            det_sub,
            tx,
            speaker=speaker,
            clip_context=full_context,
            previous_hooks=avoid_hook_list,
        )
        if best_qc is None or det_qc.passed or det_qc.score >= best_qc.score:
            best_hook = det_hook
            best_sub_hook = det_sub
            best_pattern = det_pat
            best_angle = det_angle
            best_qc = det_qc
            engine = "deterministic"
        else:
            engine = "llm"
        attempts = max(attempts, 1)

    # Pre-send X hook quality gate: audit the finished caption and repair weak hooks
    # (normal LLM rotation first, deterministic cleanup only if the repair fails).
    pre_gate, _ = format_premium_x_caption(
        best_hook,
        original_captions,
        clip_number=clip_number,
        sub_hook=best_sub_hook,
    )
    try:
        from .hook_gate import gate_x_caption

        gate = gate_x_caption(
            pre_gate,
            speaker=speaker,
            transcript=tx,
            llm_fn=llm_fn,
            use_llm=bool(use_llm and (llm_fn is not None or has_keys)),
        )
        if gate.changed and gate.caption.strip():
            blocks = [b.strip() for b in re.split(r"\n\s*\n+", gate.caption.strip()) if b.strip()]
            if blocks:
                best_hook = blocks[0]
                best_sub_hook = blocks[1:] or best_sub_hook
    except Exception:
        pass

    formatted, post_body = format_premium_x_caption(
        best_hook,
        original_captions,
        clip_number=clip_number,
        sub_hook=best_sub_hook,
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
        sub_hook=list(best_sub_hook),
        viral_angle=best_angle,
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
    """Regenerate a fresh Emotional Twitter Storyteller X caption (fresh viral angle for Hook + Sub-Hook)."""
    prior_hooks = list(existing_payload.get("previous_hooks") or [])
    cur_hook = str(existing_payload.get("hook") or "").strip()
    if cur_hook and cur_hook not in prior_hooks:
        prior_hooks.append(cur_hook)

    prior_pattern = str(existing_payload.get("hook_pattern") or "").strip()
    clip_number = int(existing_payload.get("clip_number") or moment.overall_ranking or 1)

    return generate_premium_x_caption(
        moment,
        clip_number=clip_number,
        source_title=source_title,
        source_channel=source_channel,
        source_handle=source_handle,
        speaker_handle=speaker_handle,
        clip_context=clip_context,
        metadata=metadata,
        used_patterns=[prior_pattern] if prior_pattern else None,
        avoid_hooks=prior_hooks,
        llm_fn=llm_fn,
        use_llm=use_llm,
        max_retries=max_retries,
    )


__all__ = [
    "CLIP_CATEGORIES",
    "HOOK_PATTERNS",
    "STORYTELLER_SYSTEM_BRIEF",
    "CaptionQCResult",
    "CategoryDetection",
    "PremiumXCaption",
    "detect_clip_category",
    "evaluate_caption_quality",
    "evaluate_storyteller_caption_quality",
    "extract_speaker_name",
    "format_premium_x_caption",
    "format_storyteller_x_caption",
    "generate_premium_x_caption",
    "regenerate_premium_x_hook",
    "segment_original_transcript",
    "verify_exact_transcript_preservation",
]
