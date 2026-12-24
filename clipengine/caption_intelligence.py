"""X Caption Intelligence Engine (Parts 4, 5 & 6).

Combines:
- Part 4: Human clipper editorial judgment, varied opening hook structures,
  strictly verbatim transcript selection, verified-only attribution (ft. @Speaker @Podcast),
  and 13 enforced writing principles.
- Part 5: Automatic niche detection across 5 domains (Crypto/Web3, AI/Technology,
  Business/Entrepreneurship, Finance, Podcasts/Interviews) with niche-specific framing.
- Part 6: Single-call 6-variant CaptionPack generation (Best X, Alternative X,
  Short X, TikTok, 3s Video Hook, Clip Title) + explicit best-version recommendation
  and strict non-duplication enforcement.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from clipengine.llm import call_llm_json

from .caption_rules import (
    EMOJI_RE,
    HASHTAG_RE,
    QUOTE_RE,
    CaptionValidationError,
    clean_speaker_name,
    contains_unsafe_language,
    extract_quoted_strings,
    find_banned_cliches,
    find_spam_fluff,
    normalize_for_verbatim_match,
    select_punchline_excerpts,
    strip_emojis_and_hashtags,
    verify_verbatim_quotes,
)
from .moments import Moment


# ---------------------------------------------------------------------------
# PART 5: Niche-Specific Caption Intelligence
# ---------------------------------------------------------------------------

NICHE_PROFILES: Dict[str, Dict[str, Any]] = {
    "crypto_web3": {
        "label": "Crypto / Web3",
        "focus": [
            "market insights",
            "trading psychology",
            "blockchain developments",
            "founder opinions",
            "industry controversies",
            "token economics",
            "interesting market observations",
        ],
        "editorial_guidance": (
            "Highlight sharp market insights, trading psychology, on-chain or blockchain mechanics, "
            "founder takes, token economics, or industry controversies with concrete stakes."
        ),
        "keywords": {
            "bitcoin": 3.0, "btc": 3.0, "ethereum": 3.0, "eth": 2.5, "solana": 3.0,
            "crypto": 3.0, "cryptocurrency": 3.0, "web3": 3.0, "onchain": 3.0, "on-chain": 3.0,
            "blockchain": 3.0, "defi": 3.0, "tokenomics": 3.0, "token": 2.0, "tokens": 2.0,
            "memecoin": 3.0, "memecoins": 3.0, "meme coin": 3.0, "altcoin": 3.0, "altcoins": 3.0,
            "airdrop": 2.5, "liquidation": 2.5, "liquidated": 2.5, "perps": 2.5, "perpetuals": 2.5,
            "binance": 2.5, "coinbase": 2.5, "hyperliquid": 3.0, "polymarket": 2.5,
            "stablecoin": 3.0, "stablecoins": 3.0, "smart contract": 3.0, "wallet": 1.8,
            "halving": 2.5, "satoshi": 2.5, "vitalik": 2.5, "nft": 2.5, "dao": 2.0,
            "protocol": 1.8, "validator": 2.5, "staking": 2.0, "dex": 2.5, "cex": 2.5,
            "orderbook": 2.0, "rug pull": 3.0, "layer 2": 2.5, "rollup": 2.5,
        },
    },
    "ai_tech": {
        "label": "AI / Technology",
        "focus": [
            "breakthroughs",
            "industry predictions",
            "AI capabilities",
            "technological disruption",
            "business implications",
            "surprising developments",
        ],
        "editorial_guidance": (
            "Spotlight concrete breakthroughs, AI capability shifts, industry predictions, "
            "technological disruption, and real business implications without sci-fi hype."
        ),
        "keywords": {
            "artificial intelligence": 3.5, "ai": 2.5, "llm": 3.0, "llms": 3.0,
            "openai": 3.0, "anthropic": 3.0, "claude": 2.5, "chatgpt": 3.0, "gpt": 2.5,
            "deepseek": 3.0, "grok": 2.5, "gemini": 2.0, "nvidia": 3.0, "gpu": 2.5, "gpus": 2.5,
            "semiconductor": 2.5, "chip": 1.8, "chips": 2.0, "agi": 3.0, "robotics": 3.0,
            "autonomous": 2.0, "neural network": 3.0, "machine learning": 3.0,
            "foundation model": 3.0, "inference": 2.5, "compute": 2.2, "training data": 2.5,
            "ai agent": 3.0, "ai agents": 3.0, "agents": 1.8, "automation": 2.0,
            "software": 1.8, "developer": 1.8, "developers": 1.8, "coding": 2.0,
            "silicon valley": 2.0, "saas": 2.0, "algorithm": 2.0, "transformer": 2.5,
            "open source": 2.0, "technology": 1.5, "tech": 1.3, "data center": 2.5,
        },
    },
    "business_entrepreneurship": {
        "label": "Business / Entrepreneurship",
        "focus": [
            "wealth creation",
            "business models",
            "decision-making",
            "business failures",
            "contrarian opinions",
            "entrepreneurship lessons",
        ],
        "editorial_guidance": (
            "Center on business models, operating decisions, painful failures, contrarian "
            "founder lessons, distribution, and how real companies scale or break."
        ),
        "keywords": {
            "founder": 2.5, "founders": 2.5, "startup": 2.8, "startups": 2.8, "ceo": 2.2,
            "bootstrap": 2.5, "bootstrapped": 2.5, "revenue": 2.2, "arr": 2.5, "mrr": 2.5,
            "profit margin": 2.8, "margins": 2.2, "business model": 3.0, "business": 1.8,
            "customer acquisition": 2.8, "customers": 1.8, "distribution": 2.2, "pricing": 2.2,
            "churn": 2.5, "hiring": 2.0, "firing": 2.0, "scaling": 2.2, "acquisition": 2.2,
            "venture capital": 2.5, "equity": 1.8, "company": 1.5, "companies": 1.5,
            "moat": 2.5, "entrepreneur": 3.0, "entrepreneurship": 3.0, "entrepreneurs": 3.0,
            "bankrupt": 2.5, "bankruptcy": 2.5, "sales": 1.8, "marketing": 1.8,
            "product market fit": 3.0, "agency": 1.8, "ecommerce": 2.5, "e-commerce": 2.5,
            "franchise": 2.2, "supply chain": 2.2, "competitors": 1.8, "brand": 1.6,
        },
    },
    "finance": {
        "label": "Finance",
        "focus": [
            "investing principles",
            "financial psychology",
            "wealth creation",
            "economic developments",
            "personal finance",
            "market behaviour",
        ],
        "editorial_guidance": (
            "Focus on investing principles, financial psychology, market behaviour, risk management, "
            "macro/economic forces, and clear money stakes."
        ),
        "keywords": {
            "investing": 3.0, "invest": 2.2, "investor": 2.5, "investors": 2.5,
            "stock market": 3.0, "stocks": 2.5, "equities": 2.5, "s&p 500": 3.0, "nasdaq": 2.5,
            "bond": 2.2, "bonds": 2.5, "yield": 2.0, "treasury": 2.5, "treasuries": 2.5,
            "interest rate": 2.8, "interest rates": 2.8, "federal reserve": 3.0, "fed": 2.0,
            "inflation": 2.8, "recession": 2.8, "macro": 2.2, "macroeconomic": 2.8,
            "portfolio": 2.8, "compounding": 2.8, "compound interest": 3.0, "dividend": 2.5,
            "index fund": 3.0, "etf": 2.5, "hedge fund": 2.8, "wall street": 2.5,
            "valuation": 2.5, "balance sheet": 2.8, "cash flow": 2.5, "net worth": 2.5,
            "retirement": 2.5, "taxes": 2.2, "tax": 1.8, "wealth": 2.2, "rich": 1.5,
            "market bias": 3.0, "bias": 1.6, "trading": 2.5, "trader": 2.5, "traders": 2.5,
            "forex": 3.0, "futures": 2.5, "risk management": 2.8, "drawdown": 2.5,
            "stop loss": 2.8, "personal finance": 3.0, "debt": 2.2, "credit": 1.8,
            "real estate": 2.5, "mortgage": 2.5, "savings": 2.2, "economy": 2.2,
            "price action": 2.8, "liquidity": 2.2, "position sizing": 2.8,
        },
    },
    "podcasts_interviews": {
        "label": "Podcasts / Interviews",
        "focus": [
            "interesting exchanges",
            "disagreements",
            "personal stories",
            "unexpected revelations",
            "strong opinions",
            "memorable explanations",
        ],
        "editorial_guidance": (
            "Capture the human tension, candid personal stories, sharp disagreements, "
            "unexpected revelations, and memorable exchanges cleanly without sensationalizing."
        ),
        "keywords": {
            "interview": 2.0, "podcast": 1.8, "personal story": 2.5, "childhood": 2.5,
            "marriage": 2.8, "divorce": 2.8, "memoir": 2.5, "confession": 2.5,
            "disagreement": 2.5, "debate": 2.2, "argument": 2.2, "relationship": 2.5,
            "relationships": 2.5, "life lesson": 2.5, "grew up": 2.2, "family": 2.0,
            "friendship": 2.2, "regret": 2.2, "mental health": 2.5, "therapy": 2.5,
            "celebrity": 2.2, "hollywood": 2.2, "actor": 2.0, "musician": 2.0,
            "career": 1.5, "fame": 2.2, "ego": 1.8, "happiness": 2.0,
        },
    },
}


@dataclass
class NicheDetection:
    niche: str
    label: str
    focus_points: List[str] = field(default_factory=list)
    editorial_guidance: str = ""
    confidence: float = 0.5
    matched_signals: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "niche": self.niche,
            "label": self.label,
            "focus_points": list(self.focus_points),
            "editorial_guidance": self.editorial_guidance,
            "confidence": round(self.confidence, 3),
            "matched_signals": list(self.matched_signals),
        }


def get_niche_profile(niche: str) -> Dict[str, Any]:
    return NICHE_PROFILES.get(niche, NICHE_PROFILES["podcasts_interviews"])


def _score_niche_text(text: str, keywords: Dict[str, float], weight: float) -> Tuple[float, List[str]]:
    if not text:
        return 0.0, []
    low = text.lower()
    score = 0.0
    hits: List[str] = []
    for kw, kw_weight in keywords.items():
        pat = r"\b" + re.escape(kw) + r"\b"
        if re.search(pat, low):
            score += kw_weight * weight
            hits.append(kw)
    return score, hits


def detect_niche(
    transcript: str,
    title: str = "",
    channel: str = "",
    metadata: Optional[Dict[str, Any]] = None,
) -> NicheDetection:
    """Automatically identify the clip's primary niche across the 5 supported domains."""
    meta = metadata or {}
    extra_text = " ".join(
        str(meta.get(k) or "")
        for k in ("why_interesting", "opening_sentence", "description", "tags", "topic")
    )

    scores: Dict[str, float] = {}
    matched: Dict[str, List[str]] = {}
    for niche_key, profile in NICHE_PROFILES.items():
        kws = profile["keywords"]
        s1, h1 = _score_niche_text(transcript, kws, 1.5)
        s2, h2 = _score_niche_text(title, kws, 1.2)
        s3, h3 = _score_niche_text(channel, kws, 1.1)
        s4, h4 = _score_niche_text(extra_text, kws, 1.0)
        scores[niche_key] = s1 + s2 + s3 + s4
        matched[niche_key] = list(dict.fromkeys(h1 + h2 + h3 + h4))

    # Domain niches take priority over generic podcasts_interviews whenever they have a real signal
    domain_keys = ("crypto_web3", "ai_tech", "business_entrepreneurship", "finance")
    best_domain = max(domain_keys, key=lambda k: scores[k])
    best_domain_score = scores[best_domain]
    pod_score = scores["podcasts_interviews"]

    if best_domain_score >= 2.5 and best_domain_score >= pod_score * 0.85:
        chosen = best_domain
    elif pod_score > 0:
        chosen = "podcasts_interviews"
    elif best_domain_score > 0:
        chosen = best_domain
    else:
        chosen = "podcasts_interviews"

    total = sum(scores.values())
    top_score = scores[chosen]
    confidence = min(0.98, max(0.35, (top_score / total) if total > 0 else 0.4))
    profile = NICHE_PROFILES[chosen]
    return NicheDetection(
        niche=chosen,
        label=profile["label"],
        focus_points=list(profile["focus"]),
        editorial_guidance=profile["editorial_guidance"],
        confidence=confidence,
        matched_signals=matched[chosen][:8],
    )


# ---------------------------------------------------------------------------
# PART 4: Opening Hook Patterns, Verified Attribution & 13 Editorial Principles
# ---------------------------------------------------------------------------

HOOK_PATTERNS: Tuple[str, ...] = (
    "says_claim",
    "explains_why",
    "reveals_misconception",
    "breaks_down_how",
    "admits_confession",
    "warns_cost",
    "direct_contrast",
)

HOOK_PATTERN_DESCRIPTIONS: Dict[str, str] = {
    "says_claim": "[Speaker] says [controversial or surprising claim].",
    "explains_why": "[Speaker] explains why [interesting observation or unexpected outcome].",
    "reveals_misconception": "[Speaker] reveals what most people misunderstand about [topic].",
    "breaks_down_how": "[Speaker] breaks down how [specific event or mechanism] happened.",
    "admits_confession": "[Speaker] admits [candid confession or counterintuitive truth].",
    "warns_cost": "[Speaker] warns why [common mistake or hidden risk] catches people off guard.",
    "direct_contrast": "Most people assume [common belief]. [Speaker] argues [contrarian reality].",
}

_HOOK_CLASSIFIERS: List[Tuple[str, re.Pattern]] = [
    ("reveals_misconception", re.compile(r"\b(?:reveals? what most people|misunderstand|gets? wrong about)\b", re.IGNORECASE)),
    ("breaks_down_how", re.compile(r"\b(?:breaks? down how|traces? how|recounts? how)\b", re.IGNORECASE)),
    ("explains_why", re.compile(r"\b(?:explains? why|points? out why|shows? why)\b", re.IGNORECASE)),
    ("admits_confession", re.compile(r"\b(?:admits?|confesses?|opens? up about losing)\b", re.IGNORECASE)),
    ("warns_cost", re.compile(r"\b(?:warns?|cautions?)\b", re.IGNORECASE)),
    ("direct_contrast", re.compile(r"^(?:most people|everyone|almost everyone)\b", re.IGNORECASE)),
    ("says_claim", re.compile(r"\b(?:says?|argues?|claims?|insists?|believes?)\b", re.IGNORECASE)),
]

# Editorial enforcement patterns for the 13 writing principles
INTELLIGENCE_GENERIC_INTRO_PATTERNS: List[re.Pattern] = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r"\bshares? (?:his |her |their |some |an? )?(?:insights?|thoughts?|views?|perspective)\b",
        r"\btalks? about\b",
        r"\bdiscuss(?:es|ing)?\b",
        r"\bwalks? (?:us |you )?through\b",
        r"\bweighs? in on\b",
        r"\bgives? (?:his|her|their) take\b",
        r"\bshares? (?:his|her|their) take\b",
        r"\bin this clip\b",
        r"\bin this video\b",
        r"\bin this interview\b",
    )
]

ARTIFICIAL_MARKETING_PATTERNS: List[re.Pattern] = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r"\bgame[- ]?chang(?:er|ing)\b",
        r"\bmind[- ]?blow(?:ing|n)\b",
        r"\bmust[- ]?watch\b",
        r"\bnext[- ]?level\b",
        r"\bunlock your\b",
        r"\bsecret sauce\b",
        r"\bskyrocket\b",
        r"\bsupercharge\b",
        r"\b10x your\b",
        r"\blife[- ]?changing\b",
    )
]

ENGAGEMENT_BAIT_PATTERNS: List[re.Pattern] = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r"\bwatch (?:till|until|to) the end\b",
        r"\bwait until the end\b",
        r"\bstop scrolling\b",
        r"\blike and (?:rt|retweet)\b",
        r"\bretweet if\b",
        r"\bdrop a comment\b",
        r"\bcomment below\b",
        r"\bfollow for more\b",
        r"\bbookmark this\b",
        r"\bsave this for later\b",
        r"\bthoughts\?\s*$",
        r"\bagree or disagree\?\s*$",
        r"\bthread\b",
    )
]

EXCESSIVE_ADJECTIVES = {
    "incredible", "insane", "unbelievable", "astonishing", "revolutionary",
    "groundbreaking", "extraordinary", "epic", "legendary", "massive",
    "explosive", "stunning", "shocking", "wild", "crazy", "unreal", "ultimate",
}

VALID_X_HANDLE_RE = re.compile(r"^@?[A-Za-z0-9_]{1,15}$")
FT_LINE_RE = re.compile(r"(?im)^ft\.\s+.*$")


def classify_hook_pattern(hook: str) -> str:
    h = (hook or "").strip()
    for name, pat in _HOOK_CLASSIFIERS:
        if pat.search(h):
            return name
    return "says_claim"


class HookPatternTracker:
    """Tracks recently used opening hook patterns across a job/batch to avoid repetition."""

    def __init__(self, initial: Optional[Iterable[str]] = None) -> None:
        self.used: List[str] = list(initial or [])

    def next_preferred(self, exclude: Optional[Iterable[str]] = None) -> str:
        blocked = set(exclude or ())
        recent = set(self.used[-3:]) | blocked
        for pat in HOOK_PATTERNS:
            if pat not in recent:
                return pat
        for pat in HOOK_PATTERNS:
            if pat not in blocked and (not self.used or pat != self.used[-1]):
                return pat
        return HOOK_PATTERNS[0]

    def record(self, pattern: str) -> None:
        if pattern:
            self.used.append(pattern)


def _normalize_verified_handle(raw: str) -> str:
    s = (raw or "").strip()
    if not s:
        return ""
    m = re.match(r"^https?://(?:www\.)?(?:x\.com|twitter\.com)/([A-Za-z0-9_]{1,15})/?$", s, re.IGNORECASE)
    if m:
        s = m.group(1)
    if not VALID_X_HANDLE_RE.fullmatch(s):
        return ""
    return s if s.startswith("@") else f"@{s}"


def collect_verified_handles(
    speaker_handle: str = "",
    podcast_handle: str = "",
    speaker: str = "",
    source_handle: str = "",
    metadata: Optional[Dict[str, Any]] = None,
) -> List[str]:
    """Return verified X handles ONLY from explicit handle fields or an @handle speaker string.

    STRICT RULE: Never fabricates or guesses handles from plain speaker/channel names.
    """
    meta = metadata or {}
    candidates: List[str] = []

    for raw in (
        speaker_handle,
        str(meta.get("speaker_handle") or ""),
        speaker if (speaker or "").strip().startswith("@") else "",
    ):
        h = _normalize_verified_handle(raw)
        if h:
            candidates.append(h)

    for raw in (
        podcast_handle,
        source_handle,
        str(meta.get("podcast_handle") or ""),
        str(meta.get("channel_handle") or ""),
    ):
        h = _normalize_verified_handle(raw)
        if h:
            candidates.append(h)

    seen: set[str] = set()
    out: List[str] = []
    for h in candidates:
        low = h.lower()
        if low not in seen:
            seen.add(low)
            out.append(h)
    return out


def build_verified_attribution(
    speaker_handle: str = "",
    podcast_handle: str = "",
    speaker: str = "",
    source_handle: str = "",
    metadata: Optional[Dict[str, Any]] = None,
) -> str:
    """Build 'ft. @Speaker @Podcast' strictly from verified handles, else empty string."""
    handles = collect_verified_handles(
        speaker_handle=speaker_handle,
        podcast_handle=podcast_handle,
        speaker=speaker,
        source_handle=source_handle,
        metadata=metadata,
    )
    if not handles:
        return ""
    return "ft. " + " ".join(handles[:2])


def strip_unverified_handles(caption: str, verified_handles: Iterable[str]) -> str:
    """Remove any hallucinated 'ft. @...' attribution containing unverified handles."""
    allowed = {h.lower() for h in verified_handles if h}
    out_lines: List[str] = []
    for line in (caption or "").splitlines():
        if re.match(r"^\s*ft\.\s+", line, re.IGNORECASE):
            found = re.findall(r"@[A-Za-z0-9_]{1,15}", line)
            kept = [h for h in found if h.lower() in allowed]
            if kept:
                out_lines.append("ft. " + " ".join(dict.fromkeys(kept)))
            continue
        out_lines.append(line)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out_lines)).strip()


def _content_tokens(text: str) -> set[str]:
    stop = {
        "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of",
        "with", "by", "from", "is", "are", "was", "were", "be", "been", "being",
        "that", "this", "it", "its", "as", "not", "no", "so", "if", "you", "your",
        "they", "their", "we", "our", "he", "his", "she", "her", "i", "my", "what",
        "why", "how", "about", "into", "out", "up", "all", "just", "most", "people",
    }
    words = re.findall(r"[a-z0-9]+", (text or "").lower())
    return {w for w in words if len(w) > 2 and w not in stop}


def captions_too_similar(a: str, b: str, threshold: float = 0.72) -> bool:
    """Check whether two captions say effectively the same thing (framing or full text)."""
    na = normalize_for_verbatim_match(a or "").lower()
    nb = normalize_for_verbatim_match(b or "").lower()
    if not na or not nb:
        return False
    if na == nb:
        return True

    frame_a = FT_LINE_RE.sub("", QUOTE_RE.sub(" ", a or "")).strip()
    frame_b = FT_LINE_RE.sub("", QUOTE_RE.sub(" ", b or "")).strip()

    fa_toks = _content_tokens(frame_a)
    fb_toks = _content_tokens(frame_b)
    if fa_toks and fb_toks:
        frame_jaccard = len(fa_toks & fb_toks) / len(fa_toks | fb_toks)
        if frame_jaccard >= threshold:
            return True

    full_a = _content_tokens(na)
    full_b = _content_tokens(nb)
    if full_a and full_b:
        full_jaccard = len(full_a & full_b) / len(full_a | full_b)
        if full_jaccard >= 0.85:
            return True
    return False


def hook_repeats_transcript(hook: str, excerpts: Sequence[str]) -> bool:
    """Principle 5: Do not repeat the hook verbatim inside the transcript quotes."""
    norm_hook = normalize_for_verbatim_match(hook or "").lower()
    if not norm_hook or not excerpts:
        return False
    hook_toks = _content_tokens(norm_hook)
    for ex in excerpts:
        norm_ex = normalize_for_verbatim_match(ex or "").lower()
        if not norm_ex:
            continue
        if len(norm_ex) >= 20 and norm_ex in norm_hook:
            return True
        ex_toks = _content_tokens(norm_ex)
        if len(hook_toks) >= 4 and len(ex_toks) >= 4:
            overlap = len(hook_toks & ex_toks) / min(len(hook_toks), len(ex_toks))
            if overlap >= 0.80:
                return True
    return False


def count_excessive_adjectives(text: str) -> List[str]:
    words = re.findall(r"[a-z]+", (text or "").lower())
    return [w for w in words if w in EXCESSIVE_ADJECTIVES]


def validate_intelligence_caption(
    caption: str,
    verbatim_transcript: str,
    *,
    require_quotes: bool = True,
    verified_handles: Optional[Iterable[str]] = None,
) -> List[str]:
    """Return a list of editorial/verbatim violations (empty list = clean & approved)."""
    issues: List[str] = []
    text = (caption or "").strip()
    if not text:
        return ["Caption is empty."]

    non_quoted = QUOTE_RE.sub(" ", text)

    cliches = find_banned_cliches(non_quoted)
    if cliches:
        issues.append(f"Banned cliché(s): {', '.join(cliches)}")

    for pat in INTELLIGENCE_GENERIC_INTRO_PATTERNS:
        m = pat.search(non_quoted)
        if m:
            issues.append(f"Generic introduction: {m.group(0)!r}")

    for pat in ARTIFICIAL_MARKETING_PATTERNS:
        m = pat.search(non_quoted)
        if m:
            issues.append(f"Artificial marketing language: {m.group(0)!r}")

    for pat in ENGAGEMENT_BAIT_PATTERNS:
        m = pat.search(non_quoted)
        if m:
            issues.append(f"Engagement bait: {m.group(0)!r}")

    fluff = find_spam_fluff(non_quoted)
    if fluff:
        issues.append(f"Spam/fluff: {', '.join(fluff)}")

    if EMOJI_RE.search(text):
        issues.append("Contains unnecessary emojis.")

    if HASHTAG_RE.search(text):
        issues.append("Contains hashtags (X captions must have 0 hashtags).")

    adj = count_excessive_adjectives(non_quoted)
    if len(adj) >= 2:
        issues.append(f"Excessive hype adjectives: {', '.join(adj[:3])}")

    quotes = extract_quoted_strings(text)
    if require_quotes and not quotes:
        issues.append("Missing verbatim transcript quotes.")
    if quotes:
        ok, q_errs = verify_verbatim_quotes(text, verbatim_transcript)
        if not ok:
            issues.extend(q_errs)
        for q in quotes:
            if contains_unsafe_language(q):
                issues.append("Quoted excerpt contains reach-throttling slur/profanity.")

    if verified_handles is not None:
        allowed = {h.lower() for h in verified_handles if h}
        for line in text.splitlines():
            if re.match(r"^\s*ft\.\s+", line, re.IGNORECASE):
                for h in re.findall(r"@[A-Za-z0-9_]{1,15}", line):
                    if h.lower() not in allowed:
                        issues.append(f"Invented/unverified handle in attribution: {h}")

    return issues


def _clean_hook_line(hook: str) -> str:
    h = strip_emojis_and_hashtags(hook or "", allow_hashtags=0)
    h = re.sub(r"\s+", " ", h).strip()
    h = h.strip('"\'“” ')
    return h


# ---------------------------------------------------------------------------
# Deterministic Fallback Helpers (Zero-Dependency, High Editorial Quality)
# ---------------------------------------------------------------------------

def _topic_phrase(moment: Moment, niche: NicheDetection, excerpts: Sequence[str]) -> str:
    """Derive a concise, natural topic phrase without copying the transcript verbatim."""
    why = (moment.why_interesting or "").strip()
    why = re.sub(
        r"^(?:the speaker|speaker \d+|he|she|they)\s+(?:says?|explains?|reveals?|talks? about|discusses?)\s+",
        "",
        why,
        flags=re.IGNORECASE,
    ).strip(" .")
    if why and 10 <= len(why) <= 115 and not contains_unsafe_language(why):
        return why

    if niche.matched_signals:
        sig = niche.matched_signals[0]
        return f"how {sig} really works"
    if niche.niche == "crypto_web3":
        return "what actually moves crypto markets"
    if niche.niche == "ai_tech":
        return "where AI is actually headed"
    if niche.niche == "business_entrepreneurship":
        return "what separates lasting businesses from fragile ones"
    if niche.niche == "finance":
        return "how real market decisions get made"
    return "the part of this story most people miss"


def _shorten_clause(text: str, max_chars: int = 95) -> str:
    t = re.sub(r"\s+", " ", (text or "").strip().rstrip("."))
    if len(t) <= max_chars:
        return t
    return t[:max_chars].rsplit(" ", 1)[0].rstrip(" ,;:-")


def _speaker_label(moment: Moment, speaker_handle: str = "") -> str:
    sh = _normalize_verified_handle(speaker_handle)
    if sh:
        return sh
    sp = clean_speaker_name(moment.speaker)
    if sp:
        return sp if sp.startswith("@") else _pengs_capitalize_name(sp)
    return "This speaker"


def _render_pattern_hook(
    pattern: str,
    speaker: str,
    topic: str,
    niche: NicheDetection,
    excerpts: Sequence[str],
) -> str:
    """Synthesize a crisp, natural human hook in the requested structural pattern."""
    t = _shorten_clause(topic, 92)
    t_no_why = re.sub(r"^(?:why|how|that)\s+", "", t, flags=re.IGNORECASE)
    niche_noun = {
        "crypto_web3": "crypto markets",
        "ai_tech": "AI and tech shifts",
        "business_entrepreneurship": "building a business",
        "finance": "markets and money",
        "podcasts_interviews": "this moment",
    }.get(niche.niche, "this topic")

    if pattern == "says_claim":
        if re.match(r"^(?:why|how)\b", t, re.IGNORECASE):
            hook = f"{speaker} says {niche_noun} look completely different once you see {t}."
        else:
            hook = f"{speaker} says {t}."
    elif pattern == "explains_why":
        if re.match(r"^what\b", t, re.IGNORECASE):
            hook = f"{speaker} explains {t}."
        else:
            hook = f"{speaker} explains why {t_no_why}."
    elif pattern == "reveals_misconception":
        hook = f"{speaker} reveals what most people misunderstand about {t_no_why}."
    elif pattern == "breaks_down_how":
        if re.search(r"\b(?:became|was|were|is|are|had|has|did|does|made|turned)\b", t_no_why, re.IGNORECASE):
            hook = f"{speaker} breaks down how {t_no_why}."
        else:
            hook = f"{speaker} breaks down how {t_no_why} actually plays out."
    elif pattern == "admits_confession":
        hook = f"{speaker} admits the real truth behind {t_no_why}."
    elif pattern == "warns_cost":
        hook = f"{speaker} warns why {t_no_why} catches people off guard."
    elif pattern == "direct_contrast":
        if speaker == "This speaker":
            hook = f"{_pengs_sentence_case(t_no_why)}."
        elif re.match(r"^(?:what|why|how|whether)\b", t_no_why, re.IGNORECASE):
            hook = f"{speaker} explains {t_no_why}."
        else:
            hook = f"{speaker} lays out why {t_no_why}." if not _PENGS_CLAUSE_VERB_RE.search(t_no_why) else f"{speaker} explains how {t_no_why}."
    else:
        hook = f"{speaker} explains why {t_no_why}."

    if hook_repeats_transcript(hook, excerpts):
        fallback_topic = niche.matched_signals[0] if niche.matched_signals else niche_noun
        if pattern == "reveals_misconception":
            hook = f"{speaker} reveals what most people misunderstand about {fallback_topic}."
        elif pattern == "direct_contrast":
            hook = f"Most people get {fallback_topic} backwards. {speaker} puts it plainly."
        elif pattern == "explains_why":
            hook = f"{speaker} explains why the conventional view on {fallback_topic} fails."
        elif pattern == "breaks_down_how":
            hook = f"{speaker} breaks down how {fallback_topic} really works in practice."
        else:
            hook = f"{speaker} pushes back on the standard narrative around {fallback_topic}."

    hook = _pengs_polish_hook(hook, speaker, t_no_why)
    if speaker == "This speaker":
        hook = _pengs_unknown_speaker_hook(hook, t_no_why)
    return _clean_hook_line(hook)


_PENGS_CLAUSE_VERB_RE = re.compile(
    r"\b(?:became|become|was|were|is|are|had|has|have|did|does|made|turned|got|went|changed|bought|sold)\b",
    re.IGNORECASE,
)


def _pengs_unknown_speaker_hook(hook: str, topic: str) -> str:
    """Turn 'This speaker says ...' into a concrete story lead-in (his winning unnamed-speaker posts)."""
    h = re.sub(r"^This speaker\s+", "", hook).strip()
    h = re.sub(
        r"^(?:says|explains why|explains|reveals what most people misunderstand about|reveals|"
        r"breaks down how|admits the real truth behind|admits|warns why|warns|pushes back on the standard narrative around)\s+",
        "",
        h,
        flags=re.IGNORECASE,
    ).strip()
    h = re.sub(r"^this moment look completely different once you see\s+", "", h, flags=re.IGNORECASE)
    if re.match(r"^most people\b", h, re.IGNORECASE):
        h = topic or h
    if len(h.split()) < 4 or re.search(r"\b(?:off guard|puts it plainly)\b", h, re.IGNORECASE):
        h = topic or h
    h = h.rstrip(".")
    if re.match(r"^(?:why|how)\b", h, re.IGNORECASE) and len(h.split()) >= 4:
        h = re.sub(r"^(?:why|how)\s+", "", h, flags=re.IGNORECASE).strip()
    if not h:
        return hook
    return _pengs_sentence_case(h) + "."


def _pengs_polish_hook(hook: str, speaker: str, topic: str) -> str:
    """Fix template hooks that read badly when the topic is already a full clause.

    Keeps his named-speaker + reporting-verb structure, with clean grammar.
    """
    t = (topic or "").strip().rstrip(".")
    if not t or speaker == "This speaker":
        return hook
    clause = bool(_PENGS_CLAUSE_VERB_RE.search(t))
    wh = re.match(r"^(what|why|how|whether)\b", t, re.IGNORECASE)
    low = hook.lower()
    sp = speaker.lower()
    if f"{sp} admits the real truth behind " in low and (clause or wh):
        return f"{speaker} explains {t}." if wh else f"{speaker} explains how {t}."
    if f"{sp} warns why " in low and (clause or wh):
        return f"{speaker} explains {t}." if wh else f"{speaker} explains how {t}."
    if f"{sp} reveals what most people misunderstand about " in low and wh and wh.group(1).lower() == "what":
        return f"{speaker} explains {t}."
    if f"{sp} breaks down how " in low and wh:
        return f"{speaker} explains {t}."
    return hook


def _format_x_caption(
    hook: str,
    excerpts: Sequence[str],
    attribution: str = "",
    context: str = "",
    speaker: str = "",
) -> str:
    """@pengs_love layout: hook, optional context sentence, then curly-quoted verbatim paragraphs.

    Attribution is NOT placed in the post; it goes in the self-reply (attribution_reply).
    """
    parts = [_clean_hook_line(hook)]
    for q in excerpts:
        clean_q = q.strip()
        if clean_q:
            parts.append(f"“{clean_q}”")
    return format_pengs_x_caption("\n\n".join(p for p in parts if p), context=context, speaker=speaker)


def _build_short_x_caption(
    speaker: str,
    excerpts: Sequence[str],
    topic: str,
    niche: NicheDetection,
    attribution: str = "",
) -> str:
    """Concise 1-2 line X caption for posts where a long transcript is unnecessary."""
    shortest_punch = min(excerpts, key=len) if excerpts else ""
    t_short = _shorten_clause(re.sub(r"^(?:why|how|that)\s+", "", topic, flags=re.IGNORECASE), 70)
    if shortest_punch and len(shortest_punch) <= 135:
        if speaker == "This speaker":
            line1 = f"{_pengs_sentence_case(t_short)}." if t_short else ""
        else:
            line1 = f"{speaker} on {t_short}." if t_short else f"{speaker} says:"
        parts = [line1, f"“{shortest_punch}”"]
    else:
        niche_hint = niche.matched_signals[0] if niche.matched_signals else niche.label.lower()
        parts = [f"{speaker} makes a sharp point on {niche_hint}: {t_short}."]
    return format_pengs_x_caption(
        "\n\n".join(parts).strip(), speaker=speaker, allow_context=False
    )


def _build_tiktok_caption(
    speaker: str,
    topic: str,
    niche: NicheDetection,
    excerpts: Sequence[str],
) -> str:
    t = _shorten_clause(re.sub(r"^(?:why|how|that)\s+", "", topic, flags=re.IGNORECASE), 80)
    lead = f"{speaker} on why {t}." if speaker != "This speaker" else f"Why {t}."
    niche_tags = {
        "crypto_web3": ["#crypto", "#web3"],
        "ai_tech": ["#ai", "#tech"],
        "business_entrepreneurship": ["#business", "#entrepreneurship"],
        "finance": ["#finance", "#investing"],
        "podcasts_interviews": ["#podcast", "#interview"],
    }.get(niche.niche, ["#podcast"])
    tag_line = " ".join(niche_tags[:2])
    return f"{lead}\n{tag_line}".strip()


def _build_video_hook(topic: str, excerpts: Sequence[str], niche: NicheDetection) -> str:
    """Short 4-10 word on-screen text overlay for the first 3 seconds."""
    if excerpts:
        first = excerpts[0].strip().rstrip(".?!")
        words = first.split()
        if 3 <= len(words) <= 9 and len(first) <= 58 and not contains_unsafe_language(first):
            return first
    t = re.sub(r"^(?:why|how|that)\s+", "", topic, flags=re.IGNORECASE).strip(" .")
    words = t.split()
    if 3 <= len(words) <= 9:
        return " ".join(words).capitalize()
    if len(words) > 9:
        return " ".join(words[:8]).capitalize()
    if niche.matched_signals:
        return f"What people miss about {niche.matched_signals[0]}"
    return ""


def _build_clip_title(speaker: str, topic: str, niche: NicheDetection) -> str:
    t = _shorten_clause(re.sub(r"^(?:why|how|that)\s+", "", topic, flags=re.IGNORECASE), 60)
    if speaker and speaker != "This speaker":
        return f"{speaker} — {t.capitalize()}" if t else f"{speaker} on {niche.label}"
    return t.capitalize() if t else f"{niche.label} Clip"



# ---------------------------------------------------------------------------
# @pengs_love (Hakuna) X style profile — default for every X caption
# ---------------------------------------------------------------------------
# Derived from 100 recent @pengs_love posts (Dec 10-21, 2026), comparing the top and
# bottom video-clip posts by impressions:
# - Winners: capitalised, news-style hook naming the speaker + a reporting verb
#   ("Jeff Teague says one conversation about a $300 Louis Vuitton belt changed how he
#   looked at money." — his best clip), often followed by ONE short context sentence,
#   then a few short verbatim quote paragraphs in curly quotes, blank-line separated,
#   with no speaker labels, hashtags or emojis.
# - Losers: lowercase starts, vague/unnamed openers ("Trader gave back...", "He went
#   out..."), run-on or garbled hooks, generic "Context:" filler lines, walls of quotes.
# - Attribution lives in his self-reply under the post: "via-<show>\n\nft-@a @b".

PENGS_STYLE_PROFILE = "pengs_love"
PENGS_STYLE_LABEL = "@pengs_love style"

PENGS_STYLE_GUIDE = (
    "HOUSE STYLE: @pengs_love (Hakuna's own X profile). Match it, upgraded with what performs best there:\n"
    "- MAIN POST = one hook line, optionally ONE short context sentence, then the verbatim quotes. "
    "Separate every block with a blank line.\n"
    "- HOOK: one news-style sentence that names the speaker and uses a reporting verb "
    "(says, explains, reveals, shows, admits, confesses, warns), then the concrete claim, story or stakes. "
    "Use specific details from the clip (dollar amounts, numbers, names, outcomes) when they are in the transcript. "
    "Example of his best clip hook: \"Jeff Teague says one conversation about a $300 Louis Vuitton belt changed how he looked at money.\"\n"
    "- Capitalise the first letter and every person's name in the hook. Keep the hook to one sentence (about 12-32 words). "
    "No run-ons, no typos, no title-case headline with a colon.\n"
    "- If the speaker's real name is unknown, open with a concrete story lead-in about what happens "
    "(e.g. \"A full-time nurse brings home $5,200 a month while facing $130,000 in debt\") — never a vague \"Trader...\", \"He...\" or \"POV:\".\n"
    "- CONTEXT SENTENCE (optional): one plain sentence adding the situation or stakes behind the hook. "
    "Do NOT start it with \"Context:\". Skip it if it only repeats the hook.\n"
    "- QUOTES: 2-4 short verbatim quote paragraphs (1 is fine for a short clip), each on its own paragraph in curly quotes “ ”, "
    "in transcript order, no speaker labels (never \"Host:\" / \"Guest:\" / \"Name:\"). Prefer clean punchlines over long rambling stretches.\n"
    "- No hashtags, no emojis, no links, no @handles in the main post.\n"
    "- ATTRIBUTION: never put ft./via lines inside the main post. Attribution goes in a separate self-reply.\n"
)

_PENGS_ATTR_LINE_RE = re.compile(r"^\s*(?:via|ft)\s*[-.:]", re.IGNORECASE)
_PENGS_SPEAKER_LABEL_RE = re.compile(
    r"^(?:host|guest|speaker(?:\s*\d+)?|interviewer|interviewee|[A-Z][\w.'’-]*(?:\s+[A-Z][\w.'’-]*){0,3})\s*:\s*(?=[“\"])"
)
_PENGS_GENERIC_CONTEXT_RE = re.compile(
    r"\b(?:lays? out the full context|full context behind|the exchange|why the outcome mattered|"
    r"this clip|in this moment)\b",
    re.IGNORECASE,
)
_PENGS_SMALL_WORDS = {"of", "the", "and", "a", "an", "in", "on", "for", "to", "with", "de", "da", "von"}


def _pengs_capitalize_name(name: str) -> str:
    """Capitalise lowercase words of a person's name ('chris koerner' -> 'Chris Koerner')."""
    words = (name or "").split()
    out = []
    for i, w in enumerate(words):
        if w.startswith("@") or not w[:1].islower() or (i > 0 and w.lower() in _PENGS_SMALL_WORDS):
            out.append(w)
        else:
            out.append(w[:1].upper() + w[1:])
    return " ".join(out)


def _pengs_sentence_case(line: str) -> str:
    line = (line or "").strip()
    if line and line[0].islower():
        line = line[0].upper() + line[1:]
    return line


def _clean_show_name(source_channel: str) -> str:
    name = re.sub(r"\s+", " ", (source_channel or "").strip()).strip(" -|")
    if not name or len(name) > 60 or name.lower().startswith("http"):
        return ""
    return name


def build_pengs_self_reply(
    source_channel: str = "",
    verified_handles: Iterable[str] = (),
) -> str:
    """Build the @pengs_love self-reply attribution: 'via-<show>\\n\\nft-@a @b'.

    The ft- line only ever contains verified handles; with no show and no verified
    handles the reply is empty (never invented).
    """
    show = _clean_show_name(source_channel)
    handles: List[str] = []
    seen: set[str] = set()
    for raw in verified_handles or ():
        h = _normalize_verified_handle(raw)
        if h and h.lower() not in seen:
            seen.add(h.lower())
            handles.append(h)
    lines: List[str] = []
    if show:
        lines.append(f"via-{show}")
    if handles:
        lines.append("ft-" + " ".join(handles[:3]))
    return "\n\n".join(lines)


def _pengs_context_line(moment: Moment, hook: str, excerpts: Sequence[str]) -> str:
    """One plain context sentence from the moment's 'why interesting', if it adds something."""
    why = re.sub(r"\s+", " ", (moment.why_interesting or "").strip())
    why = re.sub(r"^context\s*:\s*", "", why, flags=re.IGNORECASE)
    if len(why) < 28 or len(why) > 200 or contains_unsafe_language(why):
        return ""
    if _PENGS_GENERIC_CONTEXT_RE.search(why):
        return ""
    why_tokens = _content_tokens(why)
    hook_tokens = _content_tokens(hook)
    if why_tokens and len(why_tokens & hook_tokens) / len(why_tokens) >= 0.6:
        return ""
    if hook_repeats_transcript(why, excerpts):
        return ""
    line = _pengs_sentence_case(why)
    if line[-1] not in ".!?":
        line += "."
    return line


def format_pengs_x_caption(
    caption: str,
    *,
    context: str = "",
    speaker: str = "",
    allow_context: bool = True,
) -> str:
    """Reshape an X caption into the @pengs_love layout without changing any quoted words.

    hook / optional context / “quote” paragraphs, blank-line separated, curly quotes,
    no speaker labels, no ft./via attribution lines inside the post, capitalised opening.
    """
    text = (caption or "").replace("\r\n", "\n").strip()
    if not text:
        return ""
    kept_lines: List[str] = []
    for ln in text.splitlines():
        if _PENGS_ATTR_LINE_RE.match(ln):
            continue
        kept_lines.append(_PENGS_SPEAKER_LABEL_RE.sub("", ln.strip()))
    text = "\n".join(kept_lines)

    quotes = [q.strip() for q in extract_quoted_strings(text) if q.strip()]
    prose = QUOTE_RE.sub("\n\n", text)
    paras: List[str] = []
    for para in re.split(r"\n\s*\n", prose):
        para = re.sub(r"\s+", " ", para).strip().strip("“”\" ").strip()
        para = re.sub(r"^context\s*:\s*", "", para, flags=re.IGNORECASE).strip()
        if para and para not in paras:
            paras.append(para)

    if len(paras) == 1:
        two = re.match(r"^(.{25,}?[.!?])\s+([A-Z].{15,})$", paras[0])
        if (
            two
            and not two.group(1).endswith(("Mr.", "Dr.", "St."))
            and re.search(r"\b(?:says?|explains?|reveals?|shows?|admits?|confess(?:es)?|warns?|tells?|believes?)\b", two.group(1), re.IGNORECASE)
        ):
            paras = [two.group(1), two.group(2)]

    parts: List[str] = []
    if paras:
        hook = paras[0]
        sp = (speaker or "").strip()
        if sp and sp != "This speaker" and not sp.startswith("@"):
            fixed = _pengs_capitalize_name(sp)
            hook = re.sub(r"\b" + re.escape(sp) + r"\b", fixed, hook, flags=re.IGNORECASE)
        hook = _pengs_sentence_case(hook)
        parts.append(hook)
        extra = ""
        if allow_context:
            if len(paras) > 1:
                extra = paras[1]
            elif context.strip():
                extra = context.strip()
            if extra and _PENGS_GENERIC_CONTEXT_RE.search(extra):
                extra = ""
            if extra and extra.lower().rstrip(".") == hook.lower().rstrip("."):
                extra = ""
        if extra:
            parts.append(_pengs_sentence_case(extra))
    for q in quotes:
        parts.append(f"“{q}”")
    return "\n\n".join(parts).strip()


# ---------------------------------------------------------------------------
# PART 6: Multiple Caption Generation (CaptionPack)
# ---------------------------------------------------------------------------

RECOMMENDED_KEY_MAP: Dict[str, str] = {
    "best_x_caption": "best_x",
    "alternative_x_caption": "alt_x",
    "short_x_caption": "short_x",
}

PACK_STYLE_LABELS: Dict[str, str] = {
    "best_x": "Best X · @pengs_love style",
    "alt_x": "Alternative X · @pengs_love style",
    "short_x": "Short X · @pengs_love style",
}


@dataclass
class CaptionPack:
    best_x_caption: str
    alternative_x_caption: str
    short_x_caption: str
    tiktok_caption: str
    video_hook: str
    clip_title: str
    recommended_version: str = "best_x_caption"
    recommendation_reason: str = ""
    niche: str = "podcasts_interviews"
    niche_label: str = "Podcasts / Interviews"
    niche_focus: List[str] = field(default_factory=list)
    hook_pattern: str = "says_claim"
    alternative_hook_pattern: str = "explains_why"
    verbatim_excerpts: List[str] = field(default_factory=list)
    attribution: str = ""
    engine: str = "deterministic"
    attribution_reply: str = ""
    style_profile: str = PENGS_STYLE_PROFILE

    @property
    def recommended_key(self) -> str:
        return RECOMMENDED_KEY_MAP.get(self.recommended_version, "best_x")

    @property
    def recommended_caption(self) -> str:
        return getattr(self, self.recommended_version, self.best_x_caption)

    def to_caption_entries(self) -> Dict[str, Dict[str, Any]]:
        """Return style dicts compatible with telegram_flow's entry['captions'] map."""
        return {
            "best_x": {
                "style": "best_x",
                "label": "Best X",
                "caption": self.best_x_caption,
                "hook_pattern": self.hook_pattern,
                "verbatim_excerpts": list(self.verbatim_excerpts),
                "attribution": self.attribution,
                "attribution_reply": self.attribution_reply,
                "niche": self.niche,
            },
            "alt_x": {
                "style": "alt_x",
                "label": "Alternative X",
                "caption": self.alternative_x_caption,
                "hook_pattern": self.alternative_hook_pattern,
                "verbatim_excerpts": list(self.verbatim_excerpts),
                "attribution": self.attribution,
                "attribution_reply": self.attribution_reply,
                "niche": self.niche,
            },
            "short_x": {
                "style": "short_x",
                "label": "Short X",
                "caption": self.short_x_caption,
                "verbatim_excerpts": list(self.verbatim_excerpts[:1]),
                "attribution": self.attribution,
                "attribution_reply": self.attribution_reply,
                "niche": self.niche,
            },
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "best_x_caption": self.best_x_caption,
            "alternative_x_caption": self.alternative_x_caption,
            "short_x_caption": self.short_x_caption,
            "tiktok_caption": self.tiktok_caption,
            "video_hook": self.video_hook,
            "clip_title": self.clip_title,
            "recommended_version": self.recommended_version,
            "recommended_key": self.recommended_key,
            "recommendation_reason": self.recommendation_reason,
            "niche": self.niche,
            "niche_label": self.niche_label,
            "niche_focus": list(self.niche_focus),
            "hook_pattern": self.hook_pattern,
            "alternative_hook_pattern": self.alternative_hook_pattern,
            "verbatim_excerpts": list(self.verbatim_excerpts),
            "attribution": self.attribution,
            "attribution_reply": self.attribution_reply,
            "style_profile": self.style_profile,
            "engine": self.engine,
        }


def _choose_recommendation(moment: Moment, excerpts: Sequence[str]) -> Tuple[str, str]:
    word_count = len(re.findall(r"[A-Za-z0-9$']+", moment.verbatim_transcript or ""))
    if moment.duration_s <= 18.0 and word_count <= 32 and len(excerpts) <= 1:
        return (
            "short_x_caption",
            "Short, single-punchline clip where a tight 2-line X caption hits harder than a long transcript.",
        )
    return (
        "best_x_caption",
        "Strongest natural opening hook paired with the highest-signal verbatim transcript lines.",
    )


def _build_llm_prompts(
    moment: Moment,
    niche: NicheDetection,
    speaker: str,
    excerpts: Sequence[str],
    verified_handles: Sequence[str],
    attribution: str,
    used_hook_patterns: Sequence[str],
    source_title: str,
    source_channel: str,
) -> Tuple[str, str]:
    avoid_patterns = list(dict.fromkeys(used_hook_patterns[-3:]))
    avoid_note = (
        f"Recently used opening structures to AVOID repeating: {', '.join(avoid_patterns)}. Pick a DIFFERENT structure."
        if avoid_patterns
        else "Vary opening structures naturally across clips."
    )
    attr_note = (
        "Do NOT put any ft./via attribution line or @handles inside the X captions; attribution is posted "
        "separately as a self-reply in the @pengs_love format. NEVER invent handles."
    )

    system_prompt = (
        "You are an experienced human X clipper and short-form editorial writer.\n"
        "You write natural, sharp, high-curiosity captions—never generic AI fluff.\n\n"
        + PENGS_STYLE_GUIDE
        + "\n"
        "STRICT EDITORIAL PRINCIPLES (all 13 mandatory):\n"
        "1. Opening must create immediate curiosity.\n"
        "2. Reader understands the topic immediately.\n"
        "3. Avoid generic introductions ('shares insights', 'talks about', 'discusses', 'in this clip', 'walks through').\n"
        "4. Do not over-explain the clip.\n"
        "5. Do not repeat the hook inside the quoted transcript.\n"
        "6. Natural human language.\n"
        "7. Avoid excessive adjectives (no 'insane', 'incredible', 'revolutionary', 'massive', 'mind-blowing').\n"
        "8. Zero emojis in X captions.\n"
        "9. Zero artificial marketing language ('game-changer', 'must-watch', 'next-level').\n"
        "10. Zero hashtags in X captions (TikTok may use 1-2 natural hashtags).\n"
        "11. Zero engagement bait ('watch till the end', 'like and RT', 'drop a comment', 'thread').\n"
        f"12. {avoid_note}\n"
        "13. Never sacrifice accuracy for virality. Every word inside quotation marks MUST be an EXACT verbatim "
        "substring of the provided transcript (never rewrite, invent, or sensationalize).\n\n"
        f"DETECTED NICHE: {niche.label}\n"
        f"NICHE FOCUS: {', '.join(niche.focus_points)}\n"
        f"NICHE GUIDANCE: {niche.editorial_guidance}\n"
        f"{attr_note}\n\n"
        "Return STRICT JSON with keys:\n"
        "- best_x_caption: string (@pengs_love layout: hook line + optional one context sentence + 2-4 exact verbatim quotes in curly quotes, blank-line separated, no attribution)\n"
        "- alternative_x_caption: string (a GENUINELY DIFFERENT editorial angle and different opening structure, not a rewording)\n"
        "- short_x_caption: string (concise @pengs_love short post: one hook line + the single strongest verbatim quote)\n"
        "- tiktok_caption: string (short, natural, discovery-friendly)\n"
        "- video_hook: string (4-10 word opening on-screen text overlay for first 3 seconds, or empty string if unnecessary)\n"
        "- clip_title: string (short internal title stating the clip's central idea)\n"
        "- recommended_version: one of 'best_x_caption', 'alternative_x_caption', 'short_x_caption'\n"
        "- recommendation_reason: string (1 short sentence explaining why)"
    )

    user_prompt = json.dumps(
        {
            "speaker": speaker,
            "source_title": source_title,
            "source_channel": source_channel,
            "duration_s": round(moment.duration_s, 1),
            "why_interesting": moment.why_interesting,
            "verified_handles": list(verified_handles),
            "preselected_clean_verbatim_excerpts": list(excerpts),
            # Send the full transcript only when no excerpts were preselected (avoids paying for it twice).
            **({} if excerpts else {"full_verbatim_transcript": moment.verbatim_transcript}),
        },
        ensure_ascii=False,
    )
    return system_prompt, user_prompt


def _deterministic_caption_pack(
    moment: Moment,
    niche: NicheDetection,
    speaker: str,
    excerpts: List[str],
    attribution: str,
    used_hook_patterns: Sequence[str],
    attribution_reply: str = "",
) -> CaptionPack:
    tracker = HookPatternTracker(used_hook_patterns)
    topic = _topic_phrase(moment, niche, excerpts)

    best_pattern = tracker.next_preferred()
    alt_pattern = tracker.next_preferred(exclude=[best_pattern])

    best_hook = _render_pattern_hook(best_pattern, speaker, topic, niche, excerpts)
    alt_hook = _render_pattern_hook(alt_pattern, speaker, topic, niche, excerpts)

    context = _pengs_context_line(moment, best_hook, excerpts)
    best_x = _format_x_caption(best_hook, excerpts, context=context, speaker=speaker)
    alt_excerpts = excerpts[1:] if len(excerpts) >= 3 else excerpts
    alt_context = _pengs_context_line(moment, alt_hook, alt_excerpts)
    alt_x = _format_x_caption(alt_hook, alt_excerpts, context=alt_context, speaker=speaker)

    if captions_too_similar(best_x, alt_x):
        for candidate_pat in HOOK_PATTERNS:
            if candidate_pat in (best_pattern, alt_pattern):
                continue
            cand_hook = _render_pattern_hook(
                candidate_pat,
                speaker,
                topic,
                niche,
                alt_excerpts,
            )
            cand_x = _format_x_caption(cand_hook, alt_excerpts, context=alt_context, speaker=speaker)
            if not captions_too_similar(best_x, cand_x):
                alt_pattern = candidate_pat
                alt_x = cand_x
                break

    short_x = _build_short_x_caption(speaker, excerpts, topic, niche, attribution=attribution)
    if captions_too_similar(short_x, best_x):
        short_ex = [min(excerpts, key=len)] if excerpts else []
        short_hook = f"{speaker} says {topic}." if topic and speaker != "This speaker" else _pengs_sentence_case(topic or speaker)
        short_x = _format_x_caption(short_hook, short_ex, speaker=speaker)

    tiktok = _build_tiktok_caption(speaker, topic, niche, excerpts)
    video_hook = _build_video_hook(topic, excerpts, niche)
    clip_title = _build_clip_title(speaker, topic, niche)
    rec_ver, rec_reason = _choose_recommendation(moment, excerpts)

    return CaptionPack(
        best_x_caption=best_x,
        alternative_x_caption=alt_x,
        short_x_caption=short_x,
        tiktok_caption=tiktok,
        video_hook=video_hook,
        clip_title=clip_title,
        recommended_version=rec_ver,
        recommendation_reason=rec_reason,
        niche=niche.niche,
        niche_label=niche.label,
        niche_focus=list(niche.focus_points),
        hook_pattern=best_pattern,
        alternative_hook_pattern=alt_pattern,
        verbatim_excerpts=list(excerpts),
        attribution=attribution_reply or attribution,
        attribution_reply=attribution_reply,
        engine="deterministic",
    )


def generate_caption_pack(
    moment: Moment,
    *,
    source_title: str = "",
    source_channel: str = "",
    source_handle: str = "",
    speaker_handle: str = "",
    metadata: Optional[Dict[str, Any]] = None,
    used_hook_patterns: Optional[Sequence[str]] = None,
    llm_fn: Optional[Callable[[str, str], dict]] = None,
    use_llm: bool = True,
) -> CaptionPack:
    """Generate the full 6-variant CaptionPack for a moment in at most 1 LLM call.

    Falls back deterministically per-field or whole-pack if offline or if any LLM output
    violates verbatim, attribution, or editorial rules.
    """
    tx = (moment.verbatim_transcript or "").strip()
    if not tx:
        raise CaptionValidationError("Moment has an empty verbatim transcript.")

    excerpts = select_punchline_excerpts(tx, max_excerpts=3)
    if not excerpts:
        raise CaptionValidationError("Moment has no clean quotable verbatim lines.")

    meta = dict(metadata or {})
    meta.setdefault("why_interesting", moment.why_interesting)
    meta.setdefault("opening_sentence", moment.opening_sentence)

    niche = detect_niche(
        tx,
        title=source_title,
        channel=source_channel,
        metadata=meta,
    )
    verified_handles = collect_verified_handles(
        speaker_handle=speaker_handle,
        podcast_handle=source_handle,
        speaker=moment.speaker,
        source_handle=source_handle,
        metadata=meta,
    )
    attribution = build_verified_attribution(
        speaker_handle=speaker_handle,
        podcast_handle=source_handle,
        speaker=moment.speaker,
        source_handle=source_handle,
        metadata=meta,
    )
    attribution_reply = build_pengs_self_reply(source_channel, verified_handles)
    speaker = _speaker_label(moment, speaker_handle=speaker_handle)
    used_list = list(used_hook_patterns or [])

    fallback = _deterministic_caption_pack(
        moment, niche, speaker, excerpts, attribution, used_list, attribution_reply=attribution_reply
    )

    has_keys = bool((os.environ.get("GROQ_API_KEY") or "").strip() or (os.environ.get("GEMINI_API_KEY") or "").strip())
    caller = llm_fn if llm_fn is not None else (call_llm_json if (use_llm and has_keys) else None)
    if caller is None:
        return fallback

    sys_p, usr_p = _build_llm_prompts(
        moment=moment,
        niche=niche,
        speaker=speaker,
        excerpts=excerpts,
        verified_handles=verified_handles,
        attribution=attribution,
        used_hook_patterns=used_list,
        source_title=source_title,
        source_channel=source_channel,
    )

    try:
        raw = caller(sys_p, usr_p) or {}
    except Exception:
        return fallback

    if not isinstance(raw, dict):
        return fallback

    def _sanitize_x(candidate: Any, require_quotes: bool = True) -> Optional[str]:
        if not isinstance(candidate, str) or not candidate.strip():
            return None
        cleaned = strip_emojis_and_hashtags(candidate, allow_hashtags=0)
        cleaned = strip_unverified_handles(cleaned, verified_handles)
        issues = validate_intelligence_caption(
            cleaned,
            tx,
            require_quotes=require_quotes,
            verified_handles=verified_handles,
        )
        if issues:
            return None
        first_line = next((ln.strip() for ln in cleaned.splitlines() if ln.strip()), "")
        quotes = extract_quoted_strings(cleaned)
        if hook_repeats_transcript(first_line, quotes):
            return None
        shaped = format_pengs_x_caption(cleaned, speaker=speaker, allow_context=require_quotes)
        if shaped and not validate_intelligence_caption(
            shaped, tx, require_quotes=require_quotes, verified_handles=verified_handles
        ):
            return shaped
        return cleaned

    used_llm = False
    best_x = _sanitize_x(raw.get("best_x_caption"), require_quotes=True)
    if best_x:
        pat = classify_hook_pattern(best_x.splitlines()[0])
        if used_list and pat == used_list[-1]:
            best_x = fallback.best_x_caption
            best_pat = fallback.hook_pattern
        else:
            best_pat = pat
            used_llm = True
    else:
        best_x = fallback.best_x_caption
        best_pat = fallback.hook_pattern

    alt_x = _sanitize_x(raw.get("alternative_x_caption"), require_quotes=True)
    if alt_x and not captions_too_similar(best_x, alt_x):
        alt_pat = classify_hook_pattern(alt_x.splitlines()[0])
        used_llm = True
    else:
        alt_x = fallback.alternative_x_caption
        alt_pat = fallback.alternative_hook_pattern
        if captions_too_similar(best_x, alt_x):
            alt_pat = HookPatternTracker([best_pat, alt_pat]).next_preferred(exclude=[best_pat])
            alt_hook = _render_pattern_hook(
                alt_pat,
                speaker,
                _topic_phrase(moment, niche, excerpts),
                niche,
                excerpts,
            )
            alt_x = _format_x_caption(
                alt_hook, excerpts, context=_pengs_context_line(moment, alt_hook, excerpts), speaker=speaker
            )

    short_x = _sanitize_x(raw.get("short_x_caption"), require_quotes=False)
    if (
        short_x
        and len(short_x) <= 280
        and not captions_too_similar(short_x, best_x)
        and not captions_too_similar(short_x, alt_x)
    ):
        used_llm = True
    else:
        short_x = fallback.short_x_caption

    tiktok_raw = raw.get("tiktok_caption")
    if isinstance(tiktok_raw, str) and tiktok_raw.strip() and not find_banned_cliches(tiktok_raw):
        tiktok = strip_emojis_and_hashtags(tiktok_raw, allow_hashtags=3)
        used_llm = True
    else:
        tiktok = fallback.tiktok_caption

    vh_raw = raw.get("video_hook")
    if isinstance(vh_raw, str):
        vh_clean = strip_emojis_and_hashtags(vh_raw, allow_hashtags=0).strip('"\'“” ')
        video_hook = vh_clean if len(vh_clean) <= 80 else fallback.video_hook
    else:
        video_hook = fallback.video_hook

    ct_raw = raw.get("clip_title")
    if isinstance(ct_raw, str) and ct_raw.strip():
        clip_title = strip_emojis_and_hashtags(ct_raw, allow_hashtags=0).strip('"\'“” ')[:90]
    else:
        clip_title = fallback.clip_title

    rec_raw = str(raw.get("recommended_version") or "").strip()
    if rec_raw in RECOMMENDED_KEY_MAP:
        rec_ver = rec_raw
    else:
        rec_ver = fallback.recommended_version

    rec_reason_raw = raw.get("recommendation_reason")
    rec_reason = (
        strip_emojis_and_hashtags(rec_reason_raw, allow_hashtags=0).strip()
        if isinstance(rec_reason_raw, str) and rec_reason_raw.strip()
        else fallback.recommendation_reason
    )

    return CaptionPack(
        best_x_caption=best_x,
        alternative_x_caption=alt_x,
        short_x_caption=short_x,
        tiktok_caption=tiktok,
        video_hook=video_hook,
        clip_title=clip_title,
        recommended_version=rec_ver,
        recommendation_reason=rec_reason,
        niche=niche.niche,
        niche_label=niche.label,
        niche_focus=list(niche.focus_points),
        hook_pattern=best_pat,
        alternative_hook_pattern=alt_pat,
        verbatim_excerpts=list(excerpts),
        attribution=attribution_reply or attribution,
        attribution_reply=attribution_reply,
        engine="llm" if used_llm else "deterministic",
    )


def format_caption_pack_message(pack: Dict[str, Any], job_id: str = "", moment_ranking: int = 1) -> str:
    """Format all 6 outputs + recommendation cleanly for one-tap copy-paste in Telegram."""
    rec_ver = pack.get("recommended_version", "best_x_caption")
    rec_label = {
        "best_x_caption": "1. BEST X CAPTION",
        "alternative_x_caption": "2. ALTERNATIVE X CAPTION",
        "short_x_caption": "3. SHORT X CAPTION",
    }.get(rec_ver, "1. BEST X CAPTION")
    rec_reason = pack.get("recommendation_reason") or ""
    header = f"Caption Pack (Job {job_id}, M#{moment_ranking})" if job_id else f"Caption Pack (M#{moment_ranking})"

    lines = [
        header,
        f"Niche: {pack.get('niche_label', 'Podcasts / Interviews')}",
        f"Recommended: {rec_label}" + (f" — {rec_reason}" if rec_reason else ""),
        "",
        "1. BEST X CAPTION" + (" [RECOMMENDED]" if rec_ver == "best_x_caption" else ""),
        pack.get("best_x_caption", ""),
        "",
        "2. ALTERNATIVE X CAPTION" + (" [RECOMMENDED]" if rec_ver == "alternative_x_caption" else ""),
        pack.get("alternative_x_caption", ""),
        "",
        "3. SHORT X CAPTION" + (" [RECOMMENDED]" if rec_ver == "short_x_caption" else ""),
        pack.get("short_x_caption", ""),
        "",
        "4. TIKTOK CAPTION",
        pack.get("tiktok_caption", ""),
        "",
        "5. VIDEO HOOK (first 3s overlay)",
        pack.get("video_hook") or "(None needed for this clip)",
        "",
        "6. CLIP TITLE",
        pack.get("clip_title", ""),
    ]
    reply = (pack.get("attribution_reply") or "").strip()
    if reply:
        lines += [
            "",
            "SELF-REPLY (post this as a reply under your X post, @pengs_love style)",
            reply,
        ]
    else:
        lines += [
            "",
            "SELF-REPLY: add via-<show> and ft-@handles yourself if you know them (handles are never guessed).",
        ]
    lines += ["", "Style: @pengs_love (Hakuna) X style"]
    return "\n".join(lines).strip()
