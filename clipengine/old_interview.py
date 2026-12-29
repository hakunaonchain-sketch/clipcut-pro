"""On-demand old-interview finder (/oldinterview).

Looks for OLD long-form interviews (uploaded at least ~1 year ago) in which a famous founder,
investor, creator, trader or business figure tells a story about being fired, betrayed, cheated
out of money, losing everything, being rejected or sued (the style of conflict stories that
travel on X). It rotates through a pool of people and themes so results vary between requests,
pre-screens YouTube metadata and captions locally, spends at most a few AI calls per request,
and remembers every video and moment it already sent so nothing is repeated.

Nothing is invented: the person, show, upload date and quote all come from the video's own
metadata and captions.
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import random
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

MIN_AGE_DAYS = 365
MIN_DURATION_S = 8 * 60        # real long-form interviews only (excludes shorts and short clips)
MAX_DURATION_S = 4 * 3600 + 1800
MAX_SEARCHES = 3
SEARCH_RESULTS = 12
MAX_METADATA_LOOKUPS = 8
MAX_CAPTION_FETCHES = 4
MAX_AI_CALLS = 4               # detection + verification calls per request
MAX_CLIP_DURATION_S = 60.0     # strictly under 60 s for rendered old-interview clips
MAX_WINDOWS_PER_VIDEO = 2
WINDOW_BEFORE_S = 25.0
WINDOW_AFTER_S = 75.0

PEOPLE: Tuple[str, ...] = (
    "Mark Cuban", "Kevin O'Leary", "Daymond John", "Barbara Corcoran", "Robert Herjavec",
    "MrBeast", "Gary Vaynerchuk", "Dave Portnoy", "Grant Cardone", "Patrick Bet-David",
    "Alex Hormozi", "Robert Kiyosaki", "Tony Robbins", "Ray Dalio", "Warren Buffett",
    "Bill Ackman", "Chamath Palihapitiya", "Michael Saylor", "Brian Armstrong", "Changpeng Zhao",
    "Jack Dorsey", "Elon Musk", "Jeff Bezos", "Richard Branson", "Howard Schultz",
    "Sara Blakely", "Travis Kalanick", "Adam Neumann", "Steve Jobs", "Marc Andreessen",
    "Peter Thiel", "Reid Hoffman", "Mark Zuckerberg", "Whitney Wolfe Herd", "Anne Wojcicki",
    "Elizabeth Holmes", "Sam Bankman-Fried", "Tyler Winklevoss", "Anthony Scaramucci",
    "Cathie Wood", "Jamie Dimon", "Ken Griffin", "Steve Cohen", "Michael Burry",
    "Logan Paul", "KSI", "Joe Rogan", "Jordan Belfort", "Kevin Hart", "Dwayne Johnson",
    "Snoop Dogg", "50 Cent", "Jay-Z", "Rihanna", "Kim Kardashian", "Kylie Jenner",
    "Mark Wahlberg", "Will Smith", "Floyd Mayweather", "Conor McGregor", "Dana White",
    "Mark Cuban Shark Tank", "Codie Sanchez", "Graham Stephan", "Tai Lopez", "Jordan Peterson",
    "Simon Cowell", "Martha Stewart", "Oprah Winfrey", "Larry King", "Barbara Walters",
)

# theme -> (search phrase, caption keywords)
THEMES: Dict[str, Tuple[str, Tuple[str, ...]]] = {
    "fired": ("fired", ("fired", "fire you", "fire me", "let me go", "kicked out", "terminated", "lost my job")),
    "betrayed": ("betrayed by partner", ("betrayed", "betrayal", "stabbed me in the back", "backstab", "behind my back")),
    "cheated_money": ("cheated out of money", ("cheated", "ripped off", "scammed", "stole", "took my money", "didn't pay", "never paid", "owed me")),
    "lost_everything": ("lost everything", ("lost everything", "broke", "bankrupt", "bankruptcy", "lost it all", "lost all my money")),
    "rejected": ("rejected", ("rejected", "rejection", "turned me down", "turned us down", "said no", "laughed at me", "didn't believe")),
    "sued": ("sued lawsuit", ("sued", "lawsuit", "sued me", "court", "legal battle")),
    "humiliated": ("humiliated embarrassed", ("humiliated", "embarrassed", "made fun of", "laughed at", "mocked")),
    "pushed_out": ("pushed out of company", ("pushed out", "forced out", "ousted", "took my company", "kicked me out")),
}

EXCLUDED_RE = re.compile(r"onchain\s*capital", re.IGNORECASE)
SHORT_CLIP_TITLE_RE = re.compile(r"#shorts|\bclip(s)?\b|\bhighlights?\b", re.IGNORECASE)


@dataclass
class Candidate:
    video_id: str
    title: str
    channel: str
    upload_date: str  # YYYYMMDD
    duration: float
    url: str


@dataclass
class Window:
    video: Candidate
    start: float
    end: float
    local_score: float
    text: str
    theme: str


class AIRateLimitError(RuntimeError):
    """Raised when the AI scorer/verifier is rate-limited or unavailable."""


@dataclass
class StoryCheckResult:
    passed: bool
    is_specific_incident: bool
    editorial_score: float
    other_party: str = ""
    incident: str = ""
    outcome: str = ""
    reason: str = ""


@dataclass
class FindResult:
    found: bool
    message: str
    video: Optional[Candidate] = None
    start: float = 0.0
    end: float = 0.0
    score: float = 0.0
    quote: str = ""
    person: str = ""
    theme: str = ""
    ai_calls: int = 0
    notes: List[str] = field(default_factory=list)


# ------------------------------------------------------------------ persistence
class OldInterviewStore:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.execute(
                """CREATE TABLE IF NOT EXISTS old_interview_seen (
                    key TEXT PRIMARY KEY,
                    video_id TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    start_s REAL,
                    end_s REAL,
                    person TEXT NOT NULL DEFAULT '',
                    theme TEXT NOT NULL DEFAULT '',
                    title TEXT NOT NULL DEFAULT '',
                    score REAL,
                    seen_at REAL NOT NULL
                )"""
            )
            c.execute(
                """CREATE TABLE IF NOT EXISTS old_interview_rotation (
                    key TEXT PRIMARY KEY,
                    value INTEGER NOT NULL,
                    updated_at REAL NOT NULL
                )"""
            )

    def _conn(self):
        conn = sqlite3.connect(str(self.db_path), timeout=30)
        conn.execute("PRAGMA journal_mode=WAL;")
        return _Closing(conn)

    def next_rotation(self) -> int:
        with self._conn() as c:
            row = c.execute("SELECT value FROM old_interview_rotation WHERE key='cursor'").fetchone()
            cur = int(row[0]) if row else 0
            c.execute(
                "INSERT INTO old_interview_rotation (key, value, updated_at) VALUES ('cursor', ?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at",
                (cur + 1, time.time()),
            )
        return cur

    def seen_video(self, video_id: str) -> bool:
        with self._conn() as c:
            return c.execute("SELECT 1 FROM old_interview_seen WHERE video_id=? LIMIT 1", (video_id,)).fetchone() is not None

    def seen_moment(self, video_id: str, start: float, end: float) -> bool:
        with self._conn() as c:
            rows = c.execute(
                "SELECT start_s, end_s FROM old_interview_seen WHERE video_id=? AND kind='moment'", (video_id,)
            ).fetchall()
        for s, e in rows:
            if s is None or e is None:
                continue
            overlap = min(end, e) - max(start, s)
            if overlap > 0 and overlap >= 0.3 * max(1.0, min(end - start, e - s)):
                return True
        return False

    def mark(self, video_id: str, kind: str, start: Optional[float] = None, end: Optional[float] = None,
             person: str = "", theme: str = "", title: str = "", score: Optional[float] = None) -> None:
        key = f"{kind}:{video_id}" if kind != "moment" else f"moment:{video_id}:{int(start or 0)}:{int(end or 0)}"
        with self._conn() as c:
            c.execute(
                "INSERT OR REPLACE INTO old_interview_seen (key, video_id, kind, start_s, end_s, person, theme, title, score, seen_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (key, video_id, kind, start, end, person, theme, title, score, time.time()),
            )

    def unmark_moment(self, video_id: str, start: float, end: float) -> int:
        """Remove a marked moment (e.g. when AI rate-limited during clip scoring)."""
        with self._conn() as c:
            rows = c.execute(
                "SELECT key, start_s, end_s FROM old_interview_seen WHERE video_id=? AND kind='moment'",
                (video_id,),
            ).fetchall()
            removed = 0
            for key, s, e in rows:
                if s is None or e is None:
                    continue
                if abs(float(s) - start) <= 2.0 and abs(float(e) - end) <= 2.0:
                    c.execute("DELETE FROM old_interview_seen WHERE key=?", (key,))
                    removed += 1
                    continue
                overlap = min(end, float(e)) - max(start, float(s))
                if overlap > 0 and overlap >= 0.3 * max(1.0, min(end - start, float(e) - float(s))):
                    c.execute("DELETE FROM old_interview_seen WHERE key=?", (key,))
                    removed += 1
            return removed


class _Closing:
    def __init__(self, conn):
        self.conn = conn

    def __enter__(self):
        return self.conn

    def __exit__(self, exc_type, exc, tb):
        try:
            if exc_type is None:
                self.conn.commit()
        finally:
            self.conn.close()
        return False


# ------------------------------------------------------------------ youtube access
def _ytdlp_base() -> List[str]:
    try:
        import yt_dlp  # noqa: F401
        cmd = [sys.executable, "-m", "yt_dlp", "--no-warnings", "--no-playlist"]
    except ImportError:
        cmd = ["yt-dlp", "--no-warnings", "--no-playlist"]
    if shutil.which("deno"):
        cmd += ["--js-runtimes", "deno"]
    if shutil.which("node"):
        cmd += ["--js-runtimes", "node"]
    cmd += ["--remote-components", "ejs:github"]
    cookies = os.environ.get("YT_COOKIES", "").strip()
    if cookies:
        cf = Path(tempfile.gettempdir()) / "clipcut_yt_cookies.txt"
        if not cf.exists():
            cf.write_text(cookies + "\n", encoding="utf-8")
            try:
                os.chmod(cf, 0o600)
            except OSError:
                pass
        cmd += ["--cookies", str(cf)]
    proxy = os.environ.get("YT_PROXY", "").strip()
    if proxy:
        cmd += ["--proxy", proxy]
    return cmd


# Same client order the clip pipeline uses for downloads: defaults first, then fallbacks that get
# past YouTube bot checks on datacenter IPs such as GitHub's runners.
YT_CLIENTS: Tuple[Optional[str], ...] = (
    None, "android_vr", "mweb", "web_embedded", "tv", "web_safari", "ios",
)


def _run_json(args: List[str], timeout: int = 35, clients: Sequence[Optional[str]] = (None,)) -> dict:
    errors: List[str] = []
    for pc in clients:
        extra = ["--extractor-args", f"youtube:player_client={pc}"] if pc else []
        try:
            p = subprocess.run(_ytdlp_base() + extra + args, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            errors.append(f"{pc or 'default'}: timed out")
            continue
        if p.returncode == 0 and p.stdout.strip():
            try:
                return json.loads(p.stdout)
            except ValueError:
                errors.append(f"{pc or 'default'}: invalid JSON")
                continue
        errors.append(f"{pc or 'default'}: " + (p.stderr or "yt-dlp failed").strip()[-200:])
    raise RuntimeError(" | ".join(errors)[-400:] or "yt-dlp failed")


def search_youtube(query: str, n: int = SEARCH_RESULTS) -> List[dict]:
    data = _run_json(["--flat-playlist", "-J", "--skip-download", f"ytsearch{n}:{query}"])
    return list(data.get("entries") or [])


def video_metadata(video_id: str) -> dict:
    return _run_json(["-J", "--skip-download", f"https://www.youtube.com/watch?v={video_id}"], clients=YT_CLIENTS)


def fetch_captions(meta: dict) -> Optional[List[dict]]:
    """Return caption words [{word,start,end}] from English manual or auto captions, or None."""
    tracks = []
    subs = meta.get("subtitles") or {}
    auto = meta.get("automatic_captions") or {}
    for lang in ("en", "en-US", "en-GB", "en-orig"):
        tracks += [f for f in subs.get(lang, []) if f.get("ext") == "json3"]
    for lang in ("en", "en-orig", "en-US", "en-GB"):
        tracks += [f for f in auto.get(lang, []) if f.get("ext") == "json3"]
    if not tracks:
        return None
    url = tracks[0]["url"]
    last = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            proxy = os.environ.get("YT_PROXY", "").strip()
            if proxy:
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({"http": proxy, "https": proxy}))
                raw = opener.open(req, timeout=30).read()
            else:
                raw = urllib.request.urlopen(req, timeout=30).read()
            return parse_json3(json.loads(raw))
        except Exception as exc:  # 429s are often transient
            last = exc
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"captions unavailable: {last}")


def parse_json3(data: dict) -> List[dict]:
    words: List[dict] = []
    for ev in data.get("events") or []:
        if ev.get("aAppend") or not ev.get("segs"):
            continue
        base = float(ev.get("tStartMs") or 0) / 1000.0
        dur = float(ev.get("dDurationMs") or 0) / 1000.0
        segs = ev["segs"]
        for i, s in enumerate(segs):
            txt = (s.get("utf8") or "").replace("\n", " ").strip()
            if not txt:
                continue
            st = base + float(s.get("tOffsetMs") or 0) / 1000.0
            if i + 1 < len(segs):
                en = base + float(segs[i + 1].get("tOffsetMs") or 0) / 1000.0
            else:
                en = base + dur
            if en <= st:
                en = st + 0.3
            speaker_change = bool(s.get("isSpeakerChange")) or txt.startswith(">>")
            txt = txt.replace(">>", "").strip()
            if txt:
                words.append({"word": txt, "start": st, "end": en, "speaker_change": speaker_change})
    return words


# ------------------------------------------------------------------ filters & local prescreen
def _parse_date(s: str) -> Optional[_dt.date]:
    try:
        return _dt.datetime.strptime(str(s), "%Y%m%d").date()
    except Exception:
        return None


def is_old_enough(upload_date: str, today: Optional[_dt.date] = None, min_age_days: int = MIN_AGE_DAYS) -> bool:
    d = _parse_date(upload_date)
    if d is None:
        return False
    today = today or _dt.date.today()
    return (today - d).days >= min_age_days


def person_in_video(person: str, meta: dict) -> bool:
    name = (person or "").lower().replace("shark tank", "").strip()
    if not name:
        return True
    hay = " ".join(str(meta.get(k) or "") for k in ("title", "channel", "uploader", "description")).lower()
    parts = [p for p in re.split(r"\s+", name) if len(p) > 1]
    if name in hay:
        return True
    # allow "MrBeast" style single names and last-name mentions in the title
    title = str(meta.get("title") or "").lower()
    return bool(parts) and parts[-1] in title and (len(parts) == 1 or parts[0] in hay)


def metadata_ok(meta: dict, today: Optional[_dt.date] = None) -> Tuple[bool, str]:
    title = str(meta.get("title") or "")
    channel = str(meta.get("channel") or meta.get("uploader") or "")
    if EXCLUDED_RE.search(title) or EXCLUDED_RE.search(channel):
        return False, "excluded channel"
    if meta.get("is_live") or meta.get("live_status") in ("is_live", "is_upcoming"):
        return False, "live"
    dur = float(meta.get("duration") or 0)
    if dur < MIN_DURATION_S:
        return False, "too short for a long-form interview"
    if dur > MAX_DURATION_S:
        return False, "too long"
    if not is_old_enough(str(meta.get("upload_date") or ""), today):
        return False, "not old enough"
    lang = str(meta.get("language") or "")
    if lang and not lang.lower().startswith("en"):
        return False, "not English"
    return True, ""


def _windows_from_words(words: Sequence[dict], theme_keys: Sequence[str]) -> List[Tuple[float, float, float, str]]:
    """Slide over caption words and score ~60-90 s windows locally by conflict keywords."""
    if not words:
        return []
    all_keys = set(k for _, keys in THEMES.values() for k in keys)
    theme_set = set(theme_keys)
    out = []
    n = len(words)
    i = 0
    step_s = 20.0
    next_start = words[0]["start"]
    while i < n:
        if words[i]["start"] < next_start:
            i += 1
            continue
        start = max(0.0, words[i]["start"] - WINDOW_BEFORE_S)
        j = i
        while j < n and words[j]["end"] < words[i]["start"] + WINDOW_AFTER_S:
            j += 1
        chunk = words[i:j]
        if not chunk:
            break
        text = " ".join(w["word"] for w in chunk)
        low = text.lower()
        score = 0.0
        for k in theme_set:
            score += 3.0 * low.count(k)
        for k in all_keys - theme_set:
            score += 1.0 * low.count(k)
        if re.search(r"\$\s?\d|\b\d+(?:\.\d+)?\s*(?:million|billion|thousand)\b", low):
            score += 1.5
        if re.search(r"\b(i|me|my)\b", low):
            score += 0.5
        end = chunk[-1]["end"]
        out.append((start, end, score, text))
        next_start = words[i]["start"] + step_s
        i += 1
    return out


CONFLICT_RE = re.compile(
    r"\b(fired|fire me|fire you|firing|betrayed|betray\w*|stabbed me in the back|backstab\w*|"
    r"cheated|ripped (?:me )?off|scammed|stole|stolen|sued|lawsuit|rejected|rejection|turned (?:me|us) down|"
    r"humiliated|humiliation|embarrassed|mocked|pushed out|forced out|ousted|kicked (?:me )?out|lost everything|"
    r"lost it all|bankrupt\w*|shut (?:me|us) out|passed on (?:me|us)|said no to (?:me|us)|laughed at (?:me|us)|"
    r"didn't believe in (?:me|us)|took (?:my|our) company|replaced me)\b",
    re.IGNORECASE,
)


def moment_has_conflict(text: str) -> bool:
    """The clip itself must tell a conflict story (fired, betrayed, cheated, rejected, sued...)."""
    return bool(CONFLICT_RE.search(text or ""))


_OTHER_PARTY_RE = re.compile(
    r"\b(he|she|they|him|her|them|his|their|boss|partner|co-?founder|cofounder|board|"
    r"ceo|cfo|cto|investor|investors|manager|agent|producer|studio|network|company|bank|"
    r"client|customer|lawyer|attorney|judge|friend|brother|sister|father|dad|mother|mom|"
    r"wife|husband|team|guy|guys|exec|executive|president|chairman|owner|label|publisher|"
    r"vc|coach|director|commissioner|editor)\b",
    re.IGNORECASE,
)

_INCIDENT_ACTION_RE = re.compile(
    r"\b(told (?:me|us|him|her|them)|said to (?:me|us|him|her)|called (?:me|us|him|her)|"
    r"walked (?:in|into|out)|fired (?:me|us|him|her|them)|fire (?:me|you|him|her|us)|"
    r"sued (?:me|us|him|her|them)|stole|stolen|took (?:my|our|the|his|her)|"
    r"cheated (?:me|us|him|her)|betrayed (?:me|us|him|her)|stabbed (?:me|us|him|her)|"
    r"ripped (?:me|us|him|her) off|scammed (?:me|us|him|her)|ousted|forced (?:me|us|him|her) out|"
    r"pushed (?:me|us|him|her) out|kicked (?:me|us|him|her) out|replaced (?:me|us|him|her)|"
    r"turned (?:me|us|him|her) down|shut (?:me|us|him|her) out|passed on (?:me|us|him|her)|"
    r"laughed at (?:me|us|him|her)|refused to|owed (?:me|us|him|her)|never paid|didn['’]t pay|"
    r"cut (?:me|us|him|her) out|dropped (?:me|us|him|her)|locked (?:me|us|him|her) out|"
    r"went behind (?:my|our)|cancelled|canceled|rejected (?:me|us|him|her)|threatened|"
    r"blacklisted|humiliated (?:me|us|him|her)|mocked (?:me|us|him|her)|let (?:me|us|him|her) go|"
    r"terminated (?:me|us|him|her))\b",
    re.IGNORECASE,
)

_LIFE_LESSON_RE = re.compile(
    r"\b(real lesson|carried forward|power of broke|live a good life|can money buy|"
    r"never was miserable|reason to smile|when you['’]re broke|one direction you can go|"
    r"positive about it|stay positive|the lesson is|that['’]s why you should|mindset is)\b",
    re.IGNORECASE,
)


def has_specific_incident_signals(text: str) -> Tuple[bool, str]:
    """Deterministic pre-filter: require conflict language + another party acting on the speaker,
    rejecting passive general life-lesson reflections (e.g. 'I got fired... never was miserable')."""
    t = (text or "").strip()
    if not t or not moment_has_conflict(t):
        return False, "no conflict story language"
    has_other = bool(_OTHER_PARTY_RE.search(t))
    has_action = bool(_INCIDENT_ACTION_RE.search(t))
    if not (has_other and has_action):
        return False, "no specific incident where another party acted on the person"
    lesson_hits = len(_LIFE_LESSON_RE.findall(t))
    if lesson_hits >= 2 and not re.search(
        r"\b(fired me|fire me|fire you|betrayed me|cheated me|sued me|stole|told me|kicked me out|pushed me out|forced me out|turned me down|turned us down|replaced me|shut me out)\b",
        t,
        re.IGNORECASE,
    ):
        return False, "general life lesson rather than a specific conflict incident"
    return True, ""


def verify_old_interview_story(
    text: str,
    *,
    title: str = "",
    channel: str = "",
    duration_s: float = 0.0,
    words: Sequence = (),
    llm_fn: Optional[Callable] = None,
) -> StoryCheckResult:
    """Ask the AI detector to verify and score the EXACT final clip transcript.

    Requires:
    - duration strictly under 60 s (when duration_s > 0)
    - a specific incident where another party did something to the speaker/subject
    - a clear outcome, all supported by the transcript itself (no general life lessons)
    - editorial score computed from the AI's scores on these exact final words.

    Raises AIRateLimitError if the AI is unavailable or rate-limited (never uses a local backup).
    """
    from .llm import call_llm_json
    from .moments import _clamp_score, _extract_opening_sentence
    from .ranking import score_moment_editorial

    clean = (text or "").strip()
    if not clean:
        return StoryCheckResult(False, False, 0.0, reason="empty transcript")
    if duration_s and duration_s >= MAX_CLIP_DURATION_S:
        return StoryCheckResult(False, False, 0.0, reason=f"clip duration {duration_s:.1f}s is not under 60s")
    ok_sig, why_sig = has_specific_incident_signals(clean)
    if not ok_sig:
        return StoryCheckResult(False, False, 0.0, reason=why_sig)

    system = (
        "You are a strict clipping editor evaluating ONE final short-form clip transcript for an "
        "old-interview conflict series (style of @quazinov on X).\n\n"
        "You MUST judge ONLY the exact transcript words given — never assume context outside them.\n\n"
        "PASS (is_specific_incident: true) ONLY IF ALL THREE ARE EXPLICITLY IN THIS TRANSCRIPT:\n"
        "1. A specific, concrete incident (not a vague summary or passing mention).\n"
        "2. Another party (a named person, boss, partner, co-founder, investor, board, company, network, "
        "bank, client, etc.) did something to the speaker/subject (fired, betrayed, cheated, humiliated, "
        "rejected, sued, pushed out, shut out, ripped off, replaced).\n"
        "3. A clear outcome or consequence stated in the transcript.\n\n"
        "REJECT (is_specific_incident: false) IF:\n"
        "- It is a general life lesson, mindset reflection, or motivational advice (for example: "
        "'I was broke, I got fired, lost most of our money, but I never was miserable, that was a real lesson...').\n"
        "- It merely drops a keyword like 'fired' or 'broke' in passing without telling the actual incident.\n"
        "- No other party's concrete action is described, or there is no clear outcome.\n\n"
        "Also score this EXACT final clip (0-10 each) on standalone_score, hook_score, and shareability_score. "
        "Score 8.5-10 ONLY if this exact clip opens strong on the first line, stands alone for a cold viewer on X, "
        "and lands a real conflict story with emotional/financial stakes. Score below 8.0 if it is flat, rambling, "
        "cuts off before the payoff, or is generic advice.\n\n"
        'Return strict JSON: {"is_specific_incident": bool, "other_party": str, "incident": str, '
        '"outcome": str, "reason": str, "standalone_score": 0-10, "hook_score": 0-10, "shareability_score": 0-10}'
    )
    user = (
        f"Source title: {title or 'Unknown'}\n"
        f"Show/channel: {channel or 'Unknown'}\n"
        f"Final clip length: {duration_s:.1f}s\n\n"
        f"Exact final clip transcript:\n{clean}"
    )

    def _valid(parsed: object) -> bool:
        return isinstance(parsed, dict) and "is_specific_incident" in parsed

    caller = llm_fn or call_llm_json
    try:
        parsed = caller(system, user, validator=_valid) if llm_fn is None else caller(system, user)
    except Exception as exc:
        raise AIRateLimitError(f"AI story verification unavailable: {str(exc)[:180]}") from exc
    if not _valid(parsed):
        raise AIRateLimitError("AI story verification returned invalid JSON")

    is_inc = bool(parsed.get("is_specific_incident"))
    other_party = str(parsed.get("other_party") or "").strip()
    incident = str(parsed.get("incident") or "").strip()
    outcome = str(parsed.get("outcome") or "").strip()
    reason = str(parsed.get("reason") or "").strip()

    try:
        st = _clamp_score(parsed.get("standalone_score", 0.0), "standalone_score")
        hk = _clamp_score(parsed.get("hook_score", 0.0), "hook_score")
        sh = _clamp_score(parsed.get("shareability_score", 0.0), "shareability_score")
    except Exception:
        st = hk = sh = 0.0

    ed = score_moment_editorial(
        verbatim_transcript=clean,
        opening_sentence=_extract_opening_sentence(clean),
        standalone_score=st,
        hook_score=hk,
        shareability_score=sh,
        clip_words=words,
    ).editorial_score

    passed = bool(is_inc and other_party and outcome)
    if not passed and not reason:
        reason = "not a specific conflict incident with another party and clear outcome"
    return StoryCheckResult(
        passed=passed,
        is_specific_incident=is_inc,
        editorial_score=round(float(ed), 2),
        other_party=other_party,
        incident=incident,
        outcome=outcome,
        reason=reason,
    )


def transcript_from_words(words: Sequence[dict], offset: float = 0.0):
    from .transcribe import Segment, TranscriptResult, WordToken
    toks = []
    for idx, w in enumerate(words):
        toks.append(WordToken(id=idx, word=w["word"], start=max(0.0, w["start"] - offset), end=max(0.0, w["end"] - offset)))
    segs = []
    cur: List[WordToken] = []
    for t, w in zip(toks, words):
        if cur and (w.get("speaker_change") or len(cur) >= 25 or t.start - cur[-1].end > 2.0):
            segs.append(cur)
            cur = []
        cur.append(t)
    if cur:
        segs.append(cur)
    segments = [
        Segment(id=k, start=s[0].start, end=s[-1].end, text=" ".join(x.word for x in s),
                word_start_id=s[0].id, word_end_id=s[-1].id)
        for k, s in enumerate(segs)
    ]
    return TranscriptResult(words=toks, segments=segments, engine="youtube_captions",
                            full_text=" ".join(t.word for t in toks))


def fmt_ts(seconds: float) -> str:
    s = int(max(0, seconds))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m}:{sec:02d}"


def pretty_date(yyyymmdd: str) -> str:
    d = _parse_date(yyyymmdd)
    return d.strftime("%-d %b %Y") if d else (yyyymmdd or "unknown date")


# ------------------------------------------------------------------ rotation
def pick_targets(cursor: int, name: str = "", rng: Optional[random.Random] = None) -> List[Tuple[str, str]]:
    """Rotate deterministically through people x themes; a named person rotates through themes."""
    themes = list(THEMES)
    targets = []
    if name:
        for k in range(MAX_SEARCHES):
            th = themes[(cursor + k) % len(themes)]
            targets.append((name.strip(), th))
        return targets
    n_people = len(PEOPLE)
    for k in range(MAX_SEARCHES):
        idx = cursor * MAX_SEARCHES + k
        person = PEOPLE[(idx * 7) % n_people]  # 7 and n_people coprime-ish spread
        th = themes[(idx // 2 + cursor) % len(themes)]
        targets.append((person, th))
    # small shuffle so consecutive requests are not predictable, seeded by cursor for reproducibility
    r = rng or random.Random(cursor)
    r.shuffle(targets)
    return targets


# ------------------------------------------------------------------ main discovery
def find_old_interview(
    db_path: str | Path,
    name: str = "",
    *,
    search_fn: Callable[[str, int], List[dict]] = search_youtube,
    metadata_fn: Callable[[str], dict] = video_metadata,
    captions_fn: Callable[[dict], Optional[List[dict]]] = fetch_captions,
    detect_fn: Optional[Callable] = None,
    verify_fn: Optional[Callable] = None,
    today: Optional[_dt.date] = None,
    bar: Optional[float] = None,
) -> FindResult:
    from .moments import detect_moments, get_last_detection_stats
    from .ranking import min_qualifying_score

    detect = detect_fn or detect_moments
    bar = min_qualifying_score() if bar is None else float(bar)
    store = OldInterviewStore(db_path)
    cursor = store.next_rotation()
    targets = pick_targets(cursor, name)
    notes: List[str] = []
    ai_calls = 0
    meta_lookups = 0
    caption_fetches = 0
    caption_errors = 0
    checked_ids: set = set()
    best: Optional[Tuple[float, Window, object]] = None
    examined: List[str] = []

    windows: List[Window] = []
    for person, theme in targets:
        phrase = THEMES[theme][0]
        query = f"{person} interview {phrase}"
        try:
            entries = search_fn(query, SEARCH_RESULTS)
        except Exception as exc:
            notes.append(f"search failed for {person}: {str(exc)[:120]}")
            continue
        for e in entries:
            if meta_lookups >= MAX_METADATA_LOOKUPS or caption_fetches >= MAX_CAPTION_FETCHES:
                break
            vid = str(e.get("id") or "")
            if not vid or vid in checked_ids:
                continue
            checked_ids.add(vid)
            if store.seen_video(vid):
                continue
            title = str(e.get("title") or "")
            channel = str(e.get("channel") or e.get("uploader") or "")
            if EXCLUDED_RE.search(title) or EXCLUDED_RE.search(channel):
                continue
            dur = e.get("duration")
            if dur is not None and (float(dur) < MIN_DURATION_S or float(dur) > MAX_DURATION_S):
                continue
            meta_lookups += 1
            try:
                meta = metadata_fn(vid)
            except Exception as exc:
                notes.append(f"metadata failed {vid}: {str(exc)[:100]}")
                continue
            ok, why = metadata_ok(meta, today)
            if not ok:
                if why in ("too short for a long-form interview", "excluded channel"):
                    store.mark(vid, "rejected", title=title)
                continue
            if not person_in_video(person, meta):
                # Search results often drift to other guests; only use interviews that are actually about this person.
                continue
            caption_fetches += 1
            try:
                words = captions_fn(meta)
            except Exception as exc:
                caption_errors += 1
                notes.append(f"captions failed {vid}: {str(exc)[:100]}")
                continue
            if not words or len(words) < 500:
                store.mark(vid, "no_captions", title=title)
                continue
            cand = Candidate(
                video_id=vid,
                title=str(meta.get("title") or title),
                channel=str(meta.get("channel") or meta.get("uploader") or channel),
                upload_date=str(meta.get("upload_date") or ""),
                duration=float(meta.get("duration") or 0),
                url=f"https://www.youtube.com/watch?v={vid}",
            )
            examined.append(vid)
            local = _windows_from_words(words, THEMES[theme][1])
            local = [w for w in local if w[2] >= 3.0 and has_specific_incident_signals(w[3])[0]]
            local.sort(key=lambda w: w[2], reverse=True)
            picked: List[Tuple[float, float, float, str]] = []
            for w in local:
                if any(min(w[1], p[1]) - max(w[0], p[0]) > 20 for p in picked):
                    continue
                if store.seen_moment(vid, w[0], w[1]):
                    continue
                picked.append(w)
                if len(picked) >= MAX_WINDOWS_PER_VIDEO:
                    break
            for s, en, sc, text in picked:
                win_words = [w for w in words if w["end"] >= s and w["start"] <= en]
                windows.append(Window(cand, s, en, sc, text, theme))
                windows[-1].__dict__["_words"] = win_words
                windows[-1].__dict__["_person"] = person
        if caption_fetches >= MAX_CAPTION_FETCHES or meta_lookups >= MAX_METADATA_LOOKUPS:
            break

    windows.sort(key=lambda w: w.local_score, reverse=True)
    ai_failed = False
    for win in windows:
        if ai_calls >= MAX_AI_CALLS:
            break
        tx = transcript_from_words(win.__dict__["_words"], offset=win.start)
        ai_calls += 1
        try:
            moments = detect(tx, title=win.video.title, channel=win.video.channel, max_moments=3)
        except Exception as exc:
            notes.append(f"scoring failed: {str(exc)[:120]}")
            ai_failed = True
            continue
        stats = get_last_detection_stats() if detect_fn is None else {}
        if stats.get("heuristic_used"):
            # Backup heuristic scores can push banter over the bar; never use them to pick an old interview.
            ai_failed = True
            notes.append("AI scoring unavailable (limit hit); backup scorer ignored")
            break
        verifier = verify_fn if verify_fn is not None else (verify_old_interview_story if detect_fn is None else None)
        for m in moments:
            quote_txt = (m.verbatim_transcript or "").strip()
            abs_start = win.start + float(m.start_s)
            abs_end = win.start + float(m.end_s)
            dur_s = abs_end - abs_start
            if dur_s >= MAX_CLIP_DURATION_S:
                notes.append(f"skipped {win.video.video_id}: moment {dur_s:.1f}s is not under 60s")
                continue
            ok_inc, why_inc = has_specific_incident_signals(quote_txt)
            if not ok_inc:
                notes.append(f"skipped {win.video.video_id}: {why_inc}")
                continue
            sc = float(m.editorial_score)
            if sc < bar:
                continue
            if store.seen_moment(win.video.video_id, abs_start, abs_end):
                continue
            if verifier is not None:
                if ai_calls >= MAX_AI_CALLS:
                    break
                ai_calls += 1
                try:
                    chk = verifier(quote_txt, title=win.video.title, channel=win.video.channel, duration_s=dur_s)
                except AIRateLimitError as exc:
                    ai_failed = True
                    notes.append(str(exc)[:120])
                    break
                if not chk.passed or chk.editorial_score < bar:
                    notes.append(
                        f"skipped {win.video.video_id}: story verify failed "
                        f"(incident={chk.is_specific_incident}, score={chk.editorial_score:.1f}, {chk.reason[:80]})"
                    )
                    continue
                sc = float(chk.editorial_score)
            if sc >= bar and (best is None or sc > best[0]):
                best = (sc, win, (m, abs_start, abs_end))
        if ai_failed:
            break

    person_label = name.strip() if name else ""
    if best is not None:
        sc, win, (m, a_s, a_e) = best
        store.mark(win.video.video_id, "moment", a_s, a_e, person=win.__dict__.get("_person", ""),
                   theme=win.theme, title=win.video.title, score=sc)
        quote = (m.verbatim_transcript or "").strip()
        who = person_label or win.__dict__.get("_person", "")
        msg = (
            f"Old interview find{' for ' + who if who else ''}:\n"
            f"Show/channel: {win.video.channel}\n"
            f"Video: {win.video.title}\n"
            f"Uploaded: {pretty_date(win.video.upload_date)}\n"
            f"Link: {win.video.url}\n"
            f"Moment: {fmt_ts(a_s)} to {fmt_ts(a_e)} (score {sc:.1f}/100)\n"
            f"Quote: \"{quote[:300]}\"\n\n"
            "Sending it through the clip pipeline now."
        )
        return FindResult(True, msg, win.video, a_s, a_e, sc, quote, who, win.theme, ai_calls, notes)

    # Nothing qualified: remember examined videos that were fully scored so we don't re-check them,
    # unless the AI failed (then retry them next time).
    if not ai_failed:
        scored_ids = {w.video.video_id for w in windows}
        for vid in scored_ids:
            store.mark(vid, "checked")
    target_txt = ", ".join(f"{p} ({THEMES[t][0]})" for p, t in targets)
    meta_failures = sum(1 for n in notes if n.startswith("metadata failed"))
    if meta_failures and not windows and not examined:
        msg = ("YouTube refused to give me the details of the old interviews I found this time, so I couldn't check them. "
               "Nothing was sent. Try /oldinterview again in a bit.")
    elif caption_errors and not windows:
        msg = ("I couldn't read the captions of the old interviews I found this time (YouTube refused the caption download). "
               "Nothing was sent. Try /oldinterview again in a bit.")
    elif ai_failed:
        msg = ("The AI limit was hit while scoring old interviews, so I couldn't judge them properly. "
               "Nothing was sent and the bar was not lowered. Try /oldinterview later.")
    else:
        msg = (f"No old interview passed the {bar:g}/100 bar this time. I looked at: {target_txt}. "
               "Nothing was sent and the bar was not lowered. Send /oldinterview again to try other people and themes.")
    return FindResult(False, msg, ai_calls=ai_calls, notes=notes)
