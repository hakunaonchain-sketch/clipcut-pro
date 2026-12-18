"""Compliant Automated Source-Monitoring Module.

Uses ONLY legitimate public access:
- Primary: Official public YouTube channel Atom/RSS feeds
  (https://www.youtube.com/feeds/videos.xml?channel_id=...).
- Optional: Official YouTube Data API v3 when YOUTUBE_API_KEY is configured, for exact video
  duration filtering.
- Zero unauthorized scraping; respects platform terms and content permissions.
- Strict duplicate protection (video_id primary key in SQLite).
- Processing-limit guardrails: NEVER auto-downloads or auto-processes every video; returns
  ranked notification candidates capped by max_alerts_per_run.
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
import time
import xml.etree.ElementTree as ET
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import requests


ATOM_NS = {
    "atom": "http://www.w3.org/2005/Atom",
    "yt": "http://www.youtube.com/xml/schemas/2015",
    "media": "http://search.yahoo.com/mrss/",
}

DEFAULT_SEED_PATH = Path(__file__).resolve().parent / "sources_seed.json"

# Niche weights defaulting to Hakuna's core finance/crypto/business focus while supporting all 8 niches
DEFAULT_NICHE_WEIGHTS: Dict[str, float] = {
    "finance and investing": 1.35,
    "crypto and web3": 1.35,
    "business and entrepreneurship": 1.30,
    "ai and technology": 1.15,
    "psychology and human behaviour": 1.05,
    "interesting interviews and conversations": 1.05,
    "sports and athletes": 1.00,
    "entertainment and culture": 0.95,
}

LONGFORM_SIGNALS_RE = re.compile(
    r"\b(?:podcast|interview|full episode|ep\.?\s*\d+|conversation|q&a|deep dive|talks|confession|story)\b",
    re.IGNORECASE,
)

SHORT_TITLE_RE = re.compile(r"(?:#shorts?\b|\(short\)|\[short\])", re.IGNORECASE)


@dataclass
class MonitoredSource:
    channel_id: str
    channel_name: str
    youtube_url: str
    niche: str
    x_account: str = ""
    priority: int = 3  # 1 (lowest) to 5 (highest)
    enabled: bool = True


@dataclass
class DiscoveredVideo:
    video_id: str
    title: str
    url: str
    channel_name: str
    channel_id: str
    niche: str
    published_at: str
    suitability_score: float
    duration_seconds: Optional[int] = None
    status: str = "new"

    def to_dict(self) -> dict:
        return {
            "video_id": self.video_id,
            "title": self.title,
            "url": self.url,
            "channel_name": self.channel_name,
            "channel_id": self.channel_id,
            "niche": self.niche,
            "published_at": self.published_at,
            "suitability_score": round(self.suitability_score, 2),
            "duration_seconds": self.duration_seconds,
            "status": self.status,
        }


def parse_atom_feed(xml_text: str, source: MonitoredSource) -> List[Dict[str, str]]:
    """Parse official YouTube channel Atom XML into normalized video entries."""
    root = ET.fromstring(xml_text)
    entries: List[Dict[str, str]] = []
    for entry in root.findall("atom:entry", ATOM_NS):
        vid_el = entry.find("yt:videoId", ATOM_NS)
        title_el = entry.find("atom:title", ATOM_NS)
        pub_el = entry.find("atom:published", ATOM_NS)
        link_el = entry.find("atom:link", ATOM_NS)
        vid = (vid_el.text or "").strip() if vid_el is not None else ""
        if not vid:
            continue
        url = (link_el.attrib.get("href") or f"https://www.youtube.com/watch?v={vid}") if link_el is not None else f"https://www.youtube.com/watch?v={vid}"
        entries.append(
            {
                "video_id": vid,
                "title": (title_el.text or "").strip() if title_el is not None else "",
                "url": url,
                "published_at": (pub_el.text or "").strip() if pub_el is not None else "",
                "channel_id": source.channel_id,
                "channel_name": source.channel_name,
                "niche": source.niche,
            }
        )
    return entries


def is_likely_longform(
    url: str,
    title: str,
    duration_seconds: Optional[int] = None,
    min_duration_seconds: int = 600,
) -> bool:
    """Filter out YouTube Shorts and sub-threshold short clips when duration is known."""
    if "/shorts/" in (url or "").lower():
        return False
    if SHORT_TITLE_RE.search(title or ""):
        return False
    if duration_seconds is not None and duration_seconds < min_duration_seconds:
        return False
    return True


def score_video_suitability(
    title: str,
    niche: str,
    channel_priority: int,
    published_at: str,
    duration_seconds: Optional[int] = None,
    niche_weights: Optional[Dict[str, float]] = None,
) -> float:
    """Compute a 0-100 clip-suitability priority score for a newly uploaded video."""
    weights = niche_weights or DEFAULT_NICHE_WEIGHTS
    niche_mult = weights.get((niche or "").strip().lower(), 1.0)
    base = 40.0 + (max(1, min(5, int(channel_priority))) * 8.0)  # 48..80

    if LONGFORM_SIGNALS_RE.search(title or ""):
        base += 8.0
    if duration_seconds is not None and duration_seconds >= 1200:
        base += 6.0

    # Mild recency boost for uploads within last 48h
    if published_at:
        try:
            dt = datetime.fromisoformat(published_at.replace("Z", "+00:00"))
            age_h = max(0.0, (datetime.now(timezone.utc) - dt).total_seconds() / 3600.0)
            if age_h <= 24:
                base += 6.0
            elif age_h <= 72:
                base += 3.0
        except ValueError:
            pass

    return round(max(0.0, min(100.0, base * niche_mult)), 2)


def _parse_iso8601_duration(dur: str) -> Optional[int]:
    m = re.match(r"^PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?$", dur or "")
    if not m:
        return None
    h, mn, s = (int(x or 0) for x in m.groups())
    return h * 3600 + mn * 60 + s


def fetch_durations_youtube_api(video_ids: List[str], api_key: str) -> Dict[str, int]:
    """Optional official YouTube Data API v3 lookup for exact video durations."""
    if not video_ids or not api_key:
        return {}
    out: Dict[str, int] = {}
    for i in range(0, len(video_ids), 50):
        batch = video_ids[i : i + 50]
        resp = requests.get(
            "https://www.googleapis.com/youtube/v3/videos",
            params={"part": "contentDetails", "id": ",".join(batch), "key": api_key},
            timeout=20,
        )
        if resp.status_code != 200:
            continue
        for item in resp.json().get("items") or []:
            vid = item.get("id")
            sec = _parse_iso8601_duration((item.get("contentDetails") or {}).get("duration", ""))
            if vid and sec is not None:
                out[vid] = sec
    return out


class SourceMonitor:
    """Persistent SQLite source & seen-video monitor with manual CRUD and guardrails."""

    def __init__(
        self,
        db_path: str | Path,
        seed_path: Optional[str | Path] = DEFAULT_SEED_PATH,
        niche_weights: Optional[Dict[str, float]] = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.niche_weights = niche_weights or DEFAULT_NICHE_WEIGHTS
        self._init_db()
        if seed_path and Path(seed_path).exists() and self.count_sources() == 0:
            self.load_seed(seed_path)

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(str(self.db_path), timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        try:
            yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sources (
                    channel_id TEXT PRIMARY KEY,
                    channel_name TEXT NOT NULL,
                    youtube_url TEXT NOT NULL,
                    niche TEXT NOT NULL,
                    x_account TEXT NOT NULL DEFAULT '',
                    priority INTEGER NOT NULL DEFAULT 3,
                    enabled INTEGER NOT NULL DEFAULT 1,
                    added_at REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS seen_videos (
                    video_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    url TEXT NOT NULL,
                    channel_name TEXT NOT NULL,
                    channel_id TEXT NOT NULL,
                    niche TEXT NOT NULL,
                    published_at TEXT NOT NULL,
                    suitability_score REAL NOT NULL DEFAULT 0.0,
                    duration_seconds INTEGER,
                    status TEXT NOT NULL DEFAULT 'new',
                    seen_at REAL NOT NULL
                )
                """
            )
            conn.commit()

    def count_sources(self) -> int:
        with self._connect() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM sources").fetchone()[0])

    def load_seed(self, seed_path: str | Path) -> int:
        data = json.loads(Path(seed_path).read_text(encoding="utf-8"))
        sources = data.get("sources") or []
        now = time.time()
        inserted = 0
        with self._connect() as conn:
            for item in sources:
                cid = str(item.get("youtube_channel_id") or "").strip()
                if not cid:
                    continue
                niche = str(item.get("main_niche") or item.get("category") or "General").strip()
                prio = 4 if niche.lower() in ("finance and investing", "crypto and web3", "business and entrepreneurship") else 3
                conn.execute(
                    """
                    INSERT OR IGNORE INTO sources
                    (channel_id, channel_name, youtube_url, niche, x_account, priority, enabled, added_at)
                    VALUES (?, ?, ?, ?, ?, ?, 1, ?)
                    """,
                    (
                        cid,
                        str(item.get("channel_name") or cid),
                        str(item.get("youtube_channel_url") or f"https://www.youtube.com/channel/{cid}"),
                        niche,
                        str(item.get("x_account") or ""),
                        prio,
                        now,
                    ),
                )
                inserted += 1
            conn.commit()
        return inserted

    def add_source(
        self,
        channel_id: str,
        channel_name: str,
        youtube_url: str,
        niche: str,
        priority: int = 3,
        x_account: str = "",
    ) -> MonitoredSource:
        cid = channel_id.strip()
        prio = max(1, min(5, int(priority)))
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO sources (channel_id, channel_name, youtube_url, niche, x_account, priority, enabled, added_at)
                VALUES (?, ?, ?, ?, ?, ?, 1, ?)
                ON CONFLICT(channel_id) DO UPDATE SET
                    channel_name=excluded.channel_name,
                    youtube_url=excluded.youtube_url,
                    niche=excluded.niche,
                    x_account=excluded.x_account,
                    priority=excluded.priority,
                    enabled=1
                """,
                (cid, channel_name.strip(), youtube_url.strip(), niche.strip(), x_account.strip(), prio, time.time()),
            )
            conn.commit()
        return MonitoredSource(cid, channel_name.strip(), youtube_url.strip(), niche.strip(), x_account.strip(), prio, True)

    def remove_source(self, identifier: str) -> bool:
        ident = (identifier or "").strip()
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM sources WHERE channel_id = ? OR LOWER(channel_name) = LOWER(?)",
                (ident, ident),
            )
            conn.commit()
            return cur.rowcount > 0

    def set_priority(self, identifier: str, priority: int) -> bool:
        ident = (identifier or "").strip()
        prio = max(1, min(5, int(priority)))
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE sources SET priority = ? WHERE channel_id = ? OR LOWER(channel_name) = LOWER(?)",
                (prio, ident, ident),
            )
            conn.commit()
            return cur.rowcount > 0

    def list_sources(self, only_enabled: bool = True) -> List[MonitoredSource]:
        with self._connect() as conn:
            q = "SELECT * FROM sources"
            if only_enabled:
                q += " WHERE enabled = 1"
            q += " ORDER BY priority DESC, niche ASC, channel_name ASC"
            rows = conn.execute(q).fetchall()
            return [
                MonitoredSource(
                    channel_id=r["channel_id"],
                    channel_name=r["channel_name"],
                    youtube_url=r["youtube_url"],
                    niche=r["niche"],
                    x_account=r["x_account"],
                    priority=int(r["priority"]),
                    enabled=bool(r["enabled"]),
                )
                for r in rows
            ]

    def is_video_seen(self, video_id: str) -> bool:
        with self._connect() as conn:
            row = conn.execute("SELECT 1 FROM seen_videos WHERE video_id = ?", (video_id,)).fetchone()
            return row is not None

    def mark_video_status(self, video_id: str, status: str) -> None:
        with self._connect() as conn:
            conn.execute("UPDATE seen_videos SET status = ? WHERE video_id = ?", (status, video_id))
            conn.commit()

    def check_sources(
        self,
        max_alerts_per_run: int = 10,
        min_duration_seconds: int = 600,
        feed_fetcher: Optional[Callable[[str], str]] = None,
        duration_lookup: Optional[Callable[[List[str]], Dict[str, int]]] = None,
    ) -> List[DiscoveredVideo]:
        """Poll official YouTube Atom RSS feeds, suppress duplicates, filter Shorts,
        score clip suitability, and return up to max_alerts_per_run candidates (never auto-downloads)."""
        sources = self.list_sources(only_enabled=True)
        raw_new: List[Tuple[dict, MonitoredSource]] = []

        def _default_fetch(cid: str) -> str:
            url = f"https://www.youtube.com/feeds/videos.xml?channel_id={cid}"
            r = requests.get(url, timeout=15, headers={"User-Agent": "ClipCutProMonitor/1.0"})
            r.raise_for_status()
            return r.text

        fetcher = feed_fetcher or _default_fetch
        for src in sources:
            try:
                xml_text = fetcher(src.channel_id)
                entries = parse_atom_feed(xml_text, src)
            except Exception:
                continue
            for e in entries:
                if not self.is_video_seen(e["video_id"]):
                    raw_new.append((e, src))

        if not raw_new:
            return []

        # Optional official YouTube Data API v3 duration lookup
        durations: Dict[str, int] = {}
        yt_key = (os.environ.get("YOUTUBE_API_KEY") or "").strip()
        all_ids = [e["video_id"] for e, _ in raw_new]
        if duration_lookup is not None:
            durations = duration_lookup(all_ids)
        elif yt_key:
            try:
                durations = fetch_durations_youtube_api(all_ids, yt_key)
            except Exception:
                durations = {}

        discovered: List[DiscoveredVideo] = []
        now = time.time()
        with self._connect() as conn:
            for e, src in raw_new:
                vid = e["video_id"]
                dur_s = durations.get(vid)
                longform = is_likely_longform(e["url"], e["title"], dur_s, min_duration_seconds=min_duration_seconds)
                score = score_video_suitability(
                    title=e["title"],
                    niche=src.niche,
                    channel_priority=src.priority,
                    published_at=e["published_at"],
                    duration_seconds=dur_s,
                    niche_weights=self.niche_weights,
                )
                status = "new" if longform else "skipped_short"
                # Strict duplicate protection via INSERT OR IGNORE on PRIMARY KEY(video_id)
                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO seen_videos
                    (video_id, title, url, channel_name, channel_id, niche, published_at,
                     suitability_score, duration_seconds, status, seen_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        vid, e["title"], e["url"], src.channel_name, src.channel_id,
                        src.niche, e["published_at"], score, dur_s, status, now,
                    ),
                )
                if cur.rowcount > 0 and longform:
                    discovered.append(
                        DiscoveredVideo(
                            video_id=vid,
                            title=e["title"],
                            url=e["url"],
                            channel_name=src.channel_name,
                            channel_id=src.channel_id,
                            niche=src.niche,
                            published_at=e["published_at"],
                            suitability_score=score,
                            duration_seconds=dur_s,
                            status="new",
                        )
                    )
            conn.commit()

        discovered.sort(key=lambda d: (d.suitability_score, d.published_at), reverse=True)
        return discovered[: max(1, int(max_alerts_per_run))]


def main() -> None:
    db = os.environ.get("CLIPENGINE_DB", "store/clipengine.sqlite")
    mon = SourceMonitor(db)
    found = mon.check_sources(max_alerts_per_run=int(os.environ.get("MAX_ALERTS_PER_RUN", "10")))
    print(f"Checked {mon.count_sources()} source(s); found {len(found)} new long-form video(s).")
    for v in found:
        print(f"- [{v.suitability_score:.1f}] {v.channel_name}: {v.title} ({v.url})")
    chat_id = (os.environ.get("ALLOWED_USER_ID") or "").strip()
    if found and chat_id and os.environ.get("TELEGRAM_BOT_TOKEN"):
        from tradeedit import tg
        tg.send_message(int(chat_id), f"Source Monitor: found {len(found)} new long-form video(s) (nothing auto-downloaded):")
        for v in found:
            kb = {"inline_keyboard": [[{"text": "Queue for Clipping", "callback_data": f"ce:qvid:{v.video_id}"}]]}
            tg.send_message(
                int(chat_id),
                f"[{v.suitability_score:.1f}] {v.channel_name} ({v.niche})\n{v.title}\n{v.url}",
                reply_markup=kb,
            )


if __name__ == "__main__":
    main()
