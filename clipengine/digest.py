"""Daily Clipping Assistant & Telegram Digest (Strict Human-in-the-Loop)."""
from __future__ import annotations

import os
import sqlite3
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional

from .captions import generate_caption
from .ingest import ingest_source
from .moments import Moment, detect_moments
from .monitor import DiscoveredVideo, SourceMonitor
from .ranking import EDITORIAL_DISCLAIMER
from .transcribe import transcribe_media


DEFAULT_SETTINGS: Dict[str, int] = {
    "daily_recommendation_limit": 5,
    "monitor_frequency_hours": 24,
    "max_videos_per_digest": 3,
}


@dataclass
class DigestRecommendation:
    source_channel: str
    video_title: str
    video_url: str
    publication_date: str
    moment: Moment
    suggested_headline: str

    def to_dict(self) -> dict:
        return {
            "source_channel": self.source_channel,
            "video_title": self.video_title,
            "video_url": self.video_url,
            "publication_date": self.publication_date,
            "start_ts": self.moment.start_ts,
            "end_ts": self.moment.end_ts,
            "editorial_score": self.moment.editorial_score,
            "suggested_headline": self.suggested_headline,
            "why_interesting": self.moment.why_interesting,
        }


class DigestSettingsStore:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            conn.commit()

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(str(self.db_path), timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        try:
            yield conn
        finally:
            conn.close()

    def get_all(self) -> Dict[str, int]:
        out = dict(DEFAULT_SETTINGS)
        with self._connect() as conn:
            for r in conn.execute("SELECT key, value FROM settings").fetchall():
                if r["key"] in out:
                    try:
                        out[r["key"]] = int(r["value"])
                    except ValueError:
                        pass
        return out

    def set_setting(self, key: str, value: int) -> Dict[str, int]:
        if key == "daily_recommendation_limit":
            val = max(1, min(20, int(value)))
        elif key == "monitor_frequency_hours":
            val = max(1, min(168, int(value)))
        elif key == "max_videos_per_digest":
            val = max(1, min(10, int(value)))
        else:
            raise ValueError(f"Unknown digest setting: {key}")
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO settings (key, value, updated_at) VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at
                """,
                (key, str(val), time.time()),
            )
            conn.commit()
        return self.get_all()


def _default_analyze_video(video: DiscoveredVideo) -> List[Moment]:
    with tempfile.TemporaryDirectory(prefix="digest-") as tmp:
        info = ingest_source(video.url, tmp, max_height=720)
        tx = transcribe_media(info.source_path, tmp)
        return detect_moments(tx, title=video.title, channel=video.channel_name, max_moments=3)


def format_digest_messages(
    recommendations: List[DigestRecommendation],
    max_chunk_chars: int = 3800,
) -> List[str]:
    if not recommendations:
        return [
            "Daily Clipping Digest\n\n"
            "No new high-signal long-form moments met the quality bar in this check. "
            "Nothing was auto-published."
        ]

    header = (
        f"Daily Clipping Digest — Top {len(recommendations)} Opportunity(ies)\n"
        f"Note: {EDITORIAL_DISCLAIMER}\n"
        "Human approval required: use /clip <url> or the Preview & Approve button before exporting or posting.\n"
    )
    chunks: List[str] = []
    cur = header

    for idx, rec in enumerate(recommendations, start=1):
        m = rec.moment
        pub = rec.publication_date[:10] if rec.publication_date else "Unknown date"
        block = (
            f"\n#{idx} | Score: {m.editorial_score:.1f}/100\n"
            f"Channel: {rec.source_channel}\n"
            f"Video: {rec.video_title}\n"
            f"URL: {rec.video_url}\n"
            f"Published: {pub}\n"
            f"Moment: {m.why_interesting}\n"
            f"Timestamps: {m.start_ts} – {m.end_ts} ({m.duration_s:.1f}s)\n"
            f"Suggested Headline: {rec.suggested_headline}\n"
            f"Action: /clip {rec.video_url}\n"
        )
        if len(cur) + len(block) > max_chunk_chars:
            chunks.append(cur.strip())
            cur = block.lstrip()
        else:
            cur += block

    if cur.strip():
        chunks.append(cur.strip())
    return chunks


def run_daily_digest(
    db_path: str | Path,
    feed_fetcher: Optional[Callable[[str], str]] = None,
    video_analyzer: Optional[Callable[[DiscoveredVideo], List[Moment]]] = None,
    headline_style: str = "yonann",
) -> tuple[List[DigestRecommendation], List[str]]:
    settings = DigestSettingsStore(db_path).get_all()
    rec_limit = settings["daily_recommendation_limit"]
    max_videos = settings["max_videos_per_digest"]

    monitor = SourceMonitor(db_path)
    candidates = monitor.check_sources(max_alerts_per_run=max_videos * 3, feed_fetcher=feed_fetcher)
    selected_videos = candidates[:max_videos]

    analyzer = video_analyzer or _default_analyze_video
    all_recs: List[DigestRecommendation] = []

    for vid in selected_videos:
        try:
            moments = analyzer(vid)
        except Exception:
            monitor.mark_video_status(vid.video_id, "analysis_failed")
            continue
        monitor.mark_video_status(vid.video_id, "analyzed")
        for m in moments:
            cap = generate_caption(m, style=headline_style, source_channel=vid.channel_name)
            headline = (cap.get("hooks") or [cap.get("headline") or m.opening_sentence])[0]
            all_recs.append(
                DigestRecommendation(
                    source_channel=vid.channel_name,
                    video_title=vid.title,
                    video_url=vid.url,
                    publication_date=vid.published_at,
                    moment=m,
                    suggested_headline=headline,
                )
            )

    all_recs.sort(key=lambda r: r.moment.editorial_score, reverse=True)
    top_recs = all_recs[:rec_limit]
    messages = format_digest_messages(top_recs)
    return top_recs, messages


def main() -> None:
    from tradeedit import tg

    db_path = os.environ.get("CLIPENGINE_DB", "store/clipengine.sqlite")
    chat_id = (os.environ.get("ALLOWED_USER_ID") or "").strip()
    style = (os.environ.get("HEADLINE_STYLE") or "yonann").strip().lower()
    if style not in ("yonann", "katsuxbt", "hybrid"):
        style = "yonann"
    recs, messages = run_daily_digest(db_path, headline_style=style)
    print(f"Daily digest produced {len(recs)} recommendation(s) across {len(messages)} message(s).")
    if chat_id and os.environ.get("TELEGRAM_BOT_TOKEN"):
        for msg in messages:
            tg.send_message(int(chat_id), msg)
    else:
        for msg in messages:
            print(msg)


if __name__ == "__main__":
    main()
