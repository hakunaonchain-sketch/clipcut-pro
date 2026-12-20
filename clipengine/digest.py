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

    def get_last_digest_run_at(self) -> float:
        with self._connect() as conn:
            row = conn.execute("SELECT value FROM settings WHERE key = 'last_digest_run_at'").fetchone()
            if not row:
                return 0.0
            try:
                return float(row["value"])
            except ValueError:
                return 0.0

    def set_last_digest_run_at(self, ts: Optional[float] = None) -> float:
        val = float(time.time() if ts is None else ts)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO settings (key, value, updated_at) VALUES ('last_digest_run_at', ?, ?)
                ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at
                """,
                (f"{val:.3f}", val),
            )
            conn.commit()
        return val

    def should_run_digest(self, now: Optional[float] = None, grace_seconds: float = 300.0) -> tuple[bool, float]:
        """Return (is_due, remaining_hours) honoring monitor_frequency_hours."""
        cfg = self.get_all()
        freq_h = max(1, int(cfg.get("monitor_frequency_hours", 24)))
        last_ts = self.get_last_digest_run_at()
        if last_ts <= 0:
            return True, 0.0
        cur = float(time.time() if now is None else now)
        elapsed_s = max(0.0, cur - last_ts)
        required_s = max(0.0, freq_h * 3600.0 - grace_seconds)
        if elapsed_s >= required_s:
            return True, 0.0
        remaining_h = round((freq_h * 3600.0 - elapsed_s) / 3600.0, 2)
        return False, remaining_h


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
    force: bool = True,
) -> tuple[List[DigestRecommendation], List[str]]:
    store = DigestSettingsStore(db_path)
    if not force:
        due, rem_h = store.should_run_digest()
        if not due:
            print(f"Skipping scheduled digest: {rem_h:.2f}h remaining until next scheduled run.")
            return [], []
    settings = store.get_all()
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
            try:
                cap = generate_caption(m, style=headline_style, source_channel=vid.channel_name)
            except Exception:
                # A moment that cannot be captioned should not abort the whole digest.
                cap = {}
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
    store.set_last_digest_run_at()
    messages = format_digest_messages(top_recs)
    return top_recs, messages


def main(argv: Optional[List[str]] = None) -> None:
    import sys
    from . import tg

    args = list(sys.argv[1:] if argv is None else argv)
    force = ("--force" in args) or (os.environ.get("FORCE_DIGEST", "0").strip() == "1")
    db_path = os.environ.get("CLIPENGINE_DB", "store/clipengine.sqlite")
    chat_id = (os.environ.get("ALLOWED_USER_ID") or "").strip()
    style = (os.environ.get("HEADLINE_STYLE") or "yonann").strip().lower()
    if style not in ("yonann", "katsuxbt", "hybrid"):
        style = "yonann"
    recs, messages = run_daily_digest(db_path, headline_style=style, force=force)
    if not messages:
        return
    print(f"Daily digest produced {len(recs)} recommendation(s) across {len(messages)} message(s).")
    if chat_id and os.environ.get("TELEGRAM_BOT_TOKEN"):
        for msg in messages:
            tg.send_message(int(chat_id), msg)
    else:
        for msg in messages:
            print(msg)


if __name__ == "__main__":
    main()
