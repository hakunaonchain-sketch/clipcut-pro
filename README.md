# ClipCut Pro: Trading Edit Bot + Automated Clipping Engine

A private Telegram bot combining two integrated engines in one repository:
1. **`tradeedit/` — Crypto Trading Edit Bot** (preserved untouched): turns trade screen recordings / VODs into 16:9 1080p X edits with OCR-verified PnL cards, speed ramps, and audio mastering.
2. **`clipengine/` — Automated Podcast & Interview Clipping Engine**: multi-input ingestion, Groq Whisper word-level transcription, 12-criterion moment detection, 0–100 editorial ranking, 16:9 FFmpeg video clipping with editable/removable subtitles & previews, 3 independent X caption engines + separate TikTok/YouTube Shorts copy generator, compliant YouTube source monitoring (51 verified seed channels), and a human-in-the-loop Daily Clipping Digest.

---

## Dependencies & Environment Variables

### System Dependencies
- **Python 3.12+**
- **`ffmpeg` & `ffprobe`** (with `libx264`, `aac`, `libmp3lame`, and `libass` for subtitle burn-in)
- **`yt-dlp`** (installed via pip, used for YouTube ingestion up to 1080p native 16:9)
- **`tesseract-ocr`** (required by `tradeedit/` OCR)

### Python Dependencies (`requirements.txt`)
`requests`, `yt-dlp`, `gdown==6.5.2`, `opencv-python-headless`, `numpy`, `scipy`, `pillow`, `cryptography`, `faster-whisper`, `pytest`.

### Secrets / Environment Variables
| Variable | Required for | Notes |
| --- | --- | --- |
| `TELEGRAM_BOT_TOKEN` | Telegram bot | BotFather token |
| `ALLOWED_USER_ID` | Telegram auth | Private owner Telegram user ID |
| `GROQ_API_KEY` | Transcription + moment detection + captions | Uses Groq `whisper-large-v3` & `llama-3.3-70b-versatile` |
| `YT_COOKIES` | Optional | Netscape `cookies.txt` text for YouTube bot checks |
| `YOUTUBE_API_KEY` | Optional | Official YouTube Data API v3 for exact duration checks in `monitor.py` |
| `MAX_CONCURRENT_JOBS` | Optional (default `1`) | Bounded worker pool concurrency for `ClipJobQueue` |
| `CLAIM_CODE`, `STORE_KEY`, `GEMINI_API_KEY` | `tradeedit/` | Existing trading-edit bot secrets |

---

## Clipping Engine Architecture (`clipengine/`)

- **`ingest.py`**: Accepts YouTube URLs (`yt-dlp` native 16:9 up to 1080p), uploaded videos, and long-form podcasts. Extracts 16 kHz mono audio, probes metadata via `ffprobe`, and splits long audio (>20 MB or >25 min) at FFmpeg `silencedetect` midpoints with exact global timestamp offsets.
- **`transcribe.py`**: Groq Whisper `whisper-large-v3` (`timestamp_granularities=["word", "segment"]`) with graceful local `faster-whisper` fallback. Never invents timestamps or words.
- **`moments.py`**: Evaluates all 12 editorial criteria purely on semantic/narrative substance (never loudness), enforces a Standalone Context Gate, and runs a zero-hallucination deterministic validator mapping segment/word IDs back to exact source tokens.
- **`ranking.py`**: 0–100 Editorial Clip-Ranking System scoring 10 positive dimensions and deducting 8 explicit penalties (deterministic checks for long pauses from word gaps, incomplete sentences, weak filler openings, phrase repetition, and unresolved back-references). Returns up to Top 10 moments with plain-English explanations and an explicit disclaimer that scores measure editorial potential, not guaranteed views or virality.
- **`cutter.py` & `subtitles.py`**: Cuts ONLY validated `Moment` timestamps with word-safe breath padding (~220–240 ms clamped to adjacent words). Preserves native 16:9 resolution up to 1080p (never upscales, never zooms/crops). Supports fast preview clips, final 1080p exports, exact word-timed SRT/ASS subtitles, subtitle editing, and subtitle removal.
- **`caption_yonann.py`, `caption_katsuxbt.py`, `caption_hybrid.py`, `captions.py`, `caption_rules.py`**: Three independent X caption engines with a strict deterministic validator verifying every quoted string is an exact verbatim substring of the clip transcript and blocking AI clichés, emojis, and hashtags. Yonan mode generates 3 alternative hooks with strictly unchanged verbatim excerpts.
- **`caption_shortform.py`**: Completely separate TikTok & YouTube Shorts copy generator (on-screen display text, short captions, searchable titles/descriptions, keywords, optional hashtags, 3 alternative opening hooks, suggested video title, and 2–5 word thumbnail text — zero X quote-block leakage).
- **`queue_manager.py`**: Persistent SQLite job queue (`pending`, `running`, `awaiting_preview`, `exporting`, `done`, `failed`) with bounded worker pool, crash/stale-job recovery, error isolation, and per-job temp cleanup.
- **`monitor.py` & `sources_seed.json`**: Compliant YouTube Atom RSS monitor pre-seeded with 51 verified channels across 8 niches, strict `video_id` duplicate suppression, Shorts filtering, niche/channel priority scoring, manual CRUD, and processing-limit guardrails (never auto-downloads).
- **`digest.py`**: End-to-end Daily Clipping Assistant sending a clean Telegram Digest with all 8 required fields per recommendation. Strictly human-in-the-loop — zero automatic publishing.

---

## Telegram Commands

### Clipping Engine (`clipengine/`)
- `/clip <youtube_url>` (or upload a video/audio file captioned `/clip`) — queue for moment detection, 0–100 ranking, previews, exports & captions
- `/queue` — view queued, running, awaiting-preview, done, and failed jobs
- `/editsubs <job_id> <moment_idx> <text>` — edit subtitle cues (numbered lines, plain text, or SRT)
- `/editcaption <job_id> <moment_idx> <text>` — edit the active X caption (verbatim-validated)
- `/shortscopy <job_id> <moment_idx>` — generate TikTok & YouTube Shorts copy package
- `/sources`, `/addsource`, `/removesource`, `/prioritize`, `/checksources` — manage & check monitored YouTube channels
- `/digest`, `/setdigest <limit|freq|maxvideos> <N>` — run or configure the daily clipping digest

Every moment card includes inline buttons for **Preview Clip**, **Export 1080p Raw**, **Export + Subtitles**, **Edit Subtitles**, **Remove Subtitles**, **Yonan / Katsu / Hybrid Style**, **Hook 1 / 2 / 3**, **Edit Caption**, and **TikTok & Shorts Copy**.

### Trading Edit Bot (`tradeedit/`)
Send a Twitch / YouTube / X / Google Drive link or video file under 20 MB with optional `from=`, `to=`, `coin=`, `streamer=` (unchanged). `/status` and `/help` work as before.

---

## Running Tests
```bash
pytest -v tests/test_clipengine.py
```
