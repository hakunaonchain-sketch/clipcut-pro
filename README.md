# ClipCut Pro: Automated Podcast & Interview Clipping Bot

ClipCut Pro is a private Telegram bot that turns long-form videos into ranked, ready-to-review clips.

**Send a source and it gets clipped automatically, no command needed:**
- a **YouTube** link (`youtube.com`, `youtu.be`)
- an **X / Twitter** post link (`x.com`, `twitter.com`, `vxtwitter.com`, `fxtwitter.com`)
- a **Google Drive** link (`drive.google.com/file/d/...`, `open?id=...`, `uc?id=...`; sharing must be "Anyone with the link")
- another direct `http(s)://` video link
- a **video or video-document upload** in Telegram (up to 20 MB; for bigger files send a Google Drive link)

`/clip <url>` works the same way as pasting the link.

The engine (`clipengine/`) does multi-input ingestion, Groq Whisper word-level transcription, 12-criterion moment detection, 0-100 editorial ranking, 16:9 FFmpeg clipping with editable/removable subtitles and previews, 3 independent X caption engines (Yonan / Katsu / Hybrid) plus a separate TikTok/YouTube Shorts copy generator, compliant YouTube source monitoring, and a human-in-the-loop Daily Clipping Digest.

The Telegram poller entrypoint is `python -m clipengine.bot poll` (crash notice: `python -m clipengine.bot fail`), run by `.github/workflows/clipcut.yml`.

---

## Dependencies & Environment Variables

### System Dependencies
- **Python 3.12+**
- **`ffmpeg` & `ffprobe`** (with `libx264`, `aac`, `libmp3lame`, and `libass` for subtitle burn-in)
- **`yt-dlp`** (YouTube, X and direct-link ingestion) and **Deno 2** + **bgutil PO-token provider** (YouTube bot-check mitigation)

### Python Dependencies (`requirements.txt`)
`requests`, `yt-dlp[default]`, `bgutil-ytdlp-pot-provider`, `gdown==6.5.2`, `numpy`, `cryptography`, `faster-whisper`, `pytest`.

### Secrets / Environment Variables
| Variable | Required for | Notes |
| --- | --- | --- |
| `TELEGRAM_BOT_TOKEN` | Telegram bot | BotFather token |
| `ALLOWED_USER_ID` | Telegram auth | Private owner Telegram user ID |
| `CLAIM_CODE` | Telegram auth | Lets the owner claim the bot if `ALLOWED_USER_ID` is not set |
| `STORE_KEY` | Persistence | Fernet key encrypting `store.json.enc` and `clipengine.sqlite.enc` on the `data` branch |
| `GROQ_API_KEY` | Transcription + moment detection + captions | Uses Groq `whisper-large-v3` & `llama-3.3-70b-versatile` |
| `YT_COOKIES` | Optional | Netscape `cookies.txt` text for YouTube bot checks |
| `YT_PROXY` | Optional | Proxy URL for yt-dlp downloads |
| `YOUTUBE_API_KEY` | Optional | Official YouTube Data API v3 for exact duration checks in `monitor.py` |
| `MAX_CONCURRENT_JOBS` | Optional (default `1`) | Bounded worker pool concurrency for `ClipJobQueue` |

---

## Architecture (`clipengine/`)

- **`bot.py`**: Telegram long-poller entrypoint (`poll` / `fail`). Authorizes the owner and routes pasted links, uploads, commands and inline buttons to `telegram_flow.py`. Persists the Telegram update offset in the encrypted store.
- **`tg.py`**: Telegram Bot API client (retries, token redaction, file downloads).
- **`store.py`**: Fernet-encrypted JSON store (`store.json.enc`) for the owner id and update offset.
- **`ingest.py`**: Classifies and downloads YouTube URLs (`yt-dlp` multi-client fallback `mweb,tv,web_safari`, `android_vr`, `tv_simply,mweb`, `ios`, default; `YT_COOKIES`, `YT_PROXY`), X/Twitter post videos and direct links (`yt-dlp`, metadata title/uploader/handle preserved), Google Drive links (`gdown`, then direct Drive fallback), and local uploaded files. Extracts 16 kHz mono audio, probes metadata via `ffprobe`, and splits long audio at silence midpoints.
- **`telegram_flow.py`**: Commands, pasted-link and upload routing, job processing, and inline buttons.
- **`transcribe.py`**, **`moments.py`**, **`ranking.py`**, **`cutter.py`**, **`subtitles.py`**, caption engines, **`queue_manager.py`**, **`monitor.py`**, **`digest.py`**: transcription, moment detection, ranking, clipping, captions, persistent SQLite queue with crash recovery, source monitoring and digest.

---

## Telegram Commands

- Paste any YouTube / X / Google Drive link, or upload a video: queued immediately
- `/clip <url>` (or upload a video/audio file captioned `/clip`): same as pasting
- `/queue`: view queued, running, awaiting-preview, done, and failed jobs
- `/status`: what is queued or running
- `/cancel [job_id]`: cancel queued jobs that have not started
- `/editsubs <job_id> <moment_idx> <text>`: edit subtitle cues
- `/editcaption <job_id> <moment_idx> <text>`: edit the active X caption (verbatim-validated)
- `/shortscopy <job_id> <moment_idx>`: TikTok & YouTube Shorts copy package
- `/sources`, `/addsource`, `/removesource`, `/prioritizesource`, `/checksources`: manage & check monitored YouTube channels
- `/digest`, `/settings`, `/setlimit <N>`, `/setfreq <hours>`, `/setdigest <limit|freq|maxvideos> <N>`: daily clipping digest

Every moment card includes inline buttons for **Preview Clip**, **Export 1080p Raw**, **Export + Subtitles**, **Edit Subtitles**, **Remove Subtitles**, **Yonan / Katsu / Hybrid Style**, **Hook 1 / 2 / 3**, **Edit Caption**, and **TikTok & Shorts Copy**.

---

## Running Tests
```bash
python3 -W error::ResourceWarning -m unittest discover -s tests -v
```
