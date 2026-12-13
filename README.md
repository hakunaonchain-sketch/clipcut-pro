# ClipCut Pro: trading edit bot

A private Telegram bot (runs on GitHub Actions, polls every ~5 min) that turns a crypto trade screen recording into a finished **16:9, 1920x1080, 30 fps** edit for X.

## What you send
- a video file under 20 MB (Telegram's bot download limit), or
- a Google Drive link (anyone with the link) for bigger files, or
- a Twitch VOD / X / YouTube link with `from=HH:MM:SS to=HH:MM:SS` (only that section is downloaded)

Options: `streamer=@handle` (credit line `ft. @handle` + caption name), `coin=TICKER`, `from=` / `to=`. `/help` lists everything.

## Pipeline (`tradeedit/`)
1. `pipeline.to_cfr`: trim, convert to constant 30 fps (fills dropped-frame gaps), 1920x1080. Non-16:9 sources are fitted on a blurred 16:9 background and the bot says so.
2. `ocr.py`: finds the Bought / Sold / Holding / PnL row with tesseract, tracks it, reads every value 4 ways every 0.25 s. A frame counts only when PnL = Sold + Holding - Bought holds on its own reads, and a value counts only when it holds on 2 consecutive samples. An undotted read is dotted only from a neighbour's dotted read or when exactly one dot placement satisfies the identity. Events: buy, peak (highest stable PnL before the sell), sell (first stable post-sell state, partial fills skipped), PnL and holding at the sell. Gemini vision re-reads the crop at each event frame when `GEMINI_API_KEY` is set.
3. If a reading is doubtful (vision disagrees, an inserted dot with no vision check, or no coin name), the bot sends the crop + numbers and waits for `ok` or corrections like `buy=220.2 pnl=524.4`.
4. `transcribe.py`: Groq Whisper (local faster-whisper fallback).
5. `plan.py`: window around the trade; all speech and every number moment at 1x, dead stretches speed-ramped 2-8x; hook banner; eased zooms; step badges at the frames the numbers were read; captions (2-3 words, yellow key word); outro card. Loss trades are framed as risk management ("CUTS $X FAST", "LOSS CAPPED AT ..."), never as a win.
6. `compose.py` renders the frames; `audio.py` synthesises original SFX + music, ducks the music under the uncut voice and normalises to -14 LUFS.
7. `qc.py`: 1920x1080, 30 fps, -14 LUFS +-1, no black frames, contact sheet (+ vision check), every card number traced to an OCR read or your confirmation.
8. `caption.py`: `<Streamer> says <claim>` (no period, hashtags, emoji or CTA) + 2-4 quotes verified word for word against the transcript.

## Secrets
TELEGRAM_BOT_TOKEN, ALLOWED_USER_ID, CLAIM_CODE, STORE_KEY, GROQ_API_KEY, GEMINI_API_KEY, optional YT_COOKIES (cookies.txt text, for YouTube bot checks).

## Self-test
Actions, Run workflow: `test_url` + `test_opts` (e.g. `from=0:05:20 to=0:05:55 coin=ONBOARD streamer=@degen_lotus ok`); outputs are uploaded as the `selftest-out` artifact.
