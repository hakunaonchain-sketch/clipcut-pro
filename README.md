# ClipCut Pro (@ClipCutProHakunaBot)

TikTok-first finance podcast clipper, separate from the original ClipCut bot (hakunaonchain-sketch/telegram-clipper, untouched). Seeded from telegram-clipper 0f8f1f4.

## Use it (from a phone)
Send the bot a link (YouTube / Google Drive / direct mp4) or a video under 20 MB, optionally with: `clips=3 speaker=Name len=short|medium|long from=20:00 to=45:00 hook=off teaser=off strict raw trim=off`. `/help` explains everything.
After posting, send `cc261211-2100-1 views 1240 avg watch 9.5s full 14% likes 33 shares 4 saves 9` (or a TikTok Studio screenshot with the clip id as caption). `/report`, `/approve v2`, `/weights`, `/log`.
First use: send `/claim <claim code>` once to become the owner (or set the ALLOWED_USER_ID secret).

## What it does per job
1. Transcribe (Groq Whisper, local fallback). 2. The free-tier LLM (Gemini, then Groq, then a heuristic) proposes up to 5 moments with the boldest line, off-topic asides, host-question flag, topic and 1-10 scores.
3. For each: edit list = optional cold-open teaser (the boldest line first, research: frame 1 must be the most surprising line), then the moment with dead air (>0.45 s), um/uh and asides cut at word gaps with 30 ms fades.
4. QC score /100 from `weights.json` (rubric below). Under 70 or any auto-reject: never sent; 70-79 sent as REWORK with written fixes (`strict` = only 80+); 80+ PUBLISH.
5. Render 9:16 (face-tracked; plain-English headline card in a top band by default, `hook=off` removes it) and 16:9, word-by-word captions, -14 LUFS; `.srt`; TikTok caption + 3-5 hashtags; music and edit-style tips; duration advice; clip id + clip log.

## Scoring (weights.json v1)
topic 15 · opening 25 · keep watching 8 · dead space 10 · context-free 12 · payoff 15 · share/save 10 · length 5. Source: the QC rubric in the TikTok recovery research (opening 20, keep watching 10, context-free 15) shifted after his Studio data (14 videos): drop at 0:01-0:02 on almost every video; famous name/event or money stake in line 1 did best, vague questions worst. Opening points require a named person/event or a money stake; vague question openers are auto-rejected. Auto-rejects: host question, filler/mid-thought start, needs earlier context, >60 s.

## Feedback loop
Clip log + analytics live in one Fernet-encrypted file (`STORE_KEY` secret) on the `data` branch (this repo is public). `/report` groups by hook type, length, topic and opening (teaser or not), ranking by median average-watch % of length (views if watch time is missing), only for groups with 10+ clips. With 10+ joined clips it proposes new weights (criterion weight x (1 + 0.5 x correlation with watch %), kept 3-30, normalised to 100). Proposals are never applied until `/approve vN`.

## Why a public repo
Actions minutes are free for public repos, so the 5-minute Telegram poll (~8,600 runs/month) costs nothing; a private repo would exceed the 2,000 free minutes. Secrets stay in Actions secrets; the bot data is encrypted; clips are only sent to Telegram (self-test outputs are 7-day artifacts).

## Tests
`python scripts/test_pro.py` (QC, rejects, edit list, srt, feedback parsing, report/proposal, encrypted store, bot on simulated updates), plus the inherited `test_layout.py`, `test_pick.py`, `test_hooks.py`, `test_raw.py`. End to end without Telegram: Actions → Run workflow → `test_url` (artifact `selftest-out`), or `python -m clipper.selftest FILE_OR_URL [options]`.

## Platform-smart output (X raw + TikTok/Shorts captioned)
Every clip is two files, labelled in Telegram: **FOR X** = 16:9 raw (the untouched source window on its own cut: no captions, no hook band, no badge, no teaser, no pause/filler cuts; voice clean-up + loudness only) with a storytelling X caption (1-2 sentence human hook naming the speaker and the money stake, then 2-4 verbatim transcript quotes with speaker labels; cliche/question/hashtag hooks are replaced), and **FOR TIKTOK / SHORTS** = 9:16 under 60 s (hook band, captions, teaser, trimmed pauses, TikTok caption + hashtags, QC score). The moment prompt is finance-story-first: crashes, wealth won/lost, candid founder/investor confessions, crypto/business/investing turning points, complete arc, no generic advice or vague question openers. `story` option: X-only raw 16:9 clip of 60-150 s (no 9:16, QC length target 60-150 s, natural pauses not penalised). Legacy `raw` is unchanged. Test: `python scripts/test_platform.py`.
