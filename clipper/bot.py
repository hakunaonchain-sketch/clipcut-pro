"""ClipCut Pro Telegram entry points (GitHub Actions).
  python -m clipper.bot peek     -> read new messages; answer commands (/help, /claim, analytics, /report, /approve, /weights, /log) at once; queue video jobs
  python -m clipper.bot process  -> run queued video jobs and send clips
  python -m clipper.bot fail     -> tell queued chats the run crashed"""
import json, os, re, sys, tempfile, traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path
from . import tg, store as S, feedback as F, qc as Q

JOBS = Path(os.environ.get("RUNNER_TEMP", tempfile.gettempdir())) / "jobs.json"
WAT = timezone(timedelta(hours=1))
HELP = ("ClipCut Pro: finance podcast clips, built for X and TikTok.\n\n"
        "Every clip comes as TWO files, labelled in the chat:\n"
        "FOR X: 16:9 RAW. The untouched source window: no captions, no hook text, no overlay, natural pauses kept. Posted with a storytelling X caption "
        "(a 1-2 sentence story hook naming the speaker, then 2-4 exact quotes with speaker labels).\n"
        "FOR TIKTOK / SHORTS: 9:16 captioned, under 60 s: hook headline for the first 3 s, burned-in captions, dead space and filler trimmed. "
        "Comes with a TikTok caption + 3-5 hashtags, an .srt, a QC score /100 (weak clips are never sent), music and edit tips, and a clip id like cc261211-2100-1.\n"
        "Moments are picked for story: raw confessions, emotional or dark turning points, high-stakes money/career stories and famous names, with a full arc (stakes, tension, payoff).\n\n"
        "1) Send a link (YouTube, Google Drive, direct video URL) or a video file under 20 MB. Options in the same message:\n"
        "story  (long raw 16:9 story clip for X only, 60-150 s, nothing cut; no 9:16 because TikTok/Shorts need under 60 s)\n"
        "clips=3  (most clips to send, 1-5; weak clips are never sent)\nspeaker=Name  (used in captions and hashtags)\n"
        "len=short|medium|long  (15-30 / 30-45 / 45-58 s; default aims for 20-40 s)\nfrom=20:00 to=45:00  (only that part)\n"
        "hook=off  (no headline card on the 9:16)\nteaser=off  (don't open on the boldest line)\nstrict  (only send 80+ clips)\n"
        "raw  (old mode: both files with no captions or text, trimmed, plus transcript)\ntrim=off  (keep pauses in the 9:16)\n\n"
        "2) After posting, send the numbers with the clip id, e.g.\ncc261211-2100-1 views 1240 avg watch 9.5s full 14% likes 33 shares 4 saves 9 followers 2\n"
        "or a TikTok Studio screenshot with the clip id as the photo caption.\n\n"
        "3) /report  what works best so far (hook type, length, topic, opening) once there are 10+ clips per group, plus any proposed weight change\n"
        "/approve v2  apply a proposed weight version (never automatic)\n/weights  current scoring weights\n/log  last 10 clips\n\n"
        "Replies can take a while (free servers check about every 5 minutes, sometimes slower). Files over 20 MB: use a Google Drive link (anyone with the link).")

def set_output(k, v):
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as f: f.write(f"{k}={v}\n")

def _owner(st):
    return (os.environ.get("ALLOWED_USER_ID") or "").strip() or (str(st["owner_id"]) if st.get("owner_id") else "")

def handle_command(st, chat, uid, m, text):
    """Non-video messages. Returns True if handled."""
    W = Q.load_weights(st)
    low = text.lower()
    if text.startswith("/start") or text.startswith("/help"): tg.send_message(chat, HELP); return True
    if low.startswith("/weights"):
        tg.send_message(chat, f"Weights {W['version']}: " + ", ".join(f"{k} {v}" for k, v in W["criteria"].items()) + f". Publish at {W['publish_at']}+, rework {W['rework_at']}-{W['publish_at'] - 1}, reject below {W['rework_at']}."); return True
    if low.startswith("/log"):
        rows = st["clips"][-10:]
        tg.send_message(chat, "\n".join(f"{c['clip_id']} {c['verdict']} {c['qc_total']} · {c['duration_s']:.0f}s · {c.get('hook_type')} · {c.get('headline', '')[:50]}" for c in rows) or "No clips yet."); return True
    if low.startswith("/report"):
        txt, prop = F.report(st, W)
        if prop and not any(p["version"] == prop["version"] and p["criteria"] == prop["criteria"] for p in st["proposals"]): st["proposals"].append(prop)
        tg.send_message(chat, txt); return True
    if low.startswith("/approve"):
        v = (text.split() + [""])[1]
        prop = next((p for p in reversed(st["proposals"]) if p["version"] == v), None)
        if not prop: tg.send_message(chat, f"No proposal called {v or '(missing)'}. /report shows the latest proposal."); return True
        st["weights_active"] = {"version": prop["version"], "criteria": prop["criteria"], "approved": datetime.now(WAT).isoformat(timespec="seconds")}
        tg.send_message(chat, f"Weights {v} are now active: " + ", ".join(f"{k} {x}" for k, x in prop["criteria"].items())); return True
    photo = m.get("photo")
    if photo or F.CLIP_ID.search(text) or low.startswith("/stats"):
        cid, metrics = F.parse_text(text)
        if photo:
            try:
                p = tg.download_file(photo[-1]["file_id"], Path(tempfile.mkdtemp()) / "shot.jpg")
                metrics = {**F.parse_image(Path(p).read_bytes()), **metrics}
            except Exception as e: print("screenshot read failed:", e, file=sys.stderr)
        if not cid: tg.send_message(chat, "Add the clip id (e.g. cc261211-2100-1) to the message or the screenshot caption."); return True
        clip, err = F.add(st, cid, metrics, "screenshot" if photo else "text", datetime.now(WAT).isoformat(timespec="seconds"))
        tg.send_message(chat, err or (f"Logged for {cid}: " + ", ".join(f"{k} {v:g}" for k, v in metrics.items()) + f". {len(st['analytics'])} analytics entries so far. /report when you have 10+ clips."))
        return True
    return False

def peek():
    st = S.load(); res = tg.get_updates()
    if not res.get("ok"): print("getUpdates:", res.get("description")); set_output("has_jobs", "false"); return
    ups = res["result"]; jobs = []
    for u in ups:
        m = u.get("message") or {}
        uid, chat = str((m.get("from") or {}).get("id", "")), (m.get("chat") or {}).get("id")
        if not chat: continue
        text = (m.get("text") or m.get("caption") or "").strip()
        owner = _owner(st)
        if not owner:
            code = os.environ.get("CLAIM_CODE", "")
            if code and text.startswith("/claim") and text.split()[-1] == code:
                st["owner_id"] = uid; tg.send_message(chat, "You are now the owner of ClipCut Pro.\n\n" + HELP)
            else: tg.send_message(chat, "ClipCut Pro is private. If you are the owner, send /claim followed by your claim code.")
            continue
        if uid != owner: tg.send_message(chat, "This bot is private."); continue
        vid = m.get("video") or (m.get("document") if str((m.get("document") or {}).get("mime_type", "")).startswith("video") else None)
        if not vid and not re.search(r"https?://", text):
            if not handle_command(st, chat, uid, m, text): tg.send_message(chat, "Send a video link or file, analytics with a clip id, or /help.")
            continue
        if vid and (vid.get("file_size") or 0) > 20 * 1024 * 1024:
            tg.send_message(chat, "That file is over 20 MB, which Telegram bots can't download. Send a Google Drive link (anyone with the link) instead."); continue
        jobs.append({"chat_id": chat, "text": text, "file_id": vid["file_id"] if vid else None})
    if ups: tg.get_updates(offset=max(u["update_id"] for u in ups) + 1)
    S.save(st)
    JOBS.write_text(json.dumps(jobs))
    for j in jobs: tg.send_message(j["chat_id"], "Got it. Finding and scoring the strongest moments now. I'll message you at each step.")
    set_output("has_jobs", "true" if jobs else "false")

def send_clip(chat, r, W):
    from . import pro
    cid = r["clip_id"]
    if "9:16" in r["paths"]:   # TikTok / Shorts first, X last: the X caption then sits right under the X file
        x = tg.send_video(chat, r["paths"]["9:16"], f"{cid} · FOR TIKTOK / SHORTS · 9:16 captioned, hook text, pauses trimmed · {r['duration_s']:.0f} s · {r['verdict']} {r['qc_total']}/100", 1080, 1920)
        if not x.get("ok"): tg.send_message(chat, f"{cid} 9:16 rendered but Telegram refused the upload: {x.get('description')}")
    if r.get("x_raw"): xl = f"{cid} · FOR X · 16:9 RAW, no captions, no overlay, natural pauses · {r['x_duration_s']:.0f} s" + (" · STORY" if r.get("story") else "")
    else: xl = f"{cid} · 16:9 (raw mode: no captions, trimmed) · {r['verdict']} {r['qc_total']}/100"
    x = tg.send_video(chat, r["paths"]["16:9"], xl, 1920, 1080)
    if not x.get("ok"): tg.send_message(chat, f"{cid} 16:9 rendered but Telegram refused the upload: {x.get('description')}")
    if r.get("x_caption"): tg.send_message(chat, f"{cid} X caption (post with the 16:9 file):\n\n{r['x_caption']}")
    if r.get("srt"): tg.send_document(chat, r["srt"], f"{cid} subtitles (.srt) for the 9:16")
    tg.send_message(chat, pro.message(r, W))
    if r["mode"] == "raw" and r.get("transcript"): tg.send_message(chat, f"{cid} transcript:\n\n{r['transcript']}")

def process():
    from . import pro, download
    jobs = json.loads(JOBS.read_text()) if JOBS.exists() else []
    st = S.load()
    for j in jobs:
        chat = j["chat_id"]
        try:
            work = Path(tempfile.mkdtemp(prefix="clip-"))
            url = None
            if j["file_id"]: src = tg.download_file(j["file_id"], work / "source.mp4")
            else: url = re.search(r"https?://\S+", j["text"]).group(0); src = download.fetch(url, work)
            opts = pro.parse_options(re.sub(r"https?://\S+", "", j["text"]))
            W = Q.load_weights(st)
            def emit(kind, **kw):
                if kind in ("status", "error"): tg.send_message(chat, kw["text"])
                elif kind == "clip": send_clip(chat, kw, W)
            res, rej = pro.run(src, opts, work / "out", emit, st, url or "telegram upload")
            S.save(st)
            if res: tg.send_message(chat, f"Done: {len(res)} clip(s) sent, {len(rej)} rejected. Log analytics with the clip id after posting.")
        except Exception as e:
            traceback.print_exc(); tg.send_message(chat, f"Failed: {str(e)[-500:]}")
    S.save(st)

def fail():
    jobs = json.loads(JOBS.read_text()) if JOBS.exists() else []
    for j in jobs: tg.send_message(j["chat_id"], "The run crashed before finishing. Please send it again.")

if __name__ == "__main__":
    {"peek": peek, "process": process, "fail": fail}[sys.argv[1]]()
