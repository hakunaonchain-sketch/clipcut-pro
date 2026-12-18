"""ClipCut Pro: trading edit bot on GitHub Actions.
  python -m tradeedit.bot poll   -> long-poll Telegram for ~5.5 h: answer at once, run edits in a worker thread (one at a time, queued),
                                    then hand over to the next run (re-dispatch + cron backup; concurrency keeps one poller)
  python -m tradeedit.bot fail   -> tell queued chats the run crashed"""
import json, os, queue, re, subprocess, sys, tempfile, threading, time, traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path
from . import tg, store as S

WAT = timezone(timedelta(hours=1))
LOCK = threading.RLock()
HELP = ("How to use ClipCut Pro\n\n"
        "1. Send me the trade video. Any of these works:\n"
        "- a Twitch, YouTube or X link. That's all you need: I find every buy and sell in the stream myself.\n"
        "- a Google Drive link (set sharing to 'Anyone with the link')\n"
        "- a video file under 20 MB (bigger files: use Drive)\n\n"
        "2. Wait. I reply 'Got it' within a minute. For a long stream I tell you how many trades I found, then send each edit when it's ready "
        "(a scan of a 4-hour stream plus the edits takes about 30-60 minutes).\n\n"
        "3. For each trade you get: the 16:9 video, the X caption, the credit line (ft. @streamer), and the numbers on the cards with the time each was read.\n\n"
        "4. Sometimes I ask you to check numbers or the coin name (only when I can't confirm them from the screen). Reply ok, or fix them, e.g. "
        "t2 buy=220.2 pnl=524.4, or coin=PINKY.\n\n"
        "Optional, add to the link message:\n"
        "from=1:04:15 to=1:04:40  edit only that part\n"
        "streamer=@handle  use this X handle (otherwise I use the Twitch channel name)\n"
        "coin=TICKER  if I keep getting the coin wrong\n\n"
        "/status  what I'm doing right now\n/help  this message\n\n"
        "--- Automated Podcast / Interview Clipping Engine ---\n"
        "/clip <youtube_url>  detect standalone moments, rank 0-100, cut 16:9 previews & exports\n"
        "/queue  view clip engine jobs\n"
        "/sources, /addsource, /removesource, /prioritize, /checksources  manage monitored channels\n"
        "/digest, /setdigest <limit|freq|maxvideos> <N>  daily clipping digest (human approval only)\n\n"
        "Every number on screen is read from the video, never guessed. A losing trade is shown as risk management, never as a win.")

STATUS = {"started": None, "job": None, "step": None, "since": None, "queue": 0, "pending": 0}
def progress(text):
    STATUS["step"] = text; STATUS["since"] = time.time(); print("progress:", text, flush=True)

def status_text():
    def ago(t): m = int((time.time() - t) / 60); return f"{m} min ago" if m else "just now"
    lines = [f"Poller running since {datetime.fromtimestamp(STATUS['started'], WAT).strftime('%H:%M')} WAT ({ago(STATUS['started'])})." if STATUS["started"] else "Poller starting."]
    if STATUS["job"]:
        lines.append("Working on: " + (STATUS["job"].get("text") or "an uploaded video")[:120])
        if STATUS["step"]: lines.append(f"Step: {STATUS['step']} ({ago(STATUS['since'])})")
    else: lines.append("Idle, nothing running.")
    lines.append(f"Queue: {STATUS['queue']} job(s) waiting. Waiting for your confirmation: {STATUS['pending']}.")
    return "\n".join(lines)

def retry(fn, tries=3, wait=20):
    for k in range(tries):
        try: return fn()
        except Exception as e:
            msg = str(e)
            if k == tries - 1 or "private" in msg.lower() or "over 20 MB" in msg: raise
            print("retrying after:", msg[-200:]); time.sleep(wait * (k + 1))

def friendly(e):
    m = str(e)
    if "private" in m.lower(): return "I couldn't open that Google Drive file. Set sharing to 'Anyone with the link' and send the link again."
    if "Download failed" in m or "HTTP Error" in m or "Unable to download" in m:
        return "I couldn't download that link (the site blocked or dropped the download, even after retries). Send it again in a few minutes, or upload the video to Google Drive (Anyone with the link) and send me that link."
    if "Groq" in m or "transcri" in m.lower(): return "Transcription failed after retries. Send the same message again in a few minutes."
    return "Something broke on my side: " + m[-300:] + "\nSend the same message again. If it fails twice, send a shorter part with from=HH:MM:SS to=HH:MM:SS."

def infer_streamer(url):
    if not url or not re.search(r"twitch\.tv|youtube\.com|youtu\.be|x\.com|twitter\.com", url): return None
    p = subprocess.run([sys.executable, "-m", "yt_dlp", "--print", "%(uploader_id)s", "--no-playlist", url], capture_output=True, text=True)
    h = (p.stdout.strip().splitlines() or [""])[-1].lstrip("@")
    return h if re.fullmatch(r"[A-Za-z0-9_]{2,30}", h or "") else None

def _owner(st): return (os.environ.get("ALLOWED_USER_ID") or "").strip() or (str(st["owner_id"]) if st.get("owner_id") else "")

def hms(s):
    v = 0
    for x in s.split(":"): v = v * 60 + float(x)
    return v

def parse_options(text):
    o = {}
    m = re.match(r"\s*(t\d+)\b", text, re.I)
    if m: o["trade"] = m.group(1).lower()
    for k, v in re.findall(r"\b(from|to|coin|streamer|buy|bought|up|peak|sell|sold|pnl|holding|hold)\s*=\s*(\S+)", text, re.I):
        k = k.lower()
        if k in ("from", "to"): o[k] = hms(v)
        elif k == "coin": o["coin"] = v.lstrip("\x24").upper()
        elif k == "streamer": o["streamer"] = v.lstrip("@"); o["streamer_name"] = v.lstrip("@")
        else: o.setdefault("overrides", {})[k] = v
    return o

def fetch_source(job, work):
    from . import download
    o = parse_options(job["text"])
    if job.get("file_id"): return tg.download_file(job["file_id"], work / "source.mp4"), o
    url = re.search(r"https?://\S+", job["text"]).group(0)
    if job.get("section"): return retry(lambda: download.fetch(url, work, section=tuple(job["section"]))), o
    if not re.search(r"drive\.google\.com|docs\.google\.com", url) and ("from" in o or "to" in o):
        src = retry(lambda: download.fetch(url, work, section=(o.get("from", 0), o.get("to"))))
        o.pop("from", None); o.pop("to", None); return src, o
    return retry(lambda: download.fetch(url, work)), o

def send_result(chat, r, tag=""):
    v = tg.send_video(chat, r["path"], f"{tag}{r['coin']} trade edit · 16:9 1920x1080 · {r['qc']['duration']:.1f} s · {r['qc']['lufs']} LUFS", 1920, 1080)
    if not v.get("ok"): tg.send_document(chat, r["path"], f"{tag}{r['coin']} trade edit (sent as a file: {v.get('description')})")
    tg.send_message(chat, f"{tag}X caption:\n\n" + r["caption"])
    if r.get("credit"): tg.send_message(chat, r["credit"])
    base = r.get("trade", {}).get("start", 0)
    nums = "\n".join(f"{k}: {v['text']}  (read at {v['t']:.2f} s and {v['t2']:.2f} s of the cut" + (f", VOD {_vod(base + v['t'])}" if base else "") +
                     (", decimal placed by the PnL check" if v.get("dot_inserted") else "") + (", confirmed by you" if v.get("confirmed") else "") + ")" for k, v in r["numbers"].items())
    q = r["qc"]; qc = "QC " + ("PASS" if q["pass"] else "FAIL") + ": " + ", ".join(f"{k} {'ok' if v else 'FAIL'}" for k, v in q["checks"].items())
    if not q["pass"] and q.get("visual_notes"): qc += f" ({q['visual_notes']})"
    tg.send_message(chat, f"{tag}Numbers on the cards (all read from the screen):\n" + nums + "\n\n" + qc + ("\n\nNotes: " + "; ".join(r["notes"]) if r["notes"] else ""))

def _vod(t): t = int(t); return f"{t // 3600}:{t % 3600 // 60:02d}:{t % 60:02d}"

def ask_confirm(chat, r, tag=""):
    tg.send_photo(chat, r["crop"], f"{tag}panel at the sell/peak frame")
    nums = "\n".join(f"{k}: {v['text']}  (at {v['t']:.2f} s)" for k, v in r["ev"].items() if k in ("buy", "peak", "sell", "pnl", "holding"))
    tid = tag.strip(" :")
    tg.send_message(chat, f"{tag}Before I render, please check these on-screen numbers:\n" + nums + "\n\nWhy: " + "; ".join(r["doubts"]) +
                    f"\n\nReply {'ok' if not tid else tid + ' ok'} to use them, or correct any, e.g. {(tid + ' ') if tid else ''}buy=220.2 pnl=524.4" +
                    (", and add coin=TICKER" if not r.get("coin") else "") + ".")

def run_job(st, j):
    from . import pipeline, auto
    chat = j["chat_id"]; work = Path(tempfile.mkdtemp(prefix="trade-"))
    def keep_pending(job, r, tag):
        with LOCK:
            pend = [p for p in (st.get("pending") or []) if p.get("tag") != tag] if isinstance(st.get("pending"), list) else []
            pend.append({"job": job, "coin": r.get("coin"), "tag": tag, "at": datetime.now(WAT).isoformat(timespec="seconds")}); st["pending"] = pend
    def done(r, tag):
        send_result(chat, r, tag)
        with LOCK:
            st["log"] = (st.get("log") or [])[-50:] + [{"at": datetime.now(WAT).isoformat(timespec="seconds"), "coin": r["coin"], "loss": r["loss"], "tag": tag,
                                                        "numbers": {k: v["text"] for k, v in r["numbers"].items()}, "qc": r["qc"]["pass"]}]
    if j["kind"] == "confirm":
        extra = parse_options(j["text"]); pend = st.get("pending") or []
        todo = [p for p in pend if not extra.get("trade") or p.get("tag") == extra["trade"]]
        if not todo: tg.send_message(chat, "There's nothing waiting for confirmation."); return
        for p in todo:
            d = work / (p.get("tag") or "x"); d.mkdir(exist_ok=True)
            src, o = fetch_source(p["job"], d); o.pop("trade", None)
            if extra.get("coin"): o["coin"] = extra["coin"]
            elif p.get("coin"): o["coin"] = p["coin"]
            progress(f"rendering {p.get('tag') or 'the edit'} with your numbers")
            r = pipeline.run(src, d / "out", o, log=progress, overrides=extra.get("overrides", {}))
            tag = (p["tag"] + ": ") if p.get("tag") else ""
            with LOCK: st["pending"] = [x for x in (st.get("pending") or []) if x is not p]
            if r["status"] == "ok": done(r, tag)
            else: tg.send_message(chat, tag + r.get("message", "Couldn't render."))
        return
    o = parse_options(j["text"]); url = None
    if not j.get("file_id"): url = re.search(r"https?://\S+", j["text"]).group(0)
    if url and not o.get("streamer"):
        h = infer_streamer(url)
        if h: o["streamer"] = h; o["streamer_name"] = h; j["text"] += f" streamer=@{h}"
    long_vod = False
    if url and "from" not in o and "to" not in o and not re.search(r"drive\.google|docs\.google", url):
        p = subprocess.run([sys.executable, "-m", "yt_dlp", "--print", "duration", "--no-playlist", url], capture_output=True, text=True)
        try: long_vod = float(p.stdout.strip().splitlines()[-1]) > 240
        except Exception: long_vod = False
    if long_vod:
        tg.send_message(chat, "That's a long video with no from= to=, so I'm scanning the whole stream for trades (each buy and its sell). This takes a while; I'll send each edit as it's done.")
        def emit(kind, **kw):
            if kind == "found":
                tr = kw["trades"]
                lines = [f"{t['id']}: in ~{_vod(t['in_t'])} (Bought {t['bought']}), out ~{_vod(t['out_t'])} (Sold {t['sold']}, PnL {t['pnl']})" for t in tr]
                msg = f"Found {len(tr)} complete trade(s) (buy and sell both on screen), editing them now:\n" + "\n".join(lines) if tr else "I didn't find a complete trade (a buy and its sell both readable on screen)."
                if kw["skipped"]: msg += f"\n\n{len(kw['skipped'])} more complete trade(s) not edited (cap 6, biggest PnL first)."
                if kw["partial"]: msg += f"\n{len(kw['partial'])} partial trade(s) skipped (buy or sell not visible)."
                tg.send_message(chat, msg)
            elif kind == "result":
                t, r = kw["trade"], kw["r"]; tag = t["id"] + ": "
                job = {"text": j["text"], "section": [t["start"], t["end"]]}
                if r["status"] == "confirm": keep_pending(job, r, t["id"]); ask_confirm(chat, r, tag)
                elif r["status"] == "ok": done(r, tag)
                else: tg.send_message(chat, tag + r.get("message", ""))
            elif kind == "error": tg.send_message(chat, f"{kw['trade']['id']}: failed: {kw['err']}")
        progress("scanning the stream for trades")
        auto.run(url, work, o, emit, log=progress)
        tg.send_message(chat, "VOD scan finished."); return
    src, o = fetch_source(j, work)
    r = pipeline.run(src, work / "out", o, log=progress, overrides=o.get("overrides"))
    if r["status"] == "confirm": keep_pending({k: j[k] for k in ("text", "file_id") if k in j}, r, ""); ask_confirm(chat, r)
    elif r["status"] == "ok": done(r, "")
    else: tg.send_message(chat, r["message"])

def classify(st, m):
    uid, chat = str((m.get("from") or {}).get("id", "")), (m.get("chat") or {}).get("id")
    if not chat: return None
    text = (m.get("text") or m.get("caption") or "").strip(); owner = _owner(st)
    if not owner:
        code = os.environ.get("CLAIM_CODE", "")
        if code and text.startswith("/claim") and text.split()[-1] == code: st["owner_id"] = uid; tg.send_message(chat, "You are now the owner of ClipCut Pro.\n\n" + HELP)
        else: tg.send_message(chat, "ClipCut Pro is private. If you are the owner, send /claim followed by your claim code.")
        return None
    if uid != owner: tg.send_message(chat, "This bot is private."); return None
    if text.startswith("/start") or text.startswith("/help"): tg.send_message(chat, HELP); return None
    if text.startswith("/status"): tg.send_message(chat, status_text()); return None
    vid = m.get("video") or (m.get("document") if str((m.get("document") or {}).get("mime_type", "")).startswith("video") else None)
    if vid and (vid.get("file_size") or 0) > 20 * 1024 * 1024:
        tg.send_message(chat, "That file is over 20 MB, and Telegram only lets bots download files up to 20 MB. Upload it to Google Drive, set sharing to 'Anyone with the link', and send me the link (same options work)."); return None
    if vid or re.search(r"https?://", text): return {"kind": "new", "chat_id": chat, "text": text, "file_id": vid["file_id"] if vid else None}
    o = parse_options(text); low = re.sub(r"^t\d+\s*", "", text.lower()).strip()
    if st.get("pending") and (low in ("ok", "okay", "yes", "confirm") or o.get("overrides") or o.get("coin")): return {"kind": "confirm", "chat_id": chat, "text": text}
    tg.send_message(chat, "Send a trade screen recording (file under 20 MB, Google Drive link, or a Twitch / X / YouTube link), or /help.")
    return None

def poll():
    minutes = float(os.environ.get("POLL_MINUTES", "330")); hard = float(os.environ.get("HARD_MINUTES", "345"))
    t0 = time.time(); st = S.load(); STATUS["started"] = t0
    if not isinstance(st.get("pending"), list): st["pending"] = [st["pending"]] if st.get("pending") else []
    q = queue.Queue(); busy = {"job": None}
    cur = st.get("current")
    if cur and cur.get("attempts", 0) < 2:   # resume the job a crashed/timed-out run didn't finish
        cur["attempts"] = cur.get("attempts", 0) + 1; q.put(cur)
        try: tg.send_message(cur["chat_id"], "I restarted and I'm resuming your last job now: " + (cur.get("text") or "uploaded video")[:100])
        except Exception: pass
    elif cur:
        try: tg.send_message(cur["chat_id"], "Your last job failed twice, so I stopped retrying it: " + (cur.get("text") or "uploaded video")[:100] + "\nSend it again, or a shorter part with from= to=.")
        except Exception: pass
    st["current"] = None
    for j in st.get("queue") or []: q.put(j)
    st["queue"] = []
    def worker():
        while True:
            j = q.get()
            if j is None: return
            busy["job"] = j; STATUS["job"] = j; progress("starting")
            with LOCK: st["current"] = j; S.save(st)
            try: run_job(st, j)
            except Exception as e: traceback.print_exc(); tg.send_message(j["chat_id"], friendly(e))
            busy["job"] = None; STATUS["job"] = None; STATUS["step"] = None
            with LOCK: st["current"] = None
            with LOCK: S.save(st)
    th = threading.Thread(target=worker, daemon=True); th.start()
    clip_ctrl = None
    try:
        from clipengine.telegram_flow import ClipEngineTelegramController
        clip_ctrl = ClipEngineTelegramController(tg, max_workers=int(os.environ.get("MAX_CONCURRENT_JOBS", "1")))
    except Exception as _ce_err:
        print("clipengine init skipped:", _ce_err)
    offset = None
    while True:
        el = (time.time() - t0) / 60
        if el > hard or (el > minutes and busy["job"] is None and q.empty()): break
        if el > minutes: time.sleep(20); continue      # finishing the running edit; new messages wait for the next poller (seconds away)
        try: res = tg.get_updates(offset, timeout=50)
        except Exception as e: print("getUpdates error", e); time.sleep(5); continue
        if not res.get("ok"): print("getUpdates:", res.get("description")); time.sleep(10); continue
        for u in res["result"]:
            offset = u["update_id"] + 1
            cb = u.get("callback_query")
            if cb and clip_ctrl:
                cb_uid = str((cb.get("from") or {}).get("id", ""))
                if _owner(st) and cb_uid == _owner(st):
                    try: clip_ctrl.handle_callback(cb)
                    except Exception as _e: traceback.print_exc()
                continue
            m = u.get("message") or {}
            if clip_ctrl and m and clip_ctrl.is_clip_message(m):
                uid = str((m.get("from") or {}).get("id", ""))
                if _owner(st) and uid == _owner(st):
                    try: clip_ctrl.handle_message(m)
                    except Exception as _e: traceback.print_exc(); tg.send_message((m.get("chat") or {}).get("id"), f"Clip engine error: {_e}")
                    continue
            with LOCK: j = classify(st, m)
            if not j: continue
            ahead = q.qsize() + (1 if busy["job"] else 0)
            tg.send_message(j["chat_id"], ("Got it. " if j["kind"] == "new" else "Got it, rendering with those numbers. ") +
                            (f"{ahead} job(s) ahead of it, it starts right after." if ahead else "Starting now."))
            q.put(j)
        if res["result"]: tg.get_updates(offset, timeout=0)
        STATUS["queue"] = q.qsize(); STATUS["pending"] = len(st.get("pending") or [])
        with LOCK: S.save(st)
    with LOCK:
        left = []
        while not q.empty():
            x = q.get_nowait()
            if x: left.append(x)
        st["queue"] = left; S.save(st)
    print(f"poller done after {(time.time() - t0) / 60:.1f} min, {len(left)} job(s) handed to the next run")

def fail():
    st = S.load()
    for j in st.get("queue") or []: tg.send_message(j["chat_id"], "The run crashed before finishing. Please send it again.")

if __name__ == "__main__":
    {"poll": poll, "fail": fail}[sys.argv[1]]()
