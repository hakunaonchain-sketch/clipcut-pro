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
HELP = ("ClipCut Pro: trading edits.\n\n"
        "Send a trade screen recording and get back a finished 16:9 edit (1920x1080, 30 fps): hook banner, callouts for the coin, the buy, the move and the "
        "exit/PnL, eased zooms with spotlight, glow box, arrow and numbered steps on the exact frames the numbers appear, speed-ramps through dead "
        "stretches, the streamer's voice with bold captions, original SFX + a ducked music bed at -14 LUFS.\n\n"
        "1) Send ONE of:\n"
        "- a video file (Telegram lets bots download up to 20 MB)\n"
        "- a Google Drive link (anyone with the link) for bigger files\n"
        "- a Twitch VOD, X or YouTube link. With from=HH:MM:SS to=HH:MM:SS I edit that part. Without them (or for a long VOD) I scan the whole "
        "stream, find each trade's buy (IN) and sell (OUT), cut every complete trade from the buy to the reaction after the sell, and edit up to 6 of the biggest.\n\n"
        "Options in the same message:\n"
        "streamer=@handle  (X handle for the credit line 'ft. @handle' and the caption name)\n"
        "coin=TICKER  (if the coin name isn't readable on screen)\n\n"
        "2) Numbers: every number on a card is read off the screen (OCR on many frames, checked against PnL = Sold + Holding - Bought). "
        "Numbers that are only spoken never go on a card. If a reading is unsure I send you a crop and the numbers first. Reply:\n"
        "ok  (render everything waiting)\n"
        "t2 ok  /  t2 buy=220.2 pnl=524.4  (one trade from a VOD scan; up= sell= holding= too, pnl=skip to drop one)\n"
        "coin=ONBOARD  (if I couldn't read the coin)\n\n"
        "3) You get: the MP4, the X caption ('<Streamer> says <claim>' + 2-4 exact quotes), the credit line, and the numbers with the time each was read at. "
        "A losing trade is framed as risk management, never shown as a win.")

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
    if job.get("section"): return download.fetch(url, work, section=tuple(job["section"])), o
    if not re.search(r"drive\.google\.com|docs\.google\.com", url) and ("from" in o or "to" in o):
        src = download.fetch(url, work, section=(o.get("from", 0), o.get("to")))
        o.pop("from", None); o.pop("to", None); return src, o
    return download.fetch(url, work), o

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
            r = pipeline.run(src, d / "out", o, log=lambda s: None, overrides=extra.get("overrides", {}))
            tag = (p["tag"] + ": ") if p.get("tag") else ""
            with LOCK: st["pending"] = [x for x in (st.get("pending") or []) if x is not p]
            if r["status"] == "ok": done(r, tag)
            else: tg.send_message(chat, tag + r.get("message", "Couldn't render."))
        return
    o = parse_options(j["text"]); url = None
    if not j.get("file_id"): url = re.search(r"https?://\S+", j["text"]).group(0)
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
        auto.run(url, work, o, emit)
        tg.send_message(chat, "VOD scan finished."); return
    src, o = fetch_source(j, work)
    r = pipeline.run(src, work / "out", o, log=lambda s: tg.send_message(chat, s), overrides=o.get("overrides"))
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
    t0 = time.time(); st = S.load()
    if not isinstance(st.get("pending"), list): st["pending"] = [st["pending"]] if st.get("pending") else []
    q = queue.Queue(); busy = {"job": None}
    for j in st.get("queue") or []: q.put(j)
    st["queue"] = []
    def worker():
        while True:
            j = q.get()
            if j is None: return
            busy["job"] = j
            try: run_job(st, j)
            except Exception as e: traceback.print_exc(); tg.send_message(j["chat_id"], f"Failed: {str(e)[-500:]}")
            busy["job"] = None
            with LOCK: S.save(st)
    th = threading.Thread(target=worker, daemon=True); th.start()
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
            m = u.get("message") or {}
            with LOCK: j = classify(st, m)
            if not j: continue
            ahead = q.qsize() + (1 if busy["job"] else 0)
            tg.send_message(j["chat_id"], ("Got it. " if j["kind"] == "new" else "Got it, rendering with those numbers. ") +
                            (f"{ahead} job(s) ahead of it, it starts right after." if ahead else "Starting now."))
            q.put(j)
        if res["result"]: tg.get_updates(offset, timeout=0)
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
