"""ClipCut Pro: trading edit bot (GitHub Actions, polls Telegram).
  python -m tradeedit.bot peek     -> read new messages, answer /help at once, queue jobs (new edits or number confirmations)
  python -m tradeedit.bot process  -> run queued jobs, send the edit + X caption + credit + numbers list
  python -m tradeedit.bot fail     -> tell the chat the run crashed"""
import json, os, re, sys, tempfile, traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path
from . import tg, store as S

JOBS = Path(os.environ.get("RUNNER_TEMP", tempfile.gettempdir())) / "jobs.json"
WAT = timezone(timedelta(hours=1))
HELP = ("ClipCut Pro: trading edits.\n\n"
        "Send a trade screen recording and get back a finished 16:9 edit (1920x1080, 30 fps): hook banner, callouts for the coin, the buy, the move and the "
        "exit/PnL, eased zooms with spotlight, glow box, arrow and numbered steps on the exact frames the numbers appear, speed-ramps through dead "
        "stretches, the streamer's voice uncut with bold captions, original SFX + a ducked music bed at -14 LUFS.\n\n"
        "1) Send ONE of:\n"
        "- a video file (Telegram lets bots download up to 20 MB)\n"
        "- a Google Drive link (anyone with the link) for bigger files\n"
        "- a Twitch VOD, X or YouTube link with from=HH:MM:SS to=HH:MM:SS around the trade\n\n"
        "Options in the same message:\n"
        "streamer=@handle  (X handle for the credit line 'ft. @handle' and the caption name)\n"
        "coin=TICKER  (if the coin name isn't readable on screen)\n"
        "from=HH:MM:SS to=HH:MM:SS  (only that part; needed for long videos, max 4 min)\n\n"
        "2) Numbers: every number on a card is read off the screen (OCR on many frames, checked against PnL = Sold + Holding - Bought). "
        "Numbers that are only spoken never go on a card. If a reading is unsure I send you a crop and the numbers first. Reply:\n"
        "ok  (render with these)\n"
        "buy=220.2 pnl=524.4  (correct any of buy / up / sell / pnl / holding; use pnl=skip to drop one)\n"
        "coin=ONBOARD  (if I couldn't read the coin)\n\n"
        "3) You get: the MP4, the X caption ('<Streamer> says <claim>' + 2-4 exact quotes), the credit line, and the list of numbers with the time each was read at. "
        "A losing trade is framed as risk management, never shown as a win.\n\n"
        "Replies can take a while (free servers check about every 5 minutes).")

def set_output(k, v):
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as f: f.write(f"{k}={v}\n")

def _owner(st): return (os.environ.get("ALLOWED_USER_ID") or "").strip() or (str(st["owner_id"]) if st.get("owner_id") else "")

def hms(s):
    p = [float(x) for x in s.split(":")]; v = 0
    for x in p: v = v * 60 + x
    return v

def parse_options(text):
    o = {}
    for k, v in re.findall(r"\b(from|to|coin|streamer|buy|bought|up|peak|sell|sold|pnl|holding|hold)\s*=\s*(\S+)", text, re.I):
        k = k.lower()
        if k in ("from", "to"): o[k] = hms(v)
        elif k == "coin": o["coin"] = v.lstrip("\x24").upper()
        elif k == "streamer": o["streamer"] = v.lstrip("@"); o["streamer_name"] = v.lstrip("@")
        else: o.setdefault("overrides", {})[k] = v
    return o

def peek():
    st = S.load(); res = tg.get_updates()
    if not res.get("ok"): print("getUpdates:", res.get("description")); set_output("has_jobs", "false"); return
    ups = res["result"]; jobs = []
    for u in ups:
        m = u.get("message") or {}
        uid, chat = str((m.get("from") or {}).get("id", "")), (m.get("chat") or {}).get("id")
        if not chat: continue
        text = (m.get("text") or m.get("caption") or "").strip(); owner = _owner(st)
        if not owner:
            code = os.environ.get("CLAIM_CODE", "")
            if code and text.startswith("/claim") and text.split()[-1] == code: st["owner_id"] = uid; tg.send_message(chat, "You are now the owner of ClipCut Pro.\n\n" + HELP)
            else: tg.send_message(chat, "ClipCut Pro is private. If you are the owner, send /claim followed by your claim code.")
            continue
        if uid != owner: tg.send_message(chat, "This bot is private."); continue
        if text.startswith("/start") or text.startswith("/help"): tg.send_message(chat, HELP); continue
        vid = m.get("video") or (m.get("document") if str((m.get("document") or {}).get("mime_type", "")).startswith("video") else None)
        if vid and (vid.get("file_size") or 0) > 20 * 1024 * 1024:
            tg.send_message(chat, "That file is over 20 MB, and Telegram only lets bots download files up to 20 MB. Upload it to Google Drive, set sharing to 'Anyone with the link', and send me the link (same options work)."); continue
        if vid or re.search(r"https?://", text):
            jobs.append({"kind": "new", "chat_id": chat, "text": text, "file_id": vid["file_id"] if vid else None}); continue
        low = text.lower(); o = parse_options(text)
        if st.get("pending") and (low in ("ok", "okay", "yes", "confirm") or o.get("overrides") or o.get("coin")):
            jobs.append({"kind": "confirm", "chat_id": chat, "text": text}); continue
        tg.send_message(chat, "Send a trade screen recording (file under 20 MB, Google Drive link, or a Twitch / X / YouTube link with from= to=), or /help.")
    if ups: tg.get_updates(offset=max(u["update_id"] for u in ups) + 1)
    S.save(st); JOBS.write_text(json.dumps(jobs))
    for j in jobs: tg.send_message(j["chat_id"], "Got it. Reading the numbers off the screen now." if j["kind"] == "new" else "Got it. Rendering with those numbers now.")
    set_output("has_jobs", "true" if jobs else "false")

def fetch_source(job, work):
    from . import download
    o = parse_options(job["text"])
    if job.get("file_id"): return tg.download_file(job["file_id"], work / "source.mp4"), o
    url = re.search(r"https?://\S+", job["text"]).group(0)
    drive = re.search(r"drive\.google\.com|docs\.google\.com", url)
    if not drive and ("from" in o or "to" in o):
        src = download.fetch(url, work, section=(o.get("from", 0), o.get("to")))
        o.pop("from", None); o.pop("to", None); return src, o
    return download.fetch(url, work), o

def send_result(chat, r):
    v = tg.send_video(chat, r["path"], f"{r['coin']} trade edit · 16:9 1920x1080 · {r['qc']['duration']:.1f} s · {r['qc']['lufs']} LUFS", 1920, 1080)
    if not v.get("ok"): tg.send_document(chat, r["path"], f"{r['coin']} trade edit (sent as a file: {v.get('description')})")
    tg.send_message(chat, "X caption:\n\n" + r["caption"])
    if r.get("credit"): tg.send_message(chat, r["credit"])
    nums = "\n".join(f"{k}: {v['text']}  (read at {v['t']:.2f} s and {v['t2']:.2f} s of the clip" + (", decimal placed by the PnL check" if v.get("dot_inserted") else "") +
                     (", confirmed by you" if v.get("confirmed") else "") + ")" for k, v in r["numbers"].items())
    q = r["qc"]; qc = "QC " + ("PASS" if q["pass"] else "FAIL") + ": " + ", ".join(f"{k} {'ok' if v else 'FAIL'}" for k, v in q["checks"].items())
    tg.send_message(chat, "Numbers on the cards (all read from the screen):\n" + nums + "\n\n" + qc + ("\n\nNotes: " + "; ".join(r["notes"]) if r["notes"] else ""))

def ask_confirm(chat, r):
    tg.send_photo(chat, r["crop"], "Panel at the sell/peak frame")
    nums = "\n".join(f"{k}: {v['text']}  (at {v['t']:.2f} s)" for k, v in r["ev"].items() if k in ("buy", "peak", "sell", "pnl", "holding"))
    tg.send_message(chat, "Before I render, please check these on-screen numbers:\n" + nums + "\n\nWhy: " + "; ".join(r["doubts"]) +
                    "\n\nReply ok to use them, or correct any, e.g. buy=220.2 pnl=524.4 (up= sell= holding= too, pnl=skip to drop one)" +
                    (", and add coin=TICKER" if not r.get("coin") else "") + ".")

def process():
    from . import pipeline
    jobs = json.loads(JOBS.read_text()) if JOBS.exists() else []
    st = S.load()
    for j in jobs:
        chat = j["chat_id"]
        try:
            work = Path(tempfile.mkdtemp(prefix="trade-")); ov = None
            if j["kind"] == "confirm":
                pend = st.get("pending")
                if not pend: tg.send_message(chat, "There's nothing waiting for confirmation. Send the video again."); continue
                extra = parse_options(j["text"]); ov = extra.get("overrides", {})
                job = pend["job"]; src, o = fetch_source(job, work); o.update({k: v for k, v in extra.items() if k in ("coin",)})
                if pend.get("coin") and not o.get("coin"): o["coin"] = pend["coin"]
            else:
                src, o = fetch_source(j, work)
                ov = o.get("overrides")
            r = pipeline.run(src, work / "out", o, log=lambda s: tg.send_message(chat, s), overrides=ov)
            if r["status"] == "confirm":
                st["pending"] = {"job": {k: j[k] for k in ("text", "file_id") if k in j} if j["kind"] == "new" else st["pending"]["job"], "coin": r.get("coin"),
                                 "at": datetime.now(WAT).isoformat(timespec="seconds")}
                ask_confirm(chat, r)
            elif r["status"] == "ok":
                send_result(chat, r); st["pending"] = None
                st["log"] = (st.get("log") or [])[-50:] + [{"at": datetime.now(WAT).isoformat(timespec="seconds"), "coin": r["coin"], "loss": r["loss"],
                                                            "numbers": {k: v["text"] for k, v in r["numbers"].items()}, "qc": r["qc"]["pass"]}]
            else: tg.send_message(chat, r["message"])
        except Exception as e:
            traceback.print_exc(); tg.send_message(chat, f"Failed: {str(e)[-500:]}")
        S.save(st)
    S.save(st)

def fail():
    jobs = json.loads(JOBS.read_text()) if JOBS.exists() else []
    for j in jobs: tg.send_message(j["chat_id"], "The run crashed before finishing. Please send it again.")

if __name__ == "__main__":
    {"peek": peek, "process": process, "fail": fail}[sys.argv[1]]()
