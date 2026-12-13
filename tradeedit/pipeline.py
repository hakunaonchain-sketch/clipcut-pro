"""Trade edit pipeline: source -> CFR 30 fps 1920x1080 -> Groq Whisper -> on-screen OCR events -> (confirm if unsure) -> plan -> render
-> mix (-14 LUFS) -> mux -> QC -> X caption + credit + numbers list."""
import json, os, re, subprocess
from pathlib import Path
from . import ocr, plan as PL, compose, audio, transcribe as TR, qc, caption as CAP, coin as COIN

MAX_SRC = float(os.environ.get("MAX_SOURCE_SECONDS", "2000"))

def probe(p):
    j = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,width,height:format=duration", "-of", "json", str(p)]))
    v = next((s for s in j["streams"] if s["codec_type"] == "video"), None)
    return {"w": v["width"] if v else 0, "h": v["height"] if v else 0, "dur": float(j["format"].get("duration", 0)), "audio": any(s["codec_type"] == "audio" for s in j["streams"])}

def to_cfr(src, dst, t0=None, t1=None):
    """Constant 30 fps (fills dropped-frame gaps), 1920x1080 16:9. Non-16:9 sources are fitted inside 16:9 on a blurred background."""
    info = probe(src); ar = info["w"] / max(1, info["h"])
    vf = "fps=30,scale=1920:1080:flags=lanczos,setsar=1" if abs(ar - 16 / 9) < 0.02 else \
         "split[a][b];[a]scale=1920:1080,boxblur=30:5[bg];[b]scale=-2:1080[fg];[bg][fg]overlay=(W-w)/2:0,fps=30,setsar=1"
    cmd = ["ffmpeg", "-y", "-loglevel", "error"] + (["-ss", str(t0)] if t0 is not None else []) + ["-i", str(src)] + (["-t", str(t1 - (t0 or 0))] if t1 else [])
    cmd += ["-vf", vf, "-r", "30", "-fps_mode", "cfr", "-c:v", "libx264", "-preset", "veryfast", "-crf", "16", "-g", "15", "-c:a", "aac", "-b:a", "192k", "-ar", "44100", str(dst)]
    subprocess.run(cmd, check=True)
    return dst, abs(ar - 16 / 9) >= 0.02

def apply_overrides(ev, ov):
    """Hakuna's confirmed numbers replace the OCR text for that card (marked confirmed)."""
    keymap = {"buy": "buy", "bought": "buy", "sell": "sell", "sold": "sell", "pnl": "pnl", "up": "peak", "peak": "peak", "holding": "holding", "hold": "holding"}
    for k, v in (ov or {}).items():
        k2 = keymap.get(k)
        if not k2 or k2 not in ev: continue
        if v.lower() in ("none", "skip", "-"): ev.pop(k2); continue
        txt = v if v.startswith(("+", "-", "\x24")) else "\x24" + v
        if k2 in ("pnl", "peak") and not txt.startswith(("+", "-")): txt = "+" + txt
        txt = re.sub(r"^([+-]?)(\d)", lambda m: m.group(1) + "\x24" + m.group(2), txt)
        ev[k2] = dict(ev[k2], text=txt, value=float(re.sub(r"[^\d.]", "", txt.split("(")[0]) or 0) * (-1 if txt.startswith("-") else 1), confirmed=True)
    return ev

def check_numbers(src, ev, work, log):
    """Second opinion with Gemini vision on the exact frames. Returns list of doubts (empty = clean)."""
    doubts = []
    for key, col in (("peak", "pnl"), ("sell", "sold"), ("pnl", "pnl"), ("holding", "holding"), ("buy", "bought")):
        e = ev.get(key)
        if not e: continue
        img = ocr.crop_image(src, e["lab"], e["box"], e["t"], work / f"crop_{key}.png")
        g = ocr.gemini_read(img)
        if g is None:
            if e.get("dot_inserted"): doubts.append(f"{key}: decimal point placed by the PnL identity ({e['text']}), no vision check available")
            continue
        gv = g.get(col)
        if gv and ocr.norm(gv).split("(")[0] != ocr.norm(e["text"]).split("(")[0]:
            doubts.append(f"{key}: screen OCR {e['text']} vs vision {gv}")
    return doubts

def run(src, work, opts, log=print, overrides=None):
    work = Path(work); work.mkdir(parents=True, exist_ok=True)
    info = probe(src)
    t0 = opts.get("from"); t1 = opts.get("to")
    if not t0 and not t1 and info["dur"] > MAX_SRC: raise RuntimeError(f"The video is {info['dur'] / 60:.1f} min. Add from=HH:MM:SS to=HH:MM:SS around the trade (max {MAX_SRC / 60:.0f} min).")
    cfr, reframed = to_cfr(src, work / "cfr.mp4", t0, t1)
    notes = ["Source wasn't 16:9, so it is fitted inside 16:9 on a blurred background (no crop)."] if reframed else []
    dur = probe(cfr)["dur"]
    log("Reading the trade panel (OCR every 0.25 s)...")
    if dur <= 120: P, recs = ocr.scan(cfr, 0, dur, 0.25, log=lambda *a: print(*a))
    else:   # long trade: dense around the buy and the sell, coarse in the middle
        P, r1 = ocr.scan(cfr, 0, 40, 0.25, log=lambda *a: print(*a))
        _, r2 = ocr.scan(cfr, 40, dur - 60, max(1.0, (dur - 100) / 200), log=lambda *a: print(*a))
        _, r3 = ocr.scan(cfr, dur - 60, dur, 0.25, log=lambda *a: print(*a))
        recs = sorted(r1 + r2 + r3, key=lambda r: r["t"])
    if not P: return {"status": "no_panel", "message": "I couldn't find a Bought / Sold / Holding / PnL panel on screen, so I won't put numbers on cards. Send a clip where the position panel is visible."}
    ev, recs = ocr.events(recs)
    ev = apply_overrides(ev, overrides)
    log("Transcribing the voice (Groq Whisper)...")
    words, engine = TR.transcribe(cfr, work)
    coin_how = "given"
    coin = opts.get("coin")
    if not coin: coin, coin_how = COIN.detect(cfr, P, [ev[k]["t"] + d for k, d in (("buy", 1.0), ("buy", 3.0), ("sell", 0.0), ("peak", 0.0)) if ev.get(k)] or [1], work, words)
    if not (ev.get("sell") or ev.get("peak")):
        return {"status": "no_events", "message": "The panel is visible but no number held steady across two frames, so nothing can go on a card."}
    doubts = [] if overrides is not None else check_numbers(cfr, ev, work, log)
    if not coin: doubts.append("coin name not readable on screen, by vision or in what he says: reply coin=TICKER")
    if doubts and overrides is None:
        e = ev.get("sell") or ev.get("peak")
        crop = ocr.crop_image(cfr, e["lab"], e["box"], e["t"], work / "confirm.png")
        return {"gemini_errors": ocr.GEM_ERRORS[-5:], "status": "confirm", "ev": {k: {x: v[x] for x in ("t", "text")} for k, v in ev.items()}, "doubts": doubts, "crop": str(crop), "coin": coin}
    pl = PL.make(ev, words, coin, opts.get("streamer_name"), dur)
    log(f"Rendering the {pl['total']:.1f} s edit...")
    silent = compose.render(cfr, pl, work / "silent.mp4")
    wav = audio.mix(cfr, pl, work / "mix.wav")
    name = re.sub(r"\W+", "_", (pl["coin"] or "trade")).strip("_")
    out = work / f"trade_{name}.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(silent), "-i", str(wav), "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                    "-shortest", "-movflags", "+faststart", str(out)], check=True)
    q = qc.run(out, pl, recs, work)
    cap = CAP.make(words, pl, opts, ev)
    return {"status": "ok", "path": str(out), "plan": pl, "qc": q, "caption": cap["caption"], "credit": cap["credit"], "quotes": cap["quotes"],
            "numbers": pl["numbers_used"], "notes": notes + cap["notes"], "engine": engine, "coin": pl["coin"], "coin_how": coin_how, "loss": pl["loss"]}
