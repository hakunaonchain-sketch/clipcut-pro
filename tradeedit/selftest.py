"""Self-test without Telegram: python -m tradeedit.selftest <link> [from=.. to=.. coin=.. streamer=@..] [ok]
Long links without from/to use the VOD scan (auto-find trades). 'ok' renders even if numbers would need confirmation. Outputs: selftest-out/."""
import json, re, shutil, subprocess, sys, time
from pathlib import Path
from . import download, pipeline, auto
from .bot import parse_options

def main():
    t0 = time.time(); url = sys.argv[1]; rest = " ".join(sys.argv[2:]); o = parse_options(rest)
    out = Path("selftest-out"); out.mkdir(exist_ok=True); work = Path("selftest-work")
    ov = o.pop("overrides", None)
    if not o.get("streamer"):
        from .bot import infer_streamer
        h = infer_streamer(url)
        if h: o["streamer"] = h; o["streamer_name"] = h
    if re.search(r"\bok\b", rest) and ov is None: ov = {}
    if "from" not in o and not re.search(r"drive\.google", url):
        p = subprocess.run([sys.executable, "-m", "yt_dlp", "--print", "duration", "--no-playlist", url], capture_output=True, text=True)
        try: dur = float(p.stdout.strip().splitlines()[-1])
        except Exception: dur = 0
        if dur > 240:
            log = []
            def emit(kind, **kw):
                if kind == "found":
                    log.append({"found": kw["trades"], "skipped": kw["skipped"], "partial": kw["partial"], "scan_s": kw["scan_s"]}); print(json.dumps(log[-1], default=str)[:6000], flush=True)
                elif kind == "result":
                    r = dict(kw["r"]); r.pop("plan", None); tid = kw["trade"]["id"]
                    for k in ("path", "crop"):
                        if r.get(k): shutil.copy(r[k], out / f"{tid}_{Path(r[k]).name}")
                    if r.get("qc"): shutil.copy(r["qc"]["contact"], out / f"{tid}_contact.jpg")
                    log.append({"trade": kw["trade"], "result": r}); print(json.dumps(log[-1], default=str)[:4000], flush=True)
                else: log.append({"error": kw.get("err"), "trade": kw.get("trade")}); print(log[-1], flush=True)
            _, secs = auto.run(url, work, o, emit)
            if (work / "scan_recs.json").exists(): shutil.copy(work / "scan_recs.json", out)
            from . import ocr as _o
            log.append({"total_s": time.time() - t0, "gemini_errors": sorted(set(_o.GEM_ERRORS))[:10]}); (out / "result.json").write_text(json.dumps(log, indent=1, default=str)); return
    if "from" in o and not re.search(r"drive\.google", url): src = download.fetch(url, work, section=(o.pop("from"), o.pop("to", None)))
    else: src = download.fetch(url, work)
    r = pipeline.run(src, work / "out", o, overrides=ov)
    r.pop("plan", None)
    from . import ocr as _o
    r["gemini_errors"] = sorted(set(_o.GEM_ERRORS))[:10]
    for k in ("path", "crop"):
        if r.get(k): shutil.copy(r[k], out)
    if r.get("qc"): shutil.copy(r["qc"]["contact"], out)
    (out / "result.json").write_text(json.dumps(r, indent=1, default=str)); print(json.dumps(r, indent=1, default=str))

if __name__ == "__main__": main()
