"""Auto-find mode for long videos with no from/to: scan the VOD, pair each buy (IN) with its sell (OUT), cut each trade from a little
before the buy to the reaction after the sell, and run the normal pipeline on each cut (best trades first, by PnL size)."""
import os, time
from pathlib import Path
from . import scan, download, pipeline

MAX_TRADES = int(os.environ.get("MAX_TRADES", "6"))

def hms(t): t = int(t); return f"{t // 3600}:{t % 3600 // 60:02d}:{t % 60:02d}"

def run(url, work, opts, emit, log=print):
    t_start = time.time(); work = Path(work); work.mkdir(parents=True, exist_ok=True)
    res = scan.scan_vod(url, int(os.environ.get("SCAN_EVERY_S", "20")), log=log)
    if res is None: raise RuntimeError("Couldn't read this link as a stream to scan. Add from=HH:MM:SS to=HH:MM:SS around the trade.")
    recs, total = res
    full, partial = scan.find_trades(recs, total, log=log)
    try:
        import json
        (work / "scan_recs.json").write_text(json.dumps([{k: (v["text"] if isinstance(v, dict) and "text" in v else v) for k, v in r.items() if k in ("t", "consistent", "bought", "sold", "holding", "pnl")} for r in recs]))
    except Exception: pass
    full.sort(key=lambda t: -abs(t.get("pnl_value", 0))); picked = full[:MAX_TRADES]; picked.sort(key=lambda t: t["start"])
    for i, t in enumerate(picked, 1): t["id"] = f"t{i}"
    emit("found", trades=picked, skipped=full[MAX_TRADES:], partial=partial, scan_s=time.time() - t_start)
    out = []
    for t in picked:
        d = work / t["id"]; d.mkdir(exist_ok=True)
        try:
            log(f"{t['id']}: downloading the cut")
            src = None
            for k in range(3):
                try: src = download.fetch(url, d, section=(t["start"], t["end"])); break
                except Exception as e:
                    if k == 2: raise
                    time.sleep(20 * (k + 1))
            log(f"{t['id']}: reading numbers and editing")
            r = pipeline.run(src, d / "out", dict(opts), log=lambda s: None)
            r["trade"] = t; emit("result", trade=t, r=r); out.append(r)
        except Exception as e:
            emit("error", trade=t, err=str(e)[-400:])
    return out, time.time() - t_start
