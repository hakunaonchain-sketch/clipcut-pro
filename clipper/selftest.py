"""End-to-end check without Telegram: python -m clipper.selftest URL_OR_FILE [options] -> clips, .srt and messages in ./selftest-out (uploaded as an Actions artifact)."""
import json, sys
from pathlib import Path
from . import pro, download, qc as Q

def main():
    src, opts = sys.argv[1], " ".join(sys.argv[2:])
    out = Path("selftest-out"); out.mkdir(exist_ok=True)
    if src.startswith("http"): src = download.fetch(src, out / "src")
    st = {"owner_id": None, "clips": [], "analytics": [], "proposals": [], "weights_active": None}
    msgs = []
    def emit(kind, **kw):
        if kind in ("status", "error"): print(f"[{kind}] {kw['text']}", flush=True); msgs.append(kw["text"])
        else: m = pro.message(kw, Q.load_weights()); print(m, flush=True); msgs.append(m)
    res, rej = pro.run(src, pro.parse_options(opts), out, emit, st, sys.argv[1])
    (out / "messages.txt").write_text("\n\n----\n\n".join(msgs)); (out / "clip_log.json").write_text(json.dumps(st["clips"], indent=1))
    print(f"SELFTEST: {len(res)} clip(s), {len(rej)} rejected")
    sys.exit(0 if res or rej else 1)

if __name__ == "__main__": main()
