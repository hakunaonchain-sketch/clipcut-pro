"""Self-test without Telegram: python -m tradeedit.selftest <link> [from=.. to=.. coin=.. streamer=@..] [ok]
Runs the whole pipeline; 'ok' renders even if the numbers would need confirmation. Outputs go to selftest-out/."""
import json, re, shutil, sys
from pathlib import Path
from . import download, pipeline
from .bot import parse_options

def main():
    url = sys.argv[1]; rest = " ".join(sys.argv[2:]); o = parse_options(rest)
    out = Path("selftest-out"); out.mkdir(exist_ok=True); work = Path("selftest-work")
    if "from" in o and not re.search(r"drive\.google", url): src = download.fetch(url, work, section=(o.pop("from"), o.pop("to", None)))
    else: src = download.fetch(url, work)
    ov = o.pop("overrides", None)
    if re.search(r"\bok\b", rest) and ov is None: ov = {}
    r = pipeline.run(src, work / "out", o, overrides=ov)
    r.pop("plan", None)
    for k in ("path", "crop"):
        if r.get(k): shutil.copy(r[k], out)
    if r.get("qc"): shutil.copy(r["qc"]["contact"], out)
    (out / "result.json").write_text(json.dumps(r, indent=1, default=str)); print(json.dumps(r, indent=1, default=str))

if __name__ == "__main__": main()
