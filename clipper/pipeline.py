"""source video -> transcript -> picked moments -> rendered clips + X captions. emit(kind, **kw) reports progress."""
import argparse, json, re, shutil, subprocess, sys, traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from . import transcribe as T, pick as P, render as R, captions as C, track, trim as TR, transcript as TS

def hms(t):
    t = int(round(t)); return f"{t//3600}:{t%3600//60:02d}:{t%60:02d}"

def parse_time(s):
    parts = [float(x) for x in s.split(":")]
    return sum(p * 60 ** i for i, p in enumerate(reversed(parts)))

def parse_options(text):
    """'<link> 9:16 clips=4 speaker=DegenLotus from=20:00 to=45:00'"""
    o = {"ratio": "16:9", "n": 4, "speaker": "Speaker", "from": None, "to": None, "len": None, "trim": True, "raw": False, "badge": False}
    if re.search(r"\b9\s*:\s*16\b", text): o["ratio"] = "9:16"
    if m := re.search(r"\b(?:clips?|n)\s*[=:]\s*(\d)", text, re.I): o["n"] = max(1, min(5, int(m.group(1))))
    if m := re.search(r"speaker\s*[=:]\s*(.+?)(?=\s+(?:clips?|n|from|to|speaker|len|length|trim|badge)\s*[=:]|\s+(?:raw|nocap|nocaps|no-cap|story|strict)\b|\s+badge\b|\s+9\s*:\s*16|\s+16\s*:\s*9|$)", text, re.I | re.S): o["speaker"] = m.group(1).strip().strip("\"'") or "Speaker"
    if m := re.search(r"\b(?:len|length)\s*[=:]\s*(short|medium|long)\b", text, re.I): o["len"] = m.group(1).lower()
    if re.search(r"\btrim\s*[=:]\s*(off|no|false|0)\b", text, re.I): o["trim"] = False
    if re.search(r"\b(?:raw|nocaps?|no-caps?)\b", text, re.I): o["raw"] = True          # no captions, no on-screen text; tighter cuts; transcript sent as text
    if re.search(r"\bbadge\b(?!\s*[=:]\s*(?:off|no|false|0)\b)", text, re.I): o["badge"] = True   # raw mode only: keep the small @hakuna_clips badge
    for k in ("from", "to"):
        if m := re.search(rf"\b{k}\s*[=:]\s*([\d:.]+)", text, re.I): o[k] = parse_time(m.group(1))
    return o

def run(source, opts, outdir, emit):
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    work = outdir / "work"; work.mkdir(exist_ok=True)
    offset = 0.0
    if opts["from"] is not None or opts["to"] is not None:
        a, b = opts["from"] or 0.0, opts["to"]
        cut = work / "section.mp4"
        cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-ss", str(a)] + (["-t", str(b - a)] if b else []) + ["-i", str(source), "-c:v", "libx264", "-preset", "ultrafast", "-crf", "20", "-c:a", "aac", "-b:a", "160k", str(cut)]
        subprocess.run(cmd, check=True); source, offset = cut, a
    raw = bool(opts.get("raw"))
    emit("status", text="Transcribing…")
    words, engine = T.transcribe(source, work)
    lines = T.make_lines(words)
    total = words[-1]["end"]
    emit("status", text=f"Transcribed {hms(total)} of speech ({len(words)} words, {engine}). Picking moments…")
    picks, method = P.pick(lines, opts["n"], opts["speaker"], words, opts.get("len"), hooks=not raw)
    if not picks:
        emit("error", text="I couldn't find a moment of 12 to 58 seconds that opens on a clean, standalone hook sentence and ends on its payoff."); return []
    emit("status", text=f"Picked {len(picks)} moment(s) using {method}. Rendering…")
    results = []
    for k, p in enumerate(picks, 1):
        # word-level cut: start just before the hook word, end just after the last word, never clipping into a neighbouring word
        prev_end = words[p["i0"] - 1]["end"] if p["i0"] > 0 else 0.0
        t0 = max(0.0, min(p["t0"], max(prev_end + 0.03, p["t0"] - (0.12 if raw else 0.08))))
        nxt = words[p["i1"] + 1]["start"] if p["i1"] + 1 < len(words) else p["t1"] + 0.3
        t1 = min(max(p["t1"] + 0.05, min(p["t1"] + (0.15 if raw else 0.25), nxt - 0.03)), t0 + 59.5)
        stem = f"clip{k}-{p['category']}"
        names = [x.strip() for x in re.split(r"\s*(?:&|\+|/)\s*", opts["speaker"]) if x.strip()]   # speaker=Host & Guest -> name tags in the split layout
        names = names if len(names) == 2 and not raw else None
        cuts = []
        if raw:   # dead air and filler out, cuts only between words in measured silence, 120 ms of breath room kept, 30 ms audio fades at every join
            try: cuts = TR.plan_cuts_raw(words, t0, t1, TR.silences(source, t0, t1))
            except Exception as e: print(f"raw cut planning failed, no cuts: {str(e)[-200:]}", file=sys.stderr, flush=True)
        elif opts.get("trim", True):   # gentle pause removal: only where the words have a gap AND the audio is really quiet
            try: cuts = TR.plan_cuts(words, t0, t1, TR.silences(source, t0, t1))
            except Exception as e: print(f"pause detection failed, no trimming: {str(e)[-200:]}", file=sys.stderr, flush=True)
        applied = {}
        try: crop = R.detect_content(source, t0, t1)   # baked-in bars/padding around the picture are cropped away first
        except Exception as e: crop = None; print(f"bar detection failed: {str(e)[-120:]}", file=sys.stderr, flush=True)
        tmp, ln = R.prepare_cut(source, t0, t1, work, stem, cuts=cuts, info=applied, crop=crop, fade=0.03 if raw else 0.012)
        cuts = applied.get("cuts", [])
        cwords = TR.remap(words, t0, cuts) if cuts else None   # words on the trimmed timeline, so captions stay in sync
        try:
            cdur = R.probe(tmp)[2]
            removed = sum(b - a for a, b in cuts)
            plans = dict(zip(('9:16', '16:9'), R.make_plans(tmp, cdur, p["headline"], names)))   # tracking runs on the trimmed cut, so the crop stays in sync   # never raises; centre crop / full frame on failure
            cap = C.x_caption(p["hook"], opts["speaker"], p["quotes"], p["headline"] if p["title_score"] else None)
            post = C.post_text(p["hook"], opts["speaker"], p["clip_text"], p["headline"] if p["title_score"] else None)
            rw = (cwords, 0.0, cdur) if cwords else (words, t0, t1)   # (words, t0, t1) as render_ratio wants them
            transcript = TS.format_transcript(TS.kept_words(words, t0, t1, cuts)) if raw else ""
            if raw: (outdir / f"{stem}-transcript.txt").write_text(transcript + "\n")
            def do(ratio):
                out = outdir / f"{stem}-{ratio.replace(':', 'x')}.mp4"
                kw = dict(speaker=opts["speaker"], plan=plans[ratio], raw=raw, badge=bool(opts.get("badge")))
                try:
                    info = R.render_ratio(tmp, ln, *rw, out, ratio, work, **kw)
                    if info["size"] > 48 * 1024 * 1024: info = R.render_ratio(tmp, ln, *rw, out, ratio, work, crf=26, **kw)
                except Exception as e:
                    print(f"render {ratio} failed: {(getattr(e, 'stderr', '') or str(e))[-600:]}", file=sys.stderr, flush=True)
                    if kw["plan"] and kw["plan"].get("mode") in ("tracked", "split"):   # tracked/split crop failed: redo with a centre crop / full frame
                        kw["plan"] = plans[ratio] = {"mode": "center" if ratio == "9:16" else "full", "keys": None, "info": "tracked render failed, used fallback"}
                        info = R.render_ratio(tmp, ln, *rw, out, ratio, work, **kw)
                    else: raise
                return ratio, out, info
            with ThreadPoolExecutor(max_workers=2) as ex:   # both outputs encode at the same time (ffmpeg runs as separate processes)
                done = dict((r, (o, i)) for r, o, i in ex.map(do, ("9:16", "16:9")))
            for ratio in ("9:16", "16:9"):
                out, info = done[ratio]
                opt = p["options"]
                res = {"n": k, "category": p["category"], "start": hms(t0 + offset), "end": hms(t1 + offset), "duration": info["duration"], "path": str(out),
                       "size": info["size"], "x_caption": cap, "post_text": post, "ai_hook": p["ai_hook"], "ratio": ratio, "framing": info["framing"], "tracking": plans[ratio].get("info", ""),
                       "headline": p["headline"], "title_score": p["title_score"], "options": opt, "runner_up": p["runner_up"], "runner_score": p["runner_score"],
                       "opening": p["opening"], "hook_score": p["hook_score"], "parts": p["parts"], "total": p["total"], "reason": p["reason"],
                       "source_len": t1 - t0, "trimmed": removed, "voice": bool(applied.get("voice")), "last": ratio == "16:9", "raw": raw, "transcript": transcript}
                results.append(res)
                emit("clip", **res)
        finally:
            tmp.unlink(missing_ok=True)
    def opts_txt(r): return "\n".join(f"  {i + 1}. {o['text']}  ({o['score']}/100, {o['type'].replace('_', ' ')})" for i, o in enumerate(r.get("options") or [{"text": r["headline"], "score": r["title_score"], "type": "plain_claim"}]))
    (outdir / "captions.md").write_text("\n\n---\n\n".join(
        f"Clip {r['n']} — {r['ratio']} — {r['category']} — source {r['start']}–{r['end']} ({r['duration']:.1f}s, framing: {r['framing']})\nScore {r['total']}/100 (hook {r['parts']['hook']}, payoff {r['parts']['payoff']}, standalone {r['parts']['standalone']}, finance {r['parts']['finance']}) — {r['reason']}\nLength {r['duration']:.1f}s (source {r['source_len']:.1f}s, {r['trimmed']:.1f}s of pauses removed) · voice clean-up {'on' if r['voice'] else 'off'}\nHook options (best first):\n{opts_txt(r)}\nOpens: \"{r['opening']}\"\n\nX caption:\n{r['x_caption']}\n\nTikTok/Shorts/Reels text:\n{r['post_text']}" for r in results))
    shutil.rmtree(work, ignore_errors=True)
    return results

if __name__ == "__main__":  # local test: python -m clipper.pipeline FILE [options as one string] --out DIR
    ap = argparse.ArgumentParser(); ap.add_argument("file"); ap.add_argument("options", nargs="?", default=""); ap.add_argument("--out", default="out-test")
    a = ap.parse_args()
    def emit(kind, **kw):
        print(f"[{kind}]", kw.get("text") or json.dumps({k: v for k, v in kw.items() if k != 'x_caption'}), flush=True)
        if kind == "clip": print(kw["x_caption"], "\n", flush=True)
    run(a.file, parse_options(a.options), a.out, emit)
