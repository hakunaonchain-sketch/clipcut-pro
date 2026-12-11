"""ClipCut Pro pipeline: transcribe -> candidate moments -> per-candidate edit list (teaser + trimmed body) -> QC rubric score -> reject / rework / publish
-> render the survivors (9:16 with the plain-English hook card, 16:9), .srt, TikTok caption, suggestions, clip log. emit(kind, **kw) reports progress."""
import re, shutil, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from . import transcribe as T, pick as P, render as R, trim as TR, transcript as TS, edl as E, qc as Q, hooks as H, captions as C
from .pipeline import hms, parse_options as _base_opts

WAT = timezone(timedelta(hours=1))

AD_LINE = re.compile(r"\b(right back|after (this|the) (message|break)|sponsor|brought to you|promo code|this episode is|support (for|comes)|subscribe|link in (the )?(bio|description))\b", re.I)


def parse_options(text):
    o = _base_opts(text); o["n"] = 3 if not re.search(r"\b(?:clips?|n)\s*[=:]", text, re.I) else o["n"]
    o["hook"] = not re.search(r"\bhook\s*[=:]\s*(off|no|false|0)\b", text, re.I)
    o["teaser"] = not re.search(r"\bteaser\s*[=:]\s*(off|no|false|0)\b", text, re.I)
    o["story"] = bool(re.search(r"\bstory\b", text, re.I))   # long raw 16:9 story clip for X only (60-150 s); everything else is 9:16 + raw 16:9 under 60 s
    if o["story"]: o["len"] = "story"; o["raw"] = False
    o["strict"] = bool(re.search(r"\bstrict\b", text, re.I))   # only send 80+ (PUBLISH); default also sends 70-79 as REWORK with fixes
    return o

def _log(*a): print(*a, file=sys.stderr, flush=True)

def plan_candidate(c, words, source, opts):
    """Edit list + QC for one candidate (no rendering). Never raises."""
    c = dict(c)
    story = bool(opts.get("story"))
    i0 = c["i0"]
    if 0 < i0 < len(words) and not re.search(r"[.?!]$", words[i0 - 1]["word"].strip()):   # starts mid-sentence: back up to the sentence start (max 8 s)
        j = i0
        while j > 0 and words[i0]["start"] - words[j - 1]["start"] <= 8 and not re.search(r"[.?!]$", words[j - 1]["word"].strip()):
            j -= 1
        if j < i0 and (j == 0 or re.search(r"[.?!]$", words[j - 1]["word"].strip())) and c["t1"] - words[j]["start"] <= (P.STORY_MAX_S - 1 if story else 59):
            c["i0"], c["t0"] = j, words[j]["start"]
    prev_end = words[c["i0"] - 1]["end"] if c["i0"] > 0 else 0.0
    t0 = max(0.0, min(c["t0"], max(prev_end + 0.03, c["t0"] - 0.12)))
    nxt = words[c["i1"] + 1]["start"] if c["i1"] + 1 < len(words) else c["t1"] + 0.3
    t1 = min(max(c["t1"] + 0.05, min(c["t1"] + 0.15, nxt - 0.03)), t0 + (P.STORY_MAX_S - 0.5 if story else 59.5))
    cuts = []
    if story:   # raw 16:9 story clip: the source window as spoken, no cuts, no teaser, natural pauses kept
        segs, info = [(0.0, t1 - t0)], {"teaser": False, "removed_s": 0.0, "tangent_s": 0.0}
    else:
        if opts.get("trim", True):
            try: cuts = TR.plan_cuts_raw(words, t0, t1, TR.silences(source, t0, t1))
            except Exception as e: _log("pause plan failed:", str(e)[-150:])
        segs, info = E.build(words, t0, t1, cuts, c.get("tangents") or [], c.get("open_span"), teaser=opts.get("teaser", True))
    nw = E.remap(words, t0, segs)
    dur = sum(b - a for a, b in segs)
    pauses, fillers = (0, 0) if story else E.dead_space(nw)
    if info["teaser"]:
        ot = c.get("open_text") or ""
        i_open = next((i for i, w in enumerate(words) if w["start"] >= c["open_span"][0] - 0.05), c["i0"])
    else:
        ot, i_open = c.get("opening", ""), c["i0"]
    hs = H.hook_strength(words, i_open)[0]
    q = Q.score(c, ot, hs, c["clip_text"], dur, pauses, fillers, info["teaser"], opts["_W"], story=story)
    return {"t0": t0, "t1": t1, "segs": segs, "edl": info, "words": nw, "dur": dur, "qc": q, "open_text": ot}

def run(source, opts, outdir, emit, store=None, source_title=""):
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    work = outdir / "work"; work.mkdir(exist_ok=True)
    W = Q.load_weights(store); opts["_W"] = W
    raw = bool(opts.get("raw")); story = bool(opts.get("story"))
    emit("status", text="Transcribing…")
    words, engine = T.transcribe(source, work)
    lines = T.make_lines(words)
    emit("status", text=f"Transcribed {hms(words[-1]['end'])} ({len(words)} words, {engine}). Finding and scoring moments…")
    lo, hi = P.LENGTHS.get(opts.get("len"), (15.0, 50.0))
    picks, method = P.pick(lines, 5, opts["speaker"], words, opts.get("len") or None, hooks=not raw)
    plans = []
    for c in picks:
        try: plans.append((c, plan_candidate(c, words, source, opts)))
        except Exception as e: _log("plan failed:", repr(e)[:200])
    bar = W["publish_at"] if opts.get("strict") else W["rework_at"]
    keep = sorted([(c, p) for c, p in plans if p["qc"]["verdict"] != "REJECT" and p["qc"]["total"] >= bar], key=lambda x: -x[1]["qc"]["total"])[:opts["n"]]
    rejected = [(c, p) for c, p in plans if (c, p) not in keep]
    rej_txt = "\n".join(f"- {hms(c['t0'])}: {p['qc']['total']}/100, " + ("; ".join(p["qc"]["rejects"]) or (("below 80 (strict)" if opts.get("strict") else f"passed, but not in the top {opts['n']} (clips={opts['n']})") if p["qc"]["total"] >= W["rework_at"] else f"below {W['rework_at']}"))
                        + f" — \"{c.get('opening', '')[:60]}\"" for c, p in rejected)
    emit("status", text=f"Scored {len(plans)} candidate moment(s) with {method}. Keeping {len(keep)}, rejected {len(rejected)}." + (f"\nRejected:\n{rej_txt}" if rejected else ""))
    if not keep:
        emit("error", text=f"No clip reached {bar}/100, so I'm not sending any (weak clips are never sent). Try another episode or from=/to= on the best part."); return [], rejected
    results = []; now = datetime.now(WAT)
    for k, (c, p) in enumerate(sorted(keep, key=lambda x: x[0]["t0"]), 1):
        cid = f"cc{now:%y%m%d-%H%M}-{k}"
        stem = cid
        try: crop = R.detect_content(source, p["t0"], p["t1"])
        except Exception: crop = None
        opts_h = c.get("options") or [{"text": c.get("headline", ""), "score": c.get("title_score", 0), "type": "plain_claim"}]
        opts_h = [o for o in opts_h if not AD_LINE.search(o.get("text", ""))] or opts_h   # never an ad-break/sponsor line as the hook
        opts_h = sorted(opts_h, key=lambda o: bool(H.ANAPHORA.search(o.get("text", "")) or H.WEAK_PRONOUN.search(o.get("text", ""))))   # a stranger must understand the headline: no leading he/they/it
        headline = opts_h[0]["text"] if opts_h and opts_h[0].get("text") else c.get("headline", "")
        hook_on = opts.get("hook", True) and not raw and not story and bool(headline)
        # Platform-smart output: X gets the untouched 16:9 source window (own cut: no teaser, no pause/filler cuts, no captions, no hook band, no badge);
        # TikTok/Shorts gets the tight 9:16 (teaser + trimmed + captions + hook band). `story` = X only. Legacy `raw` keeps both ratios on the one trimmed cut.
        x_split = not raw
        tmp = ln = p9 = p16 = None; cdur = p["t1"] - p["t0"]
        if not story:
            applied = {}
            tmp, ln = R.prepare_cut(source, p["t0"], p["t1"], work, stem, info=applied, crop=crop, fade=0.03, segs=p["segs"])
            if not applied.get("segs"):   # the edit list failed in ffmpeg: plain cut, captions on the plain timeline
                p["words"] = E.remap(words, p["t0"], [(0.0, p["t1"] - p["t0"])]); p["edl"]["teaser"] = False
            cdur = R.probe(tmp)[2]
            p9, p16 = R.make_plans(tmp, cdur, headline, None, band=R.BAND if hook_on else 0)
        xtmp = xln = None; xdur = cdur
        if x_split:
            xtmp, xln = R.prepare_cut(source, p["t0"], p["t1"], work, stem + "-x", crop=crop, fade=0.012)
            xdur = R.probe(xtmp)[2]
        def do(ratio):
            is_x = ratio == "16:9" and x_split
            out = outdir / (f"{stem}-TikTok-9x16.mp4" if ratio == "9:16" else f"{stem}-X-16x9-raw.mp4" if is_x else f"{stem}-16x9.mp4")
            src_cut, src_ln, rw = (xtmp, xln, (p["words"], 0.0, xdur)) if is_x else (tmp, ln, (p["words"], 0.0, cdur))
            kw = dict(speaker=opts["speaker"], plan={"mode": "full"} if is_x else (p9 if ratio == "9:16" else p16), raw=raw or is_x,
                      badge=False if is_x else (bool(opts.get("badge")) or not raw), hook_text=headline if (hook_on and ratio == "9:16") else None)
            try: info = R.render_ratio(src_cut, src_ln, *rw, out, ratio, work, **kw)
            except Exception as e:
                _log(f"render {ratio} failed: {(getattr(e, 'stderr', '') or str(e))[-400:]}")
                kw["plan"] = {"mode": "center", "band": kw["plan"].get("band")} if ratio == "9:16" else {"mode": "full"}
                info = R.render_ratio(src_cut, src_ln, *rw, out, ratio, work, **kw)
            for crf in (26, 30):   # Telegram's 50 MB limit (long story clips)
                if info["size"] > 48 * 1024 * 1024: info = R.render_ratio(src_cut, src_ln, *rw, out, ratio, work, crf=crf, **kw)
            return ratio, info
        with ThreadPoolExecutor(max_workers=2) as ex: done = dict(ex.map(do, ("16:9",) if story else ("9:16", "16:9")))
        for t in (tmp, xtmp):
            if t: t.unlink(missing_ok=True)
        srt_path = None
        if "9:16" in done: srt_path = outdir / f"{stem}.srt"; srt_path.write_text(E.srt(p["words"]))
        tr = TS.format_transcript([w for w in p["words"]])
        music, edit = Q.music_edit(c.get("category"), c.get("topic", ""), p["edl"]["teaser"])
        q = p["qc"]
        main_dur = xdur if story else cdur
        x_caption = C.x_story_caption(c.get("hook", ""), opts["speaker"], c.get("quotes") or [])
        rec = {"clip_id": cid, "created": now.isoformat(timespec="seconds"), "source_title": source_title, "speaker": opts["speaker"], "mode": "story" if story else "raw" if raw else "pro",
               "start": hms(p["t0"]), "end": hms(p["t1"]), "duration_s": round(main_dur, 1), "x_duration_s": round(xdur, 1), "source_len_s": round(p["t1"] - p["t0"], 1), "removed_s": round(p["edl"]["removed_s"], 1),
               "teaser": p["edl"]["teaser"], "hook_on_screen": hook_on, "headline": headline, "hook_type": opts_h[0].get("type") if opts_h else None,
               "hook_options": [o["text"] for o in opts_h[:3]], "topic": c.get("topic") or c.get("category"), "category": c.get("category"),
               "qc_total": q["total"], "qc_parts": q["parts"], "qc_fracs": {k: round(v, 3) for k, v in q["fracs"].items()}, "verdict": q["verdict"], "weights_version": W.get("version"),
               "opening": p["open_text"], "framing": done["9:16"]["framing"] if "9:16" in done else "wide", "x_raw": x_split}
        if store is not None: store["clips"].append(rec)
        res = {**rec, "paths": {r: done[r]["path"] for r in done}, "srt": str(srt_path) if srt_path else None, "transcript": tr, "fixes": q["fixes"],
               "duration_tip": Q.recommend_duration(cdur, W) if not story else f"{xdur:.0f} s raw story clip for X (60-150 s is the target).", "music": music, "edit": edit, "first3": [o["text"] for o in opts_h[:3]],
               "tiktok": Q.tiktok_caption(headline or c.get("hook", ""), opts["speaker"], c["clip_text"], c.get("topic", "")), "post_line": c.get("hook", ""),
               "x_caption": x_caption, "story": story}
        results.append(res); emit("clip", **res)
    shutil.rmtree(work, ignore_errors=True)
    return results, rejected

def message(r, W):
    """Telegram text for one clip (sent after its videos)."""
    parts = " · ".join(f"{k.replace('_', ' ')} {v}/{W['criteria'][k]}" for k, v in r["qc_parts"].items())
    if r.get("story"):
        lines = [f"{r['clip_id']} · {r['verdict']} {r['qc_total']}/100 (publish at {W['publish_at']}+) · STORY clip for X only",
                 f"Score: {parts}",
                 f"Length {r['x_duration_s']:.0f} s raw 16:9 (source {r['start']}–{r['end']}), nothing cut or added. No 9:16 for story clips (TikTok/Shorts need under 60 s).",
                 f"Duration: {r['duration_tip']}"]
        if r["fixes"]: lines.append("Fix before posting: " + " | ".join(r["fixes"]))
        lines += ["", f"After posting, send me: {r['clip_id']} views … avg watch …s full …% (or a Studio screenshot with the id in the caption)."]
        return "\n".join(lines)
    lines = [f"{r['clip_id']} · {r['verdict']} {r['qc_total']}/100 (publish at {W['publish_at']}+) · score is for the TikTok/Shorts 9:16",
             f"Score: {parts}",
             f"TikTok/Shorts 9:16: {r['duration_s']:.0f} s (source {r['start']}–{r['end']}, {r['removed_s']:.1f} s of pauses/filler/asides cut{', teaser cold open' if r['teaser'] else ''})"
             + (f"\nX 16:9: {r['x_duration_s']:.0f} s raw, the source window untouched" if r.get("x_raw") else ""),
             f"Duration: {r['duration_tip']}"]
    if r["fixes"]: lines.append("Fix before posting: " + " | ".join(r["fixes"]))
    lines += ["", "First-3-second hook text" + (" (on the 9:16):" if r["hook_on_screen"] else ":")] + [f"{i + 1}. {t}" for i, t in enumerate(r["first3"])]
    lines += ["", "TikTok / Shorts caption + hashtags (post with the 9:16 file):", r["tiktok"], "", f"Music: {r['music']}", f"Edit: {r['edit']}", "",
              f"Subtitles: {r['clip_id']}.srt (sent as a file). After posting, send me: {r['clip_id']} views … avg watch …s full …% (or a Studio screenshot with the id in the caption)."]
    return "\n".join(lines)
