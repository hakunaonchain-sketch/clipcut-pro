"""Feedback loop: analytics in (text or a TikTok Studio screenshot), joined to the clip log by clip_id; /report summarises what performs best once
there are enough samples (min_samples per group); weight changes are only proposed, never applied without /approve."""
import base64, json, os, re, statistics as st
import requests

CLIP_ID = re.compile(r"\b(cc\d{6}-\d{4}-\d{1,2})\b", re.I)
KEYS = [("views", r"views?|plays?"), ("avg_watch_s", r"avg(?:\.|erage)?\s*watch(?:\s*time)?|watch\s*time|awt"), ("watched_full_pct", r"watched\s*full(?:\s*video)?|full|completion|finish(?:ed)?"),
        ("likes", r"likes?"), ("comments", r"comments?"), ("shares", r"shares?"), ("saves", r"saves?|favou?rites?"), ("new_followers", r"(?:new\s*)?followers?|follows?"),
        ("us_pct", r"us|usa|united states"), ("uk_pct", r"uk|united kingdom"), ("brazil_pct", r"brazil|br"), ("for_you_pct", r"for\s*you|fyp"), ("drop_s", r"drop(?:\s*(?:off|at))?")]

def _num(s):
    s = s.replace(",", "").strip().lower()
    m = re.match(r"([\d.]+)\s*(k|m)?", s)
    if not m: return None
    v = float(m.group(1)) * {"k": 1e3, "m": 1e6}.get(m.group(2) or "", 1)
    return v

def parse_text(text):
    """'cc261211-0035-1 views 1,240 avg watch 9.5s full 14% likes 33 shares 4 saves 9 us 12%' -> (clip_id, metrics). Order and separators are free."""
    m = CLIP_ID.search(text or ""); cid = m.group(1).lower() if m else None
    out = {}
    body = CLIP_ID.sub(" ", text or "")
    for pat in (r"\b(?:{rx})\b\s*[:=]?\s*([\d.,]+\s*[km]?)(?![\d:])", r"(?<![\w:])([\d.,]+\s*[km]?)\s*(?:s|sec|%)?\s+(?:{rx})\b"):   # 'views 1,240' first, then '1,240 views'
        for key, rx in KEYS:
            if key in out: continue
            mm = re.search(pat.format(rx=rx), body, re.I)
            if mm:
                v = _num(mm.group(1))
                if v is not None: out[key] = v
    if "avg_watch_s" in out:
        pass
    m2 = re.search(r"(\d+):(\d{2})\s*(?:avg|average)?\s*watch", body, re.I) or re.search(r"watch(?:\s*time)?\s*[:=]?\s*(\d+):(\d{2})", body, re.I)
    if m2:
        out["avg_watch_s"] = int(m2.group(1)) * 60 + int(m2.group(2))
    return cid, out

VISION_PROMPT = ("This is a TikTok Studio analytics screenshot. Return ONLY JSON with numbers you can actually read (omit anything not visible): "
                 '{"views":int,"avg_watch_s":float,"watched_full_pct":float,"likes":int,"comments":int,"shares":int,"saves":int,"new_followers":int,'
                 '"for_you_pct":float,"us_pct":float,"uk_pct":float,"brazil_pct":float,"drop_s":float}')

def parse_image(img_bytes, key=None):
    """Free-tier Gemini vision read of a screenshot -> metrics dict ({} if unreadable or no key)."""
    key = key or os.environ.get("GEMINI_API_KEY")
    if not key: return {}
    for m in ("gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-3.1-flash-lite"):
        try:
            r = requests.post(f"https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent", params={"key": key}, timeout=90,
                              json={"contents": [{"parts": [{"text": VISION_PROMPT}, {"inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(img_bytes).decode()}}]}],
                                    "generationConfig": {"responseMimeType": "application/json", "temperature": 0}})
            if r.status_code != 200: continue
            t = r.json()["candidates"][0]["content"]["parts"][0]["text"]
            d = json.loads(t[t.find("{"): t.rfind("}") + 1])
            return {k: float(v) for k, v in d.items() if isinstance(v, (int, float))}
        except Exception: continue
    return {}

def add(store, cid, metrics, source="text", when=""):
    clip = next((c for c in store["clips"] if c["clip_id"] == cid), None)
    if not clip: return None, f"I don't have a clip with id {cid}. The id is in each clip's message (e.g. cc261211-0035-1)."
    if not metrics: return None, "I couldn't read any numbers. Send e.g.: cc261211-0035-1 views 1240 avg watch 9.5s full 14% likes 33 shares 4 saves 9"
    store["analytics"].append({"clip_id": cid, "at": when, "source": source, **metrics})
    return clip, None

def _joined(store):
    latest = {}
    for a in store["analytics"]: latest[a["clip_id"]] = {**latest.get(a["clip_id"], {}), **a}
    rows = []
    for c in store["clips"]:
        a = latest.get(c["clip_id"])
        if not a: continue
        r = {**c, **{k: v for k, v in a.items() if k != "clip_id"}}
        if r.get("avg_watch_s") and r.get("duration_s"): r["watch_pct"] = 100.0 * r["avg_watch_s"] / r["duration_s"]
        rows.append(r)
    return rows

def _bucket(d):
    return "under 20 s" if d < 20 else "20-30 s" if d < 30 else "30-40 s" if d < 40 else "40 s+"

def report(store, W):
    rows = _joined(store); n_min = int(W.get("min_samples", 10))
    lines = [f"ClipCut Pro report: {len(store['clips'])} clips logged, {len(rows)} with analytics. Weights {W.get('version')}."]
    if not rows: return "\n".join(lines + ["Send analytics with a clip id first (text or a screenshot with the id in the caption)."]), None
    metric = "watch_pct" if sum(1 for r in rows if "watch_pct" in r) >= len(rows) / 2 else "views"
    lines.append(f"Ranking by median {'average watch % of length' if metric == 'watch_pct' else 'views'}; a group needs {n_min}+ clips to count.")
    dims = {"hook type": lambda r: r.get("hook_type") or "?", "length": lambda r: _bucket(r.get("duration_s", 0)), "topic": lambda r: (r.get("topic") or "?").lower(),
            "opening": lambda r: "teaser cold open" if r.get("teaser") else "straight open"}
    for name, f in dims.items():
        g = {}
        for r in rows:
            if metric in r: g.setdefault(f(r), []).append(r[metric])
        ok = {k: v for k, v in g.items() if len(v) >= n_min}
        if len(ok) >= 2:
            ranked = sorted(ok.items(), key=lambda kv: -st.median(kv[1]))
            lines.append(f"{name}: " + "; ".join(f"{k} {st.median(v):.1f} (n={len(v)})" for k, v in ranked))
        else:
            lines.append(f"{name}: not enough data yet (" + ", ".join(f"{k} n={len(v)}" for k, v in sorted(g.items())) + f"; need {n_min}+ in at least 2 groups)")
    prop = propose(rows, W, metric, n_min)
    if prop: lines.append(f"Proposed weights {prop['version']} (not applied; send /approve {prop['version']} to use them): " + ", ".join(f"{k} {v}" for k, v in prop["criteria"].items()) + f". Why: {prop['why']}")
    else: lines.append(f"No weight change proposed yet (needs {n_min}+ clips with analytics and QC scores).")
    return "\n".join(lines), prop

def _corr(x, y):
    if len(x) < 3 or st.pstdev(x) == 0 or st.pstdev(y) == 0: return 0.0
    mx, my = st.mean(x), st.mean(y)
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / (len(x) * st.pstdev(x) * st.pstdev(y))

def propose(rows, W, metric, n_min):
    rows = [r for r in rows if metric in r and r.get("qc_fracs")]
    if len(rows) < n_min: return None
    crit = W["criteria"]; new, notes = {}, []
    for k, w in crit.items():
        c = _corr([r["qc_fracs"].get(k, 0) for r in rows], [r[metric] for r in rows])
        new[k] = max(3, min(30, w * (1 + 0.5 * c)))
        if abs(c) >= 0.3: notes.append(f"{k} r={c:+.2f}")
    tot = sum(new.values()); new = {k: int(round(v * 100 / tot)) for k, v in new.items()}
    diff = 100 - sum(new.values()); k0 = max(new, key=new.get); new[k0] += diff
    if new == crit: return None
    v = "v" + str(int(re.sub(r"\D", "", W.get("version", "v1")) or 1) + 1)
    return {"version": v, "criteria": new, "based_on": len(rows), "metric": metric, "why": (", ".join(notes) or "small correlations only") + f"; n={len(rows)}"}
