"""Edit timeline from OCR events + transcript: window, 1x keep-zones (all speech + each number moment), speed-ramped dead
stretches, hook banner, camera keyframes, step badges at the frames the numbers were read, captions, SFX cues, outro card.
Every number placed on screen is an OCR'd text from ev (see numbers_used)."""
import re

W, H = 1920, 1080
HOOK = 3.2; OUTRO_LEN = 2.8
STOP = set("the a an and or but so to of in on at it is i i'm im that this for with my me you we he she they gonna just like".split())

def _speech(words, s0, s1, gap=0.7):
    spans = []
    for w in words:
        if w["end"] < s0 or w["start"] > s1: continue
        if spans and w["start"] - spans[-1][1] <= gap: spans[-1][1] = w["end"]
        else: spans.append([w["start"], w["end"]])
    return spans

def _merge(iv):
    iv = sorted([list(x) for x in iv]); out = []
    for a, b in iv:
        if out and a <= out[-1][1] + 0.35: out[-1][1] = max(out[-1][1], b)
        else: out.append([a, b])
    return out

def build_segs(keep, s0, s1):
    segs, cuts, o = [], [], 0.0
    def add(a, b, speed):
        nonlocal o
        if b - a < 0.02: return
        d = (b - a) / speed; segs.append((round(o, 4), round(o + d, 4), a, b)); o += d
    t = s0
    for a, b in keep:
        a, b = max(a, s0), min(b, s1)
        if b <= a: continue
        if a > t:
            g = a - t
            if g <= 0.8: add(t, a, 1.0)
            else: add(t, a, min(8.0, max(2.0, g / 1.0)) if g <= 20 else min(120.0, max(8.0, g / 2.5))); cuts.append(o)
        add(a, b, 1.0); t = b
    if s1 > t: add(t, s1, 1.0 if s1 - t <= 0.8 else min(8.0, max(2.0, (s1 - t) / 1.0)))
    return segs, cuts, o

def out_t(segs, st):
    for o0, o1, s0, s1 in segs:
        if s0 <= st <= s1: return o0 + (st - s0) / max(1e-6, s1 - s0) * (o1 - o0)
    return None

def captions(words, segs, t_end):
    out = []
    ws = []
    for w in words:
        a = out_t(segs, w["start"]); b = out_t(segs, w["end"])
        if a is None or b is None: continue
        sp = next(s for s in segs if s[2] <= w["start"] <= s[3])
        if abs((sp[3] - sp[2]) - (sp[1] - sp[0])) > 0.02: continue      # only 1x (uncut) speech gets captions
        ws.append((a, b, w["word"]))
    grp = []
    def flush():
        if not grp: return
        a = grp[0][0]; b = grp[-1][1]
        toks = [re.sub(r"[^\w'$%.+-]", "", g[2]).upper() for g in grp]
        toks = [x.strip(".") for x in toks if x]
        if not toks: grp.clear(); return
        key = max(range(len(toks)), key=lambda i: (any(c.isdigit() for c in toks[i]), toks[i].lower() not in STOP, len(toks[i])))
        runs = [((" " if i else "") + x, "Y" if i == key else "W") for i, x in enumerate(toks)]
        out.append([a, b, runs]); grp.clear()
    for w in ws:
        grp.append(w)
        ends_weak = re.sub(r"[^\w']", "", w[2]).lower() in STOP and len(grp) < 4
        if re.search(r"[.,?!]$", w[2]) or len(grp) >= 4 or (not ends_weak and (len(grp) >= 3 or (len(grp) >= 2 and len("".join(g[2] for g in grp)) > 14))): flush()
    flush()
    for i in range(len(out) - 1): out[i][1] = min(max(out[i][1], out[i][0] + 0.35), out[i + 1][0])
    if out: out[-1][1] = min(out[-1][1] + 0.3, t_end)
    return [tuple(x) for x in out]

def make(ev, words, coin, streamer, dur):
    coin = (coin or "THE COIN").upper().lstrip("\x24"); tick = ("\x24" + coin) if coin != "THE COIN" else coin
    name = (streamer or "THE TRADER").lstrip("@").upper()
    buy, peak, sell, pnl, hold = ev.get("buy"), ev.get("peak"), ev.get("sell"), ev.get("pnl"), ev.get("holding")
    loss = bool(pnl and pnl["value"] < 0)
    anchor = [e["t"] for e in (peak, sell) if e]
    if not anchor: raise ValueError("no stable peak or sell read on screen")
    tP = peak["t"] if peak else None; tS = sell["t"] if sell else None
    s0 = max(0.0, min(anchor) - 7.0)
    s1 = min(dur - 0.05, (tS + 5.0) if tS else (tP + 3.0))
    if not tS:
        ends = [w["end"] for w in words if w["start"] > tP - 8]
        s1 = min(dur - 0.05, tP + 20, max([tP + 3.0] + [e + 0.3 for e in ends]))
    in_seen = bool(buy and buy.get("in_seen"))
    if in_seen: s0 = max(0.0, buy["t"] - 3.0)          # the cut always starts at the buy (IN) with a short lead-in
    sp = _speech(words, s0, s1 + 4)
    if not in_seen and sp and sp[0][0] < s0 + 2 and sp[0][0] > s0 - 6: s0 = max(0.0, sp[0][0] - 0.3)
    # never cut the voice mid-sentence: run on to the end of the sentence being spoken at s1 (max +8 s)
    talking = [w for w in words if w["start"] < s1 <= w["end"] + 0.7]
    if talking:
        later = [w for w in words if w["start"] >= talking[0]["start"] and w["end"] <= s1 + 8]
        stop = next((w for w in later if w["end"] >= s1 - 0.2 and re.search(r"[.?!]$", w["word"])), None)
        if stop is None and later:
            stop = later[0]
            for w in later[1:]:
                if w["start"] - stop["end"] > 0.7: break
                stop = w
        if stop: s1 = min(dur - 0.05, max(s1, stop["end"] + 0.35))
    keep = [(a - 0.15, b + 0.2) for a, b in sp if a < s1]
    if s1 - s0 > 60:   # long trade: speech kept at 1x only around the buy, the peak and the sell; the middle is speed-ramped
        zones = [(tS - 15 if tS else s1 - 15, s1 + 1)] + ([(buy["t"] - 2, buy["t"] + 8)] if in_seen else []) + ([(tP - 3, tP + 3)] if tP is not None else [])
        keep = [k for k in keep if any(k[0] < z1 and k[1] > z0 for z0, z1 in zones)]
    if in_seen: keep.append((buy["t"] - 1.5, buy["t"] + 2.5))
    if tP is not None: keep.append((tP - 0.7, tP + 1.9))
    if tS is not None: keep.append((tS - 0.9, tS + 1.8))
    keep = _merge(keep)
    segs, cuts, live = build_segs(keep, s0, s1)
    total = live + OUTRO_LEN; oz = live
    # card numbers (all OCR texts)
    used = {}
    def num(key, e): used[key] = {"text": e["text"], "t": e["t"], "t2": e.get("t2"), "dot_inserted": e.get("dot_inserted", False)}; return e["text"]
    sprites, shows, arrows, spot, hits, sfx = {}, [], [], [], [], [("hook", HOOK)]
    # hook
    if loss:
        sprites["ban1"] = dict(runs=[(name + " CUTS ", "W"), (tick, "Y"), (" FAST", "W")], sz=64)
        sprites["ban2"] = dict(runs=[("LOSS CAPPED AT ", "W"), (num("pnl", pnl), "R")], sz=64, border="R")
    else:
        b1 = [(name + "'S ", "W"), (num("buy", buy) + " BUY", "Y")] if buy else [(name + " ON ", "W"), (tick, "Y")]
        sprites["ban1"] = dict(runs=b1, sz=64)
        top = peak if peak else pnl
        sprites["ban2"] = dict(runs=[("HITS ", "W"), (num("peak" if peak else "pnl", top), "G"), (" ON " + tick, "W")], sz=64, border="G")
    shows += [("ban1", 0.12, HOOK + 0.3, "ban1"), ("ban2", 0.45, HOOK + 0.3, "ban2")]
    sprites["corner"] = dict(runs=[(tick, "G"), ("  ·  live trade", "W")], sz=30, w="ExtraBold", bg=(10, 12, 16, 215), pad=(22, 10))
    oP = out_t(segs, tP) if tP is not None else None
    oS = out_t(segs, tS) if tS is not None else None
    b1t = HOOK + 0.9
    if buy and buy.get("in_seen"):
        ob = out_t(segs, buy["t"])
        if ob is not None: b1t = max(HOOK + 0.4, ob)
    first_zoom = b1t - 0.6
    # badge 1: buy reading (number is on screen for the whole pre-sell stretch)
    end1 = max(oP + 1.8, b1t + 2.6) if oP else ((oS - 0.3) if oS else oz)
    if buy:
        sprites["s1"] = dict(runs=[("1  ", "Y"), ("BOUGHT ", "W"), (num("buy", buy), "G")], sz=56)
        shows.append(("s1", b1t, end1, "left1")); hits.append(b1t); sfx.append(("step", b1t)); arrows.append((b1t, end1))
    if oP and not loss:
        sprites["s2"] = dict(runs=[("2  ", "Y"), ("UP ", "W"), (num("peak", peak), "G")], sz=56, border="G")
        shows.append(("s2", max(oP, b1t + 0.4), max(oP + 1.8, b1t + 2.6), "left2")); hits.append(max(oP, b1t + 0.4)); sfx.append(("peak", max(oP, b1t + 0.4)))
    pull = None
    cam = [(0, 960, 540, 1.0), (HOOK - 0.2, 990, 530, 1.06)]
    x0, y0, x1, y1 = (sell or peak or buy)["lab"][0], (sell or peak or buy)["lab"][1], (sell or peak or buy)["box"][2], (sell or peak or buy)["box"][3]
    panel = (x0, y0, x1, y1); pcx, pcy = (x0 + x1) / 2, (y0 + y1) / 2; z = max(1.6, min(2.4, 0.42 * W / max(80, x1 - x0)))
    pcx = pcx - 120 / z   # leave room on the left for badges
    MED = (W / 2 + (pcx - W / 2) * 0.35, H / 2 + (pcy - H / 2) * 0.3, 1.3)
    cam.append((first_zoom + 0.5, pcx, pcy, z))
    spot.append([first_zoom + 0.2, max(oP + 1.8, b1t + 2.6) if oP else ((oS - 1.0) if oS else oz)])
    if oS:
        gap0 = max(oP + 1.9, b1t + 2.7) if oP else (b1t + 1.5)
        if oS - gap0 > 2.0:
            pull = gap0
            cam += [(gap0 - 0.1, pcx, pcy, z * 1.05), (gap0 + 0.7, *MED), (oS - 1.2, MED[0] + 30, MED[1], MED[2] + 0.05), (oS - 0.4, pcx, pcy, z)]
            sprites["mid"] = dict(runs=[(tick + " ", "W"), ("DIPPING" if loss else "RUNNING", "R" if loss else "G")], sz=46, bg=(10, 12, 16, 225), pad=(26, 12))
            shows.append(("mid", gap0 + 0.6, oS - 1.3, "mid")); sfx.append(("pull", gap0))
        else: cam.append((oS - 0.4, pcx, pcy, z))
        sprites["s3"] = dict(runs=[("3  " if not loss else "2  ", "Y"), ("SOLD ", "W"), (num("sell", sell), "R" if not loss else "W")], sz=56)
        shows.append(("s3", oS, oz - 0.2, "left1")); hits.append(oS); sfx.append(("loss" if loss else "sell", oS)); arrows.append((oS, oz - 0.2))
        tail = [(num("pnl", pnl) + " PnL", "R" if loss else "G")]
        if hold and hold["value"] > 0 and not loss: tail.append(("  ·  " + num("holding", hold) + " STILL RIDING", "W"))
        if loss: tail.append(("  ·  RISK MANAGED", "W"))
        sprites["s4"] = dict(runs=tail, sz=50, border="R" if loss else "G")
        shows.append(("s4", oS + 0.5, oz - 0.2, "left2")); hits.append(oS + 0.5); sfx.append(("pnl", oS + 0.5))
        spot.append([oS - 0.6, oz])
        cam.append((oz, pcx, pcy, z * 1.06))
    else:
        cam.append((oz, pcx, pcy, z * 1.06))
    cam = sorted(cam)
    sfx.append(("outro", oz)); sfx.append(("open", HOOK))
    lines = [(40, [("THE TRADE", "S")], 34, "ExtraBold"), (82, [(tick, "G" if not loss else "W")], 104, "Black")]
    row1 = []
    if buy: row1 += [("IN ", "W"), (buy["text"], "Y")]
    if peak and not loss: row1 += [("  ·  UP ", "W"), (peak["text"], "G")]
    if row1: lines.append((232, row1, 56, "Black"))
    if sell: lines.append((328, [("SOLD ", "W"), (sell["text"], "R" if not loss else "W"), ("  ·  ", "W"), (pnl["text"] + " PnL", "R" if loss else "G")], 56, "Black"))
    if loss: lines.append((424, [("Cut it fast. Risk managed.", "S")], 44, "ExtraBold"))
    elif hold and hold["value"] > 0: lines.append((424, [(hold["text"] + " still riding", "S")], 44, "ExtraBold"))
    lines.append((540, [("@hakuna_clips", "S")], 34, "ExtraBold"))
    return {"segs": segs, "cuts": cuts, "total": round(total, 3), "outro_at": oz, "hook_end": HOOK, "camera": cam, "panel": panel, "sprites": sprites,
            "shows": shows, "arrows": arrows, "spot": spot, "hits": sorted(hits), "sfx": sfx, "card": lines,
            "captions": captions(words, segs, oz), "numbers_used": used, "loss": loss, "window": (s0, s1), "coin": coin}
