"""ClipCut Pro unit checks: QC scoring/rejects, edit list + .srt, feedback parsing, report/proposal, store, and the bot handler on simulated Telegram updates."""
import sys, os, json, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["STORE_DIR"] = tempfile.mkdtemp(); os.environ.pop("STORE_KEY", None); os.environ.pop("ALLOWED_USER_ID", None)
from clipper import qc as Q, edl as E, feedback as F, store as S, tg, bot, pro

W = Q.load_weights()
assert sum(W["criteria"].values()) == 100 and W["publish_at"] == 80 and W["rework_at"] == 70
def C(hook=80, payoff=80, stand=80, fin=80, **kw): return {"parts": {"hook": hook, "payoff": payoff, "standalone": stand, "finance": fin}, "llm": kw.get("llm", {}), "host_question": kw.get("hq")}
strong = Q.score(C(llm={"stranger": 90, "curiosity": 80, "share": 80}), "Buffett paid $25 million for See's Candies in 1972.", 85,
                 "Buffett paid $25 million for See's Candies in 1972. It made over $2 billion. But why did he pay so much? Because of pricing power.", 32, 0, 0, False, W)
assert strong["verdict"] == "PUBLISH" and strong["total"] >= 80, strong
vague = Q.score(C(), "Could this affect other sectors?", 40, "Could this affect other sectors? Yeah, I think it could.", 30, 0, 0, False, W)
assert vague["verdict"] == "REJECT" and any("vague question" in r for r in vague["rejects"]), vague
host = Q.score(C(), "What are you investing in right now?", 40, "What are you investing in right now? Well, I shorted most of them.", 30, 0, 0, False, W | {})
assert host["verdict"] == "REJECT", host
assert "host" in " ".join(Q.score(C(hq=True), "Tell me about the deal.", 50, "Tell me about the deal.", 30, 0, 0, False, W)["rejects"])
assert Q.score(C(), "He said it was over.", 50, "He said it was over and the bank failed.", 30, 0, 0, False, W)["rejects"]   # needs earlier context
mid = Q.score(C(hook=60, payoff=60, stand=60, fin=60), "The 2008 crash wiped out $10 trillion.", 60, "The 2008 crash wiped out $10 trillion.", 55, 3, 2, False, W)
assert mid["parts"]["length"] < 5 and mid["parts"]["dead_space"] < 10 and mid["fixes"]
assert Q.length_frac(30) == 1 and Q.length_frac(45) == 0.6 and Q.length_frac(65) == 0
tags = Q.hashtags("Buffett bought stocks and paid less tax", "Scott Galloway"); assert 3 <= len(tags) <= 5 and "#fyp" not in tags and tags[0] == "#scottgalloway", tags
assert "Fix" not in Q.recommend_duration(30, W) and "aim" in Q.recommend_duration(55, W)

# edit list: teaser first, pause cut, word boundaries, srt
def Wd(t, a, b): return {"word": t, "start": a, "end": b}
words = [Wd(x, i * 0.5, i * 0.5 + 0.4) for i, x in enumerate("So we talked about the deal and then Buffett paid $25 million for it . It was huge".split())]
words[5:] = [{**w, "start": w["start"] + 2, "end": w["end"] + 2} for w in words[5:]]   # 2 s of dead air after 'the'
segs, info = E.build(words, 0.0, words[-1]["end"] + 0.1, [(2.5, 4.3)], [], (words[8]["start"], words[12]["end"]), teaser=True)
assert info["teaser"] and segs[0][0] > 2.5, (segs, info)
nw = E.remap(words, 0.0, segs)
assert nw[0]["word"] == "Buffett" and nw[0]["start"] < 0.2 and all(b["start"] >= a["start"] - 1e-6 for a, b in zip(nw, nw[1:]))
assert E.dead_space(nw)[0] == 0
srt = E.srt(nw); assert srt.startswith("1\n00:00:00,") and "-->" in srt and all(len(l) <= 42 for l in srt.splitlines())
segs2, info2 = E.build(words, 0.0, 10.0, [], [], (words[0]["start"], words[2]["end"]))
assert not info2["teaser"]   # boldest line already opens the clip

# feedback parsing
cid, m = F.parse_text("cc261211-2100-1 views 1,240 avg watch 9.5s full 14% likes 33 comments 2 shares 4 saves 9 followers 2 US 61%")
assert cid == "cc261211-2100-1" and m["views"] == 1240 and m["avg_watch_s"] == 9.5 and m["watched_full_pct"] == 14 and m["shares"] == 4 and m["us_pct"] == 61, m
assert F.parse_text("CC261211-2100-2: 3.4K views, 0:21 avg watch time")[1] == {"views": 3400, "avg_watch_s": 21}

# store + report + proposal (needs 10+)
st = S.load(); assert st["clips"] == []
import random
random.seed(1)
for i in range(24):
    op = random.random()
    st["clips"].append({"clip_id": f"cc261211-2100-{i}", "duration_s": 25 + (i % 3) * 10, "hook_type": "number_reveal" if i % 2 else "curiosity_gap", "topic": "buffett" if i % 2 else "crypto",
                        "teaser": bool(i % 2), "qc_fracs": {"topic": 0.8, "opening": op, "keep_watching": 0.5, "dead_space": 0.9, "context_free": 0.7, "payoff": 0.7, "share_save": 0.6, "length": 1.0}})
    st["analytics"].append({"clip_id": f"cc261211-2100-{i}", "views": 200 + 500 * op, "avg_watch_s": (25 + (i % 3) * 10) * (0.1 + 0.4 * op)})
txt, prop = F.report(st, W)
assert "hook type:" in txt and "number_reveal" in txt and prop and prop["version"] == "v2" and prop["criteria"]["opening"] > W["criteria"]["opening"] and sum(prop["criteria"].values()) == 100, (txt, prop)
few = {"clips": st["clips"][:4], "analytics": st["analytics"][:4]}; t2, p2 = F.report(few, W); assert "not enough data" in t2 and p2 is None
S.save(st); assert len(S.load()["clips"]) == 24
os.environ["STORE_KEY"] = __import__("cryptography.fernet", fromlist=["Fernet"]).Fernet.generate_key().decode(); S.save(st)
assert b"cc261211" not in (S._path()).read_bytes() and len(S.load()["clips"]) == 24   # encrypted at rest

# bot on simulated updates: claim, analytics, /report, /approve, video job queued
sent = []; updates = []
tg.send_message = lambda c, t: sent.append(t); tg.get_updates = lambda offset=None: {"ok": True, "result": updates if offset is None else []}
os.environ["CLAIM_CODE"] = "4242"; os.environ["RUNNER_TEMP"] = tempfile.mkdtemp(); bot.JOBS = __import__("pathlib").Path(os.environ["RUNNER_TEMP"]) / "jobs.json"
def upd(text, uid=7, i=[0]): i[0] += 1; return {"update_id": i[0], "message": {"from": {"id": uid}, "chat": {"id": uid}, "text": text}}
updates[:] = [upd("hi"), upd("/claim 4242")]; bot.peek(); assert "private" in sent[0] and "owner" in sent[1]
updates[:] = [upd("/help", 9)]; bot.peek(); assert sent[-1] == "This bot is private."
updates[:] = [upd("/help"), upd("cc261211-2100-3 views 900 avg watch 12s full 20%"), upd("/report"), upd("/weights")]; bot.peek()
assert "ClipCut Pro" in sent[-4] and sent[-3].startswith("Logged for cc261211-2100-3") and "Proposed weights v2" in sent[-2] and "Weights v1" in sent[-1], sent[-4:]
updates[:] = [upd("/approve v2"), upd("/weights")]; bot.peek(); assert "now active" in sent[-2] and "Weights v2" in sent[-1]
updates[:] = [upd("https://youtu.be/abc clips=2 hook=off strict")]; bot.peek()
assert json.loads(bot.JOBS.read_text())[0]["text"].startswith("https://youtu.be/abc") and "Finding" in sent[-1]
o = pro.parse_options("clips=2 hook=off strict teaser=off speaker=Scott Galloway")
assert o["n"] == 2 and not o["hook"] and o["strict"] and not o["teaser"] and o["speaker"] == "Scott Galloway"
assert pro.parse_options("")["n"] == 3 and pro.parse_options("")["hook"]
print("OK pro")
