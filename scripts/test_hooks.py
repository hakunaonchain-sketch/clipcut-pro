"""Offline checks of the hook generator's validators and ranking (no keys needed). Run: python scripts/test_hooks.py"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from clipper import titles as TT, captions as C

CLIP = ("So in 1972, Buffett bought See's Candies for $25 million. Every year I raise the price on December 26th, the day after Christmas, so that everybody could sell a lot at Christmas. "
        "And over the years, See's earned him and his investors more than $2 billion in profits. I think it might be worth a lot more than that. He never sold a single share of it.")
def sc(t, ev, typ=None, clip=CLIP): return TT.score_option(t, clip, "", ev, typ)[0]
def why(t, ev, typ=None): return TT.score_option(t, CLIP, "", ev, typ)[1]

good = sc("Buffett bought See's Candies for $25 million", "Buffett bought See's Candies for $25 million", "number_reveal")
assert good and good >= 55, good
# grounding: numbers, names, evidence
assert "number" in why("Buffett bought See's for $250 million", "Buffett bought See's Candies for $25 million")
assert "name" in why("Munger bought See's Candies for $25 million", "Buffett bought See's Candies for $25 million")
assert "evidence" in why("Buffett paid $25 million for candy", "Buffett loved paying twenty five million dollars for it")
assert "evidence" in why("Buffett paid $25 million for candy", "")
# wording
assert "AI/marketing" in why("The secret behind See's $2 billion profits", "See's earned him and his investors more than $2 billion in profits")
assert "bait" in why("Wait for it: $2 billion from See's", "See's earned him and his investors more than $2 billion in profits")
assert "length" in why("See's", "See's earned him") and "length" in why("Buffett bought See's Candies in 1972 for $25 million and it paid off", "Buffett bought See's Candies for $25 million")
assert "exclamation" in why("See's earned $2 billion for Buffett!", "See's earned him and his investors more than $2 billion")
# hedges and negations must not become flat claims
assert "hedged" in why("See's is worth a lot more", "I think it might be worth a lot more than that")
assert sc("Buffett thinks See's could be worth more", "I think it might be worth a lot more than that")
assert "negation" in why("Buffett sold a single share of See's", "He never sold a single share of it")
assert sc("Buffett never sold a single share", "He never sold a single share of it")
# a said-in-the-clip phrase is allowed, an invented one is not
c2 = "Honestly nobody is talking about this, and nobody is talking about the float. The float was $20 million."
assert TT.score_option("Nobody is talking about the float", c2, "", "nobody is talking about the float")[0]
assert TT.score_option("Nobody is talking about this", CLIP, "", "Every year I raise the price on December 26th")[0] is None
# specific beats vague; repeated structure is pushed down
vague = sc("Why this stuff matters for investors", "so that everybody could sell a lot at Christmas")
assert vague is None or vague < good
second = TT.score_option("Buffett bought See's Candies for $25 million", CLIP, "", "Buffett bought See's Candies for $25 million", "number_reveal", used=["number"], others=["Buffett paid $25 million for See's Candies"])[0]
assert second < good
# assign: ranked, varied, validated, model beats transcript windows, bad model options are dropped
opts = [{"type": "number_reveal", "text": "Buffett bought See's Candies for $25 million", "evidence": "Buffett bought See's Candies for $25 million"},
        {"type": "stakes", "text": "See's earned him over $2 billion", "evidence": "See's earned him and his investors more than $2 billion in profits"},
        {"type": "contrarian", "text": "Buffett never sold a single share", "evidence": "He never sold a single share of it"},
        {"type": "curiosity_gap", "text": "The shocking secret of See's", "evidence": "Every year I raise the price on December 26th"},
        {"type": "number_reveal", "text": "Buffett bought See's for $99 million", "evidence": "Buffett bought See's Candies for $25 million"}]
out = TT.assign([{"clip_text": CLIP, "tail_text": "He never sold a single share of it.", "model_options": opts, "opening": "So in 1972, Buffett bought See's Candies for $25 million."}])[0]
texts = [o["text"] for o in out["options"]]
assert out["title"] == texts[0] and out["source"] == "model" and len(texts) >= 3, out
assert all(a["score"] >= b["score"] for a, b in zip(out["options"], out["options"][1:]))
assert not any("secret" in t.lower() or "99" in t for t in texts), texts
assert all(4 <= len(t.split()) <= 8 for t in texts)
# no model at all: transcript windows still produce a valid, verbatim title
off = TT.assign([{"clip_text": CLIP, "tail_text": "", "model_options": None, "opening": ""}])[0]
assert off["title_score"] > 0 and off["title"].lower().replace("?", "").replace("'", "") in CLIP.lower().replace("'", ""), off
# captions lead with the best hook
x = C.x_caption("Speaker says Buffett bought See's for $25 million.", "Speaker", ["He never sold a single share of it."], "Buffett never sold a single share")
assert x.startswith("Buffett never sold a single share\n\nSpeaker says"), x
assert C.post_text("Line.", "Speaker", CLIP, "Hook title").startswith("Hook title\n\nLine.")
assert C.post_text("Line.", "Speaker", CLIP).startswith("Line.")
print("OK hooks")
