import re

def _lead(title, hook):
    t = (title or "").strip()
    return f"{t}\n\n{hook.strip()}" if t and t.lower() not in hook.lower() else hook.strip()

def x_caption(hook, speaker, quotes, title=None):
    """X caption: the best hook line first, then the one-sentence news line, then verbatim quotes with speaker labels (quotes are copied from the transcript)."""
    body = "\n\n".join(f'{speaker}: "{q.strip()}"' for q in quotes)
    return f"{_lead(title, hook)}\n\n{body}"

_TAGS = [(r"\b(bitcoin|btc|crypto|ethereum|solana|memecoin|token|coin|coins|defi)\b", "#crypto"), (r"\b(stock|stocks|shares|nasdaq|s&p|earnings|dividend)\b", "#stocks"),
         (r"\b(invest|investor|investing|portfolio|etf|fund)\w*", "#investing"), (r"\b(trade|trading|trader|leverage|margin)\b", "#trading"),
         (r"\b(inflation|fed|rates|recession|economy|bank|banks|debt)\b", "#economy"), (r"\b(business|founder|company|revenue|profit|acquisition|acquired)\w*", "#business")]

def hashtags(text, speaker=""):
    tags = [t for rx, t in _TAGS if re.search(rx, text, re.I)][:3]
    tags += ["#finance", "#podcast"]
    sp = re.sub(r"[^A-Za-z0-9]", "", speaker or "")
    if sp and sp.lower() != "speaker": tags.append("#" + sp.lower())
    out = []
    for t in tags:
        if t not in out: out.append(t)
    return " ".join(out[:6])

def post_text(hook, speaker, clip_text, title=None):
    """Post format for TikTok/Shorts/Reels: best hook line, a one-line news-style summary (naming the speaker), then hashtags."""
    return f"{_lead(title, hook)}\n\n{hashtags(clip_text, speaker)}"
