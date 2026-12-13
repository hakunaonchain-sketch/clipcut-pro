"""Original SFX + music synthesis (port of audio_usdesk/audio_v2), voice mapped through the edit's 1x segments, music ducked under
speech, final mix normalised to -14 LUFS (ffmpeg loudnorm, two pass)."""
import json, re, subprocess
import numpy as np
from scipy import signal
from scipy.io import wavfile

SR = 44100
rng = np.random.default_rng(7)
def t_(n): return np.arange(int(n * SR)) / SR
def lp(x, fc, order=2): return signal.sosfilt(signal.butter(order, fc, "low", fs=SR, output="sos"), x)
def hp(x, fc, order=2): return signal.sosfilt(signal.butter(order, fc, "high", fs=SR, output="sos"), x)
def bp_sweep(x, f0, f1, q=1.2, block=512):
    out = np.zeros_like(x); n = len(x); zi = None
    for i in range(0, n, block):
        f = min(f0 * (f1 / f0) ** (i / max(n, 1)), SR * 0.45)
        sos = signal.butter(2, [f / (1 + 1 / q), min(f * (1 + 1 / q), SR * 0.46)], "band", fs=SR, output="sos")
        if zi is None or zi.shape != (sos.shape[0], 2): zi = np.zeros((sos.shape[0], 2))
        y, zi = signal.sosfilt(sos, x[i:i + block], zi=zi); out[i:i + block] = y
    return out
def place(buf, x, t, gain=1.0, pan=0.0):
    i = int(t * SR)
    if i >= buf.shape[1] or i < 0: return
    x = x[:buf.shape[1] - i]; l = gain * np.cos((pan + 1) * np.pi / 4); r = gain * np.sin((pan + 1) * np.pi / 4)
    buf[0, i:i + len(x)] += x * l; buf[1, i:i + len(x)] += x * r
def reverb(x, rt=1.1, mix=0.25):
    ir = rng.standard_normal(int(rt * SR)) * np.exp(-np.arange(int(rt * SR)) / SR / (rt / 4.5)); ir = lp(ir, 6000)
    wet = signal.fftconvolve(x, ir)[:len(x)]; wet /= max(1e-9, np.max(np.abs(wet))) / max(1e-9, np.max(np.abs(x)))
    return x * (1 - mix) + wet * mix
def whoosh(dur=0.6, up=True, gain=1.0):
    n = int(dur * SR); x = rng.standard_normal(n); y = bp_sweep(x, 250, 5000, 1.0) if up else bp_sweep(x, 5000, 250, 1.0)
    y = y * np.sin(np.linspace(0, np.pi, n)) ** 1.5; return gain * y / np.max(np.abs(y))
def impact(dur=1.4, gain=1.0):
    t = t_(dur); f = 130 * np.exp(-t * 5.5) + 38; body = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.45)
    n = lp(rng.standard_normal(len(t)), 2500) * np.exp(-t / 0.08) * 0.9; crack = hp(rng.standard_normal(len(t)), 3000) * np.exp(-t / 0.025) * 0.5
    y = reverb(body + n + crack, 1.0, 0.22); return gain * y / np.max(np.abs(y))
def ding(freqs=(1318.5, 1975.5, 2637), dur=1.1, gain=1.0):
    t = t_(dur); y = sum(np.sin(2 * np.pi * f * t) * np.exp(-t / (0.35 - 0.06 * i)) * (1 / (1 + i * 0.6)) for i, f in enumerate(freqs))
    y += 0.25 * np.sin(2 * np.pi * freqs[0] * 2.76 * t) * np.exp(-t / 0.12); y = reverb(y, 0.9, 0.2); return gain * y / np.max(np.abs(y))
def chime2(gain=1.0):
    a = ding((1568, 2349.3, 3136), 0.9); b = ding((2093, 3135.9, 4186), 1.3)
    out = np.zeros(int(1.6 * SR)); out[:len(a)] += a * 0.8; i = int(0.11 * SR); out[i:i + len(b)] += b; return gain * out / np.max(np.abs(out))
def riser(dur=2.8, gain=1.0):
    n = int(dur * SR); y = bp_sweep(rng.standard_normal(n), 300, 7000, 0.8) * (np.linspace(0, 1, n) ** 2.2); return gain * y / np.max(np.abs(y))
def sub_drop(dur=1.0, gain=1.0):
    t = t_(dur); f = 70 * np.exp(-t * 2.2) + 30; return gain * np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.5)

def make_sfx(total, ev):
    """ev: list of (kind, t). kinds: hook, open, step, peak, pull, sell, pnl, outro."""
    N = int(total * SR) + SR; sfx = np.zeros((2, N))
    for kind, t in ev:
        if kind == "hook": place(sfx, riser(min(3.0, max(1.0, t)), 0.45), 0.0); place(sfx, impact(1.2, 0.6), 0.12)
        elif kind == "open": place(sfx, whoosh(0.6, True, 0.7), t - 0.3, pan=0.3)
        elif kind == "step": place(sfx, ding(gain=0.45), t, pan=0.2)
        elif kind == "peak": place(sfx, riser(1.4, 0.35), max(0, t - 1.5)); place(sfx, ding((1568, 2093, 2637, 3136), 1.4, 0.55), t, pan=-0.2); place(sfx, impact(1.3, 0.7), t)
        elif kind == "pull": place(sfx, whoosh(0.6, False, 0.5), t - 0.3, pan=-0.3)
        elif kind == "sell": place(sfx, impact(1.5, 0.9), t); place(sfx, chime2(0.75), t + 0.02)
        elif kind == "loss": place(sfx, impact(1.5, 0.8), t); place(sfx, ding((880, 1318.5), 1.0, 0.35), t + 0.02)
        elif kind == "pnl": place(sfx, ding(gain=0.4), t, pan=0.2)
        elif kind == "outro": place(sfx, whoosh(0.6, True, 0.6), t - 0.3); place(sfx, sub_drop(1.2, 0.5), t); place(sfx, chime2(0.5), t + 0.05)
    sfx[:, int(total * SR):] = 0
    return sfx[:, :int(total * SR)]

def make_music(total, d0, oz):
    BEAT = 0.45; N = int(total * SR) + 2 * SR; music = np.zeros((2, N))
    def mnote(m): return 440.0 * 2 ** ((m - 69) / 12)
    CH = [(45, [57, 60, 64]), (41, [57, 60, 65]), (48, [55, 60, 64]), (43, [55, 59, 62])]
    def pad(freqs, dur, gain):
        t = t_(dur); y = 0
        for f in freqs:
            for d in (-0.4, 0.0, 0.4): y = y + signal.sawtooth(2 * np.pi * (f + d) * t) * 0.12
        return gain * lp(y, 1400, 2) * np.minimum(1, t / 0.25) * np.minimum(1, (dur - t) / 0.3)
    def pluck(f, dur=0.35):
        t = t_(dur); return (np.sin(2 * np.pi * f * t) + 0.4 * signal.sawtooth(2 * np.pi * f * t) * np.exp(-t / 0.06)) * np.exp(-t / 0.12)
    def kick():
        t = t_(0.35); f = 140 * np.exp(-t * 22) + 42; return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.14)
    def clap():
        x = bp_sweep(rng.standard_normal(int(0.25 * SR)), 1800, 1800, 0.9); return x * np.exp(-t_(0.25) / 0.06)
    def hat(open_=False):
        d = 0.18 if open_ else 0.05; t = t_(d); return hp(rng.standard_normal(len(t)), 7000) * np.exp(-t / (0.07 if open_ else 0.015))
    def bass(m, dur):
        t = t_(dur); f = mnote(m); return lp(np.sin(2 * np.pi * f * t + 0.8 * np.sin(2 * np.pi * f * t)) * np.exp(-t / 0.5), 300) * np.minimum(1, t / 0.01)
    for b in range(int(total / BEAT) + 8):
        tb = b * BEAT; root, tones = CH[(b // 4) % 4]
        intro = tb < d0; drop = d0 <= tb < oz; outro = tb >= oz
        if b % 4 == 0: place(music, pad([mnote(m) for m in tones], 4 * BEAT + 0.1, 0.55 if (intro or outro) else 0.4), tb)
        if drop or outro:
            for k in range(2):
                m = tones[(b * 2 + k) % 3] + (12 if (b * 2 + k) % 4 == 3 else 0)
                place(music, pluck(mnote(m + 12), 0.4), tb + k * BEAT / 2, 0.22 if drop else 0.14, pan=-0.3 if k else 0.3)
        if drop:
            if b % 4 in (0, 2): place(music, kick(), tb, 0.85); place(music, bass(root, 1.6 * BEAT), tb, 0.7)
            if b % 4 == 3: place(music, kick(), tb + BEAT / 2, 0.6)
            if b % 4 in (1, 3): place(music, clap(), tb, 0.38)
            for k in range(2): place(music, hat(k == 1 and b % 2 == 1), tb + k * BEAT / 2, 0.22)
        if outro and b % 4 == 0: place(music, kick(), tb, 0.55); place(music, bass(root, 2 * BEAT), tb, 0.5)
    out = music.copy()
    for i in range(1, 4):
        s = int(0.45 * 0.75 * SR * i); out[:, s:] += music[:, :-s] * (0.3 ** i)
    music = out; nn = int(d0 * SR)
    for ch in range(2): music[ch, :nn] = lp(music[ch, :nn], 900) * np.linspace(0.5, 1, nn)
    end = int(total * SR); fo = int(0.9 * SR); music[:, end - fo:end] *= np.linspace(1, 0, fo); music = music[:, :end]
    return music / max(1e-9, np.abs(music).max()) * 0.9

def voice_track(src, segs, total):
    """Original audio for the 1x segments only (speech is always inside 1x segments, uncut). Ramped segments are silent."""
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(src), "-vn", "-ac", "2", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True).stdout
    full = np.frombuffer(raw, np.float32).reshape(-1, 2).T if raw else np.zeros((2, 1), np.float32)
    N = int(total * SR); voice = np.zeros((2, N))
    for o0, o1, s0, s1 in segs:
        if abs((s1 - s0) - (o1 - o0)) > 0.02: continue
        a, b = int(s0 * SR), int(s1 * SR); v = full[:, a:b].astype(np.float64).copy(); n = v.shape[1]
        if n < 10: continue
        f = min(int(0.03 * SR), n // 4); v[:, :f] *= np.linspace(0, 1, f); v[:, -f:] *= np.linspace(1, 0, f)
        i = int(o0 * SR); v = v[:, :max(0, N - i)]; voice[:, i:i + v.shape[1]] += v
    return voice

def loudnorm(inp, out, target=-14.0):
    p = subprocess.run(["ffmpeg", "-hide_banner", "-i", str(inp), "-af", f"loudnorm=I={target}:TP=-1.0:LRA=11:print_format=json", "-f", "null", "-"], capture_output=True, text=True)
    m = json.loads(re.findall(r"\{[^{}]*\}", p.stderr)[-1])
    af = (f"loudnorm=I={target}:TP=-1.0:LRA=11:measured_I={m['input_i']}:measured_TP={m['input_tp']}:measured_LRA={m['input_lra']}:"
          f"measured_thresh={m['input_thresh']}:offset={m['target_offset']}:linear=true")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(inp), "-af", af, "-ar", str(SR), str(out)], check=True)
    return out

def mix(src, plan, out_wav):
    total = plan["total"]; N = int(total * SR)
    voice = voice_track(src, plan["segs"], total); pk = np.abs(voice).max()
    if pk > 1e-4: voice *= 0.7 / pk
    music = make_music(total, plan["hook_end"], plan["outro_at"]); sfx = make_sfx(total, plan["sfx"])
    mono = voice.mean(0); win = int(0.02 * SR); e = np.sqrt(np.convolve(mono ** 2, np.ones(win) / win, "same"))
    duck = np.clip((e - 0.01) / 0.03, 0, 1); g = np.zeros_like(duck); pv = 0.0; atk = np.exp(-1 / (0.015 * SR)); rel = np.exp(-1 / (0.5 * SR))
    for k, dv in enumerate(duck): c = atk if dv > pv else rel; pv = c * pv + (1 - c) * dv; g[k] = pv
    g = 1 - g * (1 - 10 ** (-16 / 20))
    def fit(x): o = np.zeros((2, N)); n = min(N, x.shape[1]); o[:, :n] = x[:, :n]; return o
    m = fit(music) * g * 0.26 + fit(sfx) * 0.55 + voice
    m *= 0.89 / max(1e-9, np.abs(m).max())
    tmp = str(out_wav) + ".pre.wav"; wavfile.write(tmp, SR, m.T.astype(np.float32))
    return loudnorm(tmp, out_wav)
