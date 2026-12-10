"""Transcription with word timestamps. Groq whisper-large-v3-turbo (free tier) first, local faster-whisper as fallback.
Returns (words, lines): words = [{word,start,end}] absolute seconds from the real audio; lines = sentence-ish groups."""
import os, re, subprocess, sys, time
from pathlib import Path
import requests
from concurrent.futures import ThreadPoolExecutor

GROQ_URL = "https://api.groq.com/openai/v1/audio/transcriptions"
CHUNK_S = 600  # 10 min mp3 @32k ~2.4 MB, far under the 25 MB free-tier upload limit

def log(*a): print(*a, file=sys.stderr, flush=True)

def extract_audio(src, wav):
    subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(src), "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(wav)], check=True)
    return wav

def _attach_punct(words, segments):
    """Groq word entries carry no punctuation; copy it from the segment text when token counts line up."""
    for seg in segments:
        sw = [w for w in words if seg["start"] - 0.05 <= w["start"] < seg["end"] + 0.05 and not w.get("_done")]
        toks = seg["text"].split()
        if len(toks) == len(sw):
            for w, t in zip(sw, toks): w["word"] = t; w["_done"] = True
        elif sw:
            m = re.search(r"[.?!,]+$", seg["text"].strip())
            if m and not sw[-1]["word"].endswith(m.group(0)[-1]): sw[-1]["word"] += m.group(0)
            for w in sw: w["_done"] = True
    for w in words: w.pop("_done", None)

def groq_transcribe(wav, key):
    dur = float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(wav)], text=True))
    if dur > 7000:  # free tier = 7,200 audio-seconds/hour
        raise RuntimeError("audio longer than Groq free hourly audio cap")
    def chunk(i, off):
        mp3 = Path(str(wav)).with_suffix(f".{i}.mp3")
        subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-ss", str(off), "-t", str(CHUNK_S), "-i", str(wav), "-ac", "1", "-b:a", "32k", str(mp3)], check=True)
        if mp3.stat().st_size < 2000: mp3.unlink(missing_ok=True); return []
        try:
            for attempt in range(3):
                with open(mp3, "rb") as f:
                    r = requests.post(GROQ_URL, headers={"Authorization": f"Bearer {key}"}, files={"file": f},
                                      data=[("model", os.environ.get("GROQ_WHISPER_MODEL", "whisper-large-v3-turbo")), ("response_format", "verbose_json"),
                                            ("timestamp_granularities[]", "word"), ("timestamp_granularities[]", "segment"), ("temperature", "0")], timeout=300)
                if r.status_code == 429 and attempt < 2:
                    time.sleep(30); continue
                r.raise_for_status(); break
        finally:
            mp3.unlink(missing_ok=True)
        j = r.json()
        cw = [{"word": w["word"].strip(), "start": w["start"] + off, "end": w["end"] + off} for w in j.get("words", [])]
        segs = [{"start": s["start"] + off, "end": s["end"] + off, "text": s["text"].strip()} for s in j.get("segments", [])]
        _attach_punct(cw, segs)
        return cw
    offs = list(range(0, int(dur) + 1, CHUNK_S))
    with ThreadPoolExecutor(max_workers=3) as ex:   # chunks upload at the same time; results are joined in order
        words = [w for part in ex.map(lambda t: chunk(*t), enumerate(offs)) for w in part]
    if not words: raise RuntimeError("Groq returned no words")
    return words

def local_transcribe(wav):
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "faster-whisper"], check=True)
        from faster_whisper import WhisperModel
    model = WhisperModel(os.environ.get("WHISPER_MODEL", "small.en"), device="cpu", compute_type="int8", cpu_threads=os.cpu_count() or 4)
    import wave, numpy as np  # decode the 16k mono wav ourselves (avoids PyAV version issues)
    with wave.open(str(wav), "rb") as wf:
        audio = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    segs, _ = model.transcribe(audio, language=os.environ.get("WHISPER_LANG", "en"), word_timestamps=True, beam_size=1,
                               vad_filter=True, vad_parameters=dict(min_silence_duration_ms=400), condition_on_previous_text=False, temperature=0.0)
    words = []
    for s in segs:
        for w in (s.words or []):
            words.append({"word": w.word.strip(), "start": float(w.start), "end": float(w.end)})
    if not words: raise RuntimeError("no speech found")
    return words

def transcribe(src, workdir):
    workdir = Path(workdir); workdir.mkdir(parents=True, exist_ok=True)
    wav = extract_audio(src, workdir / "audio.wav")
    key = os.environ.get("GROQ_API_KEY")
    engine = "faster-whisper"
    words = None
    if key and os.environ.get("FORCE_LOCAL_WHISPER") != "1":
        try:
            words = groq_transcribe(wav, key); engine = "groq-whisper-large-v3-turbo"
        except Exception as e:
            log("Groq transcription failed, using local whisper:", repr(e)[:200])
    if words is None:
        words = local_transcribe(wav)
    words = [w for w in words if w["word"]]
    words.sort(key=lambda w: w["start"])
    return words, engine

def make_lines(words, max_words=28, gap=0.8):
    lines, cur = [], []
    def flush():
        if cur:
            lines.append({"id": len(lines), "start": cur[0]["start"], "end": cur[-1]["end"], "text": " ".join(w["word"] for w in cur).replace(" ,", ",").replace(" -", "-").strip(), "i0": cur[0]["_i"], "i1": cur[-1]["_i"]})
            cur.clear()
    for i, w in enumerate(words):
        w = dict(w, _i=i)
        if cur and w["start"] - cur[-1]["end"] > gap: flush()
        cur.append(w)
        if re.search(r"[.?!]$", w["word"]) or len(cur) >= max_words: flush()
    flush()
    return lines
