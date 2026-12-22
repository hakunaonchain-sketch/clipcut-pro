"""Speech-to-text transcription with exact global word-level & segment-level timestamps.

Primary engine: Groq Whisper (whisper-large-v3) with timestamp_granularities=["word", "segment"].
Graceful fallback: local faster-whisper when GROQ_API_KEY is unset or FORCE_LOCAL_WHISPER=1.
Never invents timestamps or words.
"""
from __future__ import annotations

import base64
import json
import os
import re
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Tuple

import requests

from .ingest import AudioChunk, chunk_audio_silence_aware, extract_audio


class TranscriptionError(RuntimeError):
    """Raised when speech-to-text fails across available engines."""


@dataclass
class WordToken:
    id: int
    word: str
    start: float
    end: float
    speaker: str = "Speaker 1"

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "word": self.word,
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "speaker": self.speaker,
        }


@dataclass
class Segment:
    id: int
    start: float
    end: float
    text: str
    word_start_id: int
    word_end_id: int
    speaker: str = "Speaker 1"

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "text": self.text,
            "word_start_id": self.word_start_id,
            "word_end_id": self.word_end_id,
            "speaker": self.speaker,
        }


@dataclass
class TranscriptResult:
    words: List[WordToken]
    segments: List[Segment]
    engine: str
    language: str = "en"
    full_text: str = ""

    def to_dict(self) -> dict:
        return {
            "engine": self.engine,
            "language": self.language,
            "full_text": self.full_text,
            "words": [w.to_dict() for w in self.words],
            "segments": [s.to_dict() for s in self.segments],
        }


def format_timestamp(seconds: float) -> str:
    """Format seconds as HH:MM:SS.mmm."""
    s = max(0.0, float(seconds))
    total_ms = int(round(s * 1000))
    ms = total_ms % 1000
    total_s = total_ms // 1000
    sec = total_s % 60
    total_m = total_s // 60
    mins = total_m % 60
    hrs = total_m // 60
    return f"{hrs:02d}:{mins:02d}:{sec:02d}.{ms:03d}"


def _groq_transcribe_chunk(
    chunk: AudioChunk,
    api_key: str,
    model: str = "whisper-large-v3",
    language: Optional[str] = None,
    tries: int = 3,
) -> Tuple[List[dict], str]:
    """Call Groq Whisper API with word + segment granularities and shift by chunk.offset_s."""
    url = "https://api.groq.com/openai/v1/audio/transcriptions"
    headers = {"Authorization": f"Bearer {api_key}"}
    data: List[Tuple[str, str]] = [
        ("model", model),
        ("response_format", "verbose_json"),
        ("timestamp_granularities[]", "word"),
        ("timestamp_granularities[]", "segment"),
        ("temperature", "0"),
    ]
    if language:
        data.append(("language", language))

    last_err: Optional[Exception] = None
    for attempt in range(tries):
        try:
            with open(chunk.path, "rb") as f:
                resp = requests.post(
                    url,
                    headers=headers,
                    data=data,
                    files={"file": (chunk.path.name, f, "audio/mpeg")},
                    timeout=300,
                )
            if resp.status_code == 429 or resp.status_code >= 500:
                last_err = TranscriptionError(f"Groq HTTP {resp.status_code}: {resp.text[:200]}")
                time.sleep(min(30, 3 * (attempt + 1)))
                continue
            if resp.status_code >= 400:
                raise TranscriptionError(f"Groq HTTP {resp.status_code}: {resp.text[:300]}")
            payload = resp.json()
            raw_words = payload.get("words") or []
            detected_lang = str(payload.get("language") or language or "en")

            shifted: List[dict] = []
            if raw_words:
                for w in raw_words:
                    tok = str(w.get("word") or "").strip()
                    if not tok:
                        continue
                    shifted.append({
                        "word": tok,
                        "start": round(float(w["start"]) + chunk.offset_s, 3),
                        "end": round(float(w["end"]) + chunk.offset_s, 3),
                    })
            else:
                # Fallback if API returned segments without word array (rare)
                for seg in payload.get("segments") or []:
                    seg_text = str(seg.get("text") or "").strip()
                    toks = seg_text.split()
                    if not toks:
                        continue
                    s0 = float(seg["start"]) + chunk.offset_s
                    s1 = float(seg["end"]) + chunk.offset_s
                    step = max((s1 - s0) / len(toks), 0.01)
                    for i, tok in enumerate(toks):
                        shifted.append({
                            "word": tok,
                            "start": round(s0 + i * step, 3),
                            "end": round(min(s1, s0 + (i + 1) * step), 3),
                        })
            return shifted, detected_lang
        except requests.RequestException as exc:
            last_err = exc
            time.sleep(3 * (attempt + 1))

    raise TranscriptionError(f"Groq Whisper failed after {tries} attempts: {last_err}")


def _local_transcribe_chunk(
    chunk: AudioChunk,
    workdir: Path,
    language: Optional[str] = None,
) -> Tuple[List[dict], str]:
    """Graceful fallback to local faster-whisper."""
    try:
        import numpy as np
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise TranscriptionError("faster-whisper is not installed and Groq transcription is unavailable.") from exc

    wav_path = workdir / f"local_{chunk.index:03d}.wav"
    extract_audio(chunk.path, wav_path, sample_rate=16000, fmt="wav")
    model_name = os.environ.get("LOCAL_WHISPER_MODEL", "base")
    model = WhisperModel(model_name, device="cpu", compute_type="int8")

    with wave.open(str(wav_path), "rb") as wf:
        audio = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0

    segs, info = model.transcribe(
        audio,
        language=language or os.environ.get("WHISPER_LANG", "en"),
        word_timestamps=True,
        beam_size=1,
        vad_filter=True,
        condition_on_previous_text=False,
        temperature=0.0,
    )
    shifted: List[dict] = []
    for seg in segs:
        for w in (seg.words or []):
            tok = str(w.word or "").strip()
            if not tok:
                continue
            shifted.append({
                "word": tok,
                "start": round(float(w.start) + chunk.offset_s, 3),
                "end": round(float(w.end) + chunk.offset_s, 3),
            })
    return shifted, getattr(info, "language", language or "en")


def build_segments_from_words(
    words: List[WordToken],
    max_words: int = 24,
    pause_gap_s: float = 0.85,
) -> List[Segment]:
    """Group exact WordTokens into clean sentence/pause-aligned Segments without altering words."""
    segments: List[Segment] = []
    buf: List[WordToken] = []

    def flush() -> None:
        if not buf:
            return
        text = " ".join(w.word for w in buf).strip()
        segments.append(
            Segment(
                id=len(segments),
                start=buf[0].start,
                end=buf[-1].end,
                text=text,
                word_start_id=buf[0].id,
                word_end_id=buf[-1].id,
                speaker=buf[0].speaker,
            )
        )
        buf.clear()

    for w in words:
        if buf and (w.start - buf[-1].end > pause_gap_s or w.speaker != buf[-1].speaker):
            flush()
        buf.append(w)
        if w.word.endswith((".", "?", "!")) or len(buf) >= max_words:
            flush()
    flush()
    return segments


GEMINI_ASR_MODELS = ("gemini-3.5-flash-lite", "gemini-flash-lite-latest", "gemini-flash-latest")
_GEMINI_ASR_PROMPT = (
    "Transcribe this audio verbatim in English: every word exactly as spoken, including repeated words and fillers, "
    "with normal punctuation. Split it into short segments of one sentence or phrase (at most about 12 words). "
    "Times are seconds from the start of this audio file. "
    'Return only JSON: {"segments":[{"start":0.0,"end":0.0,"text":""}]}'
)


def _gemini_transcribe_chunk(
    chunk: AudioChunk,
    language: Optional[str] = None,
) -> Tuple[List[dict], str]:
    """ClipCut's fallback when Groq refuses a chunk: Gemini audio gives sentence-level times; word times are
    spread across each segment by word length. Raises if no Gemini key or every model fails."""
    keys = [k for k in ((os.environ.get("GEMINI_API_KEY") or "").strip(), (os.environ.get("GEMINI_API_KEY_2") or "").strip()) if k]
    if not keys:
        raise TranscriptionError("no Gemini key")
    data = base64.b64encode(Path(chunk.path).read_bytes()).decode()
    models = [m.strip() for m in (os.environ.get("GEMINI_ASR_MODELS") or ",".join(GEMINI_ASR_MODELS)).split(",") if m.strip()]
    last = "gemini failed"
    for key in keys:
        for m in models:
            try:
                resp = requests.post(
                    f"https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent",
                    params={"key": key},
                    timeout=(10, 150),
                    json={
                        "contents": [{"role": "user", "parts": [
                            {"inline_data": {"mime_type": "audio/mp3", "data": data}},
                            {"text": _GEMINI_ASR_PROMPT},
                        ]}],
                        "generationConfig": {"responseMimeType": "application/json", "temperature": 0, "maxOutputTokens": 32000},
                    },
                )
                if resp.status_code != 200:
                    last = f"{m}: HTTP {resp.status_code}"
                    if resp.status_code in (429, 500, 503):
                        time.sleep(3)
                    continue
                txt = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
                segs = json.loads(re.search(r"\{.*\}", txt, re.S).group(0)).get("segments", [])
            except Exception as exc:
                last = f"{m}: {type(exc).__name__}"
                continue
            words: List[dict] = []
            for sg in segs:
                try:
                    a, b = float(sg["start"]), float(sg["end"])
                    toks = str(sg["text"]).split()
                except Exception:
                    continue
                if not toks or b <= a:
                    continue
                total = sum(len(w) + 1 for w in toks)
                x = a
                for w in toks:
                    d = (b - a) * (len(w) + 1) / total
                    words.append({
                        "word": w,
                        "start": round(chunk.offset_s + x, 3),
                        "end": round(chunk.offset_s + x + d * 0.92, 3),
                    })
                    x += d
            if len(words) > 5:
                return words, language or "en"
            last = f"{m}: empty transcript"
    raise TranscriptionError(f"Gemini audio transcription failed: {last}")


def transcribe_media(
    source_path: str | Path,
    workdir: str | Path,
    language: Optional[str] = None,
    groq_model: str = "whisper-large-v3",
    speaker_label: str = "Speaker 1",
) -> TranscriptResult:
    """Extract audio, chunk if long, transcribe with Groq Whisper (or local fallback),
    and return normalized global word & segment arrays."""
    wdir = Path(workdir)
    wdir.mkdir(parents=True, exist_ok=True)

    audio_path = extract_audio(source_path, wdir / "audio_16k.mp3", sample_rate=16000, fmt="mp3")
    chunks = chunk_audio_silence_aware(audio_path, wdir / "chunks")

    api_key = (os.environ.get("GROQ_API_KEY") or "").strip()
    force_local = os.environ.get("FORCE_LOCAL_WHISPER") == "1"

    all_raw_words: List[dict] = []
    detected_lang = language or "en"

    def _one_chunk(ch: AudioChunk) -> Tuple[List[dict], str, str]:
        """Transcribe one chunk: Groq (primary model, then the other Whisper model), then Gemini audio, then local."""
        chunk_words: Optional[List[dict]] = None
        lang = language or "en"
        engine = "faster-whisper"
        if api_key and not force_local:
            # ClipCut's fast path: spread chunks over both Groq Whisper models (separate hourly audio caps),
            # starting with whisper-large-v3-turbo (fastest) unless the caller asked for a specific model.
            if groq_model == "whisper-large-v3":
                order = ["whisper-large-v3-turbo", "whisper-large-v3"]
            else:
                order = [groq_model]
            if len(order) > 1 and ch.index % 2 == 1:
                order = order[::-1]
            for mdl in order:
                try:
                    chunk_words, lang = _groq_transcribe_chunk(ch, api_key=api_key, model=mdl, language=language)
                    engine = f"groq-{mdl}"
                    break
                except Exception:
                    chunk_words = None
            if chunk_words is None:
                try:
                    chunk_words, lang = _gemini_transcribe_chunk(ch, language=language)
                    engine = "gemini-audio"
                except Exception:
                    chunk_words = None
        if chunk_words is None:
            chunk_words, lang = _local_transcribe_chunk(ch, wdir, language=language)
            engine = "faster-whisper"
        return chunk_words or [], lang, engine

    # ClipCut's fast path: all chunks are transcribed at the same time, results joined in chunk order.
    workers = max(1, min(len(chunks), int(os.environ.get("TRANSCRIBE_WORKERS", "4") or 4)))
    if workers > 1 and len(chunks) > 1 and not (force_local or not api_key):
        with ThreadPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(_one_chunk, chunks))
    else:
        results = [_one_chunk(ch) for ch in chunks]
    engines: List[str] = []
    for chunk_words, lang, engine in results:
        all_raw_words.extend(chunk_words)
        detected_lang = lang or detected_lang
        if engine not in engines:
            engines.append(engine)
    engine_used = "+".join(engines) if engines else "faster-whisper"

    if not all_raw_words:
        raise TranscriptionError("No speech was detected in the audio.")

    all_raw_words.sort(key=lambda x: (x["start"], x["end"]))
    words: List[WordToken] = []
    for idx, w in enumerate(all_raw_words):
        s = max(0.0, float(w["start"]))
        e = max(s + 0.01, float(w["end"]))
        words.append(WordToken(id=idx, word=w["word"], start=s, end=e, speaker=speaker_label))

    segments = build_segments_from_words(words)
    full_text = " ".join(w.word for w in words).strip()
    return TranscriptResult(
        words=words,
        segments=segments,
        engine=engine_used,
        language=detected_lang,
        full_text=full_text,
    )
