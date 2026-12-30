"""Shared resilient JSON LLM client for ClipCut Pro.

Rotates automatically across Groq models on HTTP 429 (TPD/RPM rate limits),
413 payload limits, 400/404 model deprecations, and 5xx transient errors
(with backoff retries on 500/502/503/504 demand spikes), sleeps out short
per-minute cooldowns automatically, and falls back to Google Gemini
(via GEMINI_API_KEY) if Groq models are rate-limited or unavailable.
"""

from __future__ import annotations

import json
import os
import re
import time
from typing import Callable, Optional

import requests

DEFAULT_GROQ_MODELS: tuple[str, ...] = (
    "openai/gpt-oss-120b",
    "qwen/qwen3.8-27b",
    "openai/gpt-oss-20b",
    "allam-2-7b",
)

DEFAULT_GEMINI_MODELS: tuple[str, ...] = (
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
)

# In-process model cooldown map: provider:model -> monotonic timestamp when it may be retried
_COOLDOWN_UNTIL: dict[str, float] = {}
_TRANSIENT_BACKOFFS: tuple[float, ...] = (4.0, 10.0, 20.0)

_COOLDOWN_LOCK = __import__("threading").Lock()
_DAILY_COOLDOWN_MAX_S = 1800.0
_SHORT_WAIT_MAX_S = 35.0


def _is_daily_rate_limit(resp: requests.Response, cooldown_s: float) -> bool:
    low = (resp.text or "").lower()
    if any(k in low for k in ("per day", "requests per day", "tokens per day", "tpd", "rpd")):
        return True
    return cooldown_s > 300.0


def _record_429_cooldown(key: str, resp: requests.Response) -> float:
    """Record a timed cooldown for a 429 response without permanently blacklisting the model.

    - Daily limits (TPD/RPD or retry-after > 300s): timed cooldown up to 30 min (recovers after reset).
    - Short per-minute limits (TPM/RPM or retry-after <= 90s): short timed cooldown only.
    """
    raw_cd = _parse_retry_seconds(resp)
    if _is_daily_rate_limit(resp, raw_cd):
        cd = min(max(raw_cd, 300.0), _DAILY_COOLDOWN_MAX_S)
    else:
        cd = max(1.0, min(raw_cd, 90.0))
    with _COOLDOWN_LOCK:
        _COOLDOWN_UNTIL[key] = time.monotonic() + cd
    return cd


def _skip_model(key: str, now: float) -> bool:
    with _COOLDOWN_LOCK:
        return _COOLDOWN_UNTIL.get(key, 0.0) > now


def reset_cooldowns() -> None:
    """Clear in-process rate-limit cooldowns (useful for tests)."""
    with _COOLDOWN_LOCK:
        _COOLDOWN_UNTIL.clear()


def _parse_retry_seconds(resp: requests.Response) -> float:
    hdr = resp.headers.get("retry-after")
    if hdr:
        try:
            return max(1.0, min(float(hdr), 3600.0))
        except ValueError:
            pass
    text = resp.text or ""
    m = re.search(r"try again in\s+(?:(\d+)h)?(?:(\d+)m)?([\d.]+)s", text, re.I)
    if m:
        hours = int(m.group(1) or 0)
        mins = int(m.group(2) or 0)
        secs = float(m.group(3) or 0.0)
        return max(1.0, min(hours * 3600 + mins * 60 + secs, 3600.0))
    return 60.0


def _strip_json_fences(raw: str) -> str:
    s = (raw or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.I)
        s = re.sub(r"\s*```$", "", s)
    return s.strip()


def _parse_json_object(raw: str) -> dict:
    cleaned = _strip_json_fences(raw or "{}")
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        first, last = cleaned.find("{"), cleaned.rfind("}")
        if first != -1 and last > first:
            parsed = json.loads(cleaned[first : last + 1])
        else:
            raise
    if isinstance(parsed, list) and parsed and all(isinstance(x, dict) for x in parsed):
        # Some fallback models return the moments as a bare JSON array instead of {"moments": [...]}.
        return {"moments": parsed}
    if not isinstance(parsed, dict):
        raise ValueError("LLM returned non-object JSON")
    return parsed


def _ordered_models(preferred: Optional[str], env_var: str, defaults: tuple[str, ...]) -> list[str]:
    env_val = (os.environ.get(env_var) or "").strip()
    raw = [m.strip() for m in (preferred or "", env_val, *defaults) if m and m.strip()]
    seen: set[str] = set()
    return [m for m in raw if not (m in seen or seen.add(m))]


def _call_groq_single(
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    timeout: int,
    *,
    use_json_mode: bool = True,
    allow_short_wait: bool = True,
) -> tuple[Optional[dict], Optional[str], bool]:
    """Return (parsed_dict, error_msg, should_fallback)."""
    body: dict = {
        "model": model,
        "temperature": temperature,
        "max_completion_tokens": 4096,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    if use_json_mode:
        body["response_format"] = {"type": "json_object"}

    resp: Optional[requests.Response] = None
    last_net_err: Optional[str] = None
    for attempt in range(len(_TRANSIENT_BACKOFFS) + 1):
        try:
            resp = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json=body,
                timeout=timeout,
            )
            if resp.status_code in (500, 502, 503, 504) and attempt < len(_TRANSIENT_BACKOFFS):
                time.sleep(_TRANSIENT_BACKOFFS[attempt])
                continue
            break
        except requests.RequestException as exc:
            last_net_err = f"Groq network error ({model}): {exc}"
            if attempt < len(_TRANSIENT_BACKOFFS):
                time.sleep(_TRANSIENT_BACKOFFS[attempt])
                continue
            return None, last_net_err, True

    assert resp is not None
    if resp.status_code == 429:
        _record_429_cooldown(f"groq:{model}", resp)
        return None, f"Groq HTTP 429 ({model}): {resp.text[:220]}", True

    if resp.status_code == 413:
        return None, f"Groq HTTP 413 ({model}): {resp.text[:220]}", True

    if resp.status_code == 400 and "json_validate_failed" in (resp.text or "").lower() and use_json_mode:
        return _call_groq_single(
            api_key,
            model,
            system_prompt,
            user_prompt,
            temperature,
            timeout,
            use_json_mode=False,
            allow_short_wait=allow_short_wait,
        )

    if resp.status_code in (400, 404) and any(
        k in resp.text.lower() for k in ("model", "decommissioned", "not found", "json_validate_failed")
    ):
        if "model" in resp.text.lower() or "decommissioned" in resp.text.lower():
            _COOLDOWN_UNTIL[f"groq:{model}"] = time.monotonic() + 3600.0
        return None, f"Groq HTTP {resp.status_code} ({model}): {resp.text[:220]}", True

    if resp.status_code >= 500:
        return None, f"Groq HTTP {resp.status_code} ({model}): {resp.text[:220]}", True

    if resp.status_code >= 400:
        return None, f"Groq HTTP {resp.status_code} ({model}): {resp.text[:260]}", False

    try:
        payload = resp.json()
        choices = payload.get("choices") or []
        content = ((choices[0].get("message") or {}).get("content") if choices else "{}") or "{}"
        return _parse_json_object(content), None, False
    except Exception as exc:
        return None, f"Groq ({model}) invalid JSON: {exc}", True


def _call_gemini_single(
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    timeout: int,
) -> tuple[Optional[dict], Optional[str], bool]:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    payload = {
        "system_instruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": {
            "temperature": temperature,
            "responseMimeType": "application/json",
        },
    }

    resp: Optional[requests.Response] = None
    for attempt in range(len(_TRANSIENT_BACKOFFS) + 1):
        try:
            resp = requests.post(
                url,
                params={"key": api_key},
                headers={"Content-Type": "application/json"},
                json=payload,
                timeout=timeout,
            )
            if resp.status_code in (500, 502, 503, 504) and attempt < len(_TRANSIENT_BACKOFFS):
                time.sleep(_TRANSIENT_BACKOFFS[attempt])
                continue
            break
        except requests.RequestException as exc:
            if attempt < len(_TRANSIENT_BACKOFFS):
                time.sleep(_TRANSIENT_BACKOFFS[attempt])
                continue
            return None, f"Gemini network error ({model}): {exc}", True

    assert resp is not None
    if resp.status_code == 429:
        _record_429_cooldown(f"gemini:{model}", resp)
        return None, f"Gemini HTTP 429 ({model}): {resp.text[:220]}", True

    if resp.status_code in (400, 404) or resp.status_code >= 500:
        if resp.status_code == 404:
            _COOLDOWN_UNTIL[f"gemini:{model}"] = time.monotonic() + 3600.0
        return None, f"Gemini HTTP {resp.status_code} ({model}): {resp.text[:220]}", True

    if resp.status_code >= 400:
        return None, f"Gemini HTTP {resp.status_code} ({model}): {resp.text[:260]}", False

    try:
        data = resp.json()
        cands = data.get("candidates") or []
        parts = ((cands[0].get("content") or {}).get("parts") if cands else []) or []
        raw_text = "".join(str(p.get("text") or "") for p in parts)
        return _parse_json_object(raw_text or "{}"), None, False
    except Exception as exc:
        return None, f"Gemini ({model}) invalid JSON: {exc}", True


def _run_provider_pass(
    groq_key: str,
    gemini_key: str,
    system_prompt: str,
    user_prompt: str,
    model: Optional[str],
    temperature: float,
    timeout: int,
    errors: list[str],
    validator: Optional[Callable[[dict], bool]] = None,
    wait_on_short_limit: bool = False,
) -> Optional[dict]:
    now = time.monotonic()
    if groq_key:
        groq_models = _ordered_models(model, "GROQ_LLM_MODEL", DEFAULT_GROQ_MODELS)
        for mdl in groq_models:
            if _skip_model(f"groq:{mdl}", now):
                continue
            parsed, err, should_fallback = _call_groq_single(
                groq_key, mdl, system_prompt, user_prompt, temperature, timeout
            )
            # Thumbnail copy only: a very short per-minute limit is worth waiting out to keep the best writer.
            if wait_on_short_limit and parsed is None and err and "Groq HTTP 429" in err and mdl == groq_models[0]:
                with _COOLDOWN_LOCK:
                    until = _COOLDOWN_UNTIL.get(f"groq:{mdl}", 0.0)
                remaining = until - time.monotonic()
                if remaining <= 30:
                    time.sleep(max(0.0, remaining) + 0.5)
                    with _COOLDOWN_LOCK:
                        if _COOLDOWN_UNTIL.get(f"groq:{mdl}", 0.0) <= time.monotonic():
                            _COOLDOWN_UNTIL.pop(f"groq:{mdl}", None)
                    parsed, err, should_fallback = _call_groq_single(
                        groq_key, mdl, system_prompt, user_prompt, temperature, timeout
                    )
            if parsed is not None and validator is not None and not validator(parsed):
                errors.append(f"Groq ({mdl}) returned an empty or invalid response")
                parsed = None
                continue
            if parsed is not None:
                return parsed
            if err:
                errors.append(err)
            if not should_fallback:
                break

    if gemini_key:
        gemini_models = _ordered_models(None, "GEMINI_LLM_MODEL", DEFAULT_GEMINI_MODELS)
        for mdl in gemini_models:
            if _skip_model(f"gemini:{mdl}", now):
                continue
            parsed, err, should_fallback = _call_gemini_single(
                gemini_key, mdl, system_prompt, user_prompt, temperature, timeout
            )
            if parsed is not None and validator is not None and not validator(parsed):
                errors.append(f"Gemini ({mdl}) returned an empty or invalid response")
                parsed = None
                continue
            if parsed is not None:
                return parsed
            if err:
                errors.append(err)
            if not should_fallback:
                break
    return None


def call_llm_json(
    system_prompt: str,
    user_prompt: str,
    *,
    model: Optional[str] = None,
    temperature: float = 0.2,
    timeout: int = 120,
    validator: Optional[Callable[[dict], bool]] = None,
    wait_on_short_limit: bool = False,
) -> dict:
    """Call Groq models with automatic 429/413/5xx rotation & retry, falling back to Gemini.

    validator: optional check on a parsed response. When it returns False (e.g. an empty {} from a
    fallback model), that model is treated as failed and the next model is tried. Default None keeps
    the previous behaviour for every other caller.
    """
    groq_key = (os.environ.get("GROQ_API_KEY") or "").strip()
    gemini_key = (os.environ.get("GEMINI_API_KEY") or "").strip()
    if not groq_key and not gemini_key:
        raise RuntimeError("GROQ_API_KEY or GEMINI_API_KEY is required for LLM processing.")

    errors: list[str] = []
    extra = {"wait_on_short_limit": True} if wait_on_short_limit else {}
    res = _run_provider_pass(groq_key, gemini_key, system_prompt, user_prompt, model, temperature, timeout, errors, validator, **extra)
    if res is not None:
        return res

    # If every configured model is only in a short per-minute cooldown (<= 35s), wait the shortest
    # remaining cooldown once and retry so a single busy minute never fails a job.
    active_keys: list[str] = []
    if groq_key:
        active_keys.extend(f"groq:{m}" for m in _ordered_models(model, "GROQ_LLM_MODEL", DEFAULT_GROQ_MODELS))
    if gemini_key:
        active_keys.extend(f"gemini:{m}" for m in _ordered_models(None, "GEMINI_LLM_MODEL", DEFAULT_GEMINI_MODELS))
    now = time.monotonic()
    with _COOLDOWN_LOCK:
        short_waits = [
            _COOLDOWN_UNTIL[k] - now
            for k in active_keys
            if k in _COOLDOWN_UNTIL and 0.0 < (_COOLDOWN_UNTIL[k] - now) <= _SHORT_WAIT_MAX_S
        ]
    if short_waits:
        time.sleep(min(min(short_waits) + 0.5, _SHORT_WAIT_MAX_S + 0.5))
        res = _run_provider_pass(groq_key, gemini_key, system_prompt, user_prompt, model, temperature, timeout, errors, validator)
        if res is not None:
            return res

    summary = " | ".join(errors[-3:]) if errors else "All configured LLM providers are currently in rate-limit cooldown."
    raise RuntimeError(f"All LLM models failed or hit rate limits: {summary}")
