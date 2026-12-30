import json
import os, time, requests

def _base(): return f"https://api.telegram.org/bot{os.environ['TELEGRAM_BOT_TOKEN']}"

def _post(url, tries=4, **kw):
    """Telegram calls retry on connection resets / 429 / 5xx (a reset on the final message crashed the Dec 13 run)."""
    last = None
    for k in range(tries):
        try:
            for f in (kw.get("files") or {}).values():
                if hasattr(f, "seek"): f.seek(0)
            r = requests.post(url, **kw)
            if r.status_code == 429 or r.status_code >= 500:
                try: wait = r.json().get("parameters", {}).get("retry_after")
                except Exception: wait = None
                last = RuntimeError(f"HTTP {r.status_code}"); time.sleep(min(30, wait or 3 * (k + 1))); continue
            return r
        except requests.RequestException as e:
            tok = os.environ.get("TELEGRAM_BOT_TOKEN", "")
            msg = str(e).replace(tok, "[REDACTED]") if tok else str(e)
            last = RuntimeError(msg); time.sleep(3 * (k + 1))
    raise last

def api(method, **params):
    return _post(f"{_base()}/{method}", json=params, timeout=60).json()

def send_message(chat_id, text, reply_markup=None, reply_to_message_id=None):
    chunks = [text[i:i + 4000] for i in range(0, len(text), 4000)] or [""]
    last_resp = None
    for idx, ch in enumerate(chunks):
        params = {"chat_id": chat_id, "text": ch, "disable_web_page_preview": True}
        if reply_to_message_id is not None and idx == 0:
            params["reply_to_message_id"] = int(reply_to_message_id)
        if reply_markup is not None and idx == len(chunks) - 1:
            params["reply_markup"] = reply_markup
        last_resp = api("sendMessage", **params)
    return last_resp

def answer_callback_query(callback_query_id, text=None):
    params = {"callback_query_id": callback_query_id}
    if text:
        params["text"] = text[:180]
    return api("answerCallbackQuery", **params)

def send_video(chat_id, path, caption=None, width=None, height=None, reply_markup=None):
    extra = {"reply_markup": json.dumps(reply_markup)} if reply_markup is not None else {}
    with open(path, "rb") as f:
        return _post(f"{_base()}/sendVideo", data={"chat_id": chat_id, "caption": (caption or "")[:1000], "supports_streaming": "true",
                     **({"width": width, "height": height} if width else {}), **extra}, files={"video": f}, timeout=600).json()

def send_document(chat_id, path, caption=None):
    with open(path, "rb") as f:
        return _post(f"{_base()}/sendDocument", data={"chat_id": chat_id, "caption": (caption or "")[:1000]}, files={"document": f}, timeout=300).json()

def get_updates(offset=None, timeout=0):
    return _post(f"{_base()}/getUpdates", json={"timeout": timeout, "allowed_updates": ["message", "callback_query"], **({"offset": offset} if offset else {})}, timeout=timeout + 30).json()

def download_file(file_id, dest):
    info = api("getFile", file_id=file_id)
    if not info.get("ok"): raise RuntimeError(info.get("description", "getFile failed"))
    url = f"https://api.telegram.org/file/bot{os.environ['TELEGRAM_BOT_TOKEN']}/{info['result']['file_path']}"
    with requests.get(url, stream=True, timeout=300) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            for ch in r.iter_content(1 << 20): f.write(ch)
    return dest

def send_photo(chat_id, path, caption=None):
    with open(path, "rb") as f:
        return _post(f"{_base()}/sendPhoto", data={"chat_id": chat_id, "caption": (caption or "")[:1000]}, files={"photo": f}, timeout=120).json()
