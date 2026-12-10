import os, requests

def _base(): return f"https://api.telegram.org/bot{os.environ['TELEGRAM_BOT_TOKEN']}"

def api(method, **params):
    r = requests.post(f"{_base()}/{method}", json=params, timeout=60)
    return r.json()

def send_message(chat_id, text):
    for i in range(0, len(text), 4000):
        api("sendMessage", chat_id=chat_id, text=text[i:i + 4000], disable_web_page_preview=True)

def send_video(chat_id, path, caption=None, width=None, height=None):
    with open(path, "rb") as f:
        r = requests.post(f"{_base()}/sendVideo", data={"chat_id": chat_id, "caption": (caption or "")[:1000], "supports_streaming": "true",
                          **({"width": width, "height": height} if width else {})}, files={"video": f}, timeout=600)
    return r.json()

def send_document(chat_id, path, caption=None):
    with open(path, "rb") as f:
        r = requests.post(f"{_base()}/sendDocument", data={"chat_id": chat_id, "caption": (caption or "")[:1000]}, files={"document": f}, timeout=300)
    return r.json()

def get_updates(offset=None):
    return api("getUpdates", timeout=0, allowed_updates=["message"], **({"offset": offset} if offset else {}))

def download_file(file_id, dest):
    info = api("getFile", file_id=file_id)
    if not info.get("ok"): raise RuntimeError(info.get("description", "getFile failed"))
    url = f"https://api.telegram.org/file/bot{os.environ['TELEGRAM_BOT_TOKEN']}/{info['result']['file_path']}"
    with requests.get(url, stream=True, timeout=300) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            for ch in r.iter_content(1 << 20): f.write(ch)
    return dest
