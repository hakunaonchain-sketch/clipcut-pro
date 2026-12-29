"""ClipCut Pro: automated clipping bot on GitHub Actions.
  python -m clipengine.bot poll   -> long-poll Telegram for ~5.5 h and route every owner message (pasted YouTube / X /
                                    Google Drive links, video uploads, commands, inline buttons) to the clipping engine,
                                    then hand over to the next run (re-dispatch + cron backup; concurrency keeps one poller)
  python -m clipengine.bot fail   -> tell the owner the run crashed

Inputs: YouTube, X/Twitter and Google Drive links (pasted directly or with /clip), other direct video links, and
Telegram video / video-document uploads. Jobs live in the persistent SQLite queue (clipengine.sqlite), which recovers
interrupted jobs itself with a retry limit.
"""
from __future__ import annotations

import os
import sys
import time
import traceback

from . import store as S
from . import tg

PRIVATE_MSG = "ClipCut Pro is private. If you are the owner, send /claim followed by your claim code."


def _owner(st) -> str:
    return (os.environ.get("ALLOWED_USER_ID") or "").strip() or (str(st["owner_id"]) if st.get("owner_id") else "")


def _authorize(st, uid: str, chat, text: str) -> bool:
    owner = _owner(st)
    if not owner:
        code = os.environ.get("CLAIM_CODE", "")
        if code and text.startswith("/claim") and text.split()[-1] == code:
            st["owner_id"] = uid
            tg.send_message(chat, "You are now the owner of ClipCut Pro.")
            from .telegram_flow import HELP_TEXT
            tg.send_message(chat, HELP_TEXT)
        else:
            tg.send_message(chat, PRIVATE_MSG)
        return False
    if uid != owner:
        tg.send_message(chat, "This bot is private.")
        return False
    return True


def handle_update(st, ctrl, u: dict) -> None:
    cb = u.get("callback_query")
    if cb:
        cb_uid = str((cb.get("from") or {}).get("id", ""))
        chat = ((cb.get("message") or {}).get("chat") or {}).get("id")
        if _owner(st) and cb_uid == _owner(st):
            try:
                ctrl.handle_callback(cb)
            except Exception as e:
                traceback.print_exc()
                if chat:
                    tg.send_message(chat, f"Clip engine error: {str(e)[:500]}")
        elif cb.get("id"):
            try:
                tg.answer_callback_query(cb["id"], "This bot is private.")
            except Exception:
                pass
        return
    m = u.get("message") or u.get("edited_message") or {}
    chat = (m.get("chat") or {}).get("id")
    if not m or not chat:
        return
    uid = str((m.get("from") or {}).get("id", ""))
    text = (m.get("text") or m.get("caption") or "").strip()
    if not _authorize(st, uid, chat, text):
        return
    try:
        ctrl.handle_message(m)
    except Exception as e:
        traceback.print_exc()
        tg.send_message(chat, f"Clip engine error: {str(e)[:500]}")


def _drop_legacy_trading_state(st) -> bool:
    """Forget leftover state from the removed trading-edit bot so old VODs are never resumed."""
    changed = False
    for k in ("current", "queue", "pending", "log"):
        if st.get(k):
            changed = True
        if k in st:
            st[k] = [] if k != "current" else None
    return changed


def poll() -> None:
    from .telegram_flow import ClipEngineTelegramController

    minutes = float(os.environ.get("POLL_MINUTES", "330"))
    hard = float(os.environ.get("HARD_MINUTES", "340"))
    t0 = time.time()
    st = S.load()
    if _drop_legacy_trading_state(st):
        print("dropped leftover trading-edit state (no jobs resumed)", flush=True)
    offset = st.get("tg_offset")
    ctrl = ClipEngineTelegramController(tg, max_workers=int(os.environ.get("MAX_CONCURRENT_JOBS", "1")))
    print("clipengine poller started", flush=True)
    try:
        from .telegram_flow import BOT_COMMAND_MENU
        tg.api("setMyCommands", commands=BOT_COMMAND_MENU)
    except Exception as e:
        print("command menu update skipped:", str(e)[:120], flush=True)
    try:
        while True:
            el = (time.time() - t0) / 60
            if el > hard or el > minutes:
                break
            try:
                res = tg.get_updates(offset, timeout=50)
            except Exception as e:
                print("getUpdates error", e, flush=True)
                time.sleep(5)
                continue
            if not res.get("ok"):
                print("getUpdates:", res.get("description"), flush=True)
                time.sleep(10)
                continue
            for u in res.get("result") or []:
                offset = u["update_id"] + 1
                handle_update(st, ctrl, u)
            if res.get("result"):
                st["tg_offset"] = offset
                S.save(st)
    finally:
        # Let running clip jobs finish before the runner exits (bounded by HARD_MINUTES).
        try:
            remaining = max(30.0, hard * 60 - (time.time() - t0))
            ctrl.queue.wait_until_idle(timeout_s=remaining)
            ctrl.wait_for_background_tasks(timeout_s=60)
        except Exception:
            traceback.print_exc()
        st["tg_offset"] = offset
        S.save(st)
        ctrl.shutdown(wait=True)
        print(f"poller done after {(time.time() - t0) / 60:.1f} min", flush=True)


def fail() -> None:
    chat = (os.environ.get("ALLOWED_USER_ID") or "").strip()
    if not chat:
        try:
            chat = str(S.load().get("owner_id") or "")
        except Exception:
            chat = ""
    if chat:
        tg.send_message(int(chat), "ClipCut Pro crashed or was stopped on GitHub Actions. Queued clip jobs are kept and resume on the next start; if something you sent got no reply, please send it again.")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode not in ("poll", "fail"):
        print("usage: python -m clipengine.bot poll|fail")
        sys.exit(2)
    {"poll": poll, "fail": fail}[mode]()
