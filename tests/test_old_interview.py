import datetime as dt
from types import SimpleNamespace

import pytest

from clipengine import old_interview as oi
from clipengine.telegram_flow import BOT_COMMAND_MENU, CLIP_COMMANDS, HELP_TEXT, ClipEngineTelegramController

TODAY = dt.date(2026, 12, 29)


def _words(text, start=0.0, step=0.4):
    out = []
    t = start
    for w in text.split():
        out.append({"word": w, "start": t, "end": t + step * 0.9, "speaker_change": False})
        t += step
    return out


def _long_transcript(conflict_at=600.0):
    filler = "so tell me about the early days of the company and how you started it all " * 40
    story = ("they fired me from my own company and my partner betrayed me and I lost everything "
             "I had about 40 million dollars gone and I remember sitting there thinking it was over ") * 6
    words = _words(filler, 0.0)
    words += _words(story, conflict_at)
    words += _words(filler, conflict_at + 200)
    # pad to > 500 words
    words += _words(filler, conflict_at + 600)
    return words


def _meta(vid, upload="20220210", duration=3600, channel="Bussin With The Boys", title="Dave Portnoy Mark Cuban Warren Buffett interview"):
    return {"id": vid, "title": title, "channel": channel, "upload_date": upload, "duration": duration,
            "automatic_captions": {"en": [{"ext": "json3", "url": "x"}]}}


class FakeTG:
    def __init__(self):
        self.messages = []

    def send_message(self, chat_id, text, reply_markup=None, reply_to_message_id=None):
        self.messages.append(text)
        return {"message_id": len(self.messages)}


def _moment(score, start=10.0, end=55.0, text="they fired me from my own company"):
    return SimpleNamespace(editorial_score=score, start_s=start, end_s=end, verbatim_transcript=text)


def test_command_registered_in_menu_and_help():
    assert "/oldinterview" in CLIP_COMMANDS
    assert "/oldinterview" in HELP_TEXT
    assert any(c["command"] == "oldinterview" for c in BOT_COMMAND_MENU)


def test_metadata_filters_recent_short_and_onchain():
    assert oi.metadata_ok(_meta("a"), TODAY)[0]
    assert not oi.metadata_ok(_meta("b", upload="20260701"), TODAY)[0]
    assert not oi.metadata_ok(_meta("c", duration=300), TODAY)[0]
    assert not oi.metadata_ok(_meta("d", channel="Onchain Capital"), TODAY)[0]
    assert not oi.metadata_ok(_meta("e", upload=""), TODAY)[0]


def test_rotation_varies_people_and_themes():
    a = oi.pick_targets(0)
    b = oi.pick_targets(1)
    assert len(a) == oi.MAX_SEARCHES
    assert {p for p, _ in a} != {p for p, _ in b}
    named = oi.pick_targets(3, "Mark Cuban")
    assert all(p == "Mark Cuban" for p, _ in named)
    assert len({t for _, t in named}) == len(named)


def test_finder_returns_real_metadata_and_never_repeats(tmp_path):
    db = tmp_path / "db.sqlite"
    calls = {"detect": 0}

    def search(q, n):
        return [{"id": "oldvid00001", "title": "Dave Portnoy interview", "channel": "Bussin With The Boys", "duration": 3600},
                {"id": "newvid00001", "title": "fresh", "channel": "X", "duration": 3600}]

    def meta(vid):
        return _meta(vid, upload="20220210" if vid.startswith("old") else "20261201")

    def caps(m):
        return _long_transcript()

    def detect(tx, title="", channel="", max_moments=3):
        calls["detect"] += 1
        return [_moment(86.0)]

    res = oi.find_old_interview(db, "", search_fn=search, metadata_fn=meta, captions_fn=caps,
                                detect_fn=detect, today=TODAY, bar=80)
    assert res.found, res.message
    assert res.video.video_id == "oldvid00001"
    assert "10 Feb 2022" in res.message
    assert "https://www.youtube.com/watch?v=oldvid00001" in res.message
    assert "they fired me" in res.message
    assert res.ai_calls <= oi.MAX_AI_CALLS
    assert calls["detect"] <= oi.MAX_AI_CALLS

    # a new store object (restart) still remembers the sent moment and video
    res2 = oi.find_old_interview(db, "", search_fn=search, metadata_fn=meta, captions_fn=caps,
                                 detect_fn=detect, today=TODAY, bar=80)
    assert not res2.found
    assert "No old interview passed the 80/100 bar" in res2.message


def test_below_bar_is_not_sent_and_bar_not_lowered(tmp_path):
    db = tmp_path / "db.sqlite"
    res = oi.find_old_interview(
        db, "Dave Portnoy",
        search_fn=lambda q, n: [{"id": "oldvid00002", "title": "t", "channel": "c", "duration": 2000}],
        metadata_fn=lambda v: _meta(v),
        captions_fn=lambda m: _long_transcript(),
        detect_fn=lambda tx, **k: [_moment(79.0)],
        today=TODAY, bar=80,
    )
    assert not res.found
    assert "bar was not lowered" in res.message


def test_caps_limit_ai_and_caption_fetches(tmp_path):
    db = tmp_path / "db.sqlite"
    fetched = []
    detected = []

    def search(q, n):
        return [{"id": f"vid{q[:3]}{i:05d}"[:11], "title": "interview", "channel": "c", "duration": 3000} for i in range(12)]

    def caps(m):
        fetched.append(m["id"])
        return _long_transcript()

    def detect(tx, **k):
        detected.append(1)
        return []

    oi.find_old_interview(db, "", search_fn=search, metadata_fn=lambda v: _meta(v), captions_fn=caps,
                          detect_fn=detect, today=TODAY, bar=80)
    assert len(fetched) <= oi.MAX_CAPTION_FETCHES
    assert len(detected) <= oi.MAX_AI_CALLS


def test_oldinterview_command_queues_focused_job_and_links_unchanged(tmp_path, monkeypatch):
    tg = FakeTG()
    ctrl = ClipEngineTelegramController(tg, db_path=tmp_path / "q.sqlite", max_workers=1)
    try:
        vid = oi.Candidate("oldvid00003", "Portnoy", "Bussin", "20220210", 3600, "https://www.youtube.com/watch?v=oldvid00003")
        monkeypatch.setattr(oi, "find_old_interview",
                            lambda db, name="": oi.FindResult(True, "Old interview find", vid, 100.0, 150.0, 85.0))
        ctrl.handle_message({"chat": {"id": 1}, "text": "/oldinterview Dave Portnoy"})
        ctrl.wait_for_background_tasks(timeout_s=20)
        jobs = ctrl.queue.list_jobs(chat_id=1, limit=10)
        assert len(jobs) == 1
        focus = jobs[0].payload["old_interview"]
        assert focus["start"] == 95.0 and focus["end"] == 155.0
        assert any("Old interview find" in m for m in tg.messages)

        ctrl.handle_message({"chat": {"id": 2}, "text": "https://www.youtube.com/watch?v=dQw4w9WgXcQ"})
        jobs2 = ctrl.queue.list_jobs(chat_id=2, limit=10)
        assert len(jobs2) == 1
        assert not (jobs2[0].payload or {}).get("old_interview")
        assert jobs2[0].source_type == "youtube"
    finally:
        ctrl.shutdown(wait=True)


def test_nothing_found_message_is_plain(tmp_path, monkeypatch):
    monkeypatch.setattr(oi, "find_old_interview", lambda db, name="": oi.FindResult(False, "No old interview passed the 80/100 bar this time."))
    tg = FakeTG()
    ctrl = ClipEngineTelegramController(tg, db_path=tmp_path / "q2.sqlite", max_workers=1)
    try:
        ctrl.handle_message({"chat": {"id": 1}, "text": "/oldinterview"})
        # background search may hit network; just ensure command is accepted and acknowledged
        ctrl.wait_for_background_tasks(timeout_s=20)
        assert any("Looking for an old interview" in m for m in tg.messages)
        assert any("No old interview passed" in m for m in tg.messages)
        assert ctrl.queue.list_jobs(chat_id=1, limit=10) == []
    finally:
        ctrl.shutdown(wait=False)
