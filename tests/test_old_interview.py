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


CUBAN_LIFE_LESSON_TRANSCRIPT = (
    "if you do that, because look, I mean, I was broke sleeping on the floor, but I never was miserable. "
    "I got fired, lost shit, lost most of our money, but I never was miserable. "
    "I could always find a reason to smile. And that to me was a real lesson that I carried forward. "
    "You know, Daymond John on Shark Tank calls it the power of broke. "
    "When you're broke and you got nothing, you only got one direction you can go. "
    "And if you recognize that path and are positive about it, then you're going to live a good life. "
    "Because, you know, people always also ask me, you know, can money buy you happiness?"
)

REAL_CONFLICT_TRANSCRIPT = (
    "Dave Portnoy walked into my office and told me straight to my face, I have to fire you. "
    "My own business partner had gone behind my back and told the board I was stealing clients, "
    "so they locked me out of the building and took my shares worth four million dollars. "
    "I walked out with nothing that afternoon and had to start over from scratch."
)


def test_cuban_life_lesson_rejected_as_not_specific_incident():
    ok, why = oi.has_specific_incident_signals(CUBAN_LIFE_LESSON_TRANSCRIPT)
    assert not ok, f"Cuban life lesson should be rejected, got ok={ok}"
    assert why

    chk = oi.verify_old_interview_story(
        CUBAN_LIFE_LESSON_TRANSCRIPT,
        title="Mark Cuban interview",
        channel="Podcast",
        duration_s=49.3,
        llm_fn=lambda sys_p, usr_p: (_ for _ in ()).throw(AssertionError("should fail pre-filter before LLM")),
    )
    assert not chk.passed
    assert not chk.is_specific_incident


def test_real_conflict_story_passes_pre_filter_and_ai_verify():
    ok, why = oi.has_specific_incident_signals(REAL_CONFLICT_TRANSCRIPT)
    assert ok, f"Expected real conflict incident to pass pre-filter: {why}"

    chk = oi.verify_old_interview_story(
        REAL_CONFLICT_TRANSCRIPT,
        title="Founder interview",
        channel="Bussin With The Boys",
        duration_s=45.0,
        llm_fn=lambda sys_p, usr_p: {
            "is_specific_incident": True,
            "other_party": "Dave Portnoy and his business partner / board",
            "incident": "Partner accused him behind his back and Portnoy fired him and locked him out",
            "outcome": "Lost $4M in shares and walked out with nothing",
            "reason": "Concrete firing and betrayal incident with clear financial outcome",
            "standalone_score": 9.2,
            "hook_score": 9.1,
            "shareability_score": 9.0,
        },
    )
    assert chk.passed
    assert chk.is_specific_incident
    assert chk.editorial_score >= 80.0


def test_verify_rejects_over_60s_and_non_incident_llm_answer():
    chk_long = oi.verify_old_interview_story(
        REAL_CONFLICT_TRANSCRIPT,
        duration_s=62.0,
        llm_fn=lambda s, u: (_ for _ in ()).throw(AssertionError("should reject >=60s before LLM")),
    )
    assert not chk_long.passed

    chk_no_inc = oi.verify_old_interview_story(
        REAL_CONFLICT_TRANSCRIPT,
        duration_s=45.0,
        llm_fn=lambda s, u: {
            "is_specific_incident": False,
            "other_party": "",
            "incident": "",
            "outcome": "",
            "reason": "vague reflection",
            "standalone_score": 9.0,
            "hook_score": 9.0,
            "shareability_score": 9.0,
        },
    )
    assert not chk_no_inc.passed


def test_old_interview_moments_never_keeps_finder_score_when_final_cut_below_bar(monkeypatch):
    from clipengine import moments as mom_mod
    from clipengine.telegram_flow import _old_interview_moments

    monkeypatch.setattr(mom_mod, "get_last_detection_stats", lambda: {"heuristic_used": False, "rate_limited": False})
    tx = oi.transcript_from_words(_words(REAL_CONFLICT_TRANSCRIPT, 0.0))
    focus = {"video_id": "v1", "start": 95.0, "end": 170.0, "moment_start": 100.0, "moment_end": 165.0, "score": 86.0}

    # Final audio transcript rescored 71.9 (like Mark Cuban trimmed 72s -> 49s): MUST NOT be sent.
    low_m = SimpleNamespace(
        editorial_score=71.9, start_s=0.0, end_s=49.0, duration_s=49.0,
        word_start_id=0, word_end_id=len(tx.words) - 1, verbatim_transcript=REAL_CONFLICT_TRANSCRIPT,
    )
    kept, unavail = _old_interview_moments([low_m], tx, focus, "job1")
    assert kept == []
    assert not unavail


def test_old_interview_moments_rejects_backup_scorer_and_flags_rate_limit(monkeypatch):
    from clipengine import moments as mom_mod
    from clipengine.telegram_flow import _old_interview_moments

    monkeypatch.setattr(mom_mod, "get_last_detection_stats", lambda: {"heuristic_used": True, "rate_limited": True})
    tx = oi.transcript_from_words(_words(REAL_CONFLICT_TRANSCRIPT, 0.0))
    focus = {"video_id": "v1", "start": 95.0, "end": 155.0, "moment_start": 100.0, "moment_end": 145.0, "score": 88.0}
    hi_m = SimpleNamespace(
        editorial_score=91.0, start_s=0.0, end_s=45.0, duration_s=45.0,
        word_start_id=0, word_end_id=len(tx.words) - 1, verbatim_transcript=REAL_CONFLICT_TRANSCRIPT,
    )
    kept, unavail = _old_interview_moments([hi_m], tx, focus, "job2")
    assert kept == []
    assert unavail is True


def test_old_interview_moments_uses_exact_final_ai_score_and_rejects_cuban(monkeypatch):
    from clipengine import moments as mom_mod
    from clipengine.telegram_flow import _old_interview_moments

    monkeypatch.setattr(mom_mod, "get_last_detection_stats", lambda: {"heuristic_used": False, "rate_limited": False})
    tx_cuban = oi.transcript_from_words(_words(CUBAN_LIFE_LESSON_TRANSCRIPT, 0.0))
    focus = {"video_id": "v2", "start": 0.0, "end": 55.0, "moment_start": 0.0, "moment_end": 49.0, "score": 85.0}
    cuban_m = SimpleNamespace(
        editorial_score=84.0, start_s=0.0, end_s=49.0, duration_s=49.0,
        word_start_id=0, word_end_id=len(tx_cuban.words) - 1, verbatim_transcript=CUBAN_LIFE_LESSON_TRANSCRIPT,
    )
    kept, unavail = _old_interview_moments([cuban_m], tx_cuban, focus, "job3")
    assert kept == []
    assert not unavail

    # When exact final words rescore below 80 in verifier, reject even if initial detect_moments was 85.
    tx_real = oi.transcript_from_words(_words(REAL_CONFLICT_TRANSCRIPT, 0.0))
    real_m = SimpleNamespace(
        editorial_score=85.0, start_s=0.0, end_s=45.0, duration_s=45.0,
        word_start_id=0, word_end_id=len(tx_real.words) - 1, verbatim_transcript=REAL_CONFLICT_TRANSCRIPT,
    )
    kept2, unavail2 = _old_interview_moments(
        [real_m], tx_real, focus, "job4",
        verify_fn=lambda txt, **kw: oi.StoryCheckResult(True, True, 74.5, "Portnoy", "fired", "lost $4M"),
    )
    assert kept2 == []
    assert not unavail2


def test_finder_rate_limit_does_not_mark_moment_used_and_store_unmark(tmp_path):
    db = tmp_path / "rl.sqlite"

    def raise_rl(*args, **kwargs):
        raise oi.AIRateLimitError("429 rate limited")

    res = oi.find_old_interview(
        db, "Dave Portnoy",
        search_fn=lambda q, n: [{"id": "oldvid00009", "title": "Dave Portnoy interview", "channel": "Bussin", "duration": 3000}],
        metadata_fn=lambda v: _meta(v),
        captions_fn=lambda m: _long_transcript(),
        detect_fn=lambda tx, **k: [_moment(88.0, 5.0, 50.0, REAL_CONFLICT_TRANSCRIPT)],
        verify_fn=raise_rl,
        today=TODAY, bar=80,
    )
    assert not res.found
    assert "AI limit" in res.message
    st = oi.OldInterviewStore(db)
    assert not st.seen_video("oldvid00009")

    # Also verify unmark_moment removes a marked moment when clip-job AI rate-limits.
    st.mark("oldvid00009", "moment", 100.0, 145.0, score=85.0)
    assert st.seen_moment("oldvid00009", 100.0, 145.0)
    removed = st.unmark_moment("oldvid00009", 100.0, 145.0)
    assert removed == 1
    assert not st.seen_moment("oldvid00009", 100.0, 145.0)


def test_process_clip_job_rate_limit_unmarks_moment_and_offers_no_sendtop(tmp_path, monkeypatch):
    from clipengine import moments as mom_mod
    from clipengine import telegram_flow as tf_mod

    db = tmp_path / "e2e_rl.sqlite"
    st = oi.OldInterviewStore(db)
    st.mark("oldvid00077", "moment", 100.0, 145.0, person="Dave Portnoy", score=86.0)
    assert st.seen_moment("oldvid00077", 100.0, 145.0)

    sent = []

    class CaptureTG:
        def send_message(self, chat_id, text, reply_markup=None, reply_to_message_id=None):
            sent.append((text, reply_markup))
            return {"message_id": len(sent)}

    ctrl = ClipEngineTelegramController(CaptureTG(), db_path=db, max_workers=1)
    try:
        fake_src = tmp_path / "source.mp4"
        fake_src.write_bytes(b"fake")
        fake_info = SimpleNamespace(
            source_path=str(fake_src), title="Old Interview", channel="Bussin",
            channel_handle="@bussin", to_dict=lambda: {"title": "Old Interview"},
        )
        tx = oi.transcript_from_words(_words(REAL_CONFLICT_TRANSCRIPT, 0.0))
        hi_m = SimpleNamespace(
            editorial_score=90.0, start_s=0.0, end_s=45.0, duration_s=45.0,
            word_start_id=0, word_end_id=len(tx.words) - 1, verbatim_transcript=REAL_CONFLICT_TRANSCRIPT,
        )
        monkeypatch.setattr(tf_mod, "ingest_source", lambda *a, **k: fake_info)
        monkeypatch.setattr(tf_mod, "_cut_old_interview_section", lambda *a, **k: fake_src)
        monkeypatch.setattr(tf_mod, "transcribe_media", lambda *a, **k: tx)
        monkeypatch.setattr(tf_mod, "detect_moments", lambda *a, **k: [hi_m])
        monkeypatch.setattr(mom_mod, "get_last_detection_stats", lambda: {"heuristic_used": True, "rate_limited": True})

        job = SimpleNamespace(
            job_id="j_rl_1", chat_id=42, source="https://www.youtube.com/watch?v=oldvid00077",
            source_type="youtube", workdir=str(tmp_path / "w"),
            payload={"old_interview": {"video_id": "oldvid00077", "start": 95.0, "end": 150.0, "moment_start": 100.0, "moment_end": 145.0, "score": 86.0, "person": "Dave Portnoy"}},
        )
        res = ctrl._process_clip_job(job)
        assert res["moments"] == []
        assert res.get("rate_limited") is True
        assert not st.seen_moment("oldvid00077", 100.0, 145.0), "Moment must be unmarked on AI rate limit"
        assert sent and "AI limit" in sent[-1][0]
        assert sent[-1][1] is None, "Must not offer Send top clip anyway button on AI rate limit"
    finally:
        ctrl.shutdown(wait=False)
