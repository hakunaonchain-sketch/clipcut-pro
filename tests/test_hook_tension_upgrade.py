"""Tests for the tension-first X hook upgrade: banned flat/summary/press-release patterns,
QC rejection + retry, improved deterministic fallback hooks, verbatim preservation and
clip opening / under-60s trimming."""
from __future__ import annotations

import unittest

from clipengine.caption_x_premium import (
    FLAT_SUMMARY_HOOK_PATTERNS,
    evaluate_caption_quality,
    generate_premium_x_caption,
    regenerate_premium_x_hook,
    segment_original_transcript,
    verify_exact_transcript_preservation,
)
from clipengine.moments import (
    CLIP_MAX_MOMENT_S,
    Moment,
    tighten_moment_opening,
)
from clipengine.transcribe import Segment, TranscriptResult, WordToken

# Real @pengs_love posts from this week (spoken quotes as posted).
REMY_TX = (
    "As far as I understand it, they\u2019re providing the answers, they\u2019re solving problems, but they\u2019re not providing the proofs. "
    "They\u2019re not able to explain or demonstrate how they arrived at the answer. So they\u2019re solving these problems without the proof. "
    "And, you know, basically since the Enlightenment, truth or knowledge was synonymous with understanding. "
    "The basic idea being you can\u2019t demonstrate something, or if something can\u2019t be demonstrated to you, you can\u2019t know it to be true. "
    "Whereas with AI, we\u2019re getting an intelligence that is so much more powerful than human intelligence that it provides what, "
    "for all intents and purposes, is the correct answer, but it can\u2019t tell us why. We can\u2019t figure out why. "
    "And it\u2019s not hard to figure out the problems that that could cause."
)
ALTMAN_TX = (
    "I am a natural-born tech accelerationist, so this is not an easy position for me to take. "
    "Wanting it to go as fast as possible, or wanting some cap and not wanting to go beyond it, that is a regretful conclusion for me. "
    "But I much more care about people thriving, continuing to meet and control the future. "
    "My confidence interval on us pushing the button on full RSI and nothing going wrong for people is not super high. "
    "And so I think we are going to need common limits about how fast, how far, and how that is allowed to go."
)
MCCUSKER_RESENT_TX = (
    "There's no greater resentment than the resentment a child has where a parent dictated their whole life and told them what to do. "
    "You don't want that. A lot of that is security because I've heard that happening to people where the parents grew up with not a lot of money, "
    "and they're like, you need to do something. You need to do this. You're not studying f*cking birds. "
    "You know how that band turns out to be Blink-182 or something? Yeah, I hate you forever."
)
MCCUSKER_LINKEDIN_TX = (
    "When I was in college, I did internships, I worked in offices. I remember when LinkedIn came out, a lot of people I knew were like, "
    "I gotta start building my LinkedIn profile. And I just put up a picture of myself with no shirt on LinkedIn. "
    "It just spiked my professional office career. I remember I was trying to endorse like pussy eating skills. You can endorse skills. "
    "I was like, pussy eating. I didn't realize I just completely tanked. It was right there."
)

WEAK_HOOKS = [
    ("Remy Stern, editor-in-chief of Colossus, explains the strange problem with AI solving mathematical problems "
     "without being able to prove how it arrived at the answers.", REMY_TX, "Remy Stern"),
    ("Sam Altman says accepting limits on AI development is a regretful conclusion for a natural-born tech accelerationist.",
     ALTMAN_TX, "Sam Altman"),
    ("Matt McCusker agrees there's no greater resentment than a child whose parents dictated their entire life.",
     MCCUSKER_RESENT_TX, "Matt McCusker"),
]

REAL_CLIPS = [
    ("remy", REMY_TX, "Remy Stern", "AI solving mathematical problems without being able to prove how it arrived at the answers"),
    ("altman", ALTMAN_TX, "Sam Altman", "accepting limits on AI development is a regretful conclusion for a natural-born tech accelerationist"),
    ("resent", MCCUSKER_RESENT_TX, "Matt McCusker", "no greater resentment than a child whose parents dictated their entire life"),
    ("linkedin", MCCUSKER_LINKEDIN_TX, "Matt McCusker", "he completely ruined his professional career on LinkedIn before it even started"),
]

WINNING_HOOKS = [
    ("Matt McCusker says he completely ruined his professional career on Linkedin before it even started.",
     MCCUSKER_LINKEDIN_TX, "Matt McCusker"),
]


def _moment(tx: str, speaker: str, why: str = "") -> Moment:
    return Moment(
        start_ts="00:01:00", end_ts="00:01:40", start_s=60.0, end_s=100.0, duration_s=40.0,
        verbatim_transcript=tx, speaker=speaker, opening_sentence=tx.split(".")[0], why_interesting=why,
        standalone_score=9.0, hook_score=9.0, shareability_score=9.0, overall_ranking=1,
        composite_score=9.0, editorial_score=88.0,
    )


def _is_flat(hook: str) -> bool:
    return any(p.search(hook) for p, _ in FLAT_SUMMARY_HOOK_PATTERNS)


class TestBannedFlatSummaryPatterns(unittest.TestCase):
    def test_real_views_jail_hooks_fail_tension_qc(self):
        for hook, tx, speaker in WEAK_HOOKS:
            segs = segment_original_transcript(tx)
            qc = evaluate_caption_quality(hook, segs, tx, speaker=speaker)
            self.assertFalse(qc.passed, f"weak hook must fail QC: {hook!r}")
            self.assertFalse(qc.checks["tension_first"], f"tension_first must fail: {hook!r}")

    def test_each_banned_summary_pattern_fails_qc(self):
        tx = ALTMAN_TX
        segs = segment_original_transcript(tx)
        bad = [
            "Sam Altman explains why accepting limits on AI development matters for people.",
            "Sam Altman explains the problem with pushing the button on full RSI too fast.",
            "Sam Altman discusses common limits on how fast AI development is allowed to go.",
            "Sam Altman talks about common limits on how fast AI is allowed to go.",
            "Sam Altman shares his thoughts on common limits for AI development speed.",
            "Sam Altman reflects on common limits for how far AI development is allowed to go.",
            "Sam Altman agreed that we are going to need common limits on AI development.",
            "Sam Altman, CEO of OpenAI, says we are going to need common limits on AI.",
            "Sam Altman breaks down why we are going to need common limits on AI development.",
            "Sam Altman highlights the need for common limits on how fast AI is allowed to go.",
        ]
        for hook in bad:
            qc = evaluate_caption_quality(hook, segs, tx, speaker="Sam Altman")
            self.assertFalse(qc.checks["tension_first"], f"should reject flat pattern: {hook!r}")
            self.assertFalse(qc.passed, hook)

    def test_winning_tension_hooks_still_pass(self):
        for hook, tx, speaker in WINNING_HOOKS:
            qc = evaluate_caption_quality(hook, segment_original_transcript(tx), tx, speaker=speaker)
            self.assertTrue(qc.checks["tension_first"], qc.issues)

    def test_overlong_hook_fails_tension(self):
        hook = (
            "Sam Altman says we are going to need common limits about how fast, how far, and how AI development is "
            "allowed to go because his confidence in pushing the button on full RSI and nothing going wrong for people is not super high."
        )
        qc = evaluate_caption_quality(hook, segment_original_transcript(ALTMAN_TX), ALTMAN_TX, speaker="Sam Altman")
        self.assertFalse(qc.checks["tension_first"])


class TestQCRetryLoop(unittest.TestCase):
    def test_llm_flat_hooks_are_rejected_and_retried_with_feedback(self):
        m = _moment(ALTMAN_TX, "Sam Altman", "accepting limits on AI development")
        calls = []

        def fake_llm(sys_p: str, usr_p: str) -> dict:
            calls.append(sys_p)
            if len(calls) == 1:
                return {"hook": WEAK_HOOKS[1][0], "pattern": "speaker_says"}
            if len(calls) == 2:
                self.assertIn("PREVIOUS HOOK REJECTED BY QUALITY CONTROL", sys_p)
                self.assertIn("Flat/passive", sys_p)
                return {"hook": "Sam Altman discusses the need for common limits on AI development.", "pattern": "speaker_says"}
            return {
                "hook": "Sam Altman admits he wants AI to go as fast as possible, but says he needs to cap it to keep people in control.",
                "pattern": "speaker_says",
            }

        res = generate_premium_x_caption(m, llm_fn=fake_llm, max_retries=3)
        self.assertEqual(len(calls), 3)
        self.assertEqual(res.engine, "llm")
        self.assertTrue(res.qc.passed, res.qc.issues)
        self.assertFalse(_is_flat(res.hook))
        ok, err = verify_exact_transcript_preservation(ALTMAN_TX, res.original_captions)
        self.assertTrue(ok, err)

    def test_prompt_bans_flat_summary_framing(self):
        m = _moment(REMY_TX, "Remy Stern")
        seen = []

        def fake_llm(sys_p: str, usr_p: str) -> dict:
            seen.append(sys_p)
            return {"hook": "x", "pattern": "speaker_says"}

        generate_premium_x_caption(m, llm_fn=fake_llm, max_retries=1)
        self.assertIn("TENSION-FIRST X HOOK MECHANICS", seen[0])
        self.assertIn("regretful conclusion", seen[0])
        self.assertIn("editor-in-chief", seen[0])

    def test_all_flat_llm_attempts_fall_back_to_non_flat_deterministic_hook(self):
        for key, tx, speaker, why in REAL_CLIPS:
            m = _moment(tx, speaker, why)

            def flat_llm(sys_p: str, usr_p: str, sp=speaker) -> dict:
                return {"hook": f"{sp} explains why this strange problem matters for everyone involved.", "pattern": "speaker_says"}

            res = generate_premium_x_caption(m, llm_fn=flat_llm, max_retries=2)
            self.assertEqual(res.engine, "deterministic", key)
            self.assertFalse(_is_flat(res.hook), res.hook)
            self.assertNotIn("explains", res.hook.lower())
            ok, err = verify_exact_transcript_preservation(tx, res.original_captions)
            self.assertTrue(ok, err)


class TestDeterministicFallbackHooks(unittest.TestCase):
    def test_fallback_hooks_on_real_week_clips_are_sharp_and_pass_qc(self):
        for key, tx, speaker, why in REAL_CLIPS:
            m = _moment(tx, speaker, why)
            res = generate_premium_x_caption(m, use_llm=False)
            self.assertTrue(res.qc.passed, f"{key}: {res.hook!r} {res.qc.issues}")
            self.assertTrue(res.qc.checks["tension_first"], res.hook)
            self.assertFalse(_is_flat(res.hook), res.hook)
            self.assertNotIn("agrees", res.hook.lower())
            self.assertLessEqual(len(res.hook.split()), 30, res.hook)
            self.assertIn(speaker, res.hook)
            ok, err = verify_exact_transcript_preservation(tx, res.original_captions)
            self.assertTrue(ok, err)

    def test_fallback_regeneration_changes_hook_and_keeps_transcript(self):
        for key, tx, speaker, why in REAL_CLIPS:
            m = _moment(tx, speaker, why)
            first = generate_premium_x_caption(m, use_llm=False)
            second = regenerate_premium_x_hook(first.to_dict(), m, use_llm=False)
            self.assertNotEqual(first.hook, second.hook, key)
            self.assertTrue(second.qc.passed, f"{key}: {second.hook!r} {second.qc.issues}")
            self.assertFalse(_is_flat(second.hook), second.hook)
            self.assertEqual(first.original_captions, second.original_captions)
            self.assertNotIn("myself", second.hook.lower())

    def test_fallback_never_uses_lecture_verbs_when_why_is_flat(self):
        m = _moment(REMY_TX, "Remy Stern", "Remy Stern explains the strange problem with AI proofs")
        res = generate_premium_x_caption(m, use_llm=False)
        self.assertFalse(_is_flat(res.hook), res.hook)


class TestVerbatimPreservationUnderUpgrade(unittest.TestCase):
    def test_quotes_below_hook_are_exact_spoken_words(self):
        for key, tx, speaker, why in REAL_CLIPS:
            m = _moment(tx, speaker, why)
            res = generate_premium_x_caption(m, use_llm=False)
            body = res.caption.split(res.hook, 1)[1]
            quoted = "".join(ch for ch in body if ch not in "\u201c\u201d")
            self.assertEqual(" ".join(quoted.split()), " ".join(tx.split()), key)
            self.assertTrue(res.caption.startswith("CLIP 1 \u00b7 X CAPTION"))


def _transcript(lines):
    """lines: list of (speaker, sentence). Builds word tokens at ~0.4 s per word."""
    words, segments, t, wid = [], [], 0.0, 0
    for sid, (spk, sent) in enumerate(lines):
        toks = sent.split()
        start_id = wid
        s0 = t
        for tok in toks:
            words.append(WordToken(id=wid, word=tok, start=round(t, 2), end=round(t + 0.35, 2), speaker=spk))
            wid += 1
            t += 0.4
        segments.append(Segment(id=sid, start=s0, end=t, text=sent, word_start_id=start_id, word_end_id=wid - 1, speaker=spk))
    return TranscriptResult(words=words, segments=segments, engine="test", full_text=" ".join(w.word for w in words))


def _moment_for(tr: TranscriptResult) -> Moment:
    w0, w1 = tr.words[0], tr.words[-1]
    m = _moment(tr.full_text, "Speaker 2")
    m.start_s, m.end_s = w0.start, w1.end
    m.duration_s = round(w1.end - w0.start, 3)
    m.word_start_id, m.word_end_id = w0.id, w1.id
    m.segment_start_id, m.segment_end_id = 0, len(tr.segments) - 1
    return m


class TestClipOpeningTrim(unittest.TestCase):
    def test_opens_on_bold_claim_after_filler_and_host_prompt(self):
        claim = [
            ("Speaker 2", "I just put up a picture of myself with no shirt on LinkedIn."),
            ("Speaker 2", "It just spiked my professional office career."),
            ("Speaker 2", "I remember I was trying to endorse like skills on my profile there."),
            ("Speaker 2", "I didn't realize I just completely tanked my whole career."),
            ("Speaker 2", "It was right there on the screen for everyone to see."),
            ("Speaker 2", "That was the end of my professional office career."),
        ]
        tr = _transcript([
            ("Speaker 2", "Yeah."),
            ("Speaker 2", "Right."),
            ("Speaker 1", "So let me ask you about LinkedIn."),
        ] + claim)
        out = tighten_moment_opening(_moment_for(tr), tr)
        self.assertTrue(out.verbatim_transcript.startswith("I just put up a picture"), out.verbatim_transcript)
        self.assertEqual(out.verbatim_transcript, " ".join(s for _, s in claim))
        self.assertAlmostEqual(out.start_s, tr.words[out.word_start_id].start)

    def test_long_clip_is_cut_under_60s_on_sentence_boundary(self):
        lines = [("Speaker 2", f"This is sentence number {i} and it keeps going for a while with more words here.") for i in range(30)]
        tr = _transcript(lines)
        m = _moment_for(tr)
        self.assertGreater(m.duration_s, 60)
        out = tighten_moment_opening(m, tr)
        self.assertLessEqual(out.duration_s, CLIP_MAX_MOMENT_S)
        self.assertLess(out.duration_s + 0.24, 60.0)
        self.assertTrue(out.verbatim_transcript.endswith("."), out.verbatim_transcript)
        self.assertGreaterEqual(out.duration_s, 15.0)
        self.assertIn(out.verbatim_transcript, tr.full_text)

    def test_short_clip_without_filler_is_untouched(self):
        tr = _transcript([
            ("Speaker 2", "I just put up a picture of myself with no shirt on LinkedIn."),
            ("Speaker 2", "It just spiked my professional office career."),
            ("Speaker 2", "I didn't realize I just completely tanked."),
            ("Speaker 2", "It was right there."),
            ("Speaker 2", "That was the end of my career."),
            ("Speaker 2", "Everyone saw it."),
            ("Speaker 2", "Nobody endorsed me again."),
        ])
        m = _moment_for(tr)
        before = m.verbatim_transcript
        out = tighten_moment_opening(m, tr)
        self.assertEqual(out.verbatim_transcript, before)


if __name__ == "__main__":
    unittest.main()
