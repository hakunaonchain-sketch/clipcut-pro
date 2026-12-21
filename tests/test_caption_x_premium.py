"""Comprehensive unit & integration tests for the Premium X Clip Caption Generator."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from clipengine import telegram_flow
from clipengine.caption_rules import CaptionValidationError, extract_quoted_strings
from clipengine.caption_x_premium import (
    detect_clip_category,
    evaluate_caption_quality,
    extract_speaker_name,
    format_premium_x_caption,
    generate_premium_x_caption,
    regenerate_premium_x_hook,
    segment_original_transcript,
    verify_exact_transcript_preservation,
)
from clipengine.moments import Moment
from clipengine.queue_manager import JobStatus


def _make_moment(
    tx: str,
    *,
    speaker: str = "Speaker 1",
    why: str = "",
    ranking: int = 1,
    duration_s: float = 35.0,
) -> Moment:
    return Moment(
        start_ts="00:01:00",
        end_ts="00:01:35",
        start_s=60.0,
        end_s=60.0 + duration_s,
        duration_s=duration_s,
        verbatim_transcript=tx,
        speaker=speaker,
        opening_sentence=tx.split(".")[0],
        why_interesting=why,
        standalone_score=9.0,
        hook_score=9.0,
        shareability_score=9.0,
        overall_ranking=ranking,
        composite_score=9.0,
        editorial_score=88.0,
    )


FIVE_CATEGORY_FIXTURES = [
    {
        "expected_category": "business_entrepreneurship",
        "speaker": "Alex Hormozi",
        "title": "Why Raising Prices Saved Our Agency Business Model",
        "channel": "Founders Pod",
        "why": "cutting 80 percent of low-ticket clients doubled profit margins in 90 days",
        "tx": (
            "We were doing $400,000 a month in revenue and still losing money. "
            "So we fired 80 percent of our low-ticket clients in one week. "
            "Ninety days later our profit margins doubled and nobody on the team was burning out."
        ),
    },
    {
        "expected_category": "ai_tech",
        "speaker": "Chamath Palihapitiya",
        "title": "All-In Podcast: Anthropic AI Workload Chart",
        "channel": "All-In Podcast",
        "why": "AI replicated an entire month of work by 5,300 Anthropic employees in just 3.8 hours",
        "tx": (
            "This is a chart that Anthropic published. "
            "We just put it in a different visual format. "
            "But this is crazy. "
            "The entirety of the work that Anthropic did in all of March, so 5,300 employees in 31 days, "
            "they were able to replicate in the month of October in 3.8 hours."
        ),
    },
    {
        "expected_category": "crypto_web3",
        "speaker": "Ansem",
        "title": "Solana On-Chain Liquidity and Perps Liquidations",
        "channel": "Crypto Market Live",
        "why": "over-leveraged perpetuals traders get wiped out before Bitcoin even moves 5 percent",
        "tx": (
            "Every time retail piles into 50x Bitcoin and Solana perpetuals, the market makers see the exact liquidation cluster on-chain. "
            "They don't even need to move spot price more than 5 percent to wipe out $300 million in leveraged longs. "
            "Spot holders sleep fine while perp traders donate their whole stack."
        ),
    },
    {
        "expected_category": "finance_investing",
        "speaker": "Mark Minervini",
        "title": "Portfolio Review: Holding Trades 7+ Days",
        "channel": "Trading Desk",
        "why": "holding winning trades for seven or more days produced $1.1 million while shorter trades lost money",
        "tx": (
            "I pulled my entire trading portfolio audit from last year. "
            "Every trade I held for seven or more days made me $1.1 million in net profit. "
            "Every single trade I closed in under three days? Nothing but losses."
        ),
    },
    {
        "expected_category": "sports_entertainment",
        "speaker": "Jeff Teague",
        "title": "Jeff Teague on the $300 Louis Vuitton Belt",
        "channel": "Club Shay Shay",
        "why": "one $300 Louis Vuitton belt conversation with an NBA teammate changed how he viewed money",
        "tx": (
            "Really? Because I can tell you the moment. "
            "It was a $300 Louis Vuitton belt in the locker room. "
            "He probably don't remember but I remember it played a significant role in my life. "
            "My teammate looked at me and asked why I was spending rookie money like a veteran."
        ),
    },
]


class TestFiveCategoryContextAndFormat(unittest.TestCase):
    def test_all_five_categories_detect_format_and_preserve_verbatim(self):
        patterns_seen = set()
        for clip_num, fx in enumerate(FIVE_CATEGORY_FIXTURES, start=1):
            m = _make_moment(fx["tx"], speaker=fx["speaker"], why=fx["why"], ranking=clip_num)
            cat = detect_clip_category(fx["tx"], title=fx["title"], channel=fx["channel"], speaker=fx["speaker"])
            self.assertEqual(cat.category, fx["expected_category"], f"Wrong category for {fx['speaker']}: {cat}")

            res = generate_premium_x_caption(
                m,
                clip_number=clip_num,
                source_title=fx["title"],
                source_channel=fx["channel"],
                use_llm=False,
            )
            self.assertEqual(res.category, fx["expected_category"])
            self.assertTrue(res.qc.passed, f"QC failed for {fx['expected_category']}: {res.qc.issues}")
            self.assertGreaterEqual(res.qc.score, 75)

            # Exact output format check
            expected_header = f"CLIP {clip_num} \u00b7 X CAPTION"
            self.assertTrue(res.caption.startswith(expected_header + "\n\n"), res.caption)
            self.assertNotIn("#", res.caption)
            self.assertNotIn("Context:", res.caption)
            self.assertNotIn("Host:", res.caption)
            self.assertNotIn("Guest:", res.caption)

            # Exact programmatic verbatim preservation check
            ok, err = verify_exact_transcript_preservation(fx["tx"], res.original_captions)
            self.assertTrue(ok, err)
            quotes_in_output = extract_quoted_strings(res.caption)
            ok2, err2 = verify_exact_transcript_preservation(fx["tx"], quotes_in_output)
            self.assertTrue(ok2, err2)

            # Visual chart cue triggers Pattern B on AI chart clip
            if fx["expected_category"] == "ai_tech":
                self.assertEqual(res.hook_pattern, "speaker_shows_chart")
                self.assertIn("shows a chart", res.hook.lower())

            patterns_seen.add(res.hook_pattern)

        # Must NOT use the same headline formula for every category
        self.assertGreaterEqual(len(patterns_seen), 3, f"Patterns too uniform: {patterns_seen}")


class TestStrictTranscriptPreservation(unittest.TestCase):
    def test_grammar_quirks_and_exact_word_sequence_never_altered(self):
        tx = (
            "He probably don't remember it, man. "
            "We was broke for three years straight. "
            "Then boom, $1.1 million hit the account."
        )
        segs = segment_original_transcript(tx)
        self.assertEqual(len(segs), 3)
        self.assertIn("He probably don't remember it, man.", segs[0])
        self.assertIn("We was broke for three years straight.", segs[1])
        self.assertIn("$1.1 million", segs[2])
        ok, err = verify_exact_transcript_preservation(tx, segs)
        self.assertTrue(ok, err)

    def test_unpunctuated_long_transcript_preserves_every_word(self):
        tx = (
            "every single time I tried to scalp five minute charts I gave back all my gains "
            "and the moment I switched to holding swing positions for seven days or longer "
            "my entire equity curve flipped straight up and I made over a million dollars"
        )
        segs = segment_original_transcript(tx)
        self.assertGreaterEqual(len(segs), 2)
        ok, err = verify_exact_transcript_preservation(tx, segs)
        self.assertTrue(ok, err)

    def test_verifier_detects_any_rewrite_addition_or_deletion(self):
        tx = "He probably don't remember but I remember it clearly."
        self.assertFalse(verify_exact_transcript_preservation(tx, ["He probably doesn't remember but I remember it clearly."])[0])
        self.assertFalse(verify_exact_transcript_preservation(tx, ["He probably don't remember but I remember."])[0])
        self.assertFalse(verify_exact_transcript_preservation(tx, ["He probably don't remember but I remember it very clearly."])[0])

    def test_explicit_segments_preserved_in_original_sequence(self):
        orig_segs = [
            "This is a chart that Anthropic published.",
            "We just put it in a different visual format.",
            "But this is crazy.",
            "The entirety of the work that Anthropic did in all of March, so 5,300 employees in 31 days, they were able to replicate in the month of October in 3.8 hours.",
        ]
        tx = " ".join(orig_segs)
        out = segment_original_transcript(tx, segments=orig_segs)
        self.assertEqual(out, orig_segs)

    def test_empty_transcript_raises(self):
        m = _make_moment("   ")
        with self.assertRaises(CaptionValidationError):
            generate_premium_x_caption(m, use_llm=False)


class TestQualityControlAndAutoRetry(unittest.TestCase):
    TX = (
        "This is a chart that Anthropic published. "
        "We just put it in a different visual format. "
        "But this is crazy. "
        "The entirety of the work that Anthropic did in all of March, so 5,300 employees in 31 days, "
        "they were able to replicate in the month of October in 3.8 hours."
    )

    def test_qc_rejects_weak_generic_lowercase_handle_hallucinated_and_echo_hooks(self):
        segs = segment_original_transcript(self.TX)
        bad_hooks = [
            "This changes everything! You won't believe this AI breakthrough!",
            "The future is here for Anthropic #AI",
            "chamath palihapitiya shows a chart about Anthropic work.",
            "@chamath shows a chart about Anthropic 5,300 employees.",
            "Chamath Palihapitiya says 99,000 Anthropic employees were replaced in 2 minutes.",
            "This is a chart that Anthropic published.",
        ]
        for bad in bad_hooks:
            qc = evaluate_caption_quality(bad, segs, self.TX, speaker="Chamath Palihapitiya")
            self.assertFalse(qc.passed, f"Expected QC to reject hook: {bad!r}")
            self.assertTrue(qc.issues)

    def test_llm_auto_retries_with_feedback_until_strong_hook_passes(self):
        m = _make_moment(self.TX, speaker="Chamath Palihapitiya", why="Anthropic AI workload chart")
        calls = []

        def fake_llm(sys_p: str, usr_p: str) -> dict:
            calls.append((sys_p, usr_p))
            if len(calls) == 1:
                return {"hook": "This changes everything! You won't believe this!", "pattern": "strong_revelation"}
            if len(calls) == 2:
                # Confirm QC feedback from attempt 1 was passed into attempt 2
                self.assertIn("PREVIOUS HOOK REJECTED BY QUALITY CONTROL", sys_p)
                return {"hook": "chamath says anthropic did 999,000 hours of work.", "pattern": "speaker_says"}
            return {
                "hook": "Chamath Palihapitiya shows a chart revealing how AI replicated an entire month of work by 5,300 Anthropic employees in just 3.8 hours.",
                "pattern": "speaker_shows_chart",
                "angle": "Specific chart contrast between 31 days and 3.8 hours",
            }

        res = generate_premium_x_caption(m, clip_number=1, llm_fn=fake_llm, max_retries=3)
        self.assertEqual(len(calls), 3)
        self.assertEqual(res.attempts, 3)
        self.assertEqual(res.engine, "llm")
        self.assertTrue(res.qc.passed)
        self.assertEqual(
            res.hook,
            "Chamath Palihapitiya shows a chart revealing how AI replicated an entire month of work by 5,300 Anthropic employees in just 3.8 hours.",
        )
        # Transcript must remain 100% untouched even when LLM runs
        ok, err = verify_exact_transcript_preservation(self.TX, res.original_captions)
        self.assertTrue(ok, err)

    def test_llm_falls_back_to_deterministic_when_all_retries_fail_qc(self):
        m = _make_moment(self.TX, speaker="Chamath Palihapitiya", why="AI replicated a month of work by 5,300 Anthropic employees in 3.8 hours")

        def always_bad_llm(sys_p: str, usr_p: str) -> dict:
            return {"hook": "Mind-blowing! Watch this right now #AI", "pattern": "strong_revelation"}

        res = generate_premium_x_caption(m, llm_fn=always_bad_llm, max_retries=2)
        self.assertEqual(res.engine, "deterministic")
        self.assertTrue(res.qc.passed, res.qc.issues)
        self.assertNotIn("Mind-blowing", res.hook)


class TestHookRegenerationAndTelegramIntegration(unittest.TestCase):
    def test_regenerate_hook_changes_hook_and_keeps_transcript_identical(self):
        fx = FIVE_CATEGORY_FIXTURES[3]  # Finance & investing
        m = _make_moment(fx["tx"], speaker=fx["speaker"], why=fx["why"])
        first = generate_premium_x_caption(m, clip_number=1, source_title=fx["title"], use_llm=False)
        second = regenerate_premium_x_hook(first.to_dict(), m, source_title=fx["title"], use_llm=False)

        self.assertNotEqual(first.hook, second.hook)
        self.assertEqual(first.original_captions, second.original_captions)
        self.assertIn(first.hook, second.previous_hooks)
        self.assertIn(second.hook, second.previous_hooks)
        ok, err = verify_exact_transcript_preservation(fx["tx"], second.original_captions)
        self.assertTrue(ok, err)

    def test_telegram_regenerate_hook_callback_and_command(self):
        class FakeTg:
            def __init__(self):
                self.messages = []
                self.answered = []

            def send_message(self, chat_id, text, reply_markup=None):
                self.messages.append((chat_id, text, reply_markup))

            def answer_callback_query(self, cb_id, text=""):
                self.answered.append(cb_id)

        fx = FIVE_CATEGORY_FIXTURES[1]  # AI & tech chart clip
        m = _make_moment(fx["tx"], speaker=fx["speaker"], why=fx["why"])
        prem = generate_premium_x_caption(m, clip_number=1, source_title=fx["title"], source_channel=fx["channel"], use_llm=False)

        with tempfile.TemporaryDirectory() as tmp:
            ftg = FakeTg()
            with mock.patch.object(telegram_flow.ClipJobQueue, "start_workers", lambda *a, **k: None):
                ctrl = telegram_flow.ClipEngineTelegramController(ftg, db_path=Path(tmp) / "db.sqlite")
            try:
                job = ctrl.queue.enqueue(202, "https://youtu.be/testchart999", source_type="youtube")
                ctrl.queue.update_job(
                    job.job_id,
                    status=JobStatus.AWAITING_PREVIEW,
                    result={
                        "media": {"title": fx["title"], "channel": fx["channel"], "channel_handle": "", "duration": 90.0},
                        "words": [],
                        "moments": [{
                            "moment": m.to_dict(),
                            "active_style": "premium_x",
                            "captions": {"premium_x": prem.to_caption_entry()},
                            "premium_x": prem.to_dict(),
                            "transcript_segments": list(prem.original_captions),
                            "custom_cues": None,
                            "subtitles_enabled": False,
                        }],
                    },
                )

                # Keyboard includes Premium X + Regenerate hook AND preserves existing buttons
                kb = telegram_flow.build_moment_keyboard(job.job_id, 0, active_style="premium_x")
                btn_texts = [b["text"] for row in kb["inline_keyboard"] for b in row]
                self.assertIn("* Premium X", btn_texts)
                self.assertIn("\U0001f504 Regenerate hook", btn_texts)
                self.assertIn("Best X", btn_texts)
                self.assertIn("Yonan Style", btn_texts)

                # Callback: tap Premium X
                ctrl.handle_callback({
                    "id": "cb_premx",
                    "data": f"ce:premx:{job.job_id}:0",
                    "message": {"chat": {"id": 202}},
                })
                self.assertTrue(ftg.messages[-1][1].startswith("CLIP 1 \u00b7 X CAPTION\n\n"))

                # Callback: tap Regenerate hook (offline deterministic)
                with mock.patch.dict("os.environ", {"GROQ_API_KEY": "", "GEMINI_API_KEY": ""}, clear=False):
                    ctrl.handle_callback({
                        "id": "cb_reghook",
                        "data": f"ce:reghook:{job.job_id}:0",
                        "message": {"chat": {"id": 202}},
                    })
                regen_msg = ftg.messages[-1][1]
                self.assertTrue(regen_msg.startswith("CLIP 1 \u00b7 X CAPTION\n\n"))
                updated_job = ctrl.queue.get_job(job.job_id)
                new_prem = updated_job.result["moments"][0]["premium_x"]
                self.assertNotEqual(new_prem["hook"], prem.hook)
                self.assertEqual(new_prem["original_captions"], prem.original_captions)
                self.assertGreaterEqual(len(new_prem["previous_hooks"]), 2)

                # Command: /reghook works for owner and rejects other chat
                ctrl.handle_message({"chat": {"id": 999}, "text": f"/reghook {job.job_id} 0"})
                self.assertIn("not found", ftg.messages[-1][1])
            finally:
                ctrl.shutdown(wait=False)


if __name__ == "__main__":
    unittest.main()
