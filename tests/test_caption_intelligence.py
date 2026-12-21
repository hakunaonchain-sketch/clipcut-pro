"""Comprehensive unit tests for Parts 4, 5, and 6: X Caption Intelligence Engine."""
from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from clipengine import telegram_flow
from clipengine.caption_intelligence import (
    CaptionPack,
    HookPatternTracker,
    build_verified_attribution,
    captions_too_similar,
    classify_hook_pattern,
    detect_niche,
    build_pengs_self_reply,
    format_caption_pack_message,
    format_pengs_x_caption,
    generate_caption_pack,
    hook_repeats_transcript,
    strip_unverified_handles,
    validate_intelligence_caption,
)
from clipengine.caption_rules import extract_quoted_strings, normalize_for_verbatim_match
from clipengine.moments import Moment
from clipengine.queue_manager import JobStatus


def _make_moment(
    tx: str,
    speaker: str = "Naval Ravikant",
    why: str = "most people confuse activity with leverage",
    duration_s: float = 34.0,
    rank: int = 1,
) -> Moment:
    return Moment(
        start_ts="00:00:00.000",
        end_ts=f"00:00:{int(duration_s):02d}.000",
        start_s=0.0,
        end_s=duration_s,
        duration_s=duration_s,
        verbatim_transcript=tx,
        speaker=speaker,
        opening_sentence=tx.split(". ")[0] + ".",
        why_interesting=why,
        standalone_score=9.0,
        hook_score=8.8,
        shareability_score=9.1,
        overall_ranking=rank,
        composite_score=9.0,
        editorial_score=88.0,
    )


class TestPart5NicheDetection(unittest.TestCase):
    def test_detects_crypto_web3(self):
        det = detect_niche(
            "Bitcoin liquidity dried up on perpetuals right after the altcoin liquidation cascade on Solana.",
            title="Crypto Market Structure",
            channel="Onchain Capital",
        )
        self.assertEqual(det.niche, "crypto_web3")
        self.assertEqual(det.label, "Crypto / Web3")
        self.assertIn("token economics", det.focus_points)

    def test_detects_ai_tech(self):
        det = detect_niche(
            "Foundation models and autonomous AI agents are collapsing software engineering costs faster than Nvidia can ship GPUs.",
            title="The Future of LLMs",
            channel="Tech Briefing",
        )
        self.assertEqual(det.niche, "ai_tech")
        self.assertEqual(det.label, "AI / Technology")
        self.assertIn("AI capabilities", det.focus_points)

    def test_detects_business_entrepreneurship(self):
        det = detect_niche(
            "Most bootstrapped founders fail because their customer acquisition cost destroys their profit margins before they find product market fit.",
            title="Startup Lessons",
            channel="Founders Show",
        )
        self.assertEqual(det.niche, "business_entrepreneurship")
        self.assertEqual(det.label, "Business / Entrepreneurship")
        self.assertIn("business models", det.focus_points)

    def test_detects_finance(self):
        det = detect_niche(
            "When the Federal Reserve holds interest rates higher during inflation, bond yields reprice the entire stock market portfolio.",
            title="Macro & Investing",
            channel="Market Desk",
        )
        self.assertEqual(det.niche, "finance")
        self.assertEqual(det.label, "Finance")
        self.assertIn("investing principles", det.focus_points)

    def test_detects_podcasts_interviews(self):
        det = detect_niche(
            "I never told anyone about that argument during my childhood, and it changed how I handled marriage and every relationship after.",
            title="Candid Conversation",
            channel="Late Night Interview",
        )
        self.assertEqual(det.niche, "podcasts_interviews")
        self.assertEqual(det.label, "Podcasts / Interviews")
        self.assertIn("personal stories", det.focus_points)


class TestPart4AttributionAndPrinciples(unittest.TestCase):
    def test_verified_attribution_never_invents_handles(self):
        # Plain names without handles must produce empty attribution
        self.assertEqual(
            build_verified_attribution(speaker="Naval Ravikant", source_handle="", speaker_handle=""),
            "",
        )
        # Verified handles formatted cleanly
        self.assertEqual(
            build_verified_attribution(speaker_handle="@naval", podcast_handle="allinpod"),
            "ft. @naval @allinpod",
        )
        # Deduplicates identical handles case-insensitively
        self.assertEqual(
            build_verified_attribution(speaker="@DumbMoneyHunter", source_handle="@dumbmoneyhunter"),
            "ft. @DumbMoneyHunter",
        )

    def test_strip_unverified_handles_removes_hallucinated_ft_line(self):
        raw = "Naval explains why leverage beats hours.\n\n“Code and media are permissionless leverage.”\n\nft. @FakeHandle @InventedPod"
        cleaned = strip_unverified_handles(raw, verified_handles=[])
        self.assertNotIn("ft.", cleaned)
        self.assertNotIn("@FakeHandle", cleaned)

        kept = strip_unverified_handles(
            "Hook\n\n“Quote.”\n\nft. @naval @InventedPod",
            verified_handles=["@naval"],
        )
        self.assertIn("ft. @naval", kept)
        self.assertNotIn("@InventedPod", kept)

    def test_validator_catches_editorial_violations(self):
        tx = "Most traders lose money because they fight the trend instead of managing risk."
        bad_generic = "Alex talks about risk management.\n\n“Most traders lose money because they fight the trend instead of managing risk.”"
        self.assertTrue(validate_intelligence_caption(bad_generic, tx))

        bad_marketing = "Alex says this game-changing secret sauce works.\n\n“Most traders lose money because they fight the trend instead of managing risk.”"
        self.assertTrue(validate_intelligence_caption(bad_marketing, tx))

        bad_bait = "Alex explains why traders blow up. Watch till the end.\n\n“Most traders lose money because they fight the trend instead of managing risk.”"
        self.assertTrue(validate_intelligence_caption(bad_bait, tx))

        bad_hashtags = "Alex explains why traders blow up. #trading\n\n“Most traders lose money because they fight the trend instead of managing risk.”"
        self.assertTrue(validate_intelligence_caption(bad_hashtags, tx))

        bad_invented_quote = "Alex explains why traders blow up.\n\n“Traders always lose everything in five minutes.”"
        self.assertTrue(validate_intelligence_caption(bad_invented_quote, tx))

        good = "Alex explains why fighting the tape destroys accounts.\n\n“Most traders lose money because they fight the trend instead of managing risk.”"
        self.assertEqual(validate_intelligence_caption(good, tx, verified_handles=[]), [])

    def test_hook_pattern_rotation_avoids_consecutive_repetition(self):
        tx = (
            "Most founders chase revenue too early without checking profit margins. "
            "If your business model loses money on every customer acquisition, scaling only accelerates bankruptcy."
        )
        used = []
        patterns = []
        for i in range(4):
            m = _make_moment(tx, speaker=f"Founder {i + 1}", why="scaling unprofitable revenue accelerates failure", rank=i + 1)
            pack = generate_caption_pack(m, used_hook_patterns=used, use_llm=False)
            patterns.append(pack.hook_pattern)
            used.append(pack.hook_pattern)

        # No two consecutive clips repeat the same hook pattern
        for a, b in zip(patterns, patterns[1:]):
            self.assertNotEqual(a, b, f"Repeated consecutive hook pattern: {patterns}")
        # All 4 patterns in a 4-clip batch are distinct
        self.assertEqual(len(set(patterns)), 4, patterns)


class TestPart6MultipleCaptionGeneration(unittest.TestCase):
    def test_deterministic_pack_generates_all_6_distinct_outputs_with_recommendation(self):
        tx = (
            "The bias does not exist. What you do is you create a picture of all of the different directions "
            "that things are going and then build them into one story."
        )
        m = _make_moment(
            tx,
            speaker="@DumbMoneyHunter",
            why="market bias doesn't exist and traders should combine multiple signals into one story",
            duration_s=28.0,
        )
        pack = generate_caption_pack(
            m,
            source_title="Trading Psychology & Market Bias",
            source_channel="Market Desk",
            source_handle="@marketdesk",
            use_llm=False,
        )

        self.assertIsInstance(pack, CaptionPack)
        self.assertEqual(pack.engine, "deterministic")
        self.assertEqual(pack.niche, "finance")
        self.assertTrue(pack.best_x_caption)
        self.assertTrue(pack.alternative_x_caption)
        self.assertTrue(pack.short_x_caption)
        self.assertTrue(pack.tiktok_caption)
        self.assertTrue(pack.video_hook)
        self.assertTrue(pack.clip_title)
        self.assertIn(pack.recommended_version, ("best_x_caption", "alternative_x_caption", "short_x_caption"))
        self.assertTrue(pack.recommendation_reason)

        # Verified attribution lives in the @pengs_love self-reply, not inside the post
        self.assertEqual(pack.attribution_reply, "via-Market Desk\n\nft-@DumbMoneyHunter @marketdesk")
        self.assertNotIn("ft.", pack.best_x_caption)
        self.assertNotIn("@marketdesk", pack.best_x_caption)

        # Non-duplication between X variants
        self.assertFalse(captions_too_similar(pack.best_x_caption, pack.alternative_x_caption))
        self.assertNotEqual(pack.best_x_caption, pack.short_x_caption)
        self.assertNotEqual(pack.hook_pattern, pack.alternative_hook_pattern)

        # All quotes strictly verbatim
        norm_tx = normalize_for_verbatim_match(tx)
        for cap in (pack.best_x_caption, pack.alternative_x_caption, pack.short_x_caption):
            self.assertEqual(
                validate_intelligence_caption(
                    cap, tx, require_quotes=(cap != pack.short_x_caption),
                    verified_handles=["@DumbMoneyHunter", "@marketdesk"],
                ),
                [],
            )
            for q in extract_quoted_strings(cap):
                self.assertIn(normalize_for_verbatim_match(q), norm_tx)

    def test_unpunctuated_slur_transcript_salvages_clean_verbatim_pack(self):
        tx = (
            "that's the whole lesson the bias does not exist it's a retarded thing "
            "what you do is you create a picture of all of the different directions that things are going "
            "and then build them into one story that's the lesson any questions"
        )
        m = _make_moment(tx, speaker="@DumbMoneyHunter", why="market bias is a trap for traders", duration_s=17.0)
        pack = generate_caption_pack(m, use_llm=False)

        for cap in (pack.best_x_caption, pack.alternative_x_caption, pack.short_x_caption):
            self.assertNotIn("retarded", cap.lower())
            self.assertEqual(
                validate_intelligence_caption(
                    cap, tx, require_quotes=(cap != pack.short_x_caption),
                    verified_handles=["@DumbMoneyHunter"],
                ),
                [],
            )

    def test_llm_mocked_path_enforces_distinctness_and_strips_hallucinated_handles(self):
        tx = (
            "Bitcoin does not care about short-term headlines. "
            "Every cycle, leveraged traders get liquidated right before liquidity expands."
        )
        m = _make_moment(
            tx,
            speaker="Arthur Hayes",
            why="leveraged crypto traders get wiped out right before liquidity expands",
            duration_s=32.0,
        )

        # Mock LLM returns valid best_x with a hallucinated handle, and a near-duplicate alt_x
        def fake_llm(sys_p: str, usr_p: str) -> dict:
            self.assertIn("Crypto / Web3", sys_p)
            return {
                "best_x_caption": (
                    "Arthur Hayes explains why leverage wipes out traders right before the real move.\n\n"
                    "“Bitcoin does not care about short-term headlines.”\n\n"
                    "“Every cycle, leveraged traders get liquidated right before liquidity expands.”\n\n"
                    "ft. @FakeArthurHandle"
                ),
                # Near-duplicate of best_x -> engine must reject and synthesize distinct alternative!
                "alternative_x_caption": (
                    "Arthur Hayes explains why leverage wipes out traders before the real move.\n\n"
                    "“Bitcoin does not care about short-term headlines.”\n\n"
                    "“Every cycle, leveraged traders get liquidated right before liquidity expands.”"
                ),
                "short_x_caption": (
                    "Arthur Hayes on crypto cycles:\n\n"
                    "“Bitcoin does not care about short-term headlines.”"
                ),
                "tiktok_caption": "Why leveraged traders always get wiped before the pump. #crypto #bitcoin",
                "video_hook": "Why leverage wipes out crypto traders",
                "clip_title": "Arthur Hayes on Crypto Liquidations & Liquidity",
                "recommended_version": "best_x_caption",
                "recommendation_reason": "Pairs a sharp macro hook with both high-signal quotes.",
            }

        pack = generate_caption_pack(
            m,
            source_title="Bitcoin Cycles",
            source_channel="Crypto Pod",
            llm_fn=fake_llm,
        )
        self.assertEqual(pack.engine, "llm")
        self.assertEqual(pack.niche, "crypto_web3")
        # Hallucinated handle stripped!
        self.assertNotIn("@FakeArthurHandle", pack.best_x_caption)
        self.assertNotIn("ft.", pack.best_x_caption)
        # Near-duplicate alt_x replaced with genuinely distinct angle
        self.assertFalse(captions_too_similar(pack.best_x_caption, pack.alternative_x_caption))
        self.assertEqual(pack.video_hook, "Why leverage wipes out crypto traders")
        self.assertEqual(pack.clip_title, "Arthur Hayes on Crypto Liquidations & Liquidity")
        self.assertEqual(pack.recommended_version, "best_x_caption")


class TestTelegramCaptionPackIntegration(unittest.TestCase):
    def test_telegram_callbacks_command_and_card_rendering(self):
        class FakeTg:
            def __init__(self):
                self.messages = []
                self.answered = []

            def send_message(self, chat_id, text, reply_markup=None):
                self.messages.append((chat_id, text, reply_markup))

            def answer_callback_query(self, cb_id, text=""):
                self.answered.append(cb_id)

        tx = (
            "AI agents will replace repetitive back-office workflows faster than most executives expect. "
            "Companies that ignore inference economics will lose their margins inside two years."
        )
        m = _make_moment(tx, speaker="Satya Nadella", why="AI agents are compressing enterprise margins", duration_s=30.0)
        pack = generate_caption_pack(m, source_title="AI Enterprise Shift", source_channel="Tech Summit", use_llm=False)

        with tempfile.TemporaryDirectory() as tmp:
            ftg = FakeTg()
            with mock.patch.object(telegram_flow.ClipJobQueue, "start_workers", lambda *a, **k: None):
                ctrl = telegram_flow.ClipEngineTelegramController(ftg, db_path=Path(tmp) / "db.sqlite")
            try:
                job = ctrl.queue.enqueue(101, "https://youtu.be/test1234567", source_type="youtube")
                ctrl.queue.update_job(
                    job.job_id,
                    status=JobStatus.AWAITING_PREVIEW,
                    result={
                        "media": {"title": "AI Enterprise Shift", "channel": "Tech Summit", "channel_handle": "", "duration": 60.0},
                        "words": [],
                        "moments": [{
                            "moment": m.to_dict(),
                            "active_style": "best_x",
                            "captions": pack.to_caption_entries(),
                            "caption_pack": pack.to_dict(),
                            "custom_cues": None,
                            "subtitles_enabled": False,
                        }],
                    },
                )

                # Card formatting includes Clip Title, Niche, 3s Video Hook, Recommended
                card = telegram_flow.format_moment_card(
                    job.job_id, 0, m, pack.to_caption_entries()["best_x"], caption_pack=pack.to_dict()
                )
                self.assertIn("Clip Title:", card)
                self.assertIn("Niche: AI / Technology", card)
                self.assertIn("Recommended:", card)

                # Keyboard includes Best X, Alt X, Short X, Caption Pack (6), AND legacy Yonan/Katsu/Hybrid
                kb = telegram_flow.build_moment_keyboard(job.job_id, 0, active_style="best_x")
                all_btn_texts = [b["text"] for row in kb["inline_keyboard"] for b in row]
                self.assertIn("* Best X", all_btn_texts)
                self.assertIn("Alt X", all_btn_texts)
                self.assertIn("Short X", all_btn_texts)
                self.assertIn("Caption Pack (6)", all_btn_texts)
                self.assertIn("Yonan Style", all_btn_texts)

                # Callback: switch to Alt X
                ctrl.handle_callback({
                    "id": "cb_alt",
                    "data": f"ce:pack:{job.job_id}:0:alt_x",
                    "message": {"chat": {"id": 101}},
                })
                self.assertIn("Alternative X", ftg.messages[-1][1])
                updated_job = ctrl.queue.get_job(job.job_id)
                self.assertEqual(updated_job.result["moments"][0]["active_style"], "alt_x")

                # Callback: view Full 6-variant Caption Pack
                ctrl.handle_callback({
                    "id": "cb_all",
                    "data": f"ce:pack:{job.job_id}:0:all",
                    "message": {"chat": {"id": 101}},
                })
                pack_msg = ftg.messages[-1][1]
                for header in (
                    "1. BEST X CAPTION",
                    "2. ALTERNATIVE X CAPTION",
                    "3. SHORT X CAPTION",
                    "4. TIKTOK CAPTION",
                    "5. VIDEO HOOK",
                    "6. CLIP TITLE",
                ):
                    self.assertIn(header, pack_msg)

                # Command: /captionpack works for owner and rejects other chats
                ctrl.handle_message({"chat": {"id": 101}, "text": f"/captionpack {job.job_id} 0"})
                self.assertIn("1. BEST X CAPTION", ftg.messages[-1][1])

                ctrl.handle_message({"chat": {"id": 999}, "text": f"/captionpack {job.job_id} 0"})
                self.assertIn("not found", ftg.messages[-1][1])
            finally:
                ctrl.shutdown(wait=False)


class TestPengsLoveStyle(unittest.TestCase):
    TX = (
        "Really? Because I can tell you the moment. It was a Vuitton Louis belt. "
        "He probably don't remember but I remember it played a significant role in my life. "
        "That conversation about money changed everything for me."
    )

    def test_self_reply_format_and_never_invents_handles(self):
        self.assertEqual(
            build_pengs_self_reply("the diary of a ceo", ["@mhp_guy", "StevenBartlett"]),
            "via-the diary of a ceo\n\nft-@mhp_guy @StevenBartlett",
        )
        self.assertEqual(build_pengs_self_reply("The Ramsey Show", []), "via-The Ramsey Show")
        self.assertEqual(build_pengs_self_reply("", []), "")
        pack = generate_caption_pack(
            _make_moment(self.TX, speaker="Jeff Teague", why="one conversation about a belt changed how he saw money"),
            source_channel="Club Shay Shay",
            use_llm=False,
        )
        self.assertEqual(pack.attribution_reply, "via-Club Shay Shay")
        for cap in (pack.best_x_caption, pack.alternative_x_caption, pack.short_x_caption):
            self.assertNotIn("@", cap)
            self.assertNotRegex(cap, r"(?im)^(?:ft|via)\s*[-.:]")

    def test_layout_hook_context_and_quote_paragraphs(self):
        raw = (
            "chris koerner says one deal changed his view of demand. "
            "He explains why customer demand decides everything.\n\n"
            "Host: \"And it's okay if you don't catch.\"\n\n"
            "Guest: \"I can't sleep because I'm fulfilling orders.\"\n\n"
            "ft. @someone"
        )
        out = format_pengs_x_caption(raw, speaker="chris koerner")
        blocks = out.split("\n\n")
        self.assertEqual(blocks[0], "Chris Koerner says one deal changed his view of demand.")
        self.assertEqual(blocks[1], "He explains why customer demand decides everything.")
        self.assertEqual(blocks[2], "\u201cAnd it's okay if you don't catch.\u201d")
        self.assertEqual(blocks[3], "\u201cI can't sleep because I'm fulfilling orders.\u201d")
        self.assertEqual(len(blocks), 4)
        self.assertNotIn("Host:", out)
        self.assertNotIn("Guest:", out)
        self.assertNotIn("ft.", out)
        self.assertNotIn('"', out)

    def test_context_prefix_removed_and_lowercase_opening_capitalised(self):
        out = format_pengs_x_caption(
            "founder of Maven says most traders lose.\n\nContext: The odds are stacked against new traders.\n\n\u201cLike I'm saying long-term profitability, okay?\u201d"
        )
        self.assertTrue(out.startswith("Founder of Maven says most traders lose."))
        self.assertIn("\n\nThe odds are stacked against new traders.\n\n", out)
        self.assertNotIn("Context:", out)

    def test_verbatim_quotes_preserved_exactly(self):
        pack = generate_caption_pack(
            _make_moment(self.TX, speaker="jeff teague", why="one conversation about a belt changed how he saw money"),
            source_channel="Club Shay Shay",
            use_llm=False,
        )
        norm_tx = normalize_for_verbatim_match(self.TX)
        for cap in (pack.best_x_caption, pack.alternative_x_caption, pack.short_x_caption):
            quotes = extract_quoted_strings(cap)
            self.assertTrue(quotes, cap)
            for q in quotes:
                self.assertIn(normalize_for_verbatim_match(q), norm_tx)
            self.assertTrue(cap[0].isupper(), cap)
            self.assertNotIn("#", cap)
        self.assertTrue(pack.best_x_caption.startswith("Jeff Teague "), pack.best_x_caption)
        self.assertEqual(pack.style_profile, "pengs_love")

    def test_llm_output_is_reshaped_into_pengs_layout(self):
        def fake_llm(sys_p, usr_p):
            self.assertIn("@pengs_love", sys_p)
            return {
                "best_x_caption": (
                    "jeff teague says one conversation about a belt changed how he looked at money. "
                    "It was a single moment he never forgot.\n\n"
                    "Jeff Teague: \"It was a Vuitton Louis belt.\"\n\nft. @FakeJeff"
                ),
                "alternative_x_caption": "Jeff Teague explains why the belt mattered.\n\n\u201cThat conversation about money changed everything for me.\u201d",
                "short_x_caption": "Jeff Teague on the belt:\n\n\u201cIt was a Vuitton Louis belt.\u201d",
                "tiktok_caption": "The belt that changed how Jeff Teague saw money",
                "video_hook": "It was a Vuitton Louis belt",
                "clip_title": "Jeff Teague and the belt",
                "recommended_version": "best_x_caption",
                "recommendation_reason": "Strong named hook.",
            }

        pack = generate_caption_pack(
            _make_moment(self.TX, speaker="Jeff Teague", why="belt story"),
            source_channel="Club Shay Shay",
            llm_fn=fake_llm,
        )
        self.assertEqual(pack.engine, "llm")
        blocks = pack.best_x_caption.split("\n\n")
        self.assertEqual(blocks[0], "Jeff Teague says one conversation about a belt changed how he looked at money.")
        self.assertEqual(blocks[1], "It was a single moment he never forgot.")
        self.assertEqual(blocks[2], "\u201cIt was a Vuitton Louis belt.\u201d")
        self.assertNotIn("@FakeJeff", pack.best_x_caption)
        self.assertNotIn("Jeff Teague:", pack.best_x_caption)
        self.assertEqual(pack.attribution_reply, "via-Club Shay Shay")
        msg = format_caption_pack_message(pack.to_dict())
        self.assertIn("SELF-REPLY", msg)
        self.assertIn("via-Club Shay Shay", msg)

    def test_existing_style_buttons_still_work(self):
        from clipengine.captions import CAPTION_STYLES, generate_all_caption_styles
        styles = generate_all_caption_styles(_make_moment(self.TX, speaker="Jeff Teague"))
        self.assertEqual(set(styles), set(CAPTION_STYLES))
        for st in CAPTION_STYLES:
            self.assertTrue(styles[st]["caption"])


if __name__ == "__main__":
    unittest.main()
