"""Tests for Hakuna's Emotional Twitter Storyteller X caption spec & single-button Telegram UI."""
from __future__ import annotations

import unittest

from clipengine.caption_x_premium import (
    STORYTELLER_SYSTEM_BRIEF,
    evaluate_storyteller_caption_quality,
    generate_premium_x_caption,
    regenerate_premium_x_hook,
)
from clipengine.moments import Moment
from clipengine.telegram_flow import build_moment_keyboard

EISMAN_TX = (
    "If Anthropic and OpenAI went bankrupt tomorrow, the U.S. would go into a recession the next day "
    "because the whole chain would slow down. That means Anthropic has $895 billion commitments. "
    "They won't be able to honor those commitments if they're bankrupt. They're out of business. "
    "One might say that means the U.S. Bail them out? Please, God, not again."
)
MCCUSKER_TX = (
    "When I was in college, I did internships, I worked in offices. I remember when LinkedIn came out, a lot of people I knew were like, "
    "I gotta start building my LinkedIn profile. And I just put up a picture of myself with no shirt on LinkedIn. "
    "It just spiked my professional office career. I remember I was trying to endorse skills. "
    "I didn't realize I just completely tanked. It was right there."
)


def _m(tx: str, speaker: str, why: str = "") -> Moment:
    return Moment(
        start_s=0.0, end_s=36.0, start_ts="00:00", end_ts="00:36", duration_s=36.0,
        speaker=speaker, opening_sentence=tx.split(".")[0], why_interesting=why,
        verbatim_transcript=tx, standalone_score=9.0, hook_score=9.0, shareability_score=9.0,
        overall_ranking=1, composite_score=90.0, editorial_score=90.0,
    )


class TestSingleButtonTelegramKeyboard(unittest.TestCase):
    def test_keyboard_has_exactly_one_button_and_zero_katsu_or_yonann(self):
        for style in ("premium_x", "yonann", "katsuxbt", "best_x"):
            kb = build_moment_keyboard("job123", 0, active_style=style)
            rows = kb["inline_keyboard"]
            buttons = [b for row in rows for b in row]
            self.assertEqual(len(buttons), 1, f"Expected exactly 1 button, got: {buttons}")
            btn = buttons[0]
            self.assertEqual(btn["callback_data"], "ce:reghook:job123:0")
            joined = " ".join(b["text"].lower() for b in buttons)
            for forbidden in ("katsu", "yonan", "yonann", "caption pack", "best x", "alt x", "short x", "hybrid"):
                self.assertNotIn(forbidden, joined)


class TestStorytellerPromptAndQC(unittest.TestCase):
    def test_system_prompt_contains_exact_storyteller_brief(self):
        self.assertIn("emotional Twitter storyteller", STORYTELLER_SYSTEM_BRIEF)
        self.assertIn("1. STOP-SCROLLING HOOK", STORYTELLER_SYSTEM_BRIEF)
        self.assertIn("2. SUB-HOOK", STORYTELLER_SYSTEM_BRIEF)
        self.assertIn("3. MY WRITING STYLE", STORYTELLER_SYSTEM_BRIEF)
        self.assertIn("4. IMPORTANT RULES", STORYTELLER_SYSTEM_BRIEF)
        self.assertIn("The hook gets their attention. The sub-hook makes them stay.", STORYTELLER_SYSTEM_BRIEF)

    def test_qc_rejects_labels_reportedly_ctas_news_tone_and_invented_numbers(self):
        good_sub = [
            "Anthropic alone is sitting on $895 billion in commitments that would evaporate overnight.",
            "When the idea of a U.S. bailout comes up, Eisman practically begs: 'Please, God, not again.'",
        ]
        # Valid storyteller caption passes cleanly
        ok_qc = evaluate_storyteller_caption_quality(
            "Steve Eisman says if Anthropic and OpenAI went bankrupt tomorrow, the U.S. economy would be in a recession the very next day.",
            good_sub,
            EISMAN_TX,
            speaker="Steve Eisman",
        )
        self.assertTrue(ok_qc.passed, ok_qc.issues)

        # Rejects HOOK:/SUB-HOOK: labels
        lbl_qc = evaluate_storyteller_caption_quality(
            "HOOK: Steve Eisman says if Anthropic went bankrupt tomorrow, the U.S. hits recession the next day.",
            ["SUB-HOOK: Anthropic has $895 billion in commitments that would vanish immediately."],
            EISMAN_TX,
            speaker="Steve Eisman",
        )
        self.assertFalse(lbl_qc.passed)

        # Rejects 'reportedly'
        rep_qc = evaluate_storyteller_caption_quality(
            "Steve Eisman says Anthropic reportedly has $895 billion in commitments that would trigger a U.S. recession.",
            good_sub,
            EISMAN_TX,
            speaker="Steve Eisman",
        )
        self.assertFalse(rep_qc.passed)
        self.assertFalse(rep_qc.checks["no_reportedly"])

        # Rejects generic CTA / engagement-bait question
        cta_qc = evaluate_storyteller_caption_quality(
            "Steve Eisman says if Anthropic and OpenAI went bankrupt tomorrow, the U.S. would hit a recession the next day.",
            good_sub + ["What do you think? Drop a comment below!"],
            EISMAN_TX,
            speaker="Steve Eisman",
        )
        self.assertFalse(cta_qc.passed)
        self.assertFalse(cta_qc.checks["no_generic_cta"])

        # Rejects news-headline / documentary narration
        news_qc = evaluate_storyteller_caption_quality(
            "Steve Eisman explains why AI lab bankruptcies would affect the U.S. economy.",
            good_sub,
            EISMAN_TX,
            speaker="Steve Eisman",
        )
        self.assertFalse(news_qc.passed)

        # Rejects invented numbers
        inv_qc = evaluate_storyteller_caption_quality(
            "Steve Eisman says Anthropic has $4.2 trillion in debt and would collapse tomorrow.",
            good_sub,
            EISMAN_TX,
            speaker="Steve Eisman",
        )
        self.assertFalse(inv_qc.passed)
        self.assertFalse(inv_qc.checks["grounded_in_transcript"])

    def test_real_transcript_storyteller_generation_and_regeneration(self):
        for name, tx, sp, why in [
            ("eisman", EISMAN_TX, "Steve Eisman", "AI bankruptcy triggers U.S. recession over $895B commitments"),
            ("mccusker", MCCUSKER_TX, "Matt McCusker", "Tanked his corporate office career by putting a shirtless photo on LinkedIn"),
        ]:
            m = _m(tx, sp, why)
            c1 = generate_premium_x_caption(m, use_llm=False)
            self.assertTrue(c1.qc.passed, f"{name} c1 failed: {c1.qc.issues}")
            self.assertTrue(c1.sub_hook, f"{name} missing sub_hook")
            self.assertIn("\n\n", c1.post_body)
            self.assertNotIn("HOOK:", c1.post_body)
            self.assertNotIn("SUB-HOOK:", c1.post_body)
            self.assertNotIn("CLIP ", c1.post_body)
            self.assertNotIn("reportedly", c1.post_body.lower())

            c2 = regenerate_premium_x_hook(c1.to_dict(), m, use_llm=False)
            self.assertTrue(c2.qc.passed, f"{name} c2 failed: {c2.qc.issues}")
            self.assertNotEqual(c1.hook, c2.hook)


if __name__ == "__main__":
    unittest.main()
