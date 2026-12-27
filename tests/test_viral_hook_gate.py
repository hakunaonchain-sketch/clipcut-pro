"""Tests for confession-first clip scoring and the pre-send X hook quality gate."""
from __future__ import annotations

import os
import unittest
from unittest import mock

from clipengine.caption_x_premium import generate_premium_x_caption, regenerate_premium_x_hook
from clipengine.hook_gate import audit_x_caption, deterministic_cleanup, gate_x_caption
from clipengine.moments import Moment, _build_detection_prompts, _is_weak_opening_sentence
from clipengine.ranking import score_moment_editorial
from clipengine.telegram_flow import build_moment_keyboard
from clipengine.transcribe import Segment, WordToken


CONFESSION = (
    "I was on 200 milligrams of Adderall a day and I couldn't stop. "
    "I made $30 million and I felt worthless, like everything I built meant nothing. I hated myself."
)
FLEX = (
    "I made $30 million last year and I kept $4 million. My portfolio is worth over $100 million now. "
    "I bought three houses and a Lamborghini. That's the game, you just have to scale."
)
EXPLAINER = (
    "The way the market works is that interest rates affect bond prices, and when yields rise prices fall. "
    "That's how duration works in a portfolio."
)

CLEAN = (
    "Togi admitted he was on 200mg of Adderall a day and still felt like everything he built was worthless.\n\n"
    "He kept telling everyone he was fine.\n\n"
    "Then he said he hated who he had become."
)

TX = (
    "I was on 200 milligrams of Adderall a day. I couldn't sleep, I couldn't eat, and I kept telling everyone I was fine. "
    "I made thirty million dollars and I still felt like everything I built was worthless. I hated who I had become."
)


def _moment(tx: str, speaker: str = "Togi") -> Moment:
    return Moment(
        start_ts="0", end_ts="40", start_s=0, end_s=40, duration_s=40,
        verbatim_transcript=tx, speaker=speaker, opening_sentence=tx.split(".")[0],
        why_interesting="raw confession", standalone_score=9, hook_score=9, shareability_score=9,
        overall_ranking=1, composite_score=9,
    )


def _kinds(caption: str, speaker: str = "Togi"):
    return {d.kind for d in audit_x_caption(caption, speaker)}


class TestConfessionScoring(unittest.TestCase):
    def test_prompt_prioritises_raw_confessions_and_first_three_seconds(self):
        seg = Segment(id=0, start=0, end=5, text=CONFESSION, speaker="Togi", word_start_id=0, word_end_id=5)
        sys_p, _ = _build_detection_prompts([seg], title="Togi", channel="Podcast")
        low = sys_p.lower()
        self.assertIn("score highest", low)
        self.assertIn("raw, unfiltered", low)
        self.assertIn("money flexes", low)
        self.assertIn("first 3 seconds", low)
        self.assertIn("throat-clearing", low)
        # Existing requirements preserved
        self.assertIn("emotional twitter storyteller", low)
        self.assertIn("25 to 58 seconds", sys_p)

    def test_raw_confession_scores_highest_and_flex_and_explainer_fall_below_80(self):
        conf = score_moment_editorial(CONFESSION, CONFESSION.split(".")[0], 9, 9, 9)
        conf85 = score_moment_editorial(CONFESSION, CONFESSION.split(".")[0], 8.5, 8.5, 8.5)
        flex = score_moment_editorial(FLEX, FLEX.split(".")[0], 9, 9, 9)
        expl = score_moment_editorial(EXPLAINER, EXPLAINER.split(".")[0], 9, 9, 9)
        self.assertGreaterEqual(conf.editorial_score, 85.0)
        self.assertGreaterEqual(conf85.editorial_score, 80.0)
        self.assertLess(flex.editorial_score, 80.0)
        self.assertLess(expl.editorial_score, 80.0)
        self.assertGreater(conf.editorial_score, flex.editorial_score)
        self.assertIn("money_flex_without_vulnerability", {p.name for p in flex.penalties_applied})
        self.assertIn("dry_explainer", {p.name for p in expl.penalties_applied})
        self.assertNotIn("money_flex_without_vulnerability", {p.name for p in conf.penalties_applied})

    def test_confession_with_money_is_not_treated_as_flex(self):
        r = score_moment_editorial(CONFESSION, CONFESSION.split(".")[0], 9, 9, 9)
        self.assertGreaterEqual(r.editorial_score, 85.0)

    def test_throat_clearing_opening_is_weak(self):
        def words(text):
            return [WordToken(id=i, word=w, start=i * 0.4, end=i * 0.4 + 0.3, speaker="Togi") for i, w in enumerate(text.split())]
        self.assertTrue(_is_weak_opening_sentence(words("So basically I wanted to talk about this."), "Togi"))
        self.assertTrue(_is_weak_opening_sentence(words("Let me tell you something crazy."), "Togi"))
        self.assertFalse(_is_weak_opening_sentence(words("I was on 200 milligrams of Adderall a day."), "Togi"))

    def test_weak_rambling_start_is_penalised(self):
        tx = "Let me tell you something. " + FLEX
        r = score_moment_editorial(tx, "Let me tell you something.", 8.5, 8.5, 8)
        self.assertLess(r.editorial_score, 80.0)
        self.assertIn("weak_openings", {p.name for p in r.penalties_applied})


class TestHookAudit(unittest.TestCase):
    def test_clean_hook_has_no_defects(self):
        self.assertEqual(audit_x_caption(CLEAN, "Togi"), [])

    def test_lowercase_opener(self):
        self.assertIn("lowercase_opener", _kinds("togi admitted he was on Adderall.\n\nBody."))

    def test_missing_name(self):
        self.assertIn("missing_name", _kinds("He admitted he was on 200mg of Adderall a day.\n\nBody."))

    def test_missing_name_not_flagged_when_no_recognizable_name(self):
        self.assertNotIn("missing_name", _kinds("He admitted he was on 200mg of Adderall a day.\n\nBody.", "Speaker 1"))
        self.assertNotIn("missing_name", _kinds("He admitted he was on 200mg of Adderall a day.\n\nBody.", ""))

    def test_surname_or_first_name_counts(self):
        self.assertNotIn("missing_name", _kinds("Colbert was 10 when the crash happened.\n\nBody.", "Stephen Colbert"))
        self.assertNotIn("missing_name", _kinds("Stephen Colbert was 10.\n\nBody.", "Stephen Colbert"))

    def test_banned_phrases(self):
        phrases = [
            "Here's the extraordinary part",
            "Here is the extraordinary part",
            "Here's the crazy part",
            "Let that sink in",
            "This passive income expert",
            "reportedly",
            "What do you think?",
            "Thoughts?",
            "Comment below",
            "Follow for more",
        ]
        for p in phrases:
            cap = f"Togi admitted something painful. {p}\n\nHe kept telling everyone he was fine."
            kinds = _kinds(cap)
            self.assertTrue(kinds & {"template_phrase", "generic_cta", "hedge_reportedly"}, f"{p}: {kinds}")

    def test_news_headline_tone(self):
        self.assertIn("news_headline_tone", _kinds("Togi explains why he took Adderall.\n\nBody."))
        self.assertIn("news_headline_tone", _kinds("Togi talks about his struggles.\n\nBody."))

    def test_bloated_opening(self):
        long_line = "Togi " + " ".join(["really"] * 45) + " struggled."
        self.assertIn("bloated_opening", _kinds(long_line + "\n\nBody."))


class TestHookGateRepair(unittest.TestCase):
    WEAK = (
        "here's the extraordinary part: he was on 200mg of Adderall a day.\n\n"
        "He kept telling everyone he was fine.\n\n"
        "What do you think?"
    )

    def test_clean_caption_passes_untouched_without_llm_call(self):
        calls = []

        def llm(s, u):
            calls.append(1)
            return {"hook": "changed"}

        res = gate_x_caption(CLEAN, speaker="Togi", transcript=TX, llm_fn=llm)
        self.assertEqual(res.action, "unchanged")
        self.assertEqual(res.caption, CLEAN)
        self.assertEqual(calls, [])

    def test_llm_repair_path_rewrites_weak_hook(self):
        calls = []

        def llm(s, u):
            calls.append(s)
            return {
                "hook": "Togi admitted he was on 200mg of Adderall a day and kept telling everyone he was fine.",
                "sub_hook": ["He couldn't sleep and he couldn't eat.", "He still felt like everything he built was worthless."],
            }

        res = gate_x_caption(self.WEAK, speaker="Togi", transcript=TX, llm_fn=llm)
        self.assertEqual(len(calls), 1)
        self.assertEqual(res.action, "llm_repair")
        self.assertEqual(audit_x_caption(res.caption, "Togi"), [])
        self.assertTrue(res.caption.startswith("Togi"))
        self.assertNotIn("extraordinary", res.caption.lower())
        self.assertNotIn("what do you think", res.caption.lower())

    def test_llm_runs_before_deterministic_fallback(self):
        order = []

        def llm(s, u):
            order.append("llm")
            raise RuntimeError("429 rate limited")

        with mock.patch("clipengine.hook_gate.deterministic_cleanup", side_effect=lambda c, s="": order.append("fallback") or deterministic_cleanup(c, s)):
            res = gate_x_caption(self.WEAK, speaker="Togi", transcript=TX, llm_fn=llm)
        self.assertEqual(order, ["llm", "fallback"])
        self.assertEqual(res.action, "deterministic_cleanup")
        self.assertEqual(audit_x_caption(res.caption, "Togi"), [])

    def test_bad_llm_repair_is_rejected_then_fallback_cleans(self):
        def llm(s, u):
            return {"hook": "togi reportedly made $999 million. Here's the crazy part.", "sub_hook": ["Thoughts?"]}

        res = gate_x_caption(self.WEAK, speaker="Togi", transcript=TX, llm_fn=llm)
        self.assertEqual(res.action, "deterministic_cleanup")
        self.assertEqual(audit_x_caption(res.caption, "Togi"), [])
        self.assertNotIn("999", res.caption)

    def test_invented_number_in_repair_is_rejected(self):
        def llm(s, u):
            return {"hook": "Togi admitted he lost $777 million on Adderall.", "sub_hook": ["He kept telling everyone he was fine."]}

        res = gate_x_caption(self.WEAK, speaker="Togi", transcript=TX, llm_fn=llm)
        self.assertNotEqual(res.action, "llm_repair")
        self.assertNotIn("777", res.caption)

    def test_fallback_when_llm_disabled(self):
        res = gate_x_caption(self.WEAK, speaker="Togi", transcript=TX, use_llm=False)
        self.assertEqual(res.action, "deterministic_cleanup")
        self.assertEqual(audit_x_caption(res.caption, "Togi"), [])
        self.assertTrue(res.caption.startswith("Togi"))

    def test_fallback_fixes_each_defect_class(self):
        cases = [
            "togi admitted he was on 200mg of Adderall.\n\nHe kept telling everyone he was fine.",
            "He admitted he was on 200mg of Adderall a day.\n\nHe kept telling everyone he was fine.",
            "Togi admitted he was on Adderall. Let that sink in.\n\nHe kept telling everyone he was fine.",
            "Togi was reportedly on Adderall.\n\nHe kept telling everyone he was fine.",
            "Togi admitted he was on Adderall.\n\nHe kept telling everyone he was fine. Comment below.",
            "Togi explains why he took Adderall.\n\nHe kept telling everyone he was fine.",
            "Togi " + " ".join(["really"] * 45) + " struggled.\n\nHe kept telling everyone he was fine.",
        ]
        for cap in cases:
            out = deterministic_cleanup(cap, "Togi")
            self.assertEqual(audit_x_caption(out, "Togi"), [], f"{cap!r} -> {out!r}")
            self.assertTrue(out[0].isupper(), out)


class TestGateIntegration(unittest.TestCase):
    def test_generated_caption_passes_gate_and_single_button_preserved(self):
        m = _moment(TX)
        with mock.patch.dict(os.environ, {"GROQ_API_KEY": "", "GEMINI_API_KEY": ""}):
            cap = generate_premium_x_caption(m, source_title="Togi podcast", use_llm=False)
            regen = regenerate_premium_x_hook(cap.to_dict(), m, source_title="Togi podcast", use_llm=False)
        for c in (cap, regen):
            self.assertEqual(audit_x_caption(c.post_body, c.speaker), [], c.post_body)
            self.assertTrue(c.post_body.startswith("Togi"), c.post_body)
        kb = build_moment_keyboard("job", 0)
        buttons = [b["text"] for row in kb["inline_keyboard"] for b in row]
        self.assertEqual(buttons, ["\U0001f504 Regenerate caption"])

    def test_generation_repairs_defective_llm_caption_via_gate(self):
        m = _moment(TX)
        calls = []

        def llm(sys_p, usr_p):
            calls.append(sys_p)
            if "repair" in sys_p.lower() and "flawed" in sys_p.lower():
                return {
                    "hook": "Togi admitted he was on 200 milligrams of Adderall a day.",
                    "sub_hook": ["He kept telling everyone he was fine.", "He still felt like everything he built was worthless."],
                }
            return {
                "hook": "togi admitted he was on 200 milligrams of Adderall a day. Here's the extraordinary part.",
                "sub_hook": ["He kept telling everyone he was fine.", "He still felt like everything he built was worthless. What do you think?"],
            }

        cap = generate_premium_x_caption(m, llm_fn=llm, max_retries=1)
        self.assertEqual(audit_x_caption(cap.post_body, "Togi"), [], cap.post_body)
        self.assertFalse(cap.post_body[0].islower())
        self.assertNotIn("extraordinary", cap.post_body.lower())
        self.assertNotIn("what do you think", cap.post_body.lower())


class TestCaptionCasingFixes(unittest.TestCase):
    def test_proper_noun_not_lowercased_after_says(self):
        from clipengine.caption_x_premium import _fallback_clause, _looks_like_proper_noun
        self.assertTrue(_looks_like_proper_noun("Robin"))
        self.assertFalse(_looks_like_proper_noun("If"))
        self.assertTrue(_fallback_clause("Robin burst through the door pretending to be his proctologist.").startswith("Robin"))

    def test_degree_adverb_agreement(self):
        from clipengine.caption_x_premium import _fallback_third_person
        out = _fallback_third_person("But I much more care about people thriving")
        self.assertIn("he much more cares", out)


if __name__ == "__main__":
    unittest.main()
