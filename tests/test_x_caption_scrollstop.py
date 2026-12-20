"""Scroll-stopping X caption rules: filler rejection, platform-safe quotes, opener strength."""
import re
import unittest

from clipengine.caption_hybrid import generate_hybrid_caption
from clipengine.caption_katsuxbt import generate_katsuxbt_caption
from clipengine.caption_rules import (
    CaptionValidationError,
    extract_quoted_strings,
    find_generic_openers,
    normalize_for_verbatim_match,
    select_verbatim_excerpts,
    validate_x_caption,
)
from clipengine.caption_yonann import generate_yonann_caption
from clipengine.moments import Moment

DMH_TX = (
    "That's the whole lesson. That's how you determine the bias. The bias does not exist. "
    "It's a retarded thing. What you do is you create a picture of all of the different directions "
    "that things are going and then build them into one story. That's the lesson. Any questions on that?"
)
DMH_PUNCHLINES = [
    "The bias does not exist.",
    "What you do is you create a picture of all of the different directions that things are going and then build them into one story.",
]
FILLER_LINES = [
    "That's the whole lesson.",
    "That's how you determine the bias.",
    "That's the lesson.",
    "Any questions on that?",
]


def make_moment(tx: str, speaker: str = "@DumbMoneyHunter", why: str = "traditional market bias is useless") -> Moment:
    return Moment(
        start_ts="00:00:00.000", end_ts="00:00:17.000", start_s=0.0, end_s=17.0, duration_s=17.0,
        verbatim_transcript=tx, speaker=speaker, opening_sentence=tx.split(". ")[0] + ".",
        why_interesting=why, standalone_score=9.0, hook_score=9.0, shareability_score=9.0,
        overall_ranking=1, composite_score=9.0,
    )


def all_captions(m: Moment):
    yon = generate_yonann_caption(m, hook_generator=lambda *_: [])
    kat = generate_katsuxbt_caption(m, source_channel="DMH", framing_generator=lambda *_: ("", ""))
    hyb = generate_hybrid_caption(m, source_channel="DMH", framing_generator=lambda *_: ("", ""))
    caps = [yon.render(i) for i in range(len(yon.hooks))] + [kat.caption, hyb.caption]
    return yon, kat, hyb, caps


def assert_quotes_verbatim(tc: unittest.TestCase, caption: str, tx: str):
    norm_tx = normalize_for_verbatim_match(tx)
    quotes = extract_quoted_strings(caption)
    tc.assertTrue(quotes, caption)
    for q in quotes:
        tc.assertIn(normalize_for_verbatim_match(q), norm_tx)


class TestFillerRejection(unittest.TestCase):
    def test_dumbmoneyhunter_selects_punchlines_only(self):
        self.assertEqual(select_verbatim_excerpts(DMH_TX, max_excerpts=3), DMH_PUNCHLINES)

    def test_dumbmoneyhunter_all_engines_skip_filler_and_classroom_lines(self):
        m = make_moment(DMH_TX)
        yon, kat, hyb, caps = all_captions(m)
        self.assertEqual(yon.verbatim_excerpts, DMH_PUNCHLINES)
        self.assertEqual(kat.verbatim_excerpts, DMH_PUNCHLINES)
        self.assertEqual(hyb.verbatim_excerpts, DMH_PUNCHLINES)
        for cap in caps:
            for filler in FILLER_LINES:
                self.assertNotIn(filler, cap)
            self.assertIn("The bias does not exist.", cap)
            assert_quotes_verbatim(self, cap, DMH_TX)
            self.assertLessEqual(len(extract_quoted_strings("\n".join(cap.splitlines()[1:]))), 3)

    def test_old_weak_caption_with_filler_quotes_is_rejected_by_validator(self):
        old = (
            "@DumbMoneyHunter says traditional market bias is completely useless for building a winning trade\n\n"
            "\u201cThat's the whole lesson. That's how you determine the bias.\u201d\n\n"
            "\u201cWhat you do is you create a picture of all of the different directions that things are going and then build them into one story.\u201d\n\n"
            "\u201cThat's the lesson. Any questions on that?\u201d"
        )
        with self.assertRaises(CaptionValidationError):
            validate_x_caption(old, DMH_TX, enforce_scroll_stopping=True)

    def test_winning_caption_passes_validator(self):
        winning = (
            "@DumbMoneyHunter says market bias doesn't even exist, and most traders are doing it completely backwards.\n\n"
            "\u201cThe bias does not exist.\u201d\n\n"
            "\u201cWhat you do is you create a picture of all of the different directions that things are going and then build them into one story.\u201d"
        )
        validate_x_caption(winning, DMH_TX, enforce_scroll_stopping=True)

    def test_llm_hook_quoting_filler_is_dropped(self):
        m = make_moment(DMH_TX)
        yon = generate_yonann_caption(
            m, hook_generator=lambda *_: ["@DumbMoneyHunter says \u201cThat's the whole lesson.\u201d"]
        )
        for i in range(3):
            self.assertNotIn("whole lesson", yon.render(i))


class TestPlatformSafeQuotes(unittest.TestCase):
    def test_slur_sentence_skipped_remaining_quotes_verbatim(self):
        m = make_moment(DMH_TX)
        _, _, _, caps = all_captions(m)
        for cap in caps:
            self.assertNotIn("retarded", cap.lower())
            assert_quotes_verbatim(self, cap, DMH_TX)

    def test_profanity_sentence_skipped(self):
        tx = (
            "I lost four million dollars in one afternoon. It was fucking brutal for the whole desk. "
            "The mistake was sizing every position like the market could never turn against us."
        )
        m = make_moment(tx, speaker="Alex Rivera", why="losing four million dollars in one afternoon")
        _, _, _, caps = all_captions(m)
        for cap in caps:
            self.assertNotIn("fuck", cap.lower())
            self.assertIn("four million dollars", cap)
            assert_quotes_verbatim(self, cap, tx)

    def test_validator_rejects_unsafe_quote(self):
        with self.assertRaises(CaptionValidationError):
            validate_x_caption(
                "@DumbMoneyHunter says it plainly\n\n\u201cIt's a retarded thing.\u201d",
                DMH_TX,
                enforce_scroll_stopping=True,
            )


class TestOpenerAndFormat(unittest.TestCase):
    GENERIC = [
        "@DumbMoneyHunter talks about market bias",
        "@DumbMoneyHunter breaks down the bias lesson",
        "@DumbMoneyHunter shares insights on bias",
        "@DumbMoneyHunter explains how bias works",
        "@DumbMoneyHunter discusses bias",
    ]

    def test_generic_llm_openers_are_replaced(self):
        m = make_moment(DMH_TX)
        yon = generate_yonann_caption(m, hook_generator=lambda *_: list(self.GENERIC))
        kat = generate_katsuxbt_caption(m, framing_generator=lambda *_: (self.GENERIC[0], ""))
        hyb = generate_hybrid_caption(m, framing_generator=lambda *_: (self.GENERIC[1], ""))
        caps = [yon.render(i) for i in range(3)] + [kat.caption, hyb.caption]
        for cap in caps:
            opener = cap.splitlines()[0]
            self.assertEqual(find_generic_openers(opener), [], opener)
            self.assertIn("DumbMoneyHunter", opener)

    def test_format_has_no_hashtags_emojis_links_or_spam(self):
        m = make_moment(DMH_TX)
        yon = generate_yonann_caption(m, hook_generator=lambda *_: ["Watch till the end #trading 🔥"])
        _, _, _, caps = all_captions(m)
        for cap in [yon.caption, *caps]:
            self.assertNotIn("#", cap)
            self.assertNotRegex(cap, r"https?://|www\.")
            self.assertFalse(re.search("[\U0001F300-\U0001FAFF]", cap))
            self.assertNotRegex(cap.lower(), r"watch till the end|listen closely|\bthread\b")
            self.assertTrue(cap.splitlines()[0].strip())

    def test_strong_llm_opener_is_kept(self):
        m = make_moment(DMH_TX)
        strong = "@DumbMoneyHunter says the idea of market bias does not exist"
        yon = generate_yonann_caption(m, hook_generator=lambda *_: [strong])
        self.assertEqual(yon.hooks[0], strong)

    def test_yonann_hooks_stay_three_and_distinct(self):
        yon = generate_yonann_caption(make_moment(DMH_TX), hook_generator=lambda *_: [])
        self.assertEqual(len(yon.hooks), 3)
        self.assertEqual(len(set(yon.hooks)), 3)


if __name__ == "__main__":
    unittest.main()
