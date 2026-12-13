import unittest

from model_maker import rough, words


class SlipsTests(unittest.TestCase):
    def test_counts_changed_added_missing_and_swapped_letters(self):
        self.assertEqual(rough.slips("zebar", "zebra", 2), 1)
        self.assertEqual(rough.slips("cheeta", "cheetah", 2), 1)
        self.assertEqual(rough.slips("labradoor", "labrador", 2), 1)
        self.assertEqual(rough.slips("elefant", "elephant", 2), 2)

    def test_stops_past_the_limit(self):
        self.assertEqual(rough.slips("table", "elephant", 1), 2)


class SuggestedLineTests(unittest.TestCase):
    def test_a_slip_in_the_name_is_mended(self):
        self.assertEqual(rough.suggested_line("a zebar"), "a zebra")
        self.assertEqual(rough.suggested_line("an old lookin chiar"), "an old lookin chair")
        self.assertEqual(rough.suggested_line("a hedgehoog"), "a hedgehog")

    def test_the_article_follows_the_mended_word(self):
        self.assertEqual(rough.suggested_line("a elefant"), "an elephant")

    def test_spoken_words_around_the_request_go(self):
        self.assertEqual(rough.suggested_line("I want a sword please"), "a sword")

    def test_spoken_words_go_until_none_is_left_and_then_whom_it_is_for(self):
        # The lead's ruling of 13 Dec 2026 (rulings-line-check.md, 3): short forms, every lead phrase in turn, then a
        # leftover "me", "us" or "for me".
        self.assertEqual(rough._without_fillers(rough._tokens("can u make a greyhound running")),
                         ["a", "greyhound", "running"])
        self.assertEqual(rough._without_fillers(rough._tokens("could you make me a wooden barrel")),
                         ["a", "wooden", "barrel"])
        self.assertEqual(rough._without_fillers(rough._tokens("could you please make me a wooden barell")),
                         ["a", "wooden", "barell"])
        self.assertEqual(rough._without_fillers(rough._tokens("plz can u make us a stool pls")), ["a", "stool"])
        self.assertEqual(rough._without_fillers(rough._tokens("could u make for me a lamp")), ["a", "lamp"])
        self.assertEqual(rough.suggested_line("can u make a greyhoud running"), "a greyhound running")
        # Qwen's own lines for them (F-435), with only this step: the line the studio offers.
        for qwen, offered in (("can u make a greyhound running", "a greyhound running"),
                              ("could you please make me a wooden barrel", "a wooden barrel")):
            self.assertEqual(rough._with_article(rough._without_fillers(rough._tokens(qwen))), offered)

    def test_describing_words_after_the_name_go_in_front(self):
        self.assertEqual(rough.suggested_line("a lantern red old"), "a red old lantern")

    def test_a_pose_after_the_name_is_read_as_the_plain_name(self):
        self.assertEqual(rough.suggested_line("zebra stand on four leg"), "a zebra")

    def test_a_line_that_reads_today_gets_nothing(self):
        for line in ("a zebra", "an old looking chair", "a wooden chair", "a red lantern"):
            self.assertIsNone(rough.suggested_line(line), line)

    def test_an_english_word_is_never_mended(self):
        for line in ("a cot", "a hut", "a mat", "a sward", "a carrel"):
            self.assertIsNone(rough.suggested_line(line), line)

    def test_a_short_word_is_never_two_slips_from_a_longer_noun(self):
        self.assertIsNone(rough.suggested_line("a chita running"))

    def test_a_pose_may_follow_describing_words(self):
        self.assertEqual(rough.suggested_line("cat black sitting"), "a black cat")

    def test_two_nouns_as_near_are_not_guessed(self):
        self.assertIsNone(rough.suggested_line("a kat"))

    def test_another_noun_after_the_name_is_not_guessed(self):
        self.assertIsNone(rough.suggested_line("a chair lift"))

    def test_every_suggestion_names_its_subject(self):
        for line in ("a zebar", "a dgo", "a sowrd", "a lantern red old", "a horce running"):
            suggestion = rough.suggested_line(line)
            self.assertTrue(words.subject_of(suggestion).noun, line)


if __name__ == "__main__":
    unittest.main()
