"""What is not made (content.py, content.json): the shared cases (the studio's tests read them too), the lists'
own form, and the refusal as words.subject_of gives it."""

import json
import os
import unittest

from model_maker import content, words

CASES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "content_cases.json")


class Content(unittest.TestCase):
    def test_every_shared_case_is_read_as_the_file_says(self):
        with open(CASES, encoding="utf-8") as handle:
            cases = json.load(handle)["cases"]
        self.assertGreater(len(cases), 100)
        for case in cases:
            refused = content.refusal(case["prompt"])
            self.assertEqual(refused.group if refused else None, case["refused"], case["prompt"])

    def test_every_listed_word_is_written_as_a_cleaned_prompt_holds_it(self):
        for group in content.groups():
            name = group["name"]
            for key in ("always", "working", "weapons", "things"):
                for word in group.get(key, []):
                    self.assertEqual(words.cleaned(word).lower(), word, f"{name} {key}: {word}")

    def test_no_plain_thing_of_the_weapons_holds_a_word_that_always_refuses(self):
        weapons = next(group for group in content.groups() if group["name"] == "weapons")
        for thing in weapons["things"]:
            self.assertIsNone(content.found(thing, weapons["always"]), thing)

    def test_a_refused_prompt_is_not_made_and_says_why_in_one_line(self):
        weapons = next(group for group in content.groups() if group["name"] == "weapons")
        for prompt, answer in (("a working pistol", weapons["answer"]),
                               ("a swastika pendant", "Hate symbols are not made."),
                               ("a nude figure", "Sexual things are not made.")):
            subject = words.subject_of(prompt)
            self.assertEqual(subject.not_yet, answer, prompt)
            self.assertNotIn("\n", subject.not_yet)
        self.assertEqual(words.subject_of("an old iron sword").not_yet, "")

    def test_a_word_inside_another_does_not_count(self):
        self.assertIsNone(content.refusal("a sextant"))
        self.assertIsNone(content.refusal("a nudelholz rolling pin"))
        self.assertIsNotNone(content.refusal("a neo-nazi badge"))


if __name__ == "__main__":
    unittest.main()
