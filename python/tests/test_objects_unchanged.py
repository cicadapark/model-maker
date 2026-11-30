"""Objects are not changed by the animal version (test c1 of the animal painter's plan): with the animal switch off
and on, every object prompt is read the same, gets the same picture words and seeds, goes to the object painter and
its own choice, and names the same models; the one thing that may differ is an unlisted object's size, asked of the
language model with the switch on (the F0b ruling). Prompts named with an animal word but meant as objects included."""
import os
import unittest
from unittest import mock

from model_maker import animal_pictures, credentials, facts, painter, pipeline, words

# Painter v1's 20 object controls (everyday and regression), the names the object painter must keep.
CONTROLS = (
    "a backpack", "a bookcase", "a candle in a brass holder", "a candlestick", "a clay jug", "a coffee table",
    "a crate", "a leather-bound book, closed", "a magnifying glass", "a mailbox",
    "a round wooden shield with an iron boss", "a rusty iron lantern", "a small round table", "a three-legged stool",
    "a wardrobe", "a wooden barrel with iron hoops", "a wooden treasure chest", "an armchair", "an hourglass",
    "an old looking chair")
# Objects that name an animal, a pair, a lidded thing, a weapon, and objects no table lists.
ANIMAL_WORDED = ("a stone statue of a dragon", "a stone statue of a horse", "a carving of a wolf",
                 "a toy horse on wheels", "a saddle", "a cage", "a wolf skull", "a fish skeleton")
OTHERS = ("a pair of boots", "a wooden chest with its lid shut", "an old iron sword", "an iron birdcage")


class Switch:
    def __init__(self, on):
        self.patch = mock.patch.dict(os.environ, {words.ANIMALS_SWITCH: "1" if on else "0"})

    def __enter__(self):
        self.patch.start()
        return self

    def __exit__(self, *_):
        self.patch.stop()


class Job:
    def __init__(self, subject):
        self.subject, self.record = subject, {}


def read(prompt, on):
    with Switch(on):
        subject = words.subject_of(prompt)
        said = words.picture_prompt(subject, words.DEFAULT_LEAD) if not subject.not_yet else None
        return {"subject": dict(subject.__dict__), "words": said,
                "seed": painter.seed_of(said) if said else None,
                "to_the_animal_painter": animal_pictures.is_animal(Job(subject)),
                "models": pipeline.job_models(Job(subject)),
                "size_asked": facts.wanted(subject, None)}


class ObjectsUnchanged(unittest.TestCase):
    def test_every_object_prompt_is_the_same_with_the_switch_off_and_on(self):
        for prompt in CONTROLS + ANIMAL_WORDED + OTHERS:
            off, on = read(prompt, False), read(prompt, True)
            self.assertIn(off["subject"]["kind"], ("object", "weapon"), prompt)
            self.assertFalse(off["to_the_animal_painter"] or on["to_the_animal_painter"], prompt)
            self.assertEqual(on["models"], tuple(credentials.OBJECT_MODELS), prompt)
            self.assertFalse(off["size_asked"], prompt)
            # The one field that may differ: whether an unlisted object's size is asked (only with the switch on).
            off.pop("size_asked"), on.pop("size_asked")
            self.assertEqual(off, on, prompt)

    def test_an_unlisted_objects_size_is_the_only_difference(self):
        asked = [prompt for prompt in CONTROLS + ANIMAL_WORDED + OTHERS if read(prompt, True)["size_asked"]]
        for prompt in asked:
            self.assertEqual(read(prompt, True)["subject"]["noun"], "", prompt)
        self.assertIn("a saddle", asked)
        self.assertNotIn("an old looking chair", asked)

    def test_the_object_limit_and_the_painter_named_are_as_released(self):
        from model_maker import question_judge

        self.assertEqual(question_judge.LIMIT, 0.5)
        self.assertEqual(credentials.PICTURE_MODELS, ("flux1-schnell",))
        self.assertEqual(pipeline.MODELS_USED, list(credentials.OBJECT_MODELS))


if __name__ == "__main__":
    unittest.main()
