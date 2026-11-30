"""How animal prompts are read (words.py, the animal version: docs/animals.md), against cases written before the table
of names (animal_word_cases.json): with the version switched on, at least 95 % of 200 animal prompts in the right
group; none of 200 object prompts, many holding an animal's name, read as an animal (switched on or off); the kinds
that come later and asked poses answered by name; switched off, every animal answered as before."""

import contextlib
import json
import os
import unittest
from unittest import mock

from model_maker import words

CASES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "animal_word_cases.json")
# The capability set (docs/animals.md), with each prompt's group.
CAPABILITY_SET = {
    "four-legged": ("a tabby cat", "a labrador dog", "a black and white cow", "a red deer stag"),
    "bird": ("a hen", "a pigeon", "a budgerigar", "a grey heron"),
    "fish": ("a salmon", "a clownfish", "a perch", "a blue shark"),
    "snake-or-lizard": ("a corn snake", "an adder", "a bearded dragon", "a green iguana"),
    "insect-or-spider": ("a ladybird", "a grasshopper", "a tarantula", "a dragonfly"),
}
# Each group's size for a name of the group alone (the animals plan: an unknown animal of a group gets it).
GROUP_SIZES_M = {"bird": 0.3, "fish": 0.4, "snake": 1.0, "lizard": 0.3, "insect": 0.03}
SHARE_RIGHT = 0.95


def cases():
    with open(CASES, encoding="utf-8") as file:
        return json.load(file)


@contextlib.contextmanager
def switched_on():
    """The switch on and every group made: how the five groups are read (the version released makes only GROUPS_MADE,
    and answers the others by their group's name; see as_released)."""
    with mock.patch.dict(os.environ, {words.ANIMALS_SWITCH: "1"}), \
            mock.patch.object(words, "GROUPS_MADE", tuple(words.GROUPS)):
        yield


def as_released():
    """The switch on, the groups made as this version makes them (GROUPS_MADE)."""
    return mock.patch.dict(os.environ, {words.ANIMALS_SWITCH: "1"})


def switched_off():
    return mock.patch.dict(os.environ, {words.ANIMALS_SWITCH: "0"})


def read_group(prompt):
    """The group an animal prompt is made in, or what it was read as instead."""
    subject = words.subject_of(prompt)
    if subject.kind != "animal":
        return f"{subject.kind} '{subject.noun}'"
    if subject.not_yet:
        return f"not made: {subject.not_yet}"
    return subject.group


class TheAnimalNamesAreReadInTheirGroups(unittest.TestCase):
    def test_at_least_95_in_100_animal_prompts_in_the_right_group(self):
        animals = cases()["animals"]
        self.assertEqual(len(animals), 200)
        with switched_on():
            wrong = {prompt: read_group(prompt) for prompt, group in animals if read_group(prompt) != group}
        right = len(animals) - len(wrong)
        self.assertGreaterEqual(right / len(animals), SHARE_RIGHT, f"{right} of {len(animals)} right; wrong: {wrong}")

    def test_the_capability_set_is_made_each_in_its_group(self):
        with switched_on():
            for group, prompts in CAPABILITY_SET.items():
                for prompt in prompts:
                    self.assertEqual(read_group(prompt), group, prompt)
            self.assertEqual(words.subject_of("a bearded dragon").plan, "lizard")
            self.assertEqual(words.subject_of("a tarantula").plan, "spider")
            self.assertEqual(words.subject_of("a dragonfly").plan, "insect")

    def test_a_made_animal_has_its_size_and_its_neutral_pose(self):
        with switched_on():
            cat = words.subject_of("a tabby cat")
            self.assertEqual((cat.noun, cat.size_m, cat.not_yet), ("cat", words.ANIMALS["cat"]["size_m"], ""))
            self.assertIn("four legs", cat.pose)
            with switched_off():
                self.assertIn(cat.pose, words.picture_prompt(cat))
            self.assertIn("four clear wings", words.subject_of("a dragonfly").pose)
            for name, size in GROUP_SIZES_M.items():
                self.assertEqual(words.subject_of(f"a {name}").size_m, size, name)

    def test_the_groups_own_pose_words_leave_it_made(self):
        with switched_on():
            for prompt, group in cases()["neutral"]:
                self.assertEqual(read_group(prompt), group, prompt)


class ThingsHoldingAnAnimalsNameStayThings(unittest.TestCase):
    def test_no_object_prompt_is_read_as_an_animal_switched_on_or_off(self):
        objects = cases()["objects"]
        self.assertEqual(len(objects), 200)
        for switch in (switched_on, switched_off):
            with switch():
                read = {prompt: words.subject_of(prompt) for prompt in objects}
            animals = {prompt: subject.noun for prompt, subject in read.items()
                       if subject.kind in ("animal", "character")}
            self.assertEqual(animals, {}, switch.__name__)

    def test_a_pike_alone_is_the_weapon_and_a_northern_pike_the_fish(self):
        with switched_on():
            self.assertEqual(words.subject_of("a pike").weapon_kind, "spear")
            self.assertEqual(read_group("a northern pike"), "fish")

    def test_names_that_are_also_things_are_not_animals_alone(self):
        self.assertEqual(set(words.ANIMAL_OR_THING) & set(words.ANIMAL_WORDS), set())

    def test_a_seahorse_is_no_horse(self):
        with switched_on():
            for prompt in ("a seahorse", "a sea horse"):
                subject = words.subject_of(prompt)
                self.assertEqual(subject.not_yet, words.ANIMAL_KINDS_LATER.format(kinds="Seahorses and sea dragons"),
                                 prompt)


class OtherAnimalsAreAnsweredByName(unittest.TestCase):
    def test_the_kinds_that_come_later_are_named(self):
        with switched_on():
            for prompt, kinds in cases()["later"]:
                subject = words.subject_of(prompt)
                self.assertEqual(subject.kind, "animal", prompt)
                self.assertTrue(subject.not_yet.startswith(kinds), (prompt, subject.not_yet))
                self.assertIn("come later", subject.not_yet, prompt)

    def test_an_asked_pose_is_answered_with_the_animal_to_ask_for(self):
        with switched_on():
            for prompt in cases()["poses"]:
                subject = words.subject_of(prompt)
                self.assertEqual(subject.kind, "animal", prompt)
                self.assertEqual(subject.not_yet, words.ANIMAL_POSES_LATER.format(one=words._article(subject.noun)),
                                 prompt)
            self.assertIn('Try "a cat"', words.subject_of("a sleeping cat").not_yet)

    def test_several_animals_or_an_animal_with_a_thing_are_answered(self):
        with switched_on():
            for prompt in ("two cats", "three horses", "wolves", "a dog and a cat", "geese", "a cat and a robin"):
                self.assertTrue(words.subject_of(prompt).not_yet.startswith("model-maker makes one animal"), prompt)
            for prompt in ("a dog with a basket", "a cat on a chair", "a lizard on a rock", "a goldfish in a bowl"):
                self.assertTrue(words.subject_of(prompt).not_yet.startswith("An animal with a thing"), prompt)
            for prompt in ("a cow with horns", "a three legged dog", "a cat with green eyes"):
                self.assertEqual(words.subject_of(prompt).not_yet, "", prompt)

    def test_a_plural_in_ves_of_an_animal_is_several_animals_switched_on(self):
        with switched_on():
            subject = words.subject_of("two calves")
            self.assertEqual((subject.kind, subject.not_yet), ("animal", words.SEVERAL_ANIMALS.format(one="a calf")))
        with switched_off():
            self.assertEqual(words.subject_of("two calves").not_yet, words.SEVERAL_THINGS.format(one="a calf"))

    def test_an_animal_not_named_is_asked_which(self):
        with switched_on():
            self.assertEqual(words.subject_of("an animal").not_yet, words.ANIMAL_NOT_NAMED)


class SwitchedOffEveryAnimalIsAnsweredAsBefore(unittest.TestCase):
    def test_every_animal_prompt_is_answered_animals_later(self):
        with switched_off():
            for prompt, _ in cases()["animals"] + cases()["later"]:
                subject = words.subject_of(prompt)
                self.assertEqual((subject.kind, subject.not_yet), ("animal", words.ANIMALS_LATER), prompt)
            for prompt in cases()["poses"]:
                self.assertEqual(words.subject_of(prompt).not_yet, words.ANIMALS_LATER, prompt)

    def test_the_switch_reads_plain_words(self):
        # On from 0.5.0: unset or empty is on; 0, off, no and false switch it off.
        for value, on in (("1", True), ("on", True), ("yes", True), ("TRUE", True), ("", True), ("0", False),
                          ("off", False), ("no", False), ("False", False)):
            with mock.patch.dict(os.environ, {words.ANIMALS_SWITCH: value}):
                self.assertEqual(words.animals_switched_on(), on, value)
        unset = {name: value for name, value in os.environ.items() if name != words.ANIMALS_SWITCH}
        with mock.patch.dict(os.environ, unset, clear=True):
            self.assertTrue(words.animals_switched_on(), "on when the variable is not set at all")

    def test_an_objects_picture_words_do_not_change(self):
        for prompt in ("an old looking chair", "a wooden barrel", "an old iron sword"):
            with switched_off():
                before = words.picture_prompt(words.subject_of(prompt))
            with switched_on():
                self.assertEqual(words.picture_prompt(words.subject_of(prompt)), before, prompt)


# The tuning animals (plan-after-030 "animals by group", the first look's 20 with "a pike fish"), each with its plan.
TUNING_ANIMALS = (("a brown horse", "four-legged"), ("a red fox", "four-legged"), ("a pig", "four-legged"),
                  ("a goat", "four-legged"), ("a robin", "bird"), ("a barn owl", "bird"), ("a mallard duck", "bird"),
                  ("a crow", "bird"), ("a brown trout", "fish"), ("a goldfish", "fish"), ("a pike fish", "fish"),
                  ("a carp", "fish"), ("a grass snake", "snake"), ("a green lizard", "lizard"), ("a gecko", "lizard"),
                  ("a viper", "snake"), ("a honeybee", "insect"), ("a stag beetle", "insect"),
                  ("a garden spider", "spider"), ("a butterfly", "insect"))
# The honeybee's words as painted in the A2 picture test (wording W3), whole.
HONEYBEE_AS_PAINTED_IN_A2 = (
    "lit evenly from every side like a catalogue scan, no shadow anywhere, floating in empty space with no floor and "
    "no ground shadow, on a seamless pale grey backdrop: one single object alone, the whole of it in view: a honeybee, "
    "standing still on its six legs, its body level, its legs spread, seen at a slant from above and in front, "
    "halfway between side-on and top-down, every leg visible and not overlapping, clean silhouette, true materials, "
    "crisp detail, no text, no signature, no hands, no people")


class AnimalsArePaintedInTheirPlansWords(unittest.TestCase):
    def test_every_body_plan_has_its_words(self):
        plans = {plan for group_plans in words.GROUPS.values() for plan in group_plans}
        self.assertEqual(set(words.ANIMAL_PICTURE_WORDS), plans)

    def test_switched_on_an_animal_is_said_in_its_plans_words_not_its_pose_and_the_object_view(self):
        with switched_on():
            for prompt, plan in TUNING_ANIMALS:
                subject = words.subject_of(prompt)
                self.assertEqual((subject.kind, subject.plan, subject.not_yet), ("animal", plan, ""), prompt)
                said = words.picture_prompt(subject)
                self.assertEqual(said, f"{words.LEAD} {prompt}, {words.ANIMAL_PICTURE_WORDS[plan]}, {words.STYLE}")
                self.assertNotIn(subject.pose, said, prompt)
                self.assertNotIn(words.OBJECT_VIEW, said, prompt)
            self.assertEqual(words.picture_prompt(words.subject_of("a honeybee")), HONEYBEE_AS_PAINTED_IN_A2)

    def test_switched_off_an_animals_picture_words_are_as_before(self):
        with switched_on():
            made = [words.subject_of(prompt) for prompt, _ in TUNING_ANIMALS]
        with switched_off():
            for subject in made:
                self.assertEqual(words.picture_prompt(subject),
                                 f"{words.LEAD} {subject.prompt}, {subject.pose}, {words.OBJECT_VIEW}, {words.STYLE}",
                                 subject.prompt)

    def test_a_pike_fish_is_the_fish_and_a_pike_alone_stays_the_weapon(self):
        with switched_on():
            self.assertEqual(words.subject_of("a pike fish").plan, "fish")
            self.assertTrue(words.subject_of("a pike").is_weapon)


class OnlyFourLeggedAnimalsAreMade(unittest.TestCase):
    """The version as it would be released: four-legged animals made (by the animal painter, chosen by the question
    judge, 21 Nov 2026); birds, fish, snakes and lizards, and insects and spiders read in their group and answered by
    its name, nothing made."""

    NOT_YET = {"bird": "Birds", "fish": "Fish", "snake-or-lizard": "Snakes and lizards",
               "insect-or-spider": "Insects and spiders"}

    def test_the_group_made_is_four_legged_animals(self):
        self.assertEqual(set(words.GROUPS_MADE), {"four-legged"})
        self.assertEqual(set(words.GROUP_NAMES), set(words.GROUPS))
        self.assertIn("this version makes four-legged animals.", words.ANIMAL_KINDS_LATER)

    def test_four_legged_animals_of_the_capability_set_are_made(self):
        with as_released():
            for prompt in CAPABILITY_SET["four-legged"]:
                self.assertEqual(read_group(prompt), "four-legged", prompt)
            for prompt in ("a sheep", "a wolf", "a staghound"):
                subject = words.subject_of(prompt)
                self.assertEqual((subject.kind, subject.plan, subject.not_yet), ("animal", "four-legged", ""), prompt)

    def test_the_other_groups_are_answered_by_their_name_and_not_made(self):
        with as_released():
            for group, kinds in self.NOT_YET.items():
                for prompt in CAPABILITY_SET[group]:
                    subject = words.subject_of(prompt)
                    self.assertEqual((subject.kind, subject.group), ("animal", group), prompt)
                    self.assertEqual(subject.not_yet, words.ANIMAL_KINDS_LATER.format(kinds=kinds), prompt)
                    self.assertTrue(subject.not_yet.startswith(f"{kinds} come later"), prompt)
                    self.assertIn("come later", subject.why["kind"], prompt)

    def test_every_name_of_the_table_in_another_group_is_answered_by_its_group(self):
        with as_released():
            for name, animal in words.ANIMALS.items():
                subject = words.subject_of(f"a {name}")
                if subject.kind != "animal" or subject.noun != name:
                    continue  # read as something else first (a likeness, a thing): the reading tests' business
                if animal["group"] in words.GROUPS_MADE:
                    self.assertNotEqual(subject.not_yet, words.ANIMAL_KINDS_LATER.format(
                        kinds=words.GROUP_NAMES[animal["group"]]), name)
                else:
                    self.assertEqual(subject.not_yet, words.ANIMAL_KINDS_LATER.format(
                        kinds=self.NOT_YET[animal["group"]]), name)

    def test_a_name_of_another_group_by_its_ending_is_answered_by_its_group(self):
        with as_released():
            for prompt, kinds in (("a songbird", "Birds"), ("a milksnake", "Snakes and lizards"),
                                  ("a whitefly", "Insects and spiders")):
                self.assertEqual(words.subject_of(prompt).not_yet, words.ANIMAL_KINDS_LATER.format(kinds=kinds),
                                 prompt)

    def test_a_pose_or_a_second_animal_is_answered_for_the_group_made_and_the_group_first_for_others(self):
        with as_released():
            self.assertEqual(words.subject_of("a sleeping cat").not_yet, words.ANIMAL_POSES_LATER.format(one="a cat"))
            self.assertEqual(words.subject_of("two cats").not_yet, words.SEVERAL_ANIMALS.format(one="a cat"))
            self.assertEqual(words.subject_of("a dog with a basket").not_yet, words.ANIMAL_WITH_THING.format(one="a dog"))
            for prompt in ("a flying eagle", "a coiled snake"):
                self.assertIn(" come later; this version makes four-legged animals.", words.subject_of(prompt).not_yet,
                              prompt)

    def test_kinds_after_the_five_groups_and_objects_are_as_before(self):
        with as_released():
            self.assertTrue(words.subject_of("a frog").not_yet.startswith("Frogs, toads"))
            self.assertEqual(words.subject_of("an animal").not_yet, words.ANIMAL_NOT_NAMED)
            self.assertEqual(words.subject_of("a stone statue of a horse").kind, "object")
            self.assertEqual(words.subject_of("a pike").weapon_kind, "spear")
        with switched_off():
            self.assertEqual(words.subject_of("a robin").not_yet, words.ANIMALS_LATER)


class UnknownNamesAreReadByTheirEnding(unittest.TestCase):
    def test_a_name_ending_in_a_groups_word_is_made_at_its_kinds_size(self):
        with switched_on():
            for prompt, plan in (("a songbird", "bird"), ("a hawfinch", "bird"), ("a whitefly", "insect"),
                                 ("a milksnake", "snake"), ("a staghound", "four-legged")):
                self.assertNotIn(prompt[2:], words.ANIMALS, prompt)
                subject = words.subject_of(prompt)
                self.assertEqual((subject.kind, subject.plan, subject.not_yet), ("animal", plan, ""), prompt)
                self.assertEqual(subject.size_m, words.PLAN_DEFAULT_SIZES_M[plan], prompt)
                self.assertIn("by its ending", subject.why["by_ending"], prompt)
            self.assertTrue(words.subject_of("an inchworm").not_yet.startswith("Worms and caterpillars"))
            self.assertTrue(words.subject_of("two songbirds").not_yet.startswith("model-maker makes one animal"))

    def test_things_and_words_with_such_an_ending_are_no_animals(self):
        for switch in (switched_on, switched_off):
            with switch():
                for prompt in ("a tomahawk", "a mohawk", "a sawhorse", "a clotheshorse", "a hobbyhorse", "a chopper",
                               "a selfish thing", "a humbug", "a fishhook", "a goldfinch feeder", "a mousehole",
                               "a dove grey vase", "a wolfhound collar"):
                    self.assertEqual(words.subject_of(prompt).kind, "object", (switch.__name__, prompt))
        self.assertFalse(words.is_animal_name("bookworm"))
        self.assertTrue(words.is_animal_name("songbird"))


class MoreThingsStayThings(unittest.TestCase):
    def test_apparatus_and_furniture_named_after_an_animal(self):
        for switch in (switched_on, switched_off):
            with switch():
                for prompt in ("a pommel horse", "a vaulting horse", "a clothes horse", "a cat scratching post",
                               "a pet rock", "a cattle grid", "a toy horse on wheels", "a statue of a horse"):
                    self.assertEqual(words.subject_of(prompt).kind, "object", (switch.__name__, prompt))

    def test_wood_before_an_animal_names_a_kind_and_wooden_a_likeness(self):
        with switched_on():
            self.assertEqual(read_group("a wood duck"), "bird")
            self.assertEqual(read_group("a wood ibis"), "bird")
            self.assertEqual(words.subject_of("a wooden duck").kind, "object")

    def test_a_word_for_animals_of_no_one_kind_is_asked_which(self):
        with switched_on():
            for prompt in ("a rodent", "a reptile", "a mammal", "a pet"):
                self.assertEqual(words.subject_of(prompt).not_yet, words.ANIMAL_NOT_NAMED, prompt)


class TheTable(unittest.TestCase):
    def test_every_name_has_a_plan_and_a_true_size(self):
        plans = {"four-legged", "bird", "fish", "snake", "lizard", "insect", "spider"}
        for name, animal in words.ANIMALS.items():
            self.assertIn(animal["plan"], plans, name)
            self.assertTrue(0.001 <= animal["size_m"] <= 12.0, name)
            self.assertTrue(animal["pose"], name)
        self.assertGreaterEqual(len(words.ANIMALS) + len(words.ANIMALS_LATER_BY_NAME), 300)

    def test_no_name_is_a_persons_word(self):
        self.assertEqual(set(words.ANIMAL_WORDS) & set(words.CHARACTER_WORDS), set())
        self.assertEqual(set(words.ANIMALS) & set(words.ANIMALS_LATER_BY_NAME), set())


if __name__ == "__main__":
    unittest.main()
