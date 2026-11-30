"""An unlisted object's size asked of the language model (facts.py), behind the animal version's switch."""

import hashlib
import json
import os
import shutil
import tempfile
import tomllib
import unittest
from unittest import mock

import numpy as np
from PIL import Image

from model_maker import facts, object_checks as O, pipeline, render, words

from . import shapes
from .test_finish import painted_half

REPOSITORY = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", ".."))
SWITCHED_ON = {words.ANIMALS_SWITCH: "1"}
SWITCHED_OFF = {words.ANIMALS_SWITCH: "0"}
UNLISTED = "an iron birdcage"


def answer(**said):
    base = {"thing": "birdcage", "what": "a cage of iron bars for a bird", "big_as": "a shoe box", "longest_m": 0.45,
            "rests": facts.STANDS, "mirror": "yes", "left_and_right": "no", "held": "none", "opens": "doors",
            "living": "object", "animal_group": "none"}
    return {**base, **said}


class Asked:
    """Stands in for the language model: answers each prompt from `answers` and counts the questions."""

    def __init__(self, answers=None, unavailable=""):
        self.answers, self.unavailable, self.asked, self.closed = answers or {}, unavailable, [], 0

    def ask(self, prompt):
        self.asked.append(prompt)
        if self.unavailable:
            raise facts.Unavailable(self.unavailable)
        return self.answers.get(prompt, answer()), {"llama_tag": "b11600", "seconds": 14.6}

    def close(self):
        self.closed += 1


def settings_with(asker):
    settings = pipeline.Settings(verify=False)
    settings.facts_asker = asker
    return settings


class TheQuestion(unittest.TestCase):
    def test_the_words_and_schema_are_the_facts_trial_s(self):
        # The start of the sha256 of the facts trial's own request (tools/trial/facts_trial.py, branch object-facts
        # 72905c9), JSON with sorted keys: F0's counts belong to these words.
        measured = {"a wheelbarrow": "08719140a9c4", UNLISTED: "143650d460d1"}
        for prompt, digest in measured.items():
            body = json.dumps(facts.request_body(prompt), sort_keys=True)
            self.assertEqual(hashlib.sha256(body.encode()).hexdigest()[:len(digest)], digest, prompt)

    def test_an_answer_of_another_shape_is_not_used(self):
        self.assertTrue(facts.well_formed(answer()))
        self.assertFalse(facts.well_formed({**answer(), "big_as": "a bus"}))
        self.assertFalse(facts.well_formed({**answer(), "longest_m": "big"}))
        self.assertFalse(facts.well_formed({**answer(), "extra": 1}))
        self.assertFalse(facts.well_formed([answer()]))


class TheSize(unittest.TestCase):
    def test_the_metres_are_used_within_the_bounds_whatever_the_size_class(self):
        # The F0b ruling (18 Nov 2026): the size class no longer guards the metres; only 0.01-100 m does.
        self.assertEqual(facts.size_of(answer(big_as="a chair", longest_m=1.5)), (1.5, "the language model: 1.5 m, "
                                                                                       "its longest side"))
        size, why = facts.size_of(answer(big_as="a chair", longest_m=2.5))  # a hammock "as big as a chair"
        self.assertEqual(size, 2.5)
        self.assertTrue(why.startswith(facts.SOURCE_MODEL))
        for edge in (facts.LEAST_SIZE_M, facts.MOST_SIZE_M):
            self.assertEqual(facts.size_of(answer(big_as="a coin", longest_m=edge))[0], edge)
        for outside in (300, 100.01, 0.005, 0, -1):
            size, why = facts.size_of(answer(big_as="a house", longest_m=outside))
            self.assertEqual(size, words.UNKNOWN_SIZE_M, outside)
            self.assertIn("outside 0.01-100 m", why)
            self.assertFalse(why.startswith(facts.SOURCE_MODEL))


class SwitchedOff(unittest.TestCase):
    def test_nothing_is_asked_and_the_job_is_as_before(self):
        asker = Asked()
        with mock.patch.dict(os.environ, SWITCHED_OFF), tempfile.TemporaryDirectory() as folder:
            job = pipeline.Job(os.path.join(folder, "cage"), UNLISTED, settings=settings_with(asker))
        self.assertEqual(asker.asked, [])
        self.assertNotIn("facts", job.record)
        self.assertNotIn("size", job.record["subject"]["why"])
        self.assertEqual(job["size_m"], words.UNKNOWN_SIZE_M)


class SwitchedOn(unittest.TestCase):
    def test_an_unlisted_object_gets_the_model_s_size_asked_once_and_kept(self):
        asker = Asked({UNLISTED: answer(big_as="a shoe box", longest_m=0.45)})
        with mock.patch.dict(os.environ, SWITCHED_ON), tempfile.TemporaryDirectory() as folder:
            where = os.path.join(folder, "cage")
            job = pipeline.Job(where, UNLISTED, settings=settings_with(asker))
            self.assertEqual(job["size_m"], 0.45)
            self.assertEqual(job.record["facts"]["source"], facts.SOURCE_MODEL)
            self.assertEqual(job.record["facts"]["used"], ["size"])
            self.assertEqual(job.record["facts"]["answer"]["opens"], "doors")  # recorded, not used
            self.assertIn(facts.SOURCE_MODEL, job.record["subject"]["why"]["size"])
            # Made again from its folder (the same order, or the folder alone): its record, never a second question.
            again = pipeline.Job(where, UNLISTED, settings=settings_with(asker))
            pipeline.Job(where)
            self.assertEqual(again["size_m"], 0.45)
        self.assertEqual(asker.asked, [UNLISTED])

    def test_the_size_class_is_recorded_not_used(self):
        asker = Asked({UNLISTED: answer(big_as="a hand", longest_m=0.45)})
        with mock.patch.dict(os.environ, SWITCHED_ON), tempfile.TemporaryDirectory() as folder:
            job = pipeline.Job(os.path.join(folder, "cage"), UNLISTED, settings=settings_with(asker))
        self.assertEqual(job["size_m"], 0.45)
        self.assertEqual(job.record["facts"]["used"], ["size"])
        self.assertEqual(job.record["facts"]["source"], facts.SOURCE_MODEL)
        self.assertEqual(job.record["facts"]["answer"]["big_as"], "a hand")

    def test_a_size_outside_the_bounds_leaves_today_s_size_and_says_why(self):
        asker = Asked({UNLISTED: answer(big_as="a house", longest_m=250)})
        with mock.patch.dict(os.environ, SWITCHED_ON), tempfile.TemporaryDirectory() as folder:
            job = pipeline.Job(os.path.join(folder, "cage"), UNLISTED, settings=settings_with(asker))
        self.assertEqual(job["size_m"], words.UNKNOWN_SIZE_M)
        self.assertEqual(job.record["facts"]["used"], [])
        self.assertIn("outside 0.01-100 m", job.record["subject"]["why"]["size"])

    def test_without_the_model_today_s_size_and_why(self):
        asker = Asked(unavailable="the language model is not installed")
        with mock.patch.dict(os.environ, SWITCHED_ON), tempfile.TemporaryDirectory() as folder:
            job = pipeline.Job(os.path.join(folder, "cage"), UNLISTED, settings=settings_with(asker))
        self.assertEqual(job["size_m"], words.UNKNOWN_SIZE_M)
        self.assertIsNone(job.record["facts"]["answer"])
        self.assertIn("not installed", job.record["subject"]["why"]["size"])

    def test_listed_things_weapons_animals_several_things_and_a_given_size_are_never_asked(self):
        asker = Asked()
        with mock.patch.dict(os.environ, SWITCHED_ON), tempfile.TemporaryDirectory() as folder:
            for at, prompt in enumerate(("a wooden bench", "an old iron sword", "a red fox", "three iron birdcages",
                                         "a dragon")):
                pipeline.Job(os.path.join(folder, str(at)), prompt, settings=settings_with(asker))
            job = pipeline.Job(os.path.join(folder, "sized"), UNLISTED, 0.3, settings=settings_with(asker))
        self.assertEqual(asker.asked, [])
        self.assertEqual(job["size_m"], 0.3)

    def test_the_regression_set_s_words_give_the_same_jobs_switched_on(self):
        # Every case's prompt names a listed thing: switched on, nothing is asked and every size and reading is the
        # same as switched off (the plan: the objects' regression set must hold whole with the switch on).
        with open(os.path.join(REPOSITORY, "tools", "trial", "regression.toml"), "rb") as file:
            prompts = sorted({case["prompt"] for case in tomllib.load(file)["case"]})
        self.assertGreaterEqual(len(prompts), 20)
        asker = Asked()
        with tempfile.TemporaryDirectory() as folder:
            for at, prompt in enumerate(prompts):
                made = {}
                for name, switch in (("off", SWITCHED_OFF), ("on", SWITCHED_ON)):
                    with mock.patch.dict(os.environ, switch):
                        job = pipeline.Job(os.path.join(folder, f"{at}-{name}"), prompt,
                                           settings=settings_with(asker))
                    made[name] = (job["size_m"], job.record["subject"], "facts" in job.record)
                self.assertEqual(made["on"], made["off"], prompt)
        self.assertEqual(asker.asked, [])

    def test_a_stored_facts_file_is_read_first_and_written_with_each_answer(self):
        asker = Asked({"a brass weathervane": answer(big_as="a chair", longest_m=0.9)})
        with tempfile.TemporaryDirectory() as folder:
            stored = os.path.join(folder, "facts.json")
            with open(stored, "w") as file:
                json.dump({UNLISTED: answer(big_as="a shoe box", longest_m=0.5)}, file)
            with mock.patch.dict(os.environ, {**SWITCHED_ON, facts.FACTS_FILE: stored}):
                cage = pipeline.Job(os.path.join(folder, "cage"), UNLISTED, settings=settings_with(asker))
                vane = pipeline.Job(os.path.join(folder, "vane"), "a brass weathervane", settings=settings_with(asker))
            self.assertEqual((cage["size_m"], cage.record["facts"]["source"]), (0.5, facts.SOURCE_FILE))
            self.assertEqual((vane["size_m"], vane.record["facts"]["source"]), (0.9, facts.SOURCE_MODEL))
            self.assertEqual(asker.asked, ["a brass weathervane"])
            self.assertEqual(set(facts.stored_answers(stored)), {UNLISTED, "a brass weathervane"})

    def test_a_remade_report_uses_its_own_answer(self):
        settings = settings_with(Asked())
        settings.facts_answers = {UNLISTED: answer(big_as="a chair", longest_m=0.7)}
        with mock.patch.dict(os.environ, SWITCHED_ON), tempfile.TemporaryDirectory() as folder:
            job = pipeline.Job(os.path.join(folder, "cage"), UNLISTED, settings=settings)
        self.assertEqual((job["size_m"], job.record["facts"]["source"]), (0.7, facts.SOURCE_KEPT))
        self.assertEqual(settings.facts_asker.asked, [])

    def test_the_facts_are_in_the_sidecar_and_the_report(self):
        folder = tempfile.mkdtemp()
        try:
            with mock.patch.dict(os.environ, SWITCHED_ON):
                job = pipeline.Job(os.path.join(folder, "cage"), UNLISTED,
                                   settings=settings_with(Asked({UNLISTED: answer(big_as="a chair", longest_m=0.6)})))
            corners, triangles = shapes.chair()
            corners = O.set_down(corners, job["size_m"])
            mask = render.silhouette(corners, triangles, 20, 512)
            Image.fromarray(np.where(mask[..., None], 120, 210).astype(np.uint8).repeat(3, -1)).save(
                job.path("picture.png"))
            Image.fromarray(mask.astype(np.uint8) * 255).save(job.path("mask.png"))
            np.savez_compressed(job.path("shape.npz"), corners=corners, triangles=triangles)
            cloud = painted_half(corners, triangles)
            np.savez_compressed(job.path("painted.npz"), colours=np.full((len(corners), 3), 0.5), known=None,
                                cloud_points=cloud[0], cloud_normals=cloud[1], cloud_colours=cloud[2])
            pipeline.finish_stage([job], pipeline.Settings(texture=512, verify=False), report=lambda _: None)
            with open(job.path(f"{job['slug']}.provenance.json")) as file:
                provenance = json.load(file)
            self.assertEqual(provenance["facts"]["source"], facts.SOURCE_MODEL)
            self.assertEqual(provenance["size_m"], 0.6)
            with open(job.path("report", "report.html")) as file:
                self.assertIn("0.6 m: the language model: 0.6 m, its longest side", file.read())
        finally:
            shutil.rmtree(folder)


class TheRemakeOrder(unittest.TestCase):
    def test_a_report_s_kept_answer_goes_into_the_order(self):
        from model_maker import bug_report

        record = {"prompt": UNLISTED, "facts": {"asked": UNLISTED, "answer": answer()}}
        report = mock.Mock(record=record, sidecar={}, about={})
        self.assertEqual(bug_report.order_of(report).facts, {UNLISTED: answer()})
        report.record = {"prompt": UNLISTED, "facts": {"asked": UNLISTED, "answer": {"longest_m": 9}}}
        order = bug_report.order_of(report)
        self.assertIsNone(order.facts)
        self.assertTrue(any("not well formed" in note for note in order.notes))


if __name__ == "__main__":
    unittest.main()
