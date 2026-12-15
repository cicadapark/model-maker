"""An animal's pictures: the judge's choice at 0.90, its refusals in plain words, the order of events, and objects left
exactly as they were. A fake painter process, a fake cutter and a fake judge; no card."""
import contextlib
import json
import os
import shutil
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image

from model_maker import animal_painter, animal_pictures, device, pipeline, question_judge, words

# The real refusal, kept before TheStage stands in an NVIDIA computer for it.
ANIMAL_REFUSAL = device.animal_refusal

DATA = os.path.join(os.path.dirname(__file__), "data", "animal-choice-t3b.json")


class TheChoice(unittest.TestCase):
    def test_the_stored_scores_give_the_counts_choice_on_every_name(self):
        with open(DATA) as file:
            stored = json.load(file)
        for name, scores in stored["scores"].items():
            kept = animal_pictures.chosen({int(seed): share for seed, share in scores.items()})
            self.assertEqual(kept, stored["kept_at_0_90"][name], name)

    def test_a_tie_keeps_the_lower_seed_and_under_the_limit_none(self):
        self.assertEqual(animal_pictures.chosen({5: 0.95, 3: 0.95, 4: 0.2}), 3)
        self.assertIsNone(animal_pictures.chosen({5: 0.89, 3: 0.5}))
        self.assertEqual(animal_pictures.chosen({5: 0.90}), 5)

    def test_a_passing_picture_at_the_limit_is_kept_before_a_higher_one_that_fails(self):
        scores = {1: 0.99, 2: 0.95, 3: 0.97, 4: 0.5}
        self.assertEqual(animal_pictures.chosen(scores, passing={2, 3, 4}), 3)
        self.assertEqual(animal_pictures.chosen(scores, passing={2, 4}), 2)
        # none passing reaches the limit: the highest yes of all, as before (it then fails its checks)
        self.assertEqual(animal_pictures.chosen(scores, passing={4}), 1)
        self.assertEqual(animal_pictures.chosen(scores, passing=set()), 1)
        # the limit never moves: nothing at 0.90, nothing kept
        self.assertIsNone(animal_pictures.chosen({1: 0.89, 2: 0.6}, passing={1, 2}))

    def test_the_seeds_are_one_round_of_four_from_the_words(self):
        self.assertEqual(animal_pictures.seeds_of("some words"), animal_pictures.seeds_of("some words", 0))
        first = animal_pictures.seeds_of("some words")
        self.assertEqual(len(first), 4)
        self.assertEqual(animal_pictures.seeds_of("some words", 1)[0], first[0] + 4)


class TheFolder(unittest.TestCase):
    def test_the_painters_folder_in_the_map_is_the_one_setup_fills(self):
        """The folder map itself (the sums are not checked here): the stage's lookup of the animal painter's folder,
        as setup's download names it."""
        from model_maker import registry

        entry = registry.models()[animal_pictures.PAINTER_ID]
        settings = pipeline.Settings(models="/models", verify=False)
        self.assertEqual(settings.verified(animal_pictures.PAINTER_ID, animal_pictures.PAINTER_ID),
                         [os.path.join("/models", *entry["folders"].values())])


class Events(list):
    pass


class FakeKept:
    def __init__(self, events):
        self.events, self.checked = events, set()

    def closed(self, name):
        self.events.append(f"closed {name}")

    def cutter(self, settings):
        events = self.events

        class Cutter:
            def mask(self, picture):
                events.append("cut")
                mask = np.zeros((picture.height, picture.width), bool)
                mask[200:800, 200:800] = True
                return mask
        return Cutter()

    def state_judge(self, settings):
        raise AssertionError("SigLIP 2 is not downloaded in these tests")

    def done_with(self, stage):
        self.events.append(f"done with {stage}")

    def picture_painter(self, settings):
        raise AssertionError("the object painter must not be loaded for animals")


class FakeJudge:
    """Answers from a table {seed: share}; records when it starts and stops."""

    def __init__(self, events, shares):
        self.events, self.shares = events, shares

    def __call__(self, where):
        return self

    def __enter__(self):
        self.events.append("judge started")
        return self

    def __exit__(self, *_):
        self.events.append("judge stopped")

    def ask_or_restart(self, data, question):
        self.events.append("asked")
        seed = self.current.pop(0)
        return question_judge.Answer(self.shares.get(seed), 0.5, 0.5, "Yes")


def fake_paint(events):
    def paint(pictures, weights, root, under):
        events.append("painter process")
        made = [(dict(p, file=f"picture-{k:03d}.png"), Image.new("RGB", (1024, 1024), (90, 120, 150)))
                for k, p in enumerate(pictures)]
        measures = {"pictures": [{"card_allocated_mb": 10302, "card_reserved_mb": 11502}], "encode_seconds": 9.0,
                    "load_seconds": 20.0, "resident_peak_mb": 9000, "versions": {}, "card": "a card",
                    "wall_seconds": 200.0}
        return made, measures
    return paint


class TheStage(unittest.TestCase):
    def setUp(self):
        self.work = tempfile.mkdtemp()
        self.switch = mock.patch.dict(os.environ, {"MODEL_MAKER_ANIMALS": "1"})
        self.switch.start()
        self.settings = pipeline.Settings(models=os.path.join(self.work, "models"), verify=False)
        self.settings.verified = lambda *names, checked=None: [os.path.join(self.work, "models", "painter")]
        self.events = Events()
        self.found = mock.patch.object(question_judge, "found",
                                       lambda root, models: question_judge.Found(True, "s", "m", "v", ""))
        self.found.start()
        # The stage's own steps, as on a Linux computer with an NVIDIA card (the only one animals are made on).
        self.nvidia = mock.patch.object(device, "animal_refusal", lambda *_: None)
        self.nvidia.start()
        self.card = mock.patch.object(device, "current", lambda: device.Device("cuda"))
        self.card.start()

    def tearDown(self):
        self.card.stop()
        self.nvidia.stop()
        self.found.stop()
        self.switch.stop()
        shutil.rmtree(self.work)

    def job(self, prompt):
        return pipeline.Job(pipeline.job_folder(os.path.join(self.work, "batch"), prompt), prompt,
                            settings=self.settings)

    def run_stage(self, jobs, shares, paint=None):
        judge = FakeJudge(self.events, shares)
        seeds = []
        for job in jobs:
            seeds += animal_pictures.seeds_of(words.picture_prompt(job.subject, self.settings.lead))
        judge.current = list(seeds)
        animal_pictures.stage(jobs, self.settings, lambda line: None, FakeKept(self.events), keep_going=True,
                              root=self.work, judge_class=judge, paint=paint or fake_paint(self.events))
        return seeds

    def test_the_highest_yes_over_the_limit_is_kept_with_the_animal_painters_name(self):
        goose = self.job("a goose")
        seeds = animal_pictures.seeds_of(words.picture_prompt(goose.subject, self.settings.lead))
        self.run_stage([goose], {seeds[0]: 0.4, seeds[1]: 0.97, seeds[2]: 0.95, seeds[3]: 0.1})
        self.assertTrue(goose.has("picture.png"))
        record = goose.record["picture"]
        self.assertEqual((record["seed"], record["painter"], record["limit"], record["rounds"]),
                         (seeds[1], "ernie-image-turbo", 0.9, 1))
        self.assertEqual(sorted(record["scores"]), sorted(str(s) for s in seeds))
        self.assertEqual(record["painter_process"]["card_reserved_mb"], 11502)
        self.assertEqual(sorted(os.listdir(goose.path("pictures"))),
                         sorted([f"{s}.png" for s in seeds] + [f"{s}-mask.png" for s in seeds]))

    def test_a_missing_answer_refuses_the_animal(self):
        goose = self.job("a goose")
        self.run_stage([goose], {})  # every answer None
        self.assertTrue(goose.set_aside)
        self.assertEqual(goose.record["status"], f"not made: {animal_pictures.NOT_ALL_JUDGED}")
        self.assertFalse(goose.has("picture.png"))

    def test_none_over_the_limit_is_refused_in_plain_words(self):
        goose = self.job("a goose")
        seeds = animal_pictures.seeds_of(words.picture_prompt(goose.subject, self.settings.lead))
        self.run_stage([goose], {s: 0.8 for s in seeds})
        self.assertTrue(goose.set_aside)
        self.assertEqual(goose.record["status"], f"not made: {animal_pictures.NOT_KNOWN}")
        self.assertEqual(goose.record["picture"]["scores"], {str(s): 0.8 for s in seeds})
        self.assertFalse(goose.has("picture.png"))

    def test_off_linux_and_windows_or_without_an_nvidia_card_the_painter_is_never_started(self):
        for system, backend, said in (("linux", "cpu", "Animals need an NVIDIA card (CUDA)"),
                                      ("linux", "mps", "Animals need an NVIDIA card (CUDA)"),
                                      ("win32", "cpu", "Animals need an NVIDIA card (CUDA)"),
                                      ("darwin", "mps", "Animals are made on Linux or Windows"),
                                      ("darwin", "cuda", "Animals are made on Linux or Windows")):
            with self.subTest(system=system, backend=backend):
                goose = self.job(f"a goose on {system} {backend}")
                refusal = ANIMAL_REFUSAL(device.Device(backend), system=system)
                with mock.patch.object(device, "animal_refusal", lambda *_: refusal), \
                        mock.patch.object(device, "current", lambda: device.Device(backend)):
                    animal_pictures.stage([goose], self.settings, lambda line: None, FakeKept(self.events), True,
                                          root=self.work, paint=lambda *a: self.fail("painted"))
                self.assertTrue(goose.record["status"].startswith(f"not made: {said}"), goose.record["status"])
        self.assertNotIn("painter process", self.events)
        self.assertIsNone(ANIMAL_REFUSAL(device.Device("cuda"), system="linux"))
        self.assertIsNone(ANIMAL_REFUSAL(device.Device("cuda"), system="win32"))

    def test_without_the_judge_nothing_is_painted(self):
        goose = self.job("a goose")
        with mock.patch.object(question_judge, "found", lambda root, models: question_judge.Found(False, "", "", "",
                                                                                                    "not installed")):
            animal_pictures.stage([goose], self.settings, lambda line: None, FakeKept(self.events), True,
                                  root=self.work, paint=lambda *a: self.fail("painted"))
        self.assertEqual(goose.record["status"], f"not made: {animal_pictures.NEEDS_JUDGE}")

    def test_a_failed_painter_process_refuses_the_animals_and_never_paints_otherwise(self):
        goose = self.job("a goose")

        def broken(*_):
            raise animal_painter.Failed("The animal painter failed (exit 4): no such file")
        self.run_stage([goose], {}, paint=broken)
        self.assertEqual(goose.record["status"], "not made: The animal painter failed (exit 4): no such file")
        self.assertNotIn("cut", self.events)
        self.assertNotIn("judge started", self.events)

    def test_the_order_of_events_keeps_one_big_model_at_a_time(self):
        goose = self.job("a goose")
        seeds = animal_pictures.seeds_of(words.picture_prompt(goose.subject, self.settings.lead))
        self.run_stage([goose], {s: 0.95 for s in seeds})
        order = [e for e in self.events if e != "asked"]
        self.assertEqual(order[:2], ["closed picture painter", "painter process"])
        self.assertLess(order.index("painter process"), order.index("cut"))
        self.assertLess(max(i for i, e in enumerate(order) if e == "cut"), order.index("done with pictures"))
        self.assertLess(order.index("done with pictures"), order.index("judge started"))
        self.assertEqual(self.events.count("asked"), 4)


class ObjectsUntouched(unittest.TestCase):
    def setUp(self):
        self.work = tempfile.mkdtemp()
        self.switch = mock.patch.dict(os.environ, {"MODEL_MAKER_ANIMALS": "1"})
        self.switch.start()
        self.settings = pipeline.Settings(models=os.path.join(self.work, "models"), verify=False)

    def tearDown(self):
        self.switch.stop()
        shutil.rmtree(self.work)

    def test_a_mixed_batch_hands_the_objects_alone_to_their_own_path_and_the_animals_alone_to_theirs(self):
        jobs = [pipeline.Job(pipeline.job_folder(self.work, p), p, settings=self.settings)
                for p in ("an old looking chair", "a goose", "a stone statue of a dragon")]
        with mock.patch.object(pipeline, "needs_card"), \
                mock.patch.object(pipeline, "object_pictures") as objects, \
                mock.patch.object(animal_pictures, "stage") as animals:
            pipeline.pictures_stage(jobs, self.settings)
        self.assertEqual([j["prompt"] for j in objects.call_args[0][0]],
                         ["an old looking chair", "a stone statue of a dragon"])
        self.assertEqual([j["prompt"] for j in animals.call_args[0][0]], ["a goose"])

    def test_an_animal_only_run_never_reaches_the_object_painter(self):
        jobs = [pipeline.Job(pipeline.job_folder(self.work, "a goose"), "a goose", settings=self.settings)]
        with mock.patch.object(pipeline, "needs_card"), \
                mock.patch.object(pipeline, "object_pictures", side_effect=AssertionError("objects path")), \
                mock.patch.object(animal_pictures, "stage") as animals:
            pipeline.pictures_stage(jobs, self.settings)
        self.assertEqual(len(animals.call_args[0][0]), 1)

    def test_a_mixed_batch_paints_the_animals_pictures_before_the_objects(self):
        # The animal painter needs nearly a whole 12 GB card; once this process has used the card (the objects'
        # pictures), it keeps some memory there until it ends.
        jobs = [pipeline.Job(pipeline.job_folder(self.work, p), p, settings=self.settings)
                for p in ("a wooden chest", "a dog")]
        order = []
        with mock.patch.object(pipeline, "needs_card"), \
                mock.patch.object(pipeline, "object_pictures", lambda *a: order.append("objects")), \
                mock.patch.object(animal_pictures, "stage", lambda *a: order.append("animals")):
            pipeline.pictures_stage(jobs, self.settings)
        self.assertEqual(order, ["animals", "objects"])

    def test_an_objects_only_batch_keeps_the_picture_painter_for_all_its_objects(self):
        events = []

        class CountingKept(pipeline.Kept):
            def picture_painter(self, settings):
                events.append("picture painter loaded")
                return "painter"

            def cutter(self, settings):
                return "cutter"

            def done_with(self, stage):
                events.append(f"done with {stage}")

            def closed(self, name):
                events.append(f"closed {name}")

        jobs = [pipeline.Job(pipeline.job_folder(self.work, p), p, settings=self.settings)
                for p in ("a wooden chest", "an old looking chair", "a stone statue of a dragon")]
        with mock.patch.object(pipeline, "needs_card"), \
                mock.patch.object(pipeline, "model_present", lambda *a: False), \
                mock.patch.object(pipeline.ledger, "stage", lambda *a: contextlib.nullcontext({})), \
                mock.patch.object(pipeline, "picture_job", lambda job, *a: events.append(job["prompt"])), \
                mock.patch.object(animal_pictures, "stage", side_effect=AssertionError("animals path")):
            pipeline.pictures_stage(jobs, self.settings, report=lambda line: None, kept=CountingKept())
        self.assertEqual(events, ["picture painter loaded", "a wooden chest", "an old looking chair",
                                  "a stone statue of a dragon", "done with pictures"])

    def test_the_object_limit_and_note_are_unchanged(self):
        self.assertEqual(question_judge.LIMIT, 0.5)
        self.assertEqual(animal_pictures.LIMIT, 0.9)


if __name__ == "__main__":
    unittest.main()
