"""The step between an animal's pictures and its shape (two_pictures.py): what it asks of the picture editor, what it
leaves in the job, and what happens when it cannot run. A made-up editor and face finder; no card."""
import json
import os
import shutil
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image

from model_maker import credentials, ledger, picture_editor, pipeline, registry, two_pictures
from model_maker import __main__ as command
from model_maker.kept import Kept

from . import front_picture_shapes as shapes

FACE = {"nose": list(shapes.NOSE), "eyes": [[420.0, 480.0], [604.0, 480.0]], "width": shapes.WIDTH,
        "front_box": [256, 128, 768, 640], "side_box": [100, 200, 612, 712], "looks_left": True, "likeness": [0.7],
        "side_nose": [300.0, 600.0], "side_eye": [420.0, 480.0]}


class Editor:
    """Stands in for the picture editor: gives back plain fur heads, and keeps what it was asked."""

    def __init__(self, fails_on=None):
        self.runs, self.fails_on = [], fails_on

    def __call__(self, asked, given, weights, root, out):
        if self.fails_on == len(self.runs):
            raise picture_editor.Failed("The picture editor ran out of card memory.")
        self.runs.append((asked, given))
        return {p["file"]: shapes.fur_head(p["seed"]) for p in asked}, {
            "pictures": [{"card_allocated_mb": 10500, "card_reserved_mb": 10900}], "load_seconds": 9.0}


class Cutter:
    def __init__(self, folder, device=None):
        assert device == "cpu"

    def mask(self, picture):
        light = np.asarray(picture.convert("RGB")).astype(int)
        return np.abs(light - np.array(shapes.BACKDROP)).max(-1) > 12


class TheStep(unittest.TestCase):
    def setUp(self):
        self.out = tempfile.mkdtemp()
        self.settings = pipeline.Settings(models=self.out, verify=False, two_pictures=True)
        self.settings.verified = lambda model_id, *names, checked=None: [os.path.join(self.out, n) for n in names]
        self.said = []
        self.patches = [mock.patch.dict(os.environ, {"MODEL_MAKER_LEDGER": os.path.join(self.out, "ledger")}),
                        mock.patch("model_maker.animal_face.Finder", lambda folder: "finder"),
                        mock.patch("model_maker.animal_face.found", self.found),
                        mock.patch("model_maker.cutout.Cutter", Cutter)]
        for patch in self.patches:
            patch.start()
        self.no_face = set()

    def tearDown(self):
        for patch in self.patches:
            patch.stop()
        shutil.rmtree(self.out)

    def found(self, finder, front, side):
        if side.getpixel((0, 0))[0] in self.no_face:
            raise ValueError("no head found")
        # The front head shows whiskers.
        return shapes.with_lines(shapes.fur_head(), shapes.whisker_lines()), shapes.fur_head(), json.loads(
            json.dumps(FACE))

    def quick(self):
        """The slow picture work left out, for the tests that ask only what the step does around it."""
        for patch in (mock.patch("model_maker.clean_pictures.sharp_side",
                                 lambda picture, mask, head, box: picture.convert("RGBA")),
                      mock.patch.object(two_pictures, "whiskers_taken_off", lambda noun, head, cleaned, face: (
                          head, {"whole": [], "chin": [], "brow": [], "thin": False},
                          {"whole": 0, "chin": 0, "brow": 0}))):
            patch.start()
            self.addCleanup(patch.stop)

    def job(self, prompt, corner=222):
        """A job as the pictures stage leaves it; `corner` tells its picture from another's."""
        folder = pipeline.job_folder(self.out, prompt, two_pictures=True)
        job = pipeline.Job(folder, prompt, settings=self.settings)
        os.makedirs(job.path("pictures"), exist_ok=True)
        picture = np.asarray(shapes.fur_head()).copy()
        picture[0, 0] = corner
        for name in (job.path("pictures", "7.png"), job.path("picture.png")):
            Image.fromarray(picture).save(name)
        for name in (job.path("pictures", "7-mask.png"), job.path("mask.png")):
            Image.new("L", (1024, 1024), 255).save(name)
        job.record["picture"] = {"seed": 7, "painter": credentials.ANIMAL_PAINTER}
        return job

    def stage(self, jobs, editor):
        two_pictures.stage(jobs, self.settings, self.said.append, Kept(), edit=editor, root=self.out)

    def pixels(self, path):
        return np.asarray(Image.open(path).convert("RGB"))

    def test_a_cat_and_a_cow_in_two_runs_of_the_editor(self):
        cat, cow, chair = self.job("a cat"), self.job("a cow"), self.job("a wooden chair")
        editor = Editor()
        self.stage([cat, cow, chair], editor)
        fronts, heads = editor.runs
        self.assertEqual([p["seed"] for p in fronts[0]], [1, 1])
        self.assertIn("this same cat", fronts[0][0]["words"])
        # Only the cat has whiskers to take off, and every picture is painted from one that is there by then.
        self.assertEqual(len(heads[0]), len(two_pictures.FRONT_CLEANED) + len(two_pictures.SIDE_CLEANED))
        there = set(heads[1])
        for picture in heads[0]:
            self.assertIn(picture["from"], there)
            self.assertNotIn(picture["file"], there)
            there.add(picture["file"])
        self.assertTrue(two_pictures.used(cat.record) and two_pictures.used(cow.record))
        self.assertNotIn("two_pictures", chair.record)
        self.assertEqual({w["side"] for w in two_pictures.remembered_whiskers(cat)["whiskers"]}, {-1, 1})
        self.assertIsNone(two_pictures.remembered_whiskers(cow))
        for job in (cat, cow):
            references = two_pictures.references(job)
            self.assertEqual(references.front.mode, "RGBA")
            self.assertEqual(references.sharp_side.size, (3072, 3072))
            self.assertEqual(references.side_eye, [(100 + 420 / 2) / 1024, (200 + 480 / 2) / 1024])
        # The picture as painted is kept as it was.
        self.assertTrue((self.pixels(cat.path("pictures", "7.png")) == self.pixels(chair.path("picture.png"))).all())

    def test_a_dog_is_also_asked_for_without_its_black_hairs(self):
        names = [name for name, *_ in two_pictures._Work(self.job("a dog")).cleaning()]
        self.assertEqual(len(names), len(set(names)))
        self.assertTrue({"front-7", "front-8"} <= set(names))

    def test_its_pictures_name_the_editor_beside_the_painter(self):
        self.quick()
        cow = self.job("a cow")
        self.stage([cow], Editor())
        kinds = credentials.job_pictures(cow.folder)
        self.assertIn("flux2-klein-4b", kinds[cow.path("picture.png")][1])
        self.assertIn("ernie-image-turbo", kinds[cow.path("two-pictures", "front.png")][1])
        self.assertNotIn("flux2-klein-4b", kinds[cow.path("pictures", "7.png")][1])
        self.assertEqual(pipeline.job_models(cow)[:2], ("ernie-image-turbo", "flux2-klein-4b"))
        # Every picture this step wrote is one model-maker knows, so none stays unsigned.
        self.assertEqual({n for n in os.listdir(cow.path("two-pictures")) if n.endswith(".png")},
                         {os.path.basename(p) for p in kinds if os.sep + "two-pictures" + os.sep in p})

    def test_one_animal_that_fails_is_made_from_its_side_and_the_other_goes_on(self):
        self.quick()
        self.no_face = {99}
        cow, goat = self.job("a cow", corner=99), self.job("a goat")
        before = self.pixels(cow.path("picture.png"))
        self.stage([cow, goat], Editor())
        self.assertEqual(cow.record["two_pictures"], {"used": False, "why": "ValueError: no head found"})
        self.assertFalse(cow.set_aside)
        self.assertTrue((self.pixels(cow.path("picture.png")) == before).all())
        self.assertTrue(two_pictures.used(goat.record))
        self.assertTrue(any("made from its side picture alone (ValueError: no head found)" in line
                            for line in self.said))

    def test_when_the_editor_cannot_run_the_animal_waits_and_the_same_command_tries_again(self):
        self.quick()
        for run, prompt in ((0, "a cougar"), (1, "a cat")):
            cat, chair = self.job(prompt), self.job("a wooden chair")
            self.stage([cat, chair], Editor(fails_on=run))
            self.assertNotIn("two_pictures", cat.record)
            self.assertTrue(cat.set_aside and not chair.set_aside)
            self.assertIn("card memory", cat.record["status"])
            self.assertIn("the same command tries again", cat.record["status"])
            # The same command: the job read again from its folder. What was painted before is not painted again.
            again, editor = pipeline.Job(cat.folder, prompt, settings=self.settings), Editor()
            self.stage([again], editor)
            self.assertTrue(two_pictures.used(again.record))
            self.assertEqual(len(editor.runs), 2 - run)
            done = Editor()
            self.stage([again], done)      # done: nothing is asked
            self.assertEqual(done.runs, [])

    def test_a_kept_picture_that_cannot_be_read_counts_as_missing(self):
        job = mock.Mock(folder=self.out)
        with mock.patch.object(two_pictures, "path", lambda job, name: os.path.join(self.out, name)):
            self.assertIsNone(two_pictures._kept(job, "front.png"))
            with open(os.path.join(self.out, "front.png"), "wb") as broken:
                broken.write(b"not a picture")
            self.assertIsNone(two_pictures._kept(job, "front.png"))
            Image.new("RGB", (8, 8)).save(os.path.join(self.out, "front.png"))
            self.assertEqual(two_pictures._kept(job, "front.png").size, (8, 8))

    def test_any_other_failure_costs_only_the_front_picture(self):
        self.quick()

        def full(*args, **kinds):
            raise OSError(28, "No space left on device")

        for where in ("model_maker.animal_face.Finder", "model_maker.cutout.Cutter"):
            goat = self.job("a goat" if "Finder" in where else "a sheep")
            with mock.patch(where, full):
                self.stage([goat], Editor())
            self.assertIn("No space left", goat.record["two_pictures"]["why"])
            self.assertFalse(goat.set_aside)
        horse = self.job("a horse")
        self.stage([horse], full)                      # the editor's own work folder
        self.assertIn("No space left", horse.record["two_pictures"]["why"])
        # One animal's picture that cannot be saved does not cost the other's.
        cow, pig = self.job("a cow"), self.job("a pig")
        saved = two_pictures._saved
        with mock.patch.object(two_pictures, "_saved",
                               lambda job, *rest: full() if job is cow else saved(job, *rest)):
            self.stage([cow, pig], Editor())
        self.assertFalse(cow.record["two_pictures"]["used"])
        self.assertTrue(two_pictures.used(pig.record))

    def test_when_nothing_can_be_written_the_job_is_set_aside_and_the_batch_goes_on(self):
        self.quick()
        self.no_face = {99}
        cow, goat = self.job("a cow", corner=99), self.job("a goat")
        with mock.patch.object(cow, "save", side_effect=OSError(28, "No space left on device")):
            self.stage([cow, goat], Editor())
        self.assertTrue(cow.set_aside)
        self.assertNotIn("two_pictures", cow.record)
        self.assertTrue(two_pictures.used(goat.record))
        self.assertTrue(any("No space left" in line for line in self.said))

    def test_a_refused_file_is_named_and_the_animal_is_not_made(self):
        for bad, name in (("flux2-klein-4b", "the picture editor"), ("birefnet", "BiRefNet")):
            def verified(model_id, *names, checked=None):
                if model_id == bad:
                    raise registry.RefusedFile(f"{model_id}.safetensors: its sha256 is not the registry's")
                return [self.out]

            cat, chair = self.job("a cat" if bad == "birefnet" else "a dog"), self.job("a wooden chair")
            self.settings.verified = verified
            with mock.patch.object(two_pictures, "not_ready", return_value=""):
                two_pictures.asked_for([cat, chair], self.settings, self.said.append, set())
            self.assertIn(f"needs {name}, whose files", cat.record["status"])
            self.assertTrue(cat.set_aside and not chair.set_aside)
            self.assertNotIn("two_pictures", cat.record)
        self.assertEqual(sum("made as always: a wooden chair" in line for line in self.said), 2)


class ALaterStepFails(unittest.TestCase):
    """The shape's and the paint's steps of the second picture: one that fails never costs the animal."""

    def setUp(self):
        self.out = tempfile.mkdtemp()
        self.said = []
        self.job = pipeline.Job(pipeline.job_folder(self.out, "a cow", two_pictures=True), "a cow")
        self.job.record.update({"shape": {}, "paint": {"six_views": {"kept_seed": 1}},
                                "two_pictures": {"used": True, "side_eye": [0.3, 0.3]}})
        self.shape = {"corners": np.eye(3, dtype=np.float32), "triangles": np.array([[0, 1, 2]]),
                      "nostrils": np.zeros((0, 3))}

    def tearDown(self):
        shutil.rmtree(self.out)

    def test_a_refused_skeleton_leaves_the_shape_and_the_paint_as_made(self):
        np.savez(self.job.path("shape-7.npz"), corners=self.shape["corners"], triangles=self.shape["triangles"])
        refused = {"refused": "its front and hind feet cannot be told apart"}
        cloud, views = (np.zeros((2, 3)),) * 3, {"view_of": np.zeros(2, np.int8)}
        with mock.patch("model_maker.skeleton_report.skeleton_of", return_value=refused), \
                mock.patch.object(two_pictures, "references", return_value=None):
            pipeline.shape_put_right(self.job, 7, self.said.append)(self.job.path("shape.npz"))
            after = pipeline.painted_from_front(self.job, None, self.shape, None, cloud, views,
                                                pipeline.Settings(models=self.out, verify=False), self.said.append)
        made = np.load(self.job.path("shape.npz"))
        self.assertTrue((made["corners"] == self.shape["corners"]).all())
        self.assertEqual(len(made["nostrils"]), 0)
        self.assertTrue(after[0] is cloud and after[1] is views and after[2] is False)
        for record in (self.job.record["shape"]["head_fixes"], self.job.record["paint"]["from_front"]):
            self.assertEqual(record, {"why": refused["refused"]})
        self.assertEqual(sum(refused["refused"] in line for line in self.said), 2)

    def test_views_that_cannot_be_joined_are_left_out(self):
        view_of = np.array([0, 5, 6, 11, -1], np.int8)      # the body's, the head's own, the touch-up's
        paint = {"colours": np.zeros((3, 3)), "cloud_points": np.arange(15.0).reshape(5, 3),
                 "cloud_normals": np.zeros((5, 3)), "cloud_colours": np.zeros((5, 3)),
                 "cloud_from": np.zeros(5, np.int16), "cloud_view": view_of, "view_directions": np.zeros((12, 3))}
        with mock.patch("model_maker.paint_join.joined", side_effect=ValueError("no points")):
            out = pipeline.joined_on_the_head(self.job, paint, self.shape, None, self.said.append)
        self.assertEqual(out["cloud_view"].tolist(), [0, 5, -1])
        self.assertEqual((len(out["cloud_points"]), len(out["view_directions"])), (3, 6))
        self.assertNotIn("chosen", out)
        self.assertEqual(self.job.record["paint"]["joined"], {"why": "ValueError: no points"})

    def test_the_eyes_and_the_head_s_end_reach_the_joining(self):
        self.job.record["shape"]["head_end"] = {"at": -1.0, "eye_beyond_feet": -1.7}
        with mock.patch.object(pipeline, "eyes_matched", return_value=["an eye"]), \
                mock.patch("model_maker.paint_join.joined", return_value=("joined", {})) as joined:
            pipeline.joined_on_the_head(self.job, {}, self.shape, None, self.said.append)
        self.assertEqual(joined.call_args.args[-2:], (["an eye"], -1.0))

    def test_eyes_that_cannot_be_measured_are_said(self):
        with mock.patch("model_maker.paint_join.joined", return_value=("joined", {})) as joined:
            pipeline.joined_on_the_head(self.job, {}, self.shape, None, self.said.append)
        self.assertEqual(joined.call_args.args[-2:], ((), None))
        self.assertIn("why", self.job.record["paint"]["eyes_matched"])
        self.assertEqual(sum("the eyes are not measured" in line for line in self.said), 1)

    def test_the_head_s_end_is_kept_and_an_eye_between_the_feet_is_said(self):
        Image.new("L", (4, 4), 255).save(self.job.path("mask.png"))
        for beyond, at in ((-1.7, -1.0), (0.4, None)):
            with mock.patch("model_maker.head_pass.eye_on_shape", return_value=np.zeros(2)), \
                    mock.patch("model_maker.skeleton_fitter.facing_by_eye", return_value=(at, beyond)):
                pipeline.head_end_measured(self.job, self.shape["corners"], None, self.said.append)
            self.assertEqual(self.job.record["shape"]["head_end"], {"at": at, "eye_beyond_feet": beyond})
            self.assertEqual(pipeline.head_end(self.job), at)
        self.assertEqual(sum("between the feet" in line for line in self.said), 1)

    def test_eyes_kept_by_the_side_view_come_from_its_picture(self):
        for eyes_from, asked in (("front", 0), ("side", 1)):
            with mock.patch("model_maker.paint_join.joined", return_value=("joined", {"eyes_from": eyes_from})), \
                    mock.patch.object(pipeline, "eyes_from_the_picture", return_value="eyes") as eyes:
                out = pipeline.joined_on_the_head(self.job, {}, self.shape, None, self.said.append)
            self.assertEqual((eyes.call_count, out), (asked, "eyes" if asked else "joined"))

    def test_eyes_that_cannot_be_laid_on_leave_the_painted_ones(self):
        paint = {"cloud_points": np.zeros((2, 3))}
        with mock.patch.object(two_pictures, "references", side_effect=OSError("no picture")):
            self.assertIs(pipeline.eyes_from_the_picture(self.job, paint, self.shape, self.said.append), paint)
        self.assertEqual(self.job.record["paint"]["eyes"], {"why": "OSError: no picture"})


class TheOption(unittest.TestCase):
    def setUp(self):
        self.out = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.out)

    def test_off_by_default_and_then_nothing_of_it_is_seen(self):
        settings = pipeline.Settings(models=self.out, verify=False)
        self.assertFalse(settings.two_pictures)
        self.assertNotIn("two_pictures", ledger.settings_of(settings))
        self.assertEqual(pipeline.job_folder("out", "a cat"), pipeline.job_folder("out", "a cat", two_pictures=False))
        self.assertNotEqual(pipeline.job_folder("out", "a cat"), pipeline.job_folder("out", "a cat", two_pictures=True))

    def test_the_option_reaches_the_settings_and_the_job_s_folder(self):
        asked = []

        def made(prompt, out, size, stands, symmetric, settings, stages, kept=None, typed=None):
            asked.append(settings)
            return 0, None

        with mock.patch.object(command, "made", made), mock.patch.object(command, "use_signing"):
            command.main(["make", "a cat", "--two-pictures", "--no-verify", "--out", self.out])
            command.main(["make", "a cat", "--no-verify", "--out", self.out])
        self.assertEqual([s.two_pictures for s in asked], [True, False])
        self.assertTrue(ledger.settings_of(asked[0])["two_pictures"])

    def test_only_a_four_legged_animal_s_folder_changes(self):
        prompts = os.path.join(self.out, "prompts.txt")
        with open(prompts, "w") as file:
            file.write("a cat\na wooden chair\n")
        with mock.patch.dict(os.environ, {"MODEL_MAKER_LEDGER": os.path.join(self.out, "ledger")}), \
                mock.patch.object(pipeline, "run") as run, mock.patch.object(command, "use_signing"):
            command.main(["batch", prompts, "--two-pictures", "--no-verify", "--out", self.out])
            command.main(["make", "a wooden chair", "--two-pictures", "--no-verify", "--out", self.out])
        cat, chair = (job.folder for job in run.call_args_list[0].args[0])
        self.assertEqual(cat, pipeline.job_folder(self.out, "a cat", two_pictures=True))
        self.assertEqual(chair, pipeline.job_folder(self.out, "a wooden chair"))
        self.assertEqual(run.call_args_list[1].args[0][0].folder, chair)

    def test_not_set_up_the_animal_is_not_made_and_the_run_says_what_to_do(self):
        settings = pipeline.Settings(models=self.out, verify=False, two_pictures=True)
        job = pipeline.Job(pipeline.job_folder(self.out, "a cat", two_pictures=True), "a cat", settings=settings)
        said = []
        with mock.patch.dict(os.environ, {"MODEL_MAKER_LEDGER": os.path.join(self.out, "ledger")}), \
                mock.patch.object(credentials, "current", return_value=mock.Mock(words="signed")), \
                mock.patch.object(pipeline, "pictures_stage", side_effect=AssertionError("painted all the same")):
            pipeline.run([job], settings, said.append)
        self.assertIn("--with-two-pictures", job.record["status"])


if __name__ == "__main__":
    unittest.main()
