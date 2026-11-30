"""The animal painter's parent side, with a fake child and a fake nvidia-smi (no card, no second environment)."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from unittest import mock

# Animals are made on Linux with an NVIDIA card only (device.animal_refusal refuses them elsewhere before any process
# starts); the painter's process uses POSIX process groups and the child imports `resource`, so these tests run there.
# Each test class is skipped elsewhere, so a run of this module alone still runs (and skips) its tests.
LINUX = sys.platform.startswith("linux")
ON_LINUX_ONLY = unittest.skipUnless(LINUX, "animals are made on Linux only (device.animal_refusal); this tests their "
                                    "painter's process")
if LINUX:
    from model_maker import animal_painter


FAKE_CHILD = textwrap.dedent('''
    import hashlib, json, os, sys, time
    from PIL import Image
    request, out = sys.argv[sys.argv.index("--request") + 1], sys.argv[sys.argv.index("--out") + 1]
    asked = json.load(open(request))
    how = open(os.path.join(os.path.dirname(os.path.dirname(out)), "how")).read().strip()
    if how == "sleep":
        time.sleep(60)
    if how.startswith("exit"):
        sys.exit(int(how.split()[1]))
    made = []
    for k, p in enumerate(asked["pictures"]):
        path = os.path.join(out, p["file"])
        side = 512 if how == "small" else asked["settings"]["side"]
        if not (how == "missing" and k == 1):
            Image.new("RGB", (side, side), (k * 40, 90, 160)).save(path)
        digest = hashlib.sha256(open(path, "rb").read()).hexdigest() if os.path.exists(path) else "0" * 64
        if how == "wrong-sum":
            digest = "f" * 64
        made.append({"file": p["file"], "seed": p["seed"], "sha256": digest, "seconds": 0.1,
                     "card_allocated_mb": 10302, "card_reserved_mb": 11502})
    json.dump({"format": 1, "pictures": made, "resident_peak_mb": 900}, open(os.path.join(out, "result.json"), "w"))
''')


class Answers:
    """nvidia-smi as a function: the free memory, and the compute processes (a list of pid lists, one per call)."""

    def __init__(self, free="12000", holding=None):
        self.free, self.holding, self.asked = free, list(holding or []), []

    def __call__(self, command, **_):
        self.asked.append(command)
        if "--query-gpu=memory.free" in command:
            return subprocess.CompletedProcess(command, 0, self.free + "\n", "")
        pids = self.holding.pop(0) if self.holding else []
        return subprocess.CompletedProcess(command, 0, "".join(f"{p}\n" for p in pids), "")


@ON_LINUX_ONLY
class ThePainter(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()
        os.makedirs(os.path.join(self.root, ".venv-animals", "bin"))
        # The environment's Python: this test's own (a script, so the venv it belongs to is kept).
        python = os.path.join(self.root, ".venv-animals", "bin", "python")
        with open(python, "w") as file:
            file.write(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
        os.chmod(python, 0o755)
        self.under = os.path.join(self.root, "batch")
        os.makedirs(self.under)
        self.child = os.path.join(self.root, "fake_child.py")
        with open(self.child, "w") as file:
            file.write(FAKE_CHILD)
        self.weights = os.path.join(self.root, "models", "painter")
        os.makedirs(self.weights)
        self.pictures = [{"words": "an animal", "seed": 7 + k} for k in range(4)]
        self.how("well")

    def tearDown(self):
        shutil.rmtree(self.root)

    def how(self, how):
        with open(os.path.join(self.root, "how"), "w") as file:
            file.write(how)

    def paint(self, answers=None, **changes):
        return animal_painter.paint(self.pictures, self.weights, self.root, self.under, query=answers or Answers(),
                                    child=self.child, **changes)

    def assert_nothing_left(self):
        self.assertEqual(os.listdir(self.under), [])

    def test_four_pictures_come_back_checked_and_the_work_folder_goes(self):
        made, result = self.paint()
        self.assertEqual([p["seed"] for p, _ in made], [7, 8, 9, 10])
        self.assertEqual({picture.size for _, picture in made}, {(1024, 1024)})
        self.assertEqual(result["pictures"][0]["card_reserved_mb"], 11502)
        self.assert_nothing_left()

    def test_a_relative_folder_to_work_under_still_paints(self):
        here = os.getcwd()
        os.chdir(self.root)
        try:
            made, _ = animal_painter.paint(self.pictures, self.weights, self.root, "batch", query=Answers(),
                                           child=self.child)
        finally:
            os.chdir(here)
        self.assertEqual(len(made), 4)
        self.assert_nothing_left()

    def test_the_child_gets_a_fixed_argument_list_and_a_clean_environment(self):
        seen = {}

        def popen(arguments, **options):
            seen.update(arguments=arguments, **options)
            return subprocess.Popen(arguments, **options)
        with mock.patch.dict(os.environ, {"PYTHONPATH": "/somewhere", "PYTHONSTARTUP": "/x.py", "LD_PRELOAD": "/y.so",
                                          "CUDA_VISIBLE_DEVICES": "0"}):
            self.paint(popen=popen)
        python = os.path.join(self.root, ".venv-animals", "bin", "python")
        self.assertEqual(seen["arguments"][:4], [python, "-I", "-B", self.child])
        self.assertEqual(seen["arguments"][4], "--request")
        self.assertEqual(seen["arguments"][6], "--out")
        self.assertTrue(seen["start_new_session"])
        self.assertIs(seen["stdin"], subprocess.DEVNULL)
        environment = seen["env"]
        self.assertFalse([k for k in environment if k.startswith(("PYTHON", "LD_"))])
        self.assertEqual((environment["HF_HUB_OFFLINE"], environment["CUDA_VISIBLE_DEVICES"]), ("1", "0"))
        self.assertTrue(environment["HOME"].startswith(self.under))
        self.assertNotIn("shell", seen)

    def test_the_card_checked_is_the_one_the_child_counts(self):
        answers = Answers(free="12000\n5000")
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "1"}):
            self.assertEqual(animal_painter.free_card_mb(answers), 5000)
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "GPU-1234"}):
            self.assertIsNone(animal_painter.free_card_mb(answers))
        self.assertEqual(animal_painter.child_environment("/w")["CUDA_DEVICE_ORDER"], "PCI_BUS_ID")

    def test_too_little_free_card_memory_is_said_and_nothing_starts(self):
        with self.assertRaisesRegex(animal_painter.Failed, r"An animal needs 11,900 MiB of free card memory; 6,000 MiB "
                                                           r"is free\. Close other programs using the card"):
            self.paint(Answers(free="6000"), popen=lambda *a, **k: self.fail("started"))
        self.assert_nothing_left()

    def test_without_the_environment_animals_are_not_set_up(self):
        os.remove(os.path.join(self.root, ".venv-animals", "bin", "python"))
        with self.assertRaisesRegex(animal_painter.Failed, r"run \./setup\.sh --with-animals"):
            self.paint()

    def test_each_wrong_ending_fails_in_plain_words_and_leaves_nothing(self):
        for how, words in (("exit 4", r"failed \(exit 4\)"), ("exit 3", "ran out of card memory"),
                           ("wrong-sum", "not the one it reported"), ("small", "is 512 x 512, not 1024 x 1024"),
                           ("missing", "did not make the picture for seed 8")):
            self.how(how)
            with self.assertRaisesRegex(animal_painter.Failed, words, msg=how):
                self.paint()
            self.assert_nothing_left()

    def test_over_its_time_limit_the_whole_group_is_stopped(self):
        self.how("sleep")
        began = time.time()
        with mock.patch.object(animal_painter, "START_SECONDS", 1), \
                mock.patch.object(animal_painter, "SECONDS_A_PICTURE", 0):
            with self.assertRaisesRegex(animal_painter.Failed, "did not finish in 1 s"):
                self.paint()
        self.assertLess(time.time() - began, 30)
        self.assert_nothing_left()

    def test_it_waits_until_the_child_has_left_the_card(self):
        holding = []

        def popen(arguments, **options):
            process = subprocess.Popen(arguments, **options)
            holding.extend([[process.pid], [process.pid], []])
            return process
        answers = Answers()
        answers.holding = holding
        self.paint(answers, popen=popen)
        self.assertEqual(sum("--query-compute-apps=pid" in c for c in answers.asked), 3)

    def test_a_child_that_keeps_the_card_fails_the_stage(self):
        with self.assertRaisesRegex(animal_painter.Failed, "still holds the graphics card"):
            animal_painter.wait_card_free(1234, seconds=0, query=Answers(holding=[[1234]] * 5), sleep=lambda _: None)


if __name__ == "__main__":
    unittest.main()
