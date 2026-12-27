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

from model_maker import animal_painter, processes

WINDOWS = processes.WINDOWS


FAKE_CHILD = textwrap.dedent('''
    import hashlib, json, os, sys, time
    request, out = sys.argv[sys.argv.index("--request") + 1], sys.argv[sys.argv.index("--out") + 1]
    root = os.path.dirname(os.path.dirname(out))
    sys.path[:0] = json.load(open(os.path.join(root, "paths")))  # PIL from the test's own Python (run with -I)
    from PIL import Image
    asked = json.load(open(request))
    how = open(os.path.join(root, "how")).read().strip()
    for place in (os.path.join(out, "child.pid"), os.path.join(root, "pid")):
        with open(place, "w") as said:
            said.write(str(os.getpid()))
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
        pids = pids() if callable(pids) else pids
        return subprocess.CompletedProcess(command, 0, "".join(f"{p}\n" for p in pids), "")


# A parent that paints with a child that sleeps, killed by the test once the child runs (the third ending).
KILLED_PARENT = textwrap.dedent('''
    import sys
    sys.path.insert(0, sys.argv[1])
    from model_maker import animal_painter
    root, under, child, weights = sys.argv[2:6]
    animal_painter.free_card_mb = lambda query=None: None  # no card asked: this test is about the processes
    animal_painter.paint([{"words": "an animal", "seed": 7}], weights, root, under, child=child)
''')


def gone(pid, seconds=30):
    """Whether process `pid` has ended within `seconds` (on Windows asked by its handle; elsewhere by signal 0)."""
    deadline = time.time() + seconds
    while time.time() < deadline:
        if WINDOWS:
            import ctypes

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.OpenProcess.restype = ctypes.c_void_p
            handle = kernel32.OpenProcess(0x00100000 | 0x1000, False, pid)  # SYNCHRONIZE | QUERY_LIMITED_INFORMATION
            if not handle:
                return True
            ended = kernel32.WaitForSingleObject(ctypes.c_void_p(handle), 0) == 0
            kernel32.CloseHandle(ctypes.c_void_p(handle))
            if ended:
                return True
        else:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return True
        time.sleep(0.2)
    return False


def environment_python(root):
    return os.path.join(root, ".venv-animals", *(("Scripts", "python.exe") if WINDOWS else ("bin", "python")))


class PainterFolder:
    """A folder with the second environment's Python and a made-up child in it, for the tests of a painter's process
    (the picture editor's too)."""

    @classmethod
    def setUpClass(cls):
        # On Windows the environment's Python is a real (empty) venv's, made once and copied into each test's folder:
        # its python.exe finds the Python it belongs to through pyvenv.cfg, as .venv-animals' does.
        cls.venv = None
        if WINDOWS:
            cls.venv = tempfile.mkdtemp()
            subprocess.run([sys.executable, "-m", "venv", "--without-pip", cls.venv], check=True, timeout=300)

    @classmethod
    def tearDownClass(cls):
        if cls.venv:
            shutil.rmtree(cls.venv, ignore_errors=True)

    def setUp(self):
        self.root = tempfile.mkdtemp()
        if WINDOWS:
            shutil.copytree(self.venv, os.path.join(self.root, ".venv-animals"))
        else:
            # The environment's Python: this test's own (a script, so the venv it belongs to is kept).
            os.makedirs(os.path.join(self.root, ".venv-animals", "bin"))
            with open(environment_python(self.root), "w") as file:
                file.write(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
            os.chmod(environment_python(self.root), 0o755)
        with open(os.path.join(self.root, "paths"), "w") as file:
            json.dump([path for path in sys.path if path], file)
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


class ThePainter(PainterFolder, unittest.TestCase):
    def paint(self, answers=None, **changes):
        return animal_painter.paint(self.pictures, self.weights, self.root, self.under, query=answers or Answers(),
                                    child=self.child, **changes)

    def assert_nothing_left(self):
        # The work folder goes in every ending; a failed painter's log is kept beside it (kept_log).
        self.assertEqual([f for f in os.listdir(self.under) if f != animal_painter.KEPT_LOG], [])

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
        self.assertEqual(seen["arguments"][:4], [environment_python(self.root), "-I", "-B", self.child])
        self.assertEqual(seen["arguments"][4], "--request")
        self.assertEqual(seen["arguments"][6], "--out")
        if WINDOWS:
            self.assertTrue(seen["creationflags"] & subprocess.CREATE_NEW_PROCESS_GROUP)
        else:
            self.assertTrue(seen["start_new_session"])
        self.assertIs(seen["stdin"], subprocess.DEVNULL)
        environment = seen["env"]
        self.assertFalse([k for k in environment if k.startswith(("PYTHON", "LD_"))])
        self.assertEqual((environment["HF_HUB_OFFLINE"], environment["CUDA_VISIBLE_DEVICES"]), ("1", "0"))
        self.assertTrue(environment["USERPROFILE" if WINDOWS else "HOME"].startswith(os.path.abspath(self.under)))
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

    def test_the_words_name_this_run_only_when_its_own_card_memory_is_the_cause(self):
        def smi(own, pid=os.getpid()):
            return lambda command, **_: subprocess.CompletedProcess(command, 0, f"{pid}, {own}\n", "")

        with self.assertRaisesRegex(animal_painter.Failed, r"11,709 MiB is free, and this model-maker run itself "
                                                           r"holds 194 MiB of the card from the objects it made"):
            animal_painter.room_on_card(11709, query=smi(194))
        for free, query in ((6000, smi(194)), (11709, smi(194, pid=os.getpid() + 1)), (11709, smi(50))):
            with self.subTest(free=free), self.assertRaisesRegex(animal_painter.Failed, r"is free\. Close other "
                                                                                       r"programs using the card"):
                animal_painter.room_on_card(free, query=query)
        animal_painter.room_on_card(11900, query=lambda *a, **k: self.fail("asked"))

    def test_without_the_environment_animals_are_not_set_up(self):
        os.remove(environment_python(self.root))
        with self.assertRaisesRegex(animal_painter.Failed, r"run (model-maker\.exe setup|\./setup\.sh) --with-animals"):
            self.paint()

    def test_a_failed_painter_leaves_its_whole_log_and_says_where(self):
        self.how("exit 4")
        with self.assertRaisesRegex(animal_painter.Failed, "its whole log: .*animal-painter-failed.log"):
            self.paint()
        self.assertEqual(os.listdir(self.under), [animal_painter.KEPT_LOG])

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
        self.assertTrue(gone(self.painter_pid()), "the painter itself (not only what was started) has ended")

    def painter_pid(self, seconds=60):
        """The fake painter's own process number, as it wrote it (on Windows the venv's python.exe starts it)."""
        place, deadline = os.path.join(self.root, "pid"), time.time() + seconds
        while time.time() < deadline:
            try:
                with open(place) as file:
                    return int(file.read())
            except (OSError, ValueError):
                time.sleep(0.1)
        self.fail("the painter never started")

    def test_cancelled_the_painter_itself_ends(self):
        self.how("sleep")
        test = self

        class Cancelled:
            """The started process, its wait cancelled (Ctrl+C) once the painter runs."""

            def __init__(self, process):
                self.process = process

            def __getattr__(self, name):
                return getattr(self.process, name)

            def wait(self, timeout=None):
                if timeout and timeout > 20:
                    test.painter_pid()
                    raise KeyboardInterrupt
                return self.process.wait(timeout=timeout)
        with self.assertRaises(KeyboardInterrupt):
            self.paint(popen=lambda *a, **k: Cancelled(subprocess.Popen(*a, **k)))
        self.assertTrue(gone(self.painter_pid()))
        self.assert_nothing_left()

    def test_when_model_maker_is_killed_the_painter_ends_too(self):
        self.how("sleep")
        package = os.path.dirname(os.path.dirname(os.path.abspath(animal_painter.__file__)))
        parent = subprocess.Popen([sys.executable, "-c", KILLED_PARENT, package, self.root, self.under, self.child,
                                   self.weights], stdin=subprocess.DEVNULL)
        try:
            pid = self.painter_pid()
        finally:
            parent.kill()
            parent.wait(timeout=30)
        self.assertTrue(gone(pid), "the painter outlived model-maker")

    def test_the_card_is_waited_for_with_the_painters_own_number(self):
        holding = []

        def popen(arguments, **options):
            holding.extend([["0"], []])
            return subprocess.Popen(arguments, **options)
        answers = Answers()
        answers.holding = holding
        with mock.patch.object(animal_painter, "on_card", wraps=animal_painter.on_card) as asked:
            self.paint(answers, popen=popen)
        self.assertEqual(asked.call_args_list[0].args[0], self.painter_pid())

    def test_it_waits_until_the_child_has_left_the_card(self):
        # The painter's own number (on Windows not the started python.exe's): asked when nvidia-smi is.
        answers = Answers()
        answers.holding = [lambda: [self.painter_pid()], lambda: [self.painter_pid()], []]
        self.paint(answers)
        self.assertEqual(sum("--query-compute-apps=pid" in c for c in answers.asked), 3)

    def test_a_work_folder_held_for_a_moment_is_still_removed(self):
        folder = os.path.join(self.under, "held")
        os.makedirs(folder)
        tries = []

        def rmtree(path, ignore_errors=False):
            tries.append(path)
            if len(tries) >= 3:  # held for the first two tries, as Windows holds a folder an ending process uses
                os.rmdir(path)
        with mock.patch.object(animal_painter.shutil, "rmtree", rmtree):
            self.assertTrue(animal_painter.removed(folder, seconds=5, sleep=lambda _: None))
        self.assertEqual(len(tries), 3)
        self.assertFalse(os.path.exists(folder))

    def test_a_child_that_keeps_the_card_fails_the_stage(self):
        with self.assertRaisesRegex(animal_painter.Failed, "still holds the graphics card"):
            animal_painter.wait_card_free(1234, seconds=0, query=Answers(holding=[[1234]] * 5), sleep=lambda _: None)


class OnEachSystem(unittest.TestCase):
    """What differs between Linux and Windows, asked of both on any system."""

    def test_the_set_up_command_is_the_systems_own(self):
        self.assertEqual(animal_painter.set_up_command(windows=False), "./setup.sh --with-animals")
        self.assertEqual(animal_painter.set_up_command(windows=True), "model-maker.exe setup --with-animals")

    def test_the_environments_python_is_looked_for_where_the_system_puts_it(self):
        root = tempfile.mkdtemp()
        try:
            for windows, words in ((False, r"\./setup\.sh --with-animals"), (True, r"model-maker\.exe setup --with-animals")):
                with self.assertRaisesRegex(animal_painter.Failed, words):
                    animal_painter.python_of(root, windows=windows)
            scripts = os.path.join(root, ".venv-animals", "Scripts")
            os.makedirs(scripts)
            open(os.path.join(scripts, "python.exe"), "w").close()
            self.assertEqual(animal_painter.python_of(root, windows=True), os.path.join(scripts, "python.exe"))
        finally:
            shutil.rmtree(root)

    def test_the_childs_environment_on_windows_has_what_windows_needs_and_nothing_inherited(self):
        outside = {"SystemRoot": r"C:\Windows", "PATH": r"C:\tools;C:\Python", "PYTHONPATH": r"C:\x",
                   "USERPROFILE": r"D:\profile", "CUDA_VISIBLE_DEVICES": "1", "APPDATA": r"D:\appdata",
                   "PROCESSOR_ARCHITECTURE": "AMD64", "COMSPEC": r"C:\Windows\cmd.exe"}
        environment = animal_painter.child_environment(r"C:\work", windows=True, environ=outside)
        self.assertEqual(environment["SystemRoot"], r"C:\Windows")
        self.assertEqual(environment["PATH"], os.path.join(r"C:\Windows", "System32"))
        self.assertEqual({environment[k] for k in ("TEMP", "TMP", "USERPROFILE", "APPDATA", "LOCALAPPDATA")},
                         {r"C:\work"})
        self.assertEqual((environment["SystemDrive"], environment["PROCESSOR_ARCHITECTURE"]), ("C:", "AMD64"))
        self.assertEqual(environment["CUDA_VISIBLE_DEVICES"], "1")
        self.assertEqual(environment["PYTORCH_CUDA_ALLOC_CONF"], "garbage_collection_threshold:0.8")
        self.assertFalse([k for k in environment if k.startswith(("PYTHON", "LD_", "COMSPEC"))])
        self.assertEqual(environment["USERNAME"], "model-maker")  # a fixed name, never the person's
        self.assertTrue(environment["TORCHINDUCTOR_CACHE_DIR"].startswith(r"C:\work"))
        self.assertEqual(set(environment), {"SystemRoot", "SystemDrive", "PATH", "TEMP", "TMP", "USERPROFILE",
                                            "APPDATA", "LOCALAPPDATA", "PROCESSOR_ARCHITECTURE", "USERNAME",
                                            "TORCHINDUCTOR_CACHE_DIR", "PYTORCH_CUDA_ALLOC_CONF",
                                            "CUDA_VISIBLE_DEVICES", "HF_HOME", "HF_HUB_OFFLINE",
                                            "TRANSFORMERS_OFFLINE", "CUDA_DEVICE_ORDER"})

    def test_the_childs_environment_on_linux_is_as_measured(self):
        environment = animal_painter.child_environment("/work", windows=False, environ={"PATH": "/opt/bin"})
        self.assertEqual((environment["PATH"], environment["HOME"], environment["TMPDIR"]), ("/usr/bin:/bin", "/work",
                                                                                          "/work"))
        self.assertEqual(environment["PYTORCH_CUDA_ALLOC_CONF"], "expandable_segments:True")
        self.assertNotIn("CUDA_VISIBLE_DEVICES", environment)


if __name__ == "__main__":
    unittest.main()
