"""A line that names nothing model-maker knows is corrected before the make, and says so; --as-typed keeps it."""
import contextlib
import io
import json
import os
import shutil
import tempfile
import unittest
from unittest import mock

from model_maker import __main__ as command, pipeline, rough, words


class LineToMake(unittest.TestCase):
    def corrected(self, typed, as_typed=False):
        said = []
        return command.line_to_make(typed, as_typed, said.append), said

    def test_a_slip_is_corrected_and_said_once(self):
        self.assertEqual(self.corrected("a sowrd"), ("a sword", ['Corrected "a sowrd" to "a sword"']))

    def test_as_typed_keeps_the_line_and_says_nothing(self):
        self.assertEqual(self.corrected("a sowrd", as_typed=True), ("a sowrd", []))

    def test_a_line_the_reading_names_is_left_as_it_is(self):
        for line in ("an old looking chair", "an old iron sword", "a pair of boots"):
            self.assertEqual(self.corrected(line), (line, []), line)

    def test_a_line_refused_as_typed_stays_refused(self):
        self.assertEqual(self.corrected("a swastika"), ("a swastika", []))

    def test_a_name_painted_from_its_words_is_never_corrected(self):
        # "katana" is no word of the English list and one slip from "jacana", a bird; "umbrella stand" lost its stand.
        # Both are names the picture model is given words for, so they are meant as written (bar-katana-3).
        self.assertEqual(self.corrected("a katana"), ("a katana", []))
        self.assertEqual(self.corrected("PLEASE MAKE A KATANA"), ("PLEASE MAKE A KATANA", []))
        self.assertEqual(self.corrected("a umbrella stand"), ("a umbrella stand", []))
        for name in words.THING_PICTURE_WORDS:
            self.assertIsNone(rough.suggested_line(f"a {name}"), name)


class TheCommand(unittest.TestCase):
    def setUp(self):
        self.out = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.out)

    def jobs(self, argv):
        """The jobs the command would run for these words, and what it printed; no stage runs."""
        caught, said = [], io.StringIO()
        with mock.patch.object(pipeline, "run", lambda jobs, *_, **__: caught.extend(jobs)), \
                mock.patch.object(command, "settings_of", lambda args: pipeline.Settings(verify=False)), \
                contextlib.redirect_stdout(said):
            command.main(argv)
        return caught, said.getvalue()

    def record(self, job):
        with open(os.path.join(job.folder, "job.json")) as file:
            return json.load(file)

    def test_make_goes_on_with_the_corrected_line_and_keeps_both(self):
        (job,), said = self.jobs(["make", "a sowrd", "--out", self.out])
        self.assertEqual(said.splitlines()[0], 'Corrected "a sowrd" to "a sword"')
        self.assertEqual(said.count("Corrected"), 1)
        record = self.record(job)
        self.assertEqual((record["prompt"], record["typed"]), ("a sword", "a sowrd"))
        self.assertEqual(job.folder, pipeline.job_folder(self.out, "a sword"))
        self.assertEqual(job.subject.noun, "sword")

    def test_make_as_typed_makes_the_line_as_typed(self):
        (job,), said = self.jobs(["make", "a sowrd", "--as-typed", "--out", self.out])
        self.assertNotIn("Corrected", said)
        record = self.record(job)
        self.assertEqual(record["prompt"], "a sowrd")
        self.assertNotIn("typed", record)
        self.assertEqual(job.folder, pipeline.job_folder(self.out, "a sowrd"))

    def test_a_line_the_reading_names_keeps_its_record_as_before(self):
        (job,), said = self.jobs(["make", "an old iron sword", "--out", self.out])
        self.assertNotIn("Corrected", said)
        self.assertNotIn("typed", self.record(job))

    def test_batch_corrects_each_line_and_as_typed_keeps_them(self):
        prompts = os.path.join(self.out, "prompts.txt")
        with open(prompts, "w") as file:
            file.write("a sowrd\nan old looking chair\n")
        jobs, said = self.jobs(["batch", prompts, "--out", os.path.join(self.out, "corrected")])
        self.assertEqual([job["prompt"] for job in jobs], ["a sword", "an old looking chair"])
        self.assertEqual([job.record.get("typed") for job in jobs], ["a sowrd", None])
        self.assertEqual(said.count("Corrected"), 1)
        jobs, said = self.jobs(["batch", prompts, "--out", os.path.join(self.out, "typed"), "--as-typed"])
        self.assertEqual([job["prompt"] for job in jobs], ["a sowrd", "an old looking chair"])
        self.assertNotIn("Corrected", said)

    def test_the_help_shows_as_typed(self):
        for step in ("make", "batch"):
            shown = io.StringIO()
            with contextlib.redirect_stdout(shown), self.assertRaises(SystemExit):
                command.main([step, "--help"])
            self.assertIn("--as-typed", shown.getvalue(), step)


class TheReport(unittest.TestCase):
    def test_the_report_says_the_line_as_typed_only_when_corrected(self):
        from model_maker import report

        self.assertIn("\"a sowrd\"", report.typed_words({"prompt": "a sword", "typed": "a sowrd"}))
        self.assertEqual(report.typed_words({"prompt": "a sword"}), "")


if __name__ == "__main__":
    unittest.main()
