"""The picture editor's process, without a card: what it accepts, what the caller gives it and checks of it."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

from PIL import Image

from model_maker import picture_editor, picture_editor_child, registry

from .test_animal_painter import Answers, PainterFolder

BadRequest = picture_editor_child.shared.BadRequest


def request(**changes):
    picture = {"words": "from the front", "seed": 1, "from": "side.png", "file": "front.png"}
    return {"format": 1, "weights": os.path.abspath("/models/editor"), "settings": picture_editor.settings(),
            "given": ["side.png"], "pictures": [picture], **changes}


class TheRequest(unittest.TestCase):
    def test_a_picture_may_be_painted_from_one_asked_for_before_it(self):
        first = request()["pictures"][0]
        second = {**first, "from": "front.png", "file": "clean.png"}
        picture_editor_child.checked_request(request(pictures=[first, second]))
        with self.assertRaisesRegex(BadRequest, "not there yet"):
            picture_editor_child.checked_request(request(pictures=[second, first]))

    def test_bad_requests_are_refused(self):
        first = request()["pictures"][0]
        for bad in (request(given=["../side.png"]), request(given="side.png"),
                    request(settings={**picture_editor.settings(), "pipeline": "OtherPipeline"}),
                    request(settings={**picture_editor.settings(), "more": 1}),
                    request(pictures=[{**first, "file": "side.png"}]), request(pictures=[{**first, "file": "/x.png"}]),
                    request(pictures=[{k: v for k, v in first.items() if k != "from"}]), request(format=2)):
            with self.assertRaises(BadRequest):
                picture_editor_child.checked_request(bad)

    def test_the_child_starts_on_its_own_as_the_caller_starts_it(self):
        # With -I, as in its own environment: it finds the animal painter's process beside it and nothing else of ours.
        work = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, work)
        with open(os.path.join(work, "request.json"), "w") as file:
            json.dump(request(format=2), file)
        done = subprocess.run([sys.executable, "-I", "-B", picture_editor.CHILD_FILE, "--request",
                               os.path.join(work, "request.json"), "--out", work], capture_output=True, text=True,
                              timeout=120)
        self.assertEqual(done.returncode, 2, done.stderr)
        self.assertIn("picture editor: bad request", done.stderr)


class TheEditor(PainterFolder, unittest.TestCase):
    """Its process is run as the animal painter's (test_animal_painter.py); here only what differs."""

    def edited(self, **changes):
        asked = [{"words": "from the front", "seed": 1, "from": "side.png", "file": "front.png"},
                 {"words": "without whiskers", "seed": 2, "from": "front.png", "file": "clean.png"}]
        return picture_editor.edited(asked, {"side.png": Image.new("RGB", (1024, 1024), (9, 9, 9))}, self.weights,
                                     self.root, self.under, query=changes.pop("answers", None) or Answers(),
                                     child=self.child, **changes)

    def test_the_pictures_come_back_by_name(self):
        made, measures = self.edited()
        self.assertEqual(set(made), {"front.png", "clean.png"})
        self.assertIn("wall_seconds", measures)
        self.assertEqual(os.listdir(self.under), [])

    def test_its_failures_are_said_in_its_own_name(self):
        self.how("exit 3")
        with self.assertRaisesRegex(picture_editor.Failed, "^The picture editor ran out of card memory"):
            self.edited()
        self.how("exit 4")
        with self.assertRaisesRegex(picture_editor.Failed, "^The picture editor failed"):
            self.edited()
        self.assertEqual(os.listdir(self.under), [picture_editor.KEPT_LOG])

    def test_too_little_free_card_memory_is_said_before_it_starts(self):
        with self.assertRaisesRegex(picture_editor.Failed, "A front picture needs 10,700 MiB"):
            self.edited(answers=Answers(free="8000"))


class TheRegistry(unittest.TestCase):
    def test_it_is_registered_optional_and_fetched_only_when_asked_for(self):
        entry = registry.models()[picture_editor.settings()["registry_id"]]
        self.assertEqual((entry["licence"], entry["optional"], entry["on_request"]), ("Apache-2.0", "two-pictures", True))
        self.assertEqual(list(entry["folders"].values()), [picture_editor.settings()["folder"]])


if __name__ == "__main__":
    unittest.main()
