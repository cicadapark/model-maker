"""The picture editor, from model-maker's side: FLUX.2 [klein] 4B, which paints a picture again as the words ask.

It makes an animal's front picture from its side picture and takes the painted whiskers off a head
(two_pictures.py). It runs as the animal painter does (animal_painter.py): a process of its own
(picture_editor_child.py) in the animal painter's environment, started once for a list of pictures, everything it says
it made checked here."""

import json
import os
import subprocess
import time

from . import animal_painter
from .animal_painter import Failed

SETTINGS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "picture_editor.json")
CHILD_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "picture_editor_child.py")
NAME = "The picture editor"
KEPT_LOG = "picture-editor-failed.log"
# Measured on an RTX 3060: its process held at most 10,652 MiB of the card, for 1 picture and for 8 (PyTorch counted
# 10,506 MiB reserved, 10,017 allocated).
FREE_CARD_NEED_MB = 10_700
START_SECONDS = 300
SECONDS_A_PICTURE = 120


def settings():
    with open(SETTINGS_FILE) as file:
        return json.load(file)


def edited(asked, given, weights, root, under, popen=subprocess.Popen, query=None, child=CHILD_FILE):
    """The pictures `asked` ([{"words", "seed", "from", "file"}]), painted in their order in one run of the editor's
    process. `from` names one of `given` ({file name: PIL picture}) or a picture asked for earlier in the list.
    `weights`: its folder, already checked against the registry; `root`: model-maker's folder; `under`: the folder its
    work folder is made in. Returns ({file name: PIL picture}, the process's measures)."""
    python = animal_painter.python_of(root)
    editor_settings = settings()
    animal_painter.room_on_card(animal_painter.free_card_mb(query), FREE_CARD_NEED_MB, query, "A front picture")
    work = animal_painter.work_folder(under, "picture-editor-")
    try:
        for name, picture in given.items():
            picture.convert("RGB").save(os.path.join(work, name))
        started = time.time()
        animal_painter.child_run(
            NAME, python, child, work,
            {"format": 1, "weights": os.path.abspath(weights), "settings": editor_settings, "given": sorted(given),
             "pictures": asked},
            START_SECONDS + SECONDS_A_PICTURE * len(asked), under, popen, query, KEPT_LOG)
        made, result = animal_painter.checked_pictures(work, asked, editor_settings["side"], NAME)
        result["wall_seconds"] = round(time.time() - started, 1)
        return {picture["file"]: image for picture, image in made}, result
    finally:
        animal_painter.removed(work)


__all__ = ["Failed", "edited", "settings"]
