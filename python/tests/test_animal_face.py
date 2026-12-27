"""An animal's nose and eyes found by likeness, with made-up descriptions in place of DINOv2's (no model)."""
import unittest

import numpy as np
from PIL import Image, ImageDraw

from model_maker import animal_face

BACKDROP, FUR = (222, 222, 222), (168, 128, 92)
# The parts by their colour in the made-up pictures: a nose, an eye.
NOSE, EYE = (40, 30, 200), (30, 200, 40)


class ByColour:
    """Describes a patch by which part's colour it shows, as DINOv2 would by what it looks like."""

    known = [[np.array([1.0, 0, 0])], [np.array([0, 1.0, 0])], [np.array([0, 1.0, 0])], [np.array([1.0, 0, 0])]]
    in_front = animal_face.Finder.in_front

    def described(self, picture):
        side = animal_face.PATCHES * 4
        rgb = np.asarray(picture.convert("RGB").resize((side, side))).astype(float)
        near = [np.exp(-(np.abs(rgb - colour).max(-1) / 40) ** 2) for colour in (NOSE, EYE)]
        parts = np.stack([*near, np.full(near[0].shape, 0.05)], -1)
        parts = parts.reshape(animal_face.PATCHES, 4, animal_face.PATCHES, 4, 3).mean((1, 3))
        return parts / np.linalg.norm(parts, axis=-1, keepdims=True)


def dot(draw, place, radius, colour):
    draw.ellipse((place[0] - radius, place[1] - radius, place[0] + radius, place[1] + radius), fill=colour)


def pictures(looks_left):
    front, side = Image.new("RGB", (1024, 1024), BACKDROP), Image.new("RGB", (1024, 1024), BACKDROP)
    draw = ImageDraw.Draw(front)
    dot(draw, (512, 300), 170, FUR)
    draw.rectangle((380, 400, 640, 900), fill=FUR)
    for place, colour in (((512, 340), NOSE), ((452, 270), EYE), ((572, 270), EYE)):
        dot(draw, place, 18, colour)
    draw = ImageDraw.Draw(side)
    draw.rectangle((250, 420, 900, 640), fill=FUR)
    dot(draw, (230, 360), 110, FUR)
    dot(draw, (130, 380), 18, NOSE)
    dot(draw, (215, 330), 16, EYE)
    return front, side if looks_left else side.transpose(Image.FLIP_LEFT_RIGHT)


def in_whole(place, box):
    """A place on a head's picture, in the whole picture."""
    return [box[k] + place[k] / animal_face.SIDE * (box[2] - box[0]) for k in (0, 1)]


class Found(unittest.TestCase):
    def test_the_nose_and_the_eyes_are_found_in_both_pictures_whichever_way_it_looks(self):
        for looks_left in (True, False):
            _, _, record = animal_face.found(ByColour(), *pictures(looks_left))
            self.assertEqual(record["looks_left"], looks_left)
            for place, wanted in zip([record["nose"], *record["eyes"]], [(512, 340), (452, 270), (572, 270)]):
                np.testing.assert_allclose(in_whole(place, record["front_box"]), wanted, atol=12)
            for name, x, y in (("side_nose", 130, 380), ("side_eye", 215, 330)):
                np.testing.assert_allclose(in_whole(record[name], record["side_box"]),
                                           (x if looks_left else 1024 - x, y), atol=12)

    def test_a_box_over_the_picture_s_edge_goes_on_in_the_backdrop_s_colour(self):
        cut = animal_face.cropped(pictures(True)[0], (-200, -200, 312, 312))
        self.assertEqual((cut.size, cut.getpixel((5, 5))), ((1024, 1024), BACKDROP))


class TheExamples(unittest.TestCase):
    def test_the_file_holds_four_heads_four_parts_and_no_picture(self):
        parts = animal_face.examples()
        self.assertEqual([len(part) for part in parts], [4] * 4)
        for one in (one for part in parts for one in part):
            self.assertEqual(one.ndim, 1)
            self.assertAlmostEqual(float(np.linalg.norm(one)), 1, places=2)


if __name__ == "__main__":
    unittest.main()
