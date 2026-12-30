"""The side picture's eyes laid on a made-up head: found where the painted view shows them, clean, and nowhere else."""
import dataclasses
import unittest
from unittest import mock

import numpy as np
from PIL import Image, ImageDraw

from model_maker import head_pass, paint, picture_eyes
from model_maker.mesh_tools import corner_normals

from .test_head_pass import HEAD, animal

SKIN, PUPIL, BLACK = (220, 180, 170), (40, 60, 120), (5, 5, 5)
WIDTH = 60      # an eye's width in the picture's pixels
INSIDE = np.full((600, 600), 1e3)      # every pixel of the picture lies deep inside the animal's outline


def with_eye(size, at, width, drop=False):
    """Pale skin with an eye: a white, a pupil and its light; `drop`: a black drop beside it."""
    picture = Image.new("RGB", size, SKIN)
    draw = ImageDraw.Draw(picture)

    def spot(x, y, half, colour):
        draw.ellipse([at[0] + (x - half) * width, at[1] + (y - half) * width,
                      at[0] + (x + half) * width, at[1] + (y + half) * width], fill=colour)

    spot(0, 0, 0.42, (250, 250, 250))
    spot(0.04, 0, 0.27, PUPIL)
    spot(0.12, -0.1, 0.08, (255, 255, 255))
    if drop:
        spot(-0.9, 0.7, 0.15, BLACK)
    return picture


class AnEye(unittest.TestCase):
    def setUp(self):
        self.eye = picture_eyes._Eye(np.asarray(with_eye((600, 600), (300, 300), WIDTH, drop=True)) / 255,
                                     np.array([300.0, 300.0]), WIDTH, 1000.0, np.array([0.40, 0.78]), -1, INSIDE)
        self.box = head_pass.HeadBox(np.array([0.42, 0.75, 0.0]), 0.25, np.array([1.0, 0, 0]))
        self.dots = paint.SIDE * head_pass.VIEW_SHARE / (2 * self.box.half)

    def view(self, moved, side, other=None):
        """A painted side view whose eye lies `moved` eye widths from the expected place."""
        place = self.eye.expected + np.array(moved) * self.eye.size
        at = (384 + (place[0] - 0.42) * self.dots * side, 384 - (place[1] - 0.75) * self.dots)
        picture = with_eye((768, 768), at, self.eye.size * self.dots)
        return (picture if side > 0 else picture.transform(
            picture.size, Image.AFFINE, (-1, 0, 2 * at[0], 0, 1, 0))), place

    def test_it_is_found_where_each_side_view_shows_it(self):
        for side in (1, -1):
            view, place = self.view((1.6, -0.2), side)
            found, alike = picture_eyes._eye_in_view(view, side, self.eye, self.box)
            self.assertLess(np.abs(found - place).max(), 0.1 * self.eye.size)
            self.assertGreater(alike, 0.9)

    def test_the_picture_s_background_is_not_laid_on(self):
        outline = np.zeros((600, 600))
        outline[:, 300:] = np.arange(300)       # the animal lies to the right of the eye's middle
        eye = dataclasses.replace(self.eye, animal=outline)
        at = np.array([0.40, 0.78])
        places = np.array([at - [0.01, 0], at, at + [0.0005 * WIDTH * picture_eyes.EDGE, 0], at + [0.05, 0]])
        np.testing.assert_allclose(eye.on_animal(places, at), [0, 0, 0.5, 1], atol=0.06)

    def test_plain_skin_and_an_eye_too_high_are_no_eye(self):
        self.assertIsNone(picture_eyes._eye_in_view(Image.new("RGB", (768, 768), SKIN), 1, self.eye, self.box))
        self.assertIsNone(picture_eyes._eye_in_view(self.view((0, 2.5), 1)[0], 1, self.eye, self.box))

    def test_plain_fur_the_colour_of_the_animal_is_no_eye(self):
        fur = (210, 120, 40)
        picture = Image.new("RGB", (600, 600), fur)
        ImageDraw.Draw(picture).ellipse((288, 288, 312, 312), fill=(60, 35, 15))     # a small dark eye
        eye = dataclasses.replace(self.eye, picture=np.asarray(picture) / 255)
        plain = Image.new("RGB", (768, 768), fur)
        with mock.patch.object(picture_eyes, "ALIKE_IN_SHAPE", -1):
            self.assertIsNotNone(picture_eyes._eye_in_view(plain, 1, eye, self.box))
        self.assertIsNone(picture_eyes._eye_in_view(plain, 1, eye, self.box))

    def test_an_eye_near_the_edge_of_the_picture_loses_its_drop_too(self):
        for at in ((560, 300), (300, 560), (40, 40)):
            picture = np.asarray(with_eye((600, 600), at, WIDTH, drop=True)) / 255
            eye = picture_eyes._without_drops(dataclasses.replace(self.eye, picture=picture,
                                                                  middle=np.array(at, float)))
            row, column = int(at[1] + 0.7 * WIDTH), int(at[0] - 0.9 * WIDTH)
            if 0 <= row < 600 and 0 <= column < 600:
                self.assertGreater(eye.picture[row, column].min(), 0.5)
            self.assertEqual(eye.picture.shape, (600, 600, 3))

    def test_a_striped_coat_keeps_its_stripes(self):
        striped = np.asarray(with_eye((600, 600), (300, 300), WIDTH)).copy()
        stripes = (np.arange(600) // 12 % 3 == 0)[None, :] & (striped == SKIN).all(-1)
        striped[stripes] = BLACK
        eye = dataclasses.replace(self.eye, picture=striped / 255)
        self.assertIs(picture_eyes._without_drops(eye), eye)

    def test_a_dark_wrinkle_above_the_eye_is_no_drop(self):
        wrinkled = self.eye.picture.copy()
        middle, above = 300, int(300 - 1.2 * WIDTH)
        wrinkled[above:above + 4, middle - 20:middle + 20] = np.array(BLACK) / 255
        eye = dataclasses.replace(self.eye, picture=wrinkled)
        filled = picture_eyes._without_drops(eye)
        self.assertIsNot(filled, eye)                                                   # the drop below was filled
        np.testing.assert_array_equal(filled.picture[above:above + 4], wrinkled[above:above + 4])

    def test_the_drop_goes_and_the_eye_stays(self):
        clean = picture_eyes._without_drops(self.eye).picture
        self.assertLess(self.eye.picture[342, 246].max(), 0.05)
        self.assertLess(np.abs(clean[342, 246] - np.array(SKIN) / 255).max(), 0.08)
        self.assertTrue((clean[280:320, 280:320] == self.eye.picture[280:320, 280:320]).all())


class Blending(unittest.TestCase):
    def test_a_coat_of_black_and_white_patches_is_told_from_a_plain_one_in_shadow(self):
        light, animal = np.full((600, 600), 0.8), np.ones((600, 600), bool)
        shadow = light * np.linspace(0.6, 1, 600)[:, None]
        black_patch = np.where(np.arange(600) < 230, 0.05, light)
        for coat, patched in ((light, False), (shadow, False), (black_patch, True)):
            self.assertEqual(picture_eyes._is_patched(coat, animal, np.array([300.0, 300.0]), WIDTH), patched)
        # What is not the animal does not count.
        self.assertFalse(picture_eyes._is_patched(black_patch, black_patch > 0.5, np.array([300.0, 300.0]), WIDTH))


class OneSkin(unittest.TestCase):
    def test_an_ear_before_the_cheek_is_another_skin(self):
        depth = np.tile(np.linspace(0, 0.5, 40), (40, 1))      # a slanted cheek
        depth[:10, 25:] += 2                                    # an ear
        depth[30:, :5] = -np.inf                                # nothing there
        skin = picture_eyes._one_skin(depth, 0.3)
        self.assertFalse(skin[:10, 25:].any() or skin[30:, :5].any())
        self.assertEqual(skin.sum(), 40 * 40 - 10 * 15 - 10 * 5)


class OnTheHead(unittest.TestCase):
    def setUp(self):
        corners, triangles = (np.asarray(part) for part in animal()[:2])
        self.shape = corners.astype(float), triangles.astype(np.int64)
        self.box = head_pass.head_box(HEAD, self.shape[0])
        points, normals = self.shape[0], corner_normals(*self.shape)
        count = len(points)
        self.paint = {"cloud_points": points.astype(np.float32), "cloud_normals": normals.astype(np.float32),
                      "cloud_colours": np.full((count, 3), 0.8, np.float32), "cloud_from": np.zeros(count, np.int16),
                      "cloud_view": np.zeros(count, np.int8), "chosen": np.ones(count, bool),
                      "view_directions": np.zeros((12, 3))}
        self.eye = picture_eyes._Eye(np.asarray(with_eye((600, 600), (300, 300), WIDTH)) / 255,
                                     np.array([300.0, 300.0]), WIDTH, WIDTH / 0.03, np.array([0.42, 0.77]), -1, INSIDE)

    def laid(self, found):
        with mock.patch.object(picture_eyes.animal_head, "measured", return_value=HEAD), \
                mock.patch.object(picture_eyes, "_picture_eye", return_value=self.eye), \
                mock.patch.object(picture_eyes, "_eye_in_view", side_effect=found):
            return picture_eyes.laid_on_head(self.paint, *self.shape, {0: None, 2: None},
                                             Image.new("RGBA", (600, 600)), None, None, None)

    def test_both_sides_have_the_pupil_at_the_place_found_and_the_rest_is_untouched(self):
        place = np.array([0.42, 0.77])
        out, record = self.laid([(place, 0.9), (place, 0.8)])
        self.assertEqual(record, {"eyes_from_picture": 2, "alike": [0.9, 0.8]})
        lengths = {len(out[name]) for name in self.paint if name != "view_directions"}
        self.assertEqual(len(lengths), 1)
        for side in (1, -1):
            here = (out["cloud_points"][:, 2] * side > 0) & \
                (np.hypot(*(out["cloud_points"][:, :2] - place).T) < 0.15 * 0.03)
            self.assertGreater(here.sum(), 5)
            blue = out["cloud_colours"][here]
            self.assertTrue((blue[:, 2] - blue[:, 0] > 0.2).mean() > 0.8)
        far = np.hypot(*(self.paint["cloud_points"][:, :2] - place).T) > 0.08
        self.assertEqual((np.hypot(*(out["cloud_points"][:, :2] - place).T) > 0.08).sum(), far.sum())

    def test_it_takes_the_tone_of_the_paint_and_fades_into_it(self):
        self.paint["cloud_colours"][:] = np.array(SKIN) / 255 - 0.1
        place = np.array([0.42, 0.77])
        out, _ = self.laid([(place, 0.9), None])
        away = np.hypot(*(out["cloud_points"][:, :2] - place).T) / 0.03
        skin = (away > 0.6) & (away < picture_eyes.END) & (out["cloud_points"][:, 2] > 0)
        self.assertGreater(skin.sum(), 100)
        np.testing.assert_allclose(out["cloud_colours"][skin], np.tile(np.array(SKIN) / 255 - 0.1, (skin.sum(), 1)),
                                   atol=0.02)
        # Tones too far apart to be one light: the piece ends in a fade, with every shade between the two.
        self.paint["cloud_colours"][:] = 0.1
        out, _ = self.laid([(place, 0.9), None])
        red = out["cloud_colours"][skin][:, 0]
        for shade in np.linspace(0.2, 0.7, 6):
            self.assertLess(np.abs(red - shade).min(), 0.05)

    def test_a_patched_coat_keeps_its_paint(self):
        self.eye = dataclasses.replace(self.eye, patched=True)
        out, record = self.laid([])
        self.assertIs(out, self.paint)
        self.assertEqual(record["eyes_from_picture"], 0)
        self.assertTrue(record["patched_coat"])

    def test_the_picture_s_eye_is_expected_at_its_own_place_on_the_shape(self):
        corners, dots = self.shape[0], 600
        low, high = corners[:, :2].min(0), corners[:, :2].max(0)
        side = int(1.2 * dots * (high - low).max())
        start = side / 2 - (low + high) / 2 * dots * [1, -1]

        def in_picture(places):
            return places[:, :2] * [dots, -dots] + start

        mask = Image.new("L", (side, side))
        draw = ImageDraw.Draw(mask)
        for triangle in self.shape[1]:
            draw.polygon([tuple(at) for at in in_picture(corners[triangle])], fill=255)
        sharp = np.dstack([np.full((side, side, 3), 200), np.asarray(mask)]).astype(float)
        place = np.array([[0.42, 0.77]])
        eye = picture_eyes._picture_eye(sharp, in_picture(place)[0] / side, 300, corners, self.box, (0, 0, 1))
        np.testing.assert_allclose(eye.expected, place[0], atol=0.01)
        self.assertAlmostEqual(eye.scale / dots, 1, delta=0.02)
        self.assertFalse(eye.patched)

    def test_a_side_without_a_found_eye_keeps_its_paint(self):
        out, record = self.laid([None, None])
        self.assertIs(out, self.paint)
        self.assertEqual(record, {"eyes_from_picture": 0, "alike": [None, None]})


if __name__ == "__main__":
    unittest.main()
