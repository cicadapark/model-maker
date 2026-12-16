import os
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image
from skimage.color import lab2rgb, rgb2lab

from model_maker import paint, pipeline
from .test_view_agreement import BLACK, DIRECTIONS, WHITE, FakeJob, painted_round

SIDE = 32


def view(lightness, a=0.0, b=0.0, spread=4.0, seed=0):
    """A view: a pale grey backdrop round a square object of this median CIELAB L (varied by up to `spread`), as 0-1
    RGB."""
    rng = np.random.default_rng(seed)
    lab = np.zeros((SIDE, SIDE, 3))
    lab[..., 0] = 90.0
    inside = OBJECT
    lab[inside, 0] = lightness + rng.uniform(-spread, spread, int(inside.sum()))
    lab[inside, 1], lab[inside, 2] = a, b
    return np.clip(lab2rgb(lab), 0, 1)


OBJECT = np.zeros((SIDE, SIDE), bool)
OBJECT[8:24, 8:24] = True
OBJECTS = [OBJECT] * 6


def median_l(image):
    return float(np.median(rgb2lab(image)[..., 0][OBJECT]))


class LiftedTest(unittest.TestCase):
    def test_a_dark_side_view_is_lifted_to_the_others_median_colour_kept(self):
        images = [view(72, seed=0), view(40, a=12, b=20, seed=1), view(70, seed=2), view(68, seed=3),
                  view(75, seed=4), view(30, seed=5)]
        out, record = paint.lifted(images, OBJECTS)
        others = float(np.median([median_l(images[k]) for k in (0, 2, 3)]))
        self.assertAlmostEqual(median_l(out[1]), others, delta=0.5)
        self.assertEqual([r["view"] for r in record], [1])
        self.assertAlmostEqual(record[0]["gain"], others / median_l(images[1]), places=3)
        before, after = rgb2lab(images[1])[OBJECT], rgb2lab(out[1])[OBJECT]
        np.testing.assert_allclose(after[:, 1:], before[:, 1:], atol=0.5)  # a and b kept
        np.testing.assert_array_equal(out[1][~OBJECT], images[1][~OBJECT])

    def test_the_front_never_changes_even_when_it_is_the_darkest(self):
        images = [view(30, seed=0), view(70, seed=1), view(72, seed=2), view(71, seed=3), view(70, seed=4),
                  view(70, seed=5)]
        out, record = paint.lifted(images, OBJECTS)
        self.assertIs(out[0], images[0])
        self.assertEqual(record, [])

    def test_a_view_within_12_L_is_untouched(self):
        images = [view(72, seed=0), view(61, seed=1), view(72, seed=2), view(72, seed=3), view(72, seed=4),
                  view(72, seed=5)]
        self.assertLess(median_l(images[2]) - median_l(images[1]), paint.DARK_SIDE_FROM)
        out, record = paint.lifted(images, OBJECTS)
        self.assertEqual(record, [])
        for k in range(6):
            self.assertIs(out[k], images[k])
            np.testing.assert_array_equal(out[k], images[k])

    def test_a_view_14_L_under_is_lifted(self):
        images = [view(72, spread=0), view(58, spread=0, seed=1), view(72, spread=0, seed=2),
                  view(72, spread=0, seed=3), view(72, seed=4), view(72, seed=5)]
        self.assertEqual([r["view"] for r in paint.lifted(images, OBJECTS)[1]], [1])

    def test_a_black_view_is_not_lifted(self):
        images = [view(72, seed=0), view(0.5, spread=0.4, seed=1), view(72, seed=2), view(72, seed=3),
                  view(72, seed=4), view(72, seed=5)]
        self.assertLess(median_l(images[1]), paint.LEAST_LIFTED_MEDIAN)
        out, record = paint.lifted(images, OBJECTS)
        self.assertEqual(record, [])
        self.assertIs(out[1], images[1])

    def test_above_and_below_never_change(self):
        images = [view(72, seed=0), view(72, seed=1), view(72, seed=2), view(72, seed=3), view(20, seed=4),
                  view(15, seed=5)]
        out, record = paint.lifted(images, OBJECTS)
        self.assertEqual(record, [])
        self.assertIs(out[4], images[4])
        self.assertIs(out[5], images[5])

    def test_the_front_counts_for_the_others(self):
        # Back and left as dark as the right: none is out of family, none lifted.
        images = [view(72, seed=0), view(40, seed=1), view(42, seed=2), view(41, seed=3), view(72, seed=4),
                  view(72, seed=5)]
        self.assertEqual(paint.lifted(images, OBJECTS)[1], [])


class LiftedPaintTest(unittest.TestCase):
    def test_the_agreement_is_judged_on_the_painters_own_views_and_the_lift_recorded(self):
        # Seed 0's right view is black as painted and lifted after (its lifted colours agree); seed 1 agrees.
        calls = []

        def painted(painter, corners, triangles, rgb, mask, text, seed=0, views_out=None, report=print, steps=20,
                    with_views=False, turn=None, models=None):
            calls.append(seed)
            os.makedirs(views_out, exist_ok=True)
            for k in range(6):
                Image.new("RGB", (8, 8), (seed, k, 0)).save(os.path.join(views_out, f"view-{k}.png"))
            points, normals, colours, view_of = painted_round(spacing=0.004)
            own = painted_round((WHITE, BLACK if seed == 0 else WHITE, WHITE, WHITE), spacing=0.004)[2]
            lift = [{"view": 1, "median_L": 2.0, "others_median_L": 93.0, "gain": 46.5}] if seed == 0 else []
            extra = {"view_of": view_of.astype(np.int8), "directions": DIRECTIONS.astype(np.float32), "lifted": lift}
            if lift:
                extra["unlifted"] = own.astype(np.float32)
            return np.full((3, 3), seed), np.ones(3, bool), (points, normals, colours), extra

        settings = mock.Mock(paint_steps=20, attempt=0)
        with tempfile.TemporaryDirectory() as folder, mock.patch("model_maker.paint.painted", painted):
            os.makedirs(os.path.join(folder, "views"))
            found = pipeline.painted_views(FakeJob(folder), None, {"corners": None, "triangles": None}, None, None,
                                           settings, report=lambda *_: None)
        self.assertEqual(calls, [0, 1])  # still painted again
        self.assertEqual(found[4]["kept_seed"], 1)
        self.assertEqual(found[4]["lifted"], [])

    def test_the_kept_trys_lift_is_in_the_record(self):
        def painted(painter, corners, triangles, rgb, mask, text, seed=0, views_out=None, report=print, steps=20,
                    with_views=False, turn=None, models=None):
            os.makedirs(views_out, exist_ok=True)
            for k in range(6):
                Image.new("RGB", (8, 8), (seed, k, 0)).save(os.path.join(views_out, f"view-{k}.png"))
            points, normals, colours, view_of = painted_round(spacing=0.004)
            lift = [{"view": 2, "median_L": 50.0, "others_median_L": 70.0, "gain": 1.4}]
            return np.full((3, 3), seed), np.ones(3, bool), (points, normals, colours), {
                "view_of": view_of.astype(np.int8), "directions": DIRECTIONS.astype(np.float32), "lifted": lift,
                "unlifted": colours.astype(np.float32)}

        settings = mock.Mock(paint_steps=20, attempt=0)
        with tempfile.TemporaryDirectory() as folder, mock.patch("model_maker.paint.painted", painted):
            os.makedirs(os.path.join(folder, "views"))
            found = pipeline.painted_views(FakeJob(folder), None, {"corners": None, "triangles": None}, None, None,
                                           settings, report=lambda *_: None)
        self.assertEqual(found[4]["lifted"], [{"view": 2, "median_L": 50.0, "others_median_L": 70.0, "gain": 1.4}])


if __name__ == "__main__":
    unittest.main()
