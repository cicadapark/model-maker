"""The small faults of a made head put right: stumps off, an eye flap flat, the nostrils closed for a kind without whiskers."""
import unittest
from unittest import mock

import numpy as np

from model_maker import animal_head, shape_fixes

from .test_whiskers import JOINTS, animal, ellipsoid, joined

NOSE = np.array([1.0, 0.0, 0.0])
# A made-up head: its nose tip at x = 1, one head width across, looking along +x.
HEAD = {"forward": np.array([1.0, 0, 0]), "left": np.array([0, 0, -1.0]), "nose": NOSE, "head_width": 1.0,
        "head_length": 1.0, "head_joint": np.zeros(3), "neck_joint": np.array([-0.4, -0.2, 0])}


def head():
    return ellipsoid((0.0, 0.0, 0.0), (1.0, 0.5, 0.5), rings=160, segments=240)


def pitted(corners, middles, reach=0.045, depth=0.13):
    """The corners with a narrow pit pressed in at each place."""
    out = corners.copy()
    for middle in middles:
        near = np.exp(-(np.linalg.norm(corners - middle, axis=1) / reach) ** 4)
        out -= near[:, None] * depth * np.array([0, 0, np.sign(middle[2])])
    return out


def on_skin(x, y, side):
    return np.array([x, y, side * 0.5 * np.sqrt(1 - x ** 2 - (y / 0.5) ** 2)])


class Stumps(unittest.TestCase):
    def test_a_knob_on_the_snout_goes_and_the_snout_stays(self):
        corners, triangles = head()
        knob = ellipsoid(on_skin(0.85, -0.03, 1), (0.02, 0.02, 0.09), rings=20, segments=24)
        both, faces = joined((corners, triangles), knob)
        fixed, count = shape_fixes.without_stumps(both, faces, HEAD)
        self.assertGreater(count, 0)
        was = np.abs(both[len(corners):, 2]).max()
        self.assertLess(np.abs(fixed[len(corners):, 2]).max(), was - 0.04)
        self.assertLess(np.linalg.norm(fixed[:len(corners)] - corners, axis=1).max(), 0.03)

    def test_a_smooth_snout_is_returned_as_it_is(self):
        corners, triangles = head()
        fixed, count = shape_fixes.without_stumps(corners, triangles, HEAD)
        self.assertEqual(count, 0)
        self.assertIs(fixed, corners)


class Nostrils(unittest.TestCase):
    def setUp(self):
        self.smooth, self.triangles = head()
        self.places = [on_skin(0.86, 0.04, side) for side in (1, -1)]
        self.corners = pitted(self.smooth, self.places)

    def test_they_are_found_one_a_side_closed_and_their_places_kept(self):
        fixed, places, record = self.fixed(has_whiskers=False)
        self.assertEqual(record["nostrils_closed"], 2)
        for wanted in self.places:
            self.assertLess(np.linalg.norm(places - wanted, axis=1).min(), 0.15)
        middle = np.array([np.argmin(np.linalg.norm(self.smooth - place, axis=1)) for place in self.places])
        deep_before = np.abs(self.corners[middle] - self.smooth[middle]).max()
        self.assertLess(np.abs(fixed[middle] - self.smooth[middle]).max(), 0.35 * deep_before)

    def test_the_rest_of_the_animal_does_not_move(self):
        fixed, _, _ = self.fixed(has_whiskers=False)
        far = np.min([np.linalg.norm(self.corners - place, axis=1) for place in self.places], 0) > 0.35
        self.assertTrue((fixed[far] == self.corners[far]).all())

    def test_a_pigs_snout_stays_as_it_is(self):
        # Its nostrils face forward in a disc: the disc's rim was taken for a nostril and cut away.
        fixed, places, record = self.fixed(has_whiskers=False, noun="pig")
        self.assertEqual((record["nostrils_closed"], len(places)), (0, 0))
        self.assertIs(fixed, self.corners)

    def test_an_animal_with_whiskers_keeps_its_nostrils(self):
        _, places, record = self.fixed(has_whiskers=True)
        self.assertEqual(len(places), 0)
        self.assertNotIn("nostrils_closed", record)

    def fixed(self, has_whiskers, noun=""):
        with mock.patch.object(animal_head, "measured", return_value=HEAD):
            return shape_fixes.fixed(self.corners, self.triangles, has_whiskers, noun)


class TheHead(unittest.TestCase):
    def test_an_animal_without_pads_is_measured_too(self):
        # The step of a kind without whiskers must run although the whiskers' own landmarks are not found on it.
        corners, triangles, _ = animal()
        bones = {"bones": [(name, None, place) for name, place in JOINTS.items()]}
        with mock.patch("model_maker.skeleton_report.skeleton_of", return_value=bones), \
                mock.patch("model_maker.whiskers.landmarks", return_value={"why": "no whisker pad"}):
            found = animal_head.measured(corners, triangles)
        self.assertAlmostEqual(found["nose"][0], 0.5, places=2)
        self.assertGreater(found["head_width"], 0.05)
        self.assertEqual(list(found["forward"]), [1, 0, 0])

    def test_a_refused_skeleton_is_said(self):
        with mock.patch("model_maker.skeleton_report.skeleton_of", return_value={"refused": "no legs"}):
            with self.assertRaisesRegex(animal_head.NoHead, "no legs"):
                animal_head.measured(*animal()[:2])


if __name__ == "__main__":
    unittest.main()
