"""Which view keeps the eyes is measured, and the other view's paint is moved onto them."""
import unittest

import numpy as np

from model_maker import eye_match

FRONT, SIDE = 9, 6


def eye(front_sees, side_sees, step=(0.0, 0.0, 0.0), sure=True, outward=1.0):
    place = np.array([0.5, 0.5, 0.2 * outward])
    return eye_match.Eye(place, place - np.array(step) if sure else None, np.array([0, 0, outward]),
                         (front_sees, side_sees), 0.9)


class TheChoice(unittest.TestCase):
    def test_the_view_that_sees_the_eyes_better_keeps_them(self):
        self.assertAlmostEqual(eye_match.front_sees_better([eye(0.8, 0.5), eye(0.9, 0.6)]), 0.3)
        self.assertAlmostEqual(eye_match.front_sees_better([eye(0.7, 0.7), eye(0.3, 0.9)]), -0.3)

    def test_only_sure_eyes_count(self):
        self.assertAlmostEqual(eye_match.front_sees_better([eye(0.8, 0.5), eye(0.1, 0.9, sure=False)]), 0.3)
        self.assertIsNone(eye_match.front_sees_better([eye(0.8, 0.5, sure=False)]))
        self.assertIsNone(eye_match.front_sees_better([]))

    def test_an_eye_that_is_not_sure_takes_the_other_one_s_step_mirrored(self):
        steps = eye_match._steps([eye(0.8, 0.5, (0.02, 0.01, 0.03)), eye(0.8, 0.5, sure=False, outward=-1.0)])
        np.testing.assert_allclose(steps, [(0.02, 0.01, 0.03), (0.02, 0.01, -0.03)])

    def test_a_mesh_with_no_corner_near_the_eye_still_has_a_direction(self):
        corners, normals = np.eye(4, 3) * 9, np.tile([0.0, 0.0, 2.0], (4, 1))
        np.testing.assert_allclose(eye_match._skin_normal(corners, normals, np.zeros(3), 1.0), (0, 0, 1))


class BothSides(unittest.TestCase):
    """A head that looks along +x with its nose at (1, 0.5, 0)."""
    head = {"nose": (1.0, 0.5, 0.0), "head_joint": (0.0, 0.7, 0.0), "head_width": 1.0}
    corners = np.array([[0.5, 0.5, -0.21], [0.5, 0.5, 0.2], [0.9, 0.4, -0.1]])

    def test_a_side_without_an_eye_takes_the_sure_one_s_mirrored_place_on_the_skin(self):
        one = eye(0.8, 0.5)
        for matched in ([one], [one, eye(0.9, 0.4, sure=False)]):      # the second lies on the same side
            both = eye_match.on_both_sides(matched, self.head, self.corners)
            self.assertIs(both[0], one)
            np.testing.assert_allclose(both[1].front, self.corners[0])
            np.testing.assert_allclose(both[1].outward, (0, 0, -1))
            self.assertIsNone(both[1].side)

    def test_a_find_that_is_neither_sure_nor_mirrored_is_replaced(self):
        wrong = eye(0.8, 0.5, sure=False, outward=-1.0)
        wrong.front = wrong.front + [0, 0.3, 0]
        both = eye_match.on_both_sides([wrong, eye(0.8, 0.5)], self.head, self.corners)
        np.testing.assert_allclose(both[1].front, self.corners[0])

    def test_two_good_eyes_stay(self):
        for sure in (True, False):
            matched = [eye(0.8, 0.5), eye(0.8, 0.5, sure=sure, outward=-1.0)]
            self.assertIs(eye_match.on_both_sides(matched, self.head, self.corners), matched)


class ThePair(unittest.TestCase):
    head = {"nose": (0.0, 0.5, 0.0), "head_joint": (1.0, 0.7, 1.0), "head_width": 0.5}

    def eyes(self, *places):
        return [eye_match.Eye(np.array(place), None, np.zeros(3), (1, 0), 0.9) for place in places]

    def test_two_places_mirrored_about_the_nose_are_a_pair(self):
        # The head looks along (-1, 0, -1): across it is (1, 0, -1).
        self.assertTrue(eye_match.pair_in_front(self.eyes((0.3, 0.7, 0.1), (0.1, 0.7, 0.3)), self.head))

    def test_a_place_too_high_or_too_far_out_or_missing_is_no_pair(self):
        for other in ((0.1, 0.8, 0.3), (0.0, 0.7, 0.4)):
            self.assertFalse(eye_match.pair_in_front(self.eyes((0.3, 0.7, 0.1), other), self.head))
        self.assertFalse(eye_match.pair_in_front(self.eyes((0.3, 0.7, 0.1)), self.head))


class TheMove(unittest.TestCase):
    """A flat cheek painted by a side view with a dark eye, and by the front view."""

    def setUp(self):
        x, y = (values.ravel() for values in np.meshgrid(np.linspace(0, 1, 201), np.linspace(0, 1, 201)))
        cheek = np.stack([x, y, np.full(len(x), 0.2)], 1)
        self.step = np.array([0.05, -0.03, 0.0])
        self.eye = eye(0.8, 0.5, self.step)
        dark = np.linalg.norm(cheek - self.eye.side, axis=1) < 0.03
        directions = np.zeros((12, 3))
        directions[SIDE], directions[FRONT] = (0, 0, 1), (1, 0, 0)
        self.paint = {"cloud_points": np.concatenate([cheek, cheek]),
                      "cloud_colours": np.concatenate([np.where(dark, 0.1, 0.8)[:, None] * np.ones(3),
                                                       np.full((len(cheek), 3), 0.5)]),
                      "cloud_view": np.repeat([SIDE, FRONT], len(cheek)).astype(np.int8),
                      "view_directions": directions}
        self.cheek = cheek

    def test_the_side_view_s_eye_lies_on_the_front_view_s(self):
        out = eye_match.moved(self.paint, [self.eye], FRONT, 1.0)["cloud_colours"]
        side = out[:len(self.cheek), 0]
        middle = self.cheek[side < 0.3].mean(0)
        self.assertLess(np.linalg.norm(middle - self.eye.front), 0.01)
        self.assertGreater(side[np.linalg.norm(self.cheek - self.eye.side, axis=1) < 0.01].min(), 0.7)

    def test_the_front_view_and_the_paint_far_away_stay(self):
        out = eye_match.moved(self.paint, [self.eye], FRONT, 1.0)["cloud_colours"]
        np.testing.assert_allclose(out[len(self.cheek):], 0.5)
        far = np.linalg.norm(self.cheek - self.eye.front, axis=1) > 0.53
        np.testing.assert_allclose(out[:len(self.cheek)][far], 0.8, atol=1e-6)

    def test_nothing_folds(self):
        # Paint that says where it came from: along the step no two places change their order.
        for long in (0.01, 0.1, eye_match.SAME_EYE):
            paint = dict(self.paint, cloud_colours=np.repeat(self.paint["cloud_points"][:, :1], 3, 1))
            out = eye_match.moved(paint, [eye(0.8, 0.5, (long, 0, 0))], FRONT, 1.0)["cloud_colours"]
            came_from = out[:len(self.cheek), 0].reshape(201, 201)
            self.assertGreaterEqual(np.diff(came_from[:, 40:], axis=1).min(), -1e-6)
            self.assertAlmostEqual(came_from[100, 100], 0.5 - long, delta=0.005)


if __name__ == "__main__":
    unittest.main()
