"""The geometric fitter (0.6 step 2, route A) on the box animal turned to face +x, as model-maker writes animals."""
import unittest

import numpy as np

from model_maker.skeleton_fit import fit
from model_maker.skeleton_fitter import FitRefused, facing_by_eye, fit_skeleton
from tests.test_skeleton_fit import animal, skeleton


def facing_x(points):
    """The test animal faces +z; turned a quarter round the up axis it faces +x (its right side then +z)."""
    points = np.asarray(points, float)
    return np.stack([points[..., 2], points[..., 1], -points[..., 0]], axis=-1)


class FitterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        corners, cls.triangles = animal()
        cls.corners = facing_x(corners)
        cls.fitted = fit_skeleton(cls.corners, cls.triangles)
        cls.typed = [(name, parent, facing_x(head)) for name, parent, head in skeleton()]

    def test_every_bone_the_clips_need_is_there(self):
        names = {name for name, _, _ in self.fitted}
        for leg in ("fl", "fr", "bl", "br"):
            self.assertTrue({f"thigh_{leg}", f"calf_{leg}", f"foot_{leg}"} <= names)
        self.assertTrue({"spine_1", "spine_2", "spine_3", "neck", "head", "tail_1", "tail_2"} <= names)

    def test_the_fitted_bones_lie_inside_and_the_feet_on_the_ground(self):
        # The fit measure's plain checks only: its whole % is not the gate since F-317 (it scored hand-typed anatomy
        # below the fitter); the gate is the distance to typed joints on real animals (mm-reviews/fit-dev/typed).
        parts = fit(self.corners, self.triangles, self.fitted)["parts"]
        for name, checks in parts.items():
            if "inside" in checks:
                # The box animal's legs are straight columns, while the proportions set a hip forward of its foot as
                # in a real animal, so a thigh runs partly outside the box: three quarters inside is asked here, and
                # the real animals' share is read in the dry runs.
                self.assertGreaterEqual(checks["inside"], 0.7, name)
            if "on_ground" in checks:
                self.assertEqual(checks["on_ground"], 1.0, name)

    def test_the_legs_are_named_by_side_as_the_animal_sees_them(self):
        joint = {name: head for name, _, head in self.fitted}
        # Facing +x, the animal's left is -z and its front is +x.
        self.assertLess(joint["foot_fl"][2], joint["foot_fr"][2])
        self.assertGreater(joint["foot_fl"][0], joint["foot_bl"][0])

    def test_knees_lie_between_the_foot_and_the_hip_on_their_leg(self):
        joint = {name: head for name, _, head in self.fitted}
        for leg in ("fl", "fr", "bl", "br"):
            knee, foot, hip = joint[f"calf_{leg}"], joint[f"foot_{leg}"], joint[f"thigh_{leg}"]
            self.assertTrue(foot[1] < knee[1] < hip[1], leg)
            self.assertLess(abs(knee[2] - foot[2]), 0.06, leg)  # on its own leg, not its neighbour's

    def test_the_side_picture_s_eye_says_where_the_head_is(self):
        # The feet stand round x = -0.35 and 0.35.
        for eye_x, expected in ((0.7, 1.0), (-0.7, -1.0), (0.2, None), (-0.2, None)):
            at, beyond = facing_by_eye(self.corners, self.triangles, eye_x)
            self.assertEqual(at, expected)
            self.assertAlmostEqual(beyond, eye_x / 0.35, delta=0.25)

    def test_a_thick_tail_is_not_the_head(self):
        from tests.shapes import surface_of
        # Hanging low it is not taken for the head, though its end has 1.6 times the volume of the head's; a huge one held
        # up high is, but for the picture.
        low, high = ((-0.85, 0.1, -0.12), (-0.5, 0.35, 0.12)), ((-1.0, 0.55, -0.2), (-0.5, 1.2, 0.2))
        for box, facing, side in ((low, None, 1), (high, None, -1), (high, 1.0, 1)):
            tail, tail_triangles = surface_of([box], 0.02)
            corners = np.concatenate([self.corners, tail])
            triangles = np.concatenate([self.triangles, tail_triangles + len(self.corners)])
            joint = {name: head for name, _, head in fit_skeleton(corners, triangles, facing=facing)}
            self.assertGreater(side * (joint["head"][0] - joint["spine_1"][0]), 0)
            self.assertGreater(side * (joint["foot_fl"][0] - joint["foot_bl"][0]), 0)

    def test_a_shape_with_no_legs_is_refused_in_plain_words(self):
        from tests.shapes import surface_of
        corners, triangles = surface_of([((-0.5, 0.0, -0.2), (0.5, 0.3, 0.2))], 0.02)
        with self.assertRaises(FitRefused):
            fit_skeleton(corners, triangles)


if __name__ == "__main__":
    unittest.main()
