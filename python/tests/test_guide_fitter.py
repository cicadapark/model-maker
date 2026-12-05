"""The guide fitter (0.6 step 2, route B try 2) on the box animal: the guide's landmarks are where the boxes put
them, the joints follow the guide's fractions, and a landmark that cannot be read leaves the proportions' joint."""
import unittest
from unittest import mock

import numpy as np

from model_maker import guide_fitter
from model_maker.guide_fitter import fit_by_guide
from model_maker.skeleton_fitter import FitRefused, fit_skeleton
from tests.shapes import surface_of
from tests.test_skeleton_fit import animal
from tests.test_skeleton_fitter import facing_x

# The box animal facing +x (tests/test_skeleton_fit.py): body x -0.5..0.5, y 0.5..0.8; hind legs round x = -0.35,
# forelegs round x = 0.35, each 0.08 wide and 0.028 ahead of its hip where it meets the belly; a thin tail behind.
BELLY, BACK, RUMP = 0.5, 0.8, -0.5
FLANK_X = -0.35 + 0.028 + 0.04
ELBOW_X = 0.35 + 0.028 - 0.04
NEAR = 0.02


class GuideFitterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        corners, cls.triangles = animal()
        cls.corners = facing_x(corners)
        cls.fit = fit_by_guide(cls.corners, cls.triangles)
        cls.joint = {name: joint for name, _, joint in cls.fit.bones}

    def test_the_bones_and_their_order_are_the_proportion_fitters(self):
        plain = fit_skeleton(self.corners, self.triangles, guide_fitter.GUIDE_PROPORTIONS)
        self.assertEqual([(name, parent) for name, parent, _ in self.fit.bones],
                         [(name, parent) for name, parent, _ in plain])

    def test_no_hidden_landmark_fails_on_a_plain_animal(self):
        for landmark in ("elbow", "flank", "foreleg", "buttock", "withers", "breast"):
            self.assertNotIn(landmark, self.fit.failed)

    def test_the_hip_is_a_third_of_the_way_from_the_buttock_to_the_flank_corner(self):
        hip_x = RUMP + (FLANK_X - RUMP) / 3   # the tail (0.06 across) is not the rump (0.3 across)
        for side in ("bl", "br"):
            self.assertAlmostEqual(self.joint["thigh_" + side][0], hip_x, delta=NEAR)
            self.assertAlmostEqual(self.joint["thigh_" + side][1], BELLY + 2 / 3 * (BACK - BELLY), delta=NEAR)
        self.assertAlmostEqual(self.joint["spine_1"][0], hip_x, delta=NEAR)
        self.assertAlmostEqual(self.joint["spine_1"][1], BELLY + 0.8 * (BACK - BELLY), delta=NEAR)

    def test_the_spine_follows_the_belly_and_back_lines(self):
        # Over the foreleg (0.08 wide, its rear edge at the elbow corner; the stacked boxes leave the corner a step
        # or two below the belly).
        self.assertTrue(ELBOW_X < self.joint["spine_3"][0] < ELBOW_X + 0.08 + NEAR, self.joint["spine_3"])
        self.assertAlmostEqual(self.joint["spine_3"][1], BELLY + 0.7 * (BACK - BELLY), delta=NEAR)
        self.assertAlmostEqual(self.joint["spine_2"][0], (self.joint["spine_1"][0] + self.joint["spine_3"][0]) / 2,
                               delta=1e-6)
        self.assertAlmostEqual(self.joint["spine_2"][1], BELLY + 0.8 * (BACK - BELLY), delta=NEAR)

    def test_the_shoulder_lies_between_the_breast_point_and_the_elbow_corner(self):
        for side in ("fl", "fr"):
            shoulder = self.joint["thigh_" + side]
            self.assertTrue(ELBOW_X < shoulder[0] <= 0.5 + NEAR, shoulder)
            self.assertTrue(BELLY < shoulder[1] < BACK, shoulder)
        self.assertTrue(BELLY < self.joint["neck"][1] < 0.86)

    def test_each_leg_runs_from_the_hip_down_over_the_knee_to_a_foot_above_the_ground(self):
        for leg in ("fl", "fr", "bl", "br"):
            foot, knee, hip = (self.joint[f"{part}_{leg}"] for part in ("foot", "calf", "thigh"))
            self.assertTrue(0.0 < foot[1] < knee[1] < hip[1], leg)
            self.assertLess(abs(knee[2] - foot[2]), 0.06, leg)
        self.assertLess(self.joint["foot_fl"][2], self.joint["foot_fr"][2])   # facing +x the left is -z

    def test_an_animal_facing_the_other_way_gets_the_mirrored_joints(self):
        turned = self.corners * np.array([-1.0, 1.0, 1.0])
        mirrored = fit_by_guide(turned, self.triangles[:, ::-1])
        joint = {name: joint for name, _, joint in mirrored.bones}
        for name in ("spine_1", "spine_3", "neck", "head"):
            self.assertAlmostEqual(joint[name][0], -self.joint[name][0], delta=NEAR, msg=name)
            self.assertAlmostEqual(joint[name][1], self.joint[name][1], delta=NEAR, msg=name)
        self.assertAlmostEqual(mirrored.anchor, -self.fit.anchor, delta=NEAR)

    def test_a_tail_lying_on_the_rump_does_not_move_the_hip(self):
        corners, triangles = animal()
        tail, tail_triangles = surface_of([((-0.03, 0.45, -0.56), (0.03, 0.78, -0.5))], 0.02)   # hangs behind the rump
        both = np.concatenate([corners, tail])
        fit = fit_by_guide(facing_x(both), np.concatenate([triangles, tail_triangles + len(corners)]))
        joint = {name: joint for name, _, joint in fit.bones}
        self.assertAlmostEqual(joint["thigh_bl"][0], self.joint["thigh_bl"][0], delta=NEAR)

    def test_a_landmark_that_cannot_be_read_leaves_the_proportions_joint(self):
        plain = {name: joint for name, _, joint in
                 fit_skeleton(self.corners, self.triangles, guide_fitter.GUIDE_PROPORTIONS)}
        with mock.patch.object(guide_fitter, "_landmarks", return_value={}):
            fit = fit_by_guide(self.corners, self.triangles)
        joint = {name: joint for name, _, joint in fit.bones}
        for name in ("spine_1", "spine_2", "spine_3", "neck", "thigh_fl", "thigh_br"):
            self.assertIn(name[:7], " ".join(fit.failed))
            self.assertAlmostEqual(joint[name][0] + fit.anchor, plain[name][0], delta=1e-6, msg=name)
            self.assertAlmostEqual(joint[name][1], plain[name][1], delta=1e-6, msg=name)

    def test_a_shape_with_no_legs_is_refused_in_plain_words(self):
        corners, triangles = surface_of([((-0.5, 0.0, -0.2), (0.5, 0.3, 0.2))], 0.02)
        with self.assertRaises(FitRefused):
            fit_by_guide(corners, triangles)


class OutlineRuleTests(unittest.TestCase):
    """The leg rules on drawn outlines: rows of (height, front edge, rear edge, middle z), 1 m long animal."""

    @staticmethod
    def outline(widths, rear=None):
        heights = 0.005 + 0.01 * np.arange(len(widths))
        rear = np.asarray(rear if rear is not None else widths, float)
        return np.stack([heights, rear - np.asarray(widths, float), rear, np.zeros(len(widths))], axis=1)

    def test_the_foot_is_where_the_paw_ends(self):
        paw = self.outline([0.07, 0.08, 0.08, 0.075, 0.07, 0.047, 0.046, 0.046, 0.05, 0.05])
        self.assertEqual(guide_fitter._foot_row(paw, 1.0), 5)

    def test_a_leg_that_narrows_nowhere_has_no_foot_to_read(self):
        self.assertIsNone(guide_fitter._foot_row(self.outline([0.05] * 12), 1.0))

    def test_the_hock_is_the_rear_edges_corner_and_a_straight_edge_has_none(self):
        rear = [0.05] * 6 + [0.052, 0.056, 0.06, 0.064, 0.066, 0.06, 0.05, 0.04, 0.03, 0.02, 0.01, 0.0]
        self.assertEqual(guide_fitter._hock_row(self.outline([0.04] * len(rear), rear), 2, 1.0), 10)
        straight = list(np.linspace(0.05, 0.12, 18))
        self.assertIsNone(guide_fitter._hock_row(self.outline([0.04] * 18, straight), 2, 1.0))

    def test_a_hoofed_knee_is_where_the_cannon_has_thickened_again(self):
        widths = [0.06, 0.056, 0.06, 0.055, 0.05, 0.045, 0.04, 0.04, 0.042, 0.046, 0.05, 0.054, 0.058, 0.06, 0.062,
                  0.064, 0.066, 0.068, 0.07, 0.072]
        self.assertEqual(guide_fitter._knee_row(self.outline(widths), 1, 1.0), 11)   # 0.054 >= 1.33 x 0.04

    def test_a_pawed_wrist_is_the_bump_of_the_rear_edge_above_the_paw(self):
        rear = [0.05, 0.05, 0.051, 0.064, 0.066, 0.064] + [0.06] * 14
        self.assertEqual(guide_fitter._knee_row(self.outline([0.046] * 20, rear), 1, 1.0), 4)


if __name__ == "__main__":
    unittest.main()
