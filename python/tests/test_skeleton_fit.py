"""The fit measure (0.6 step 1) on a known four-legged shape: the hand-typed skeleton scores high, and each of three
spoilt ones (a bone outside, a leg drawn inside the body, a knee slid 10 % along its leg) scores below it."""
import unittest

import numpy as np

from model_maker.skeleton_fit import fit, inside
from tests.shapes import surface_of

LEGS = {"fl": (0.1, 0.35), "fr": (-0.1, 0.35), "bl": (0.1, -0.35), "br": (-0.1, -0.35)}
KNEE_Y = 0.31
KNEE_AHEAD = 0.08
FOOT_AHEAD = 0.04


def animal():
    """A box animal facing +z: body, head, tail, and four legs bent at the knee: the upper leg slants 8 cm forward
    from the hip to the knee, the lower leg goes 4 cm back to the foot (each leg a stack of 2 cm boxes)."""
    boxes = [((-0.15, 0.5, -0.5), (0.15, 0.8, 0.5)),        # body
             ((-0.08, 0.62, 0.45), (0.08, 0.86, 0.72)),      # neck and head
             ((-0.03, 0.6, -0.8), (0.03, 0.66, -0.45))]      # tail
    for x, z in LEGS.values():
        for y in np.arange(0.0, 0.62, 0.02):
            ahead = KNEE_AHEAD * (0.6 - y) / (0.6 - KNEE_Y) if y >= KNEE_Y else \
                FOOT_AHEAD + (KNEE_AHEAD - FOOT_AHEAD) * (y - 0.02) / (KNEE_Y - 0.02)
            boxes.append(((x - 0.04, y - 0.01, z + ahead - 0.04), (x + 0.04, y + 0.03, z + ahead + 0.04)))
    return surface_of(boxes, 0.02)


def skeleton(change=None):
    bones = [("spine_1", None, (0, 0.65, -0.4)), ("spine_2", 0, (0, 0.65, 0.0)), ("spine_3", 1, (0, 0.65, 0.4)),
             ("neck", 2, (0, 0.72, 0.5)), ("head", 3, (0, 0.76, 0.66)),
             ("tail_1", 0, (0, 0.63, -0.5)), ("tail_2", 5, (0, 0.63, -0.75))]
    for leg, (x, z) in LEGS.items():
        top = 2 if leg.startswith("f") else 0
        at = len(bones)
        bones += [(f"thigh_{leg}", top, (x, 0.6, z)), (f"calf_{leg}", at, (x, KNEE_Y, z + KNEE_AHEAD)),
                  (f"foot_{leg}", at + 1, (x, 0.02, z + FOOT_AHEAD))]
    if change:
        bones = [(name, parent, change.get(name, head)) for name, parent, head in bones]
    return bones


class FitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.corners, cls.triangles = animal()
        cls.right = fit(cls.corners, cls.triangles, skeleton())

    def test_the_winding_number_tells_inside_from_outside(self):
        points = np.array([[0, 0.65, 0.0], [0, 1.2, 0.0], [0.1, 0.1, 0.35 + 0.06]])
        self.assertEqual(inside(points, self.corners, self.triangles).tolist(), [True, False, True])

    def test_the_hand_typed_skeleton_fits(self):
        self.assertGreaterEqual(self.right["fit_percent"], 90.0, self.right)

    def test_a_bone_outside_scores_lower(self):
        spoilt = fit(self.corners, self.triangles, skeleton({"spine_2": (0, 1.0, 0.0)}))
        self.assertLess(spoilt["fit_percent"], self.right["fit_percent"])
        self.assertLess(spoilt["parts"]["spine_1"]["inside"], 0.9)

    def test_a_leg_drawn_inside_the_body_scores_lower(self):
        x, z = LEGS["fl"]
        spoilt = fit(self.corners, self.triangles, skeleton({"calf_fl": (x, 0.62, z + 0.2)}))
        self.assertLess(spoilt["fit_percent"], self.right["fit_percent"])

    def test_a_knee_slid_ten_percent_along_its_leg_scores_lower(self):
        x, z = LEGS["br"]
        spoilt = fit(self.corners, self.triangles, skeleton({"calf_br": (x, KNEE_Y + 0.06, z + KNEE_AHEAD * 0.8)}))
        self.assertLess(spoilt["parts"]["calf_br"]["at_bend"], self.right["parts"]["calf_br"]["at_bend"])
        self.assertLess(spoilt["fit_percent"], self.right["fit_percent"])


if __name__ == "__main__":
    unittest.main()
