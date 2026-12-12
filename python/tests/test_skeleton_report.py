"""The skeleton in a four-legged animal's report (skeleton_report.py, 0.6 step 7)."""
import json
import os
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np

from model_maker import report, skeleton_report
from model_maker.skeleton_fit import fit
from tests.test_skeleton_fit import animal
from tests.test_skeleton_fitter import facing_x


class SkeletonReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        corners, cls.triangles = animal()
        cls.corners = facing_x(corners)
        cls.record, cls.pictures = skeleton_report.made(cls.corners, cls.triangles)

    def test_only_four_legged_animals_get_one(self):
        self.assertTrue(skeleton_report.is_four_legged(SimpleNamespace(kind="animal", plan="four-legged")))
        self.assertFalse(skeleton_report.is_four_legged(SimpleNamespace(kind="animal", plan="bird")))
        self.assertFalse(skeleton_report.is_four_legged(SimpleNamespace(kind="object", plan=None)))

    def test_the_record_names_every_joint_and_its_parent(self):
        names = [joint["name"] for joint in self.record["joints"]]
        self.assertIn("head", names)
        self.assertIn("foot_br", names)
        for joint in self.record["joints"]:
            self.assertTrue(joint["parent"] is None or joint["parent"] in names)
            self.assertEqual(len(joint["position"]), 3)

    def test_the_fit_is_the_measure_of_the_same_joints(self):
        index = {joint["name"]: k for k, joint in enumerate(self.record["joints"])}
        bones = [(j["name"], None if j["parent"] is None else index[j["parent"]], np.array(j["position"]))
                 for j in self.record["joints"]]
        self.assertAlmostEqual(fit(self.corners, self.triangles, bones)["fit_percent"], self.record["fit_percent"],
                               delta=0.1)

    def test_both_pictures_are_made(self):
        self.assertEqual(set(self.pictures), {"skeleton-xray.png", "head-above.png"})
        for picture, caption in self.pictures.values():
            self.assertGreater(picture.size[0], 0)
            self.assertTrue(caption)

    def test_a_straight_head_draws_two_lines_in_line(self):
        joints = {j["name"]: np.array(j["position"]) for j in self.record["joints"]}
        lines = skeleton_report.head_lines(self.corners, self.triangles, joints)
        spine, head = lines["spine"], lines["head"]
        self.assertIsNotNone(spine)
        self.assertIsNotNone(head)
        angle = lambda ends: np.degrees(np.arctan2(ends[1, 1] - ends[0, 1], ends[1, 0] - ends[0, 0]))
        self.assertLess(abs(angle(spine) - angle(head)), 5.0)

    def test_the_file_is_plain_json(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "a.skeleton.json")
            skeleton_report.file_written(path, self.record)
            with open(path) as file:
                self.assertEqual(json.load(file)["fit_percent"], self.record["fit_percent"])

    def test_a_refused_fit_says_why_and_draws_nothing(self):
        flat = np.array([[0, 0, 0], [1, 0, 0], [0, 0, 1]], float)
        record, pictures = skeleton_report.made(flat, np.array([[0, 1, 2]]))
        self.assertIn("refused", record)
        self.assertEqual(pictures, {})
        self.assertIn("No skeleton", report.skeleton_section(record, "", ""))

    def test_a_step_that_breaks_is_said_and_costs_nothing_else(self):
        from unittest import mock
        with mock.patch.object(skeleton_report, "fit_by_guide", side_effect=IndexError("index 9 is out of bounds")):
            record, pictures = skeleton_report.made(self.corners, self.triangles)
        self.assertEqual(pictures, {})
        self.assertIn("the skeleton step failed (IndexError", record["refused"])
        self.assertIn("No skeleton", report.skeleton_section(record, "", ""))

    def test_a_line_that_cannot_be_drawn_is_said_under_the_picture(self):
        from unittest import mock
        with mock.patch.object(skeleton_report, "head_lines", return_value={"spine": None, "head": None}):
            _, pictures = skeleton_report.made(self.corners, self.triangles)
        self.assertIn("spine and head line could not be drawn", pictures["head-above.png"][1])

    def test_its_pictures_are_signed_as_drawn_over_the_shape(self):
        from model_maker import credentials
        for name in ("skeleton-xray.png", "head-above.png"):
            kind = max((k for k in credentials.REPORT_KINDS if name.startswith(k)), key=len)
            self.assertEqual(credentials.REPORT_KINDS[kind], (credentials.COMPOSITE, credentials.SHAPE_MODELS))

    def test_the_section_says_preview_and_the_fit(self):
        section = report.skeleton_section(self.record, "", "")
        self.assertIn("preview", section.lower())
        self.assertIn(f"{self.record['fit_percent']:.1f} %", section)
        self.assertNotIn("rigged", section.lower())


if __name__ == "__main__":
    unittest.main()


class HeadCheckTests(unittest.TestCase):
    """The "head straight" check (skeleton_report.head_check, 12 Dec 2026)."""

    JOINTS = {"spine_1": [0.3, 0.8, 0.0], "spine_3": [1.7, 0.8, 0.0], "neck": [2.0, 0.9, 0.0], "head": [2.4, 1.0, 0.0]}

    @staticmethod
    def head_points(turn_degrees=0.0):
        rng = np.random.default_rng(7)
        body = rng.uniform([0.0, 0.5, -0.3], [2.0, 1.1, 0.3], (20000, 3))
        head = rng.uniform([2.0, 0.8, -0.2], [2.6, 1.2, 0.2], (20000, 3))
        # The head turned about the upright line through the neck joint.
        a = np.radians(turn_degrees)
        x, z = head[:, 0] - 2.0, head[:, 2]
        head[:, 0], head[:, 2] = 2.0 + x * np.cos(a) - z * np.sin(a), x * np.sin(a) + z * np.cos(a)
        return np.vstack([body, head])

    def test_a_head_that_mirrors_itself_reads_near_none(self):
        self.assertLess(skeleton_report.head_asymmetry(self.head_points(), self.JOINTS), 0.05)

    def test_a_head_turned_to_one_side_reads_over_the_limit(self):
        self.assertGreater(skeleton_report.head_asymmetry(self.head_points(35.0), self.JOINTS),
                           skeleton_report.HEAD_TURNED)

    def test_the_measure_does_not_care_which_way_the_animal_faces(self):
        flipped = {name: [-x, y, z] for name, (x, y, z) in self.JOINTS.items()}
        points = self.head_points(35.0) * [-1.0, 1.0, 1.0]
        self.assertAlmostEqual(skeleton_report.head_asymmetry(points, flipped),
                               skeleton_report.head_asymmetry(self.head_points(35.0), self.JOINTS), places=9)

    def test_no_check_without_a_fitted_skeleton(self):
        corners, triangles = animal()
        self.assertIsNone(skeleton_report.head_check(corners, triangles, {"refused": "no legs found"}))
        self.assertIsNone(skeleton_report.head_check(corners, triangles, None))

    def test_the_test_animal_s_straight_head_passes(self):
        corners, triangles = animal()
        corners = facing_x(corners)
        record, _ = skeleton_report.made(corners, triangles)
        check = skeleton_report.head_check(corners, triangles, record)
        self.assertIsNotNone(check)
        self.assertTrue(check.passed, check.words)
        self.assertEqual(check.name, "head straight")
        self.assertTrue(check.counted)

