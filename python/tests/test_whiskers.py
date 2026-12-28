"""Whiskers (N57): the kinds table, the landmarks on a made-up head, the builder (rooted, tapered, the trim), the
option and the triangle budget."""
import contextlib
import io
import json
import os
import shutil
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np

from model_maker import glb, ledger, pipeline, whiskers
from model_maker import __main__ as command
from model_maker.skeleton_fit import inside


def ellipsoid(centre, radii, rings=40, segments=64):
    """A closed ellipsoid, wound outward."""
    corners = [(0.0, 1.0, 0.0)]
    for i in range(1, rings):
        polar = np.pi * i / rings
        for j in range(segments):
            turn = 2 * np.pi * j / segments
            corners.append((np.sin(polar) * np.cos(turn), np.cos(polar), np.sin(polar) * np.sin(turn)))
    corners.append((0.0, -1.0, 0.0))
    corners = np.array(corners) * radii + centre
    last = len(corners) - 1
    triangles = []
    for j in range(segments):
        triangles.append((0, 1 + (j + 1) % segments, 1 + j))
    for i in range(rings - 2):
        for j in range(segments):
            a, b = 1 + i * segments + j, 1 + i * segments + (j + 1) % segments
            triangles += [(a, b, a + segments), (b, b + segments, a + segments)]
    base = 1 + (rings - 2) * segments
    for j in range(segments):
        triangles.append((base + j, base + (j + 1) % segments, last))
    return corners, np.array(triangles, np.int64)


def joined(*pieces):
    corners, triangles, count = [], [], 0
    for c, t in pieces:
        corners.append(c)
        triangles.append(t + count)
        count += len(c)
    return np.vstack(corners), np.vstack(triangles)


# A made-up animal facing +x: a body and a long head (its nose tip at x = 0.50), and the skeleton's joints.
JOINTS = {"spine_1": (-0.2, 0.55, 0.0), "neck": (0.28, 0.6, 0.0), "head": (0.35, 0.63, 0.0)}


def animal(cheeks=False, facing=1.0):
    pieces = [ellipsoid((0.0, 0.5, 0.0), (0.3, 0.15, 0.12)), ellipsoid((0.4, 0.62, 0.0), (0.1, 0.05, 0.055))]
    if cheeks:
        # Big cheeks behind the pads on both sides: a strand at its rest angle would run into them.
        pieces += [ellipsoid((0.45, 0.6, side * 0.09), (0.025, 0.03, 0.025)) for side in (1, -1)]
    corners, triangles = joined(*pieces)
    joints = dict(JOINTS)
    if facing < 0:
        corners = corners * [-1, 1, -1]
        joints = {k: (-x, y, -z) for k, (x, y, z) in joints.items()}
    return corners, triangles, joints


CAT = SimpleNamespace(kind="animal", noun="cat")


class KindsTable(unittest.TestCase):
    def test_the_six_kinds_and_their_colours(self):
        self.assertEqual(set(whiskers.KINDS), {"cat", "cheetah", "cougar", "jaguar", "fox", "dog"})
        for noun in ("cat", "cheetah", "cougar", "jaguar"):
            self.assertEqual(whiskers.KINDS[noun][3], whiskers.WHITE)
        for noun in ("fox", "dog"):
            self.assertEqual(whiskers.KINDS[noun][3], whiskers.BLACK)

    def test_every_other_kind_gets_none(self):
        for noun in ("cow", "bear", "bison", "goat", "pig", "sheep", "zebra", "kitten", "horse"):
            animal_ = SimpleNamespace(kind="animal", noun=noun)
            self.assertIsNone(whiskers.kind_of(animal_))
            self.assertEqual(whiskers.most_triangles(animal_), 0)
        self.assertIsNone(whiskers.kind_of(SimpleNamespace(kind="object", noun="cat")))

    def test_the_most_triangles_a_kind_adds(self):
        self.assertEqual(whiskers.TRIANGLES_A_STRAND, 84)
        self.assertEqual(whiskers.most_triangles(CAT), 2 * 12 * 84)
        self.assertLessEqual(max(whiskers.most_triangles(SimpleNamespace(kind="animal", noun=n))
                                 for n in whiskers.KINDS), 2100)


class ADog(unittest.TestCase):
    def test_a_dog_gets_few_short_thin_whiskers(self):
        corners, triangles, joints = animal()
        dog = whiskers.whiskers(SimpleNamespace(kind="animal", noun="dog"), corners, triangles, joints)["record"]
        cat = whiskers.whiskers(CAT, corners, triangles, joints)["record"]
        self.assertEqual(dog["a_side"], 4)
        self.assertLessEqual(dog["length_m"][1], 0.16 * dog["head_width_m"] + 1e-4)
        self.assertLess(dog["root_radius_m"], 0.4 * cat["root_radius_m"])


class Landmarks(unittest.TestCase):
    def test_the_nose_and_the_pads_on_a_made_up_head(self):
        for facing in (1.0, -1.0):
            with self.subTest(facing=facing):
                corners, triangles, joints = animal(facing=facing)
                marks = whiskers.landmarks(corners, triangles, joints)
                self.assertNotIn("why", marks)
                self.assertAlmostEqual(marks["nose"][0], 0.5 * facing, delta=0.005)
                self.assertAlmostEqual(marks["head_width"], 0.11, delta=0.01)
                left, right = marks["pads"]["left"][0], marks["pads"]["right"][0]
                # The pads face each other across the snout, at one height, ahead of the head joint.
                self.assertGreater(left @ marks["left"], 0.03)
                self.assertGreater(-(right @ marks["left"]), 0.03)
                self.assertAlmostEqual(left[0], right[0], delta=0.002)
                self.assertAlmostEqual(left[1], right[1], delta=0.002)
                self.assertGreater(left[0] * facing, 0.42)

    def test_no_head_joint_no_landmarks(self):
        corners, triangles, joints = animal()
        del joints["head"]
        self.assertIn("why", whiskers.landmarks(corners, triangles, joints))


def segment_distance(point, start, end):
    """The distance from a point to each segment start-end."""
    along = end - start
    t = np.clip(((point - start) * along).sum(1) / np.maximum((along * along).sum(1), 1e-30), 0.0, 1.0)
    return np.linalg.norm(point - (start + t[:, None] * along), axis=1)


def distance_to_surface(point, corners, triangles):
    """The exact distance from a point to the nearest of all the triangles, worked out here (not by whiskers.Body):
    to the plane where the point's foot falls inside the triangle, else to the nearest edge."""
    a, b, c = (corners[triangles[:, k]] for k in range(3))
    normal = np.cross(b - a, c - a)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-30)
    height = ((point - a) * normal).sum(1)
    foot = point - height[:, None] * normal
    within = np.ones(len(a), bool)
    for start, end in ((a, b), (b, c), (c, a)):
        within &= (np.cross(end - start, foot - start) * normal).sum(1) >= 0
    edges = np.minimum.reduce([segment_distance(point, a, b), segment_distance(point, b, c),
                               segment_distance(point, c, a)])
    return float(np.where(within, np.abs(height), edges).min())


def deepest_by_winding(corners, triangles, path):
    """An independent check: the deepest point past the root inside the body, every 0.1 mm along the centre line.
    Inside by the winding number at every point (no shared answers); the depth by the exact distance to every
    triangle (distance_to_surface, not whiskers.Body)."""
    points = whiskers.centre_line(path, 0.0001)
    found = inside(points, corners, triangles)
    if not found.any():
        return 0.0
    return max(distance_to_surface(point, corners, triangles) for point in points[found])


class Builder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.corners, cls.triangles, cls.joints = animal()
        cls.before = (cls.corners.copy(), cls.triangles.copy())
        cls.made = whiskers.whiskers(CAT, cls.corners, cls.triangles, cls.joints)

    def test_both_sides_alike_and_within_the_triangles(self):
        record = self.made["record"]
        self.assertEqual(record["part"], "whiskers")
        self.assertEqual(record["a_side"], 12)
        sides = [np.sign(s["path"][0] @ self.made["marks"]["left"]) for s in self.made["strands"]]
        self.assertEqual(sides.count(1.0), sides.count(-1.0))
        self.assertEqual(len(self.made["part"]["triangles"]), record["triangles"])
        self.assertLessEqual(record["triangles"], whiskers.most_triangles(CAT))
        self.assertEqual(self.made["part"]["colour"], whiskers.WHITE)

    def test_every_root_is_under_the_skin_and_no_strand_runs_inside(self):
        body = whiskers.Body(self.corners, self.triangles)
        for strand in self.made["strands"]:
            depth = whiskers.root_depth(body, strand["path"][0])
            self.assertGreaterEqual(depth, whiskers.LEAST_ROOT_DEPTH_M - 1e-9)
            self.assertLessEqual(deepest_by_winding(self.corners, self.triangles, strand["path"]),
                                 whiskers.MOST_INSIDE_M + 1e-6)

    def test_a_strand_narrows_to_its_tip(self):
        corners = self.made["part"]["corners"]
        sides, rings = whiskers.SIDES, whiskers.RINGS
        path = self.made["strands"][0]["path"]
        radii = [np.linalg.norm(corners[i * sides] - path[i]) for i in range(rings)]
        self.assertAlmostEqual(radii[-1] / radii[0], whiskers.TIP_SHARE, places=3)
        self.assertTrue(all(a >= b - 1e-12 for a, b in zip(radii, radii[1:])))

    def test_the_body_is_only_read(self):
        np.testing.assert_array_equal(self.corners, self.before[0])
        np.testing.assert_array_equal(self.triangles, self.before[1])

    def test_a_strand_that_would_run_into_the_cheek_is_turned_or_shortened(self):
        corners, triangles, joints = animal(cheeks=True)
        made = whiskers.whiskers(CAT, corners, triangles, joints)
        record = made["record"]
        self.assertGreater(record["trimmed"] + record["left_out_a_side"], 0)
        self.assertEqual(record["a_side"] * 2, len(made["strands"]))
        for strand in made["strands"]:
            self.assertLessEqual(deepest_by_winding(corners, triangles, strand["path"]), whiskers.MOST_INSIDE_M + 1e-6)

    def test_the_deepest_point_inside_is_measured(self):
        body = whiskers.Body(self.corners, self.triangles)
        through = np.array([[0.0, 0.5, -0.3], [0.0, 0.5, 0.3]])
        self.assertGreater(whiskers.deepest_inside(body, whiskers.centre_line(through)), whiskers.MOST_INSIDE_M)
        beside = np.array([[0.0, 0.9, -0.3], [0.0, 0.9, 0.3]])
        self.assertEqual(whiskers.deepest_inside(body, whiskers.centre_line(beside)), 0.0)

    def test_the_part_is_its_own_mesh_in_the_glb_and_the_picture_is_drawn(self):
        corners, triangles = self.corners, self.triangles
        data = glb.glb_bytes("cat", corners, triangles, np.tile([0.0, 1.0, 0.0], (len(corners), 1)),
                             np.zeros((len(corners), 2)), np.full((4, 4, 3), 0.5), parts=[self.made["part"]])
        document, _ = glb.read_document(data)
        self.assertEqual([n["name"] for n in document["nodes"]], ["cat", "whiskers"])
        sheet = whiskers.picture(corners, triangles, lambda owner, bary: np.full((len(owner), 3), 0.5), self.made,
                                 side=120)
        self.assertEqual(sheet.size, (480, 120))

    def test_the_finish_step_says_why_there_are_none(self):
        corners, triangles, _ = animal()
        self.assertEqual(whiskers.made(CAT, corners, triangles, {"joints": []}, wanted=False)["record"]["why"],
                         "left out: --no-whiskers")
        self.assertIn("no fitted skeleton", whiskers.made(CAT, corners, triangles, {"refused": "x"})["record"]["why"])
        missing = whiskers.made(CAT, corners, triangles, {"joints": [{"name": "head", "position": "x"}]})
        self.assertEqual(missing["record"]["why"], "the fitted skeleton has no head, neck or spine_1 joint")
        # A step that raises is caught: no part, and the record says why.
        broken = whiskers.made(CAT, corners, triangles, {"joints": [{"name": name, "position": "x"}
                                                                    for name in ("spine_1", "neck", "head")]})
        self.assertIsNone(broken["part"])
        self.assertTrue(broken["record"]["why"].startswith("the whiskers step failed"), broken["record"]["why"])

    def test_a_picture_that_breaks_costs_nothing(self):
        self.assertIsNone(whiskers.picture(np.zeros((3, 3)), np.array([[0, 1, 2]]), None, {"marks": {}}))


class Option(unittest.TestCase):
    def asked(self, *more):
        from unittest import mock

        caught = []

        def made(prompt, out, size, stands, symmetric, settings, stages, kept=None, typed=None):
            caught.append(settings)
            return 0, None

        with mock.patch.object(command, "made", made), contextlib.redirect_stderr(io.StringIO()):
            command.main(["make", "a cat", "--out", "out", *more])
        return caught.pop()

    def test_the_option_reaches_the_settings_and_the_record(self):
        self.assertTrue(self.asked().whiskers)
        settings = self.asked("--no-whiskers")
        self.assertFalse(settings.whiskers)
        self.assertEqual(ledger.settings_of(settings)["whiskers"], False)
        # Without it the settings kept are as before (no new key).
        self.assertNotIn("whiskers", ledger.settings_of(self.asked()))

    def test_a_job_keeps_the_run_s_choice(self):
        folder = tempfile.mkdtemp()
        try:
            path = os.path.join(folder, "cat")
            job = pipeline.Job(path, "a cat", settings=pipeline.Settings(verify=False, whiskers=False))
            self.assertFalse(pipeline.wants_whiskers(job.record))
            job = pipeline.Job(path, "a cat", settings=pipeline.Settings(verify=False))
            self.assertTrue(pipeline.wants_whiskers(job.record))
            job.save()
            with open(os.path.join(path, "job.json")) as file:
                self.assertNotIn("whiskers", json.load(file)["settings"])
            # `finish` (no settings) keeps what the record says.
            pipeline.Job(path, "a cat", settings=pipeline.Settings(verify=False, whiskers=False)).save()
            self.assertFalse(pipeline.wants_whiskers(pipeline.Job(path).record))
        finally:
            shutil.rmtree(folder)

    def test_a_batch_run_again_with_the_choice_changed_finishes_again(self):
        folder = tempfile.mkdtemp()
        try:
            path = os.path.join(folder, "cat")
            job = pipeline.Job(path, "a cat", settings=pipeline.Settings(verify=False))
            np.savez_compressed(job.path("painted.npz"), colours=np.zeros((1, 3)))
            with open(job.path(f"{job['slug']}.glb"), "wb") as file:
                file.write(b"glb")
            job.record["finished_from"] = pipeline.made_stamp(job)
            job.save()
            # Run again as it was: finished; with --no-whiskers: wanted again, then finished once it has been.
            again = pipeline.Job(path, "a cat", settings=pipeline.Settings(verify=False))
            self.assertFalse(pipeline.stage_wanted(again, "finish"))
            changed = pipeline.Job(path, "a cat", settings=pipeline.Settings(verify=False, whiskers=False))
            self.assertTrue(pipeline.stage_wanted(changed, "finish"))
            changed.record["finished_from"] = pipeline.made_stamp(changed)
            self.assertFalse(pipeline.stage_wanted(changed, "finish"))
            # And back: whiskers wanted again, finished again.
            back = pipeline.Job(path, "a cat", settings=pipeline.Settings(verify=False))
            back.record["finished_from"] = changed.record["finished_from"]
            self.assertTrue(pipeline.stage_wanted(back, "finish"))
            # A cow has no whiskers: its stamp stays the same with the choice changed, so it is not finished again.
            cow = pipeline.Job(os.path.join(folder, "cow"), "a cow", settings=pipeline.Settings(verify=False))
            np.savez_compressed(cow.path("painted.npz"), colours=np.zeros((1, 3)))
            stamp = pipeline.made_stamp(cow)
            changed = pipeline.Job(cow.folder, "a cow", settings=pipeline.Settings(verify=False, whiskers=False))
            self.assertFalse(pipeline.wants_whiskers(changed.record))
            self.assertEqual(pipeline.made_stamp(changed), stamp)
        finally:
            shutil.rmtree(folder)

    def test_a_record_without_settings_keeps_the_choice(self):
        folder = tempfile.mkdtemp()
        try:
            path = os.path.join(folder, "cat")
            pipeline.Job(path, "a cat", settings=pipeline.Settings(verify=False)).save()
            with open(os.path.join(path, "job.json")) as file:
                record = json.load(file)
            record.pop("settings", None)
            with open(os.path.join(path, "job.json"), "w") as file:
                json.dump(record, file)
            job = pipeline.Job(path, "a cat", settings=pipeline.Settings(verify=False, whiskers=False))
            self.assertEqual(job.record["settings"], {"whiskers": False})
            self.assertFalse(pipeline.wants_whiskers(job.record))
            job.save()
            # Run again without the option: the key goes, whiskers are wanted again.
            job = pipeline.Job(path, "a cat", settings=pipeline.Settings(verify=False))
            self.assertTrue(pipeline.wants_whiskers(job.record))
        finally:
            shutil.rmtree(folder)

    def test_a_remake_from_a_bug_report_keeps_the_choice(self):
        from model_maker import bug_report

        def order(settings):
            report = SimpleNamespace(record={"prompt": "a cat", "settings": settings}, sidecar={}, about={})
            return bug_report.order_of(report)

        self.assertFalse(order({"tries": 4, "whiskers": False}).settings["whiskers"])
        self.assertNotIn("whiskers", order({"tries": 4}).settings)
        self.assertFalse(pipeline.Settings(verify=False, **order({"whiskers": False}).settings).whiskers)


class Budget(unittest.TestCase):
    def test_the_whiskers_triangles_come_out_of_a_budget_given(self):
        from unittest import mock

        from model_maker import simplify

        def simplified(corners, triangles, wanted):
            return corners, triangles[:wanted], np.arange(len(corners)), "edge collapse"

        corners, triangles = ellipsoid((0, 0, 0), (1, 1, 1), rings=80, segments=160)
        colours = np.zeros((len(corners), 3))
        record = {"settings": {"triangles": 20000, "triangles_kept": True}}
        reserve = whiskers.most_triangles(CAT)
        with mock.patch.object(simplify, "simplified", simplified):
            _, kept, _, cut = pipeline.within_budget(record, corners, triangles, colours, reserve)
        self.assertLessEqual(len(kept) + reserve, 20000)
        self.assertEqual(cut["kept_for_parts"], reserve)
        self.assertEqual(pipeline.whiskers_wanted(record, CAT), (True, ""))
        # Without a budget given nothing is cut, whiskers or not.
        _, kept, _, cut = pipeline.within_budget({"settings": {"triangles": 20000}}, corners, triangles, colours,
                                                 reserve)
        self.assertEqual(len(kept), len(triangles))
        self.assertIsNone(cut)

    def test_a_budget_too_small_to_share_keeps_them_out(self):
        for budget in (1000, 3015):
            wanted, why = pipeline.whiskers_wanted({"settings": {"triangles": budget, "triangles_kept": True}}, CAT)
            self.assertFalse(wanted)
            self.assertIn(f"--triangles {budget}", why)
        self.assertTrue(pipeline.whiskers_wanted({"settings": {"triangles": 3016, "triangles_kept": True}}, CAT)[0])
        # A kind without whiskers and --no-whiskers.
        self.assertFalse(pipeline.whiskers_wanted({}, SimpleNamespace(kind="animal", noun="cow"))[0])
        self.assertEqual(pipeline.whiskers_wanted({"settings": {"whiskers": False}}, CAT),
                         (False, "left out: --no-whiskers"))


if __name__ == "__main__":
    unittest.main()
