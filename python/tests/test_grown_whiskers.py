"""Whiskers grown from what a front picture showed, on a made-up animal."""
import copy
import json
import types
import unittest

import numpy as np

from model_maker import grown_whiskers, pipeline, whiskers

from .test_whiskers import JOINTS, animal

NOSE, WIDTH, EYES = [500.0, 500.0], 400.0, [[414.0, 380.0], [586.0, 380.0]]


def seen(a_side=4, length=0.35, brow=0):
    def hair(side, row, up=0.0):
        root = np.array([NOSE[0] + side * 0.12 * WIDTH, NOSE[1] + 14 * row - up])
        return {"side": side, "points": [list(root + [side * s * length * WIDTH, 0]) for s in np.linspace(0, 1, 9)],
                "length": length, "strength": 1.0 + 0.1 * row}

    marks = {"whole": [hair(side, row) for side in (-1, 1) for row in range(a_side)], "chin": []}
    return marks, [hair(1, row, up=130) for row in range(brow)]


def subject(noun):
    return types.SimpleNamespace(kind="animal", noun=noun)


def remembered(thin=False, **how):
    marks, brow = seen(**how)
    # As the job keeps it: through a file.
    return json.loads(json.dumps(grown_whiskers.remembered(marks, brow, NOSE, WIDTH, EYES, thin)))


class Grown(unittest.TestCase):
    def setUp(self):
        self.corners, self.triangles, _ = animal()

    def grown(self, noun, kept):
        return grown_whiskers.grown(subject(noun), self.corners, self.triangles, JOINTS, kept)

    def test_as_many_as_seen_both_sides_and_no_strand_inside(self):
        made = self.grown("cat", remembered())
        self.assertEqual((made["record"]["left"], made["record"]["right"]), (4, 4))
        self.assertEqual(made["part"]["name"], whiskers.NAME)
        body = whiskers.Body(self.corners, self.triangles)
        for strand in made["strands"]:
            self.assertLessEqual(whiskers.deepest_inside(body, whiskers.centre_line(strand["path"])),
                                 whiskers.MOST_INSIDE_M)

    def test_the_budget_knows_the_most_they_can_add(self):
        kept = remembered(brow=2)
        made = self.grown("cat", kept)
        self.assertLessEqual(len(made["part"]["triangles"]), grown_whiskers.most_triangles(subject("cat"), kept))
        self.assertEqual(grown_whiskers.most_triangles(subject("cat"), kept),
                         (8 + 4) * grown_whiskers.TRIANGLES_A_STRAND)
        self.assertEqual(grown_whiskers.most_triangles(subject("cat"), None), whiskers.most_triangles(subject("cat")))
        self.assertEqual(grown_whiskers.most_triangles(subject("cow"), None), 0)

    def test_a_budget_too_small_for_those_seen_leaves_them_out(self):
        kept = remembered(a_side=20)
        record = {"settings": {"triangles_kept": True, "triangles": 5000}}
        self.assertTrue(pipeline.whiskers_wanted(record, subject("cat"))[0])
        self.assertFalse(pipeline.whiskers_wanted(record, subject("cat"), kept)[0])
        self.assertEqual(pipeline.whiskers_wanted({"settings": {"whiskers": False}}, subject("cat"), kept),
                         (False, "left out: --no-whiskers"))

    def test_too_few_seen_the_table_gives_the_places_and_the_picture_the_length(self):
        kept = remembered(a_side=2, length=0.2)
        self.assertFalse(grown_whiskers.enough_seen(kept))
        made = self.grown("cat", kept)
        usual = whiskers.whiskers(subject("cat"), self.corners, self.triangles, JOINTS)
        self.assertEqual(made["record"]["a_side"], usual["record"]["a_side"])
        self.assertLess(made["record"]["length_m"][1], usual["record"]["length_m"][1])
        self.assertLess(made["record"]["root_radius_m"], usual["record"]["root_radius_m"])

    def test_a_dog_s_are_thin_and_black_and_nothing_leaks_to_the_next_animal(self):
        kinds, radius = copy.deepcopy(whiskers.KINDS), whiskers.RADIUS_SHARE
        first = self.grown("cat", remembered())
        dog = self.grown("dog", remembered(thin=True))
        fox = self.grown("fox", remembered(thin=True))
        self.grown("fox", remembered(a_side=1))
        again = self.grown("cat", remembered())
        self.assertEqual(dog["part"]["colour"], whiskers.BLACK)
        usual = first["record"]["root_radius_m"]
        self.assertAlmostEqual(fox["record"]["root_radius_m"], 0.6 * usual, places=5)
        self.assertAlmostEqual(dog["record"]["root_radius_m"], 0.35 * usual, places=5)
        self.assertTrue((first["part"]["corners"] == again["part"]["corners"]).all())
        self.assertEqual((whiskers.KINDS, whiskers.RADIUS_SHARE), (kinds, radius))

    def test_a_dog_s_lie_further_back_along_the_muzzle(self):
        # The made-up animal looks along +x.
        def furthest_ahead(noun):
            made = self.grown(noun, remembered(thin=True))
            return max(np.asarray(s["path"])[-1][0] - np.asarray(s["path"])[0][0] for s in made["strands"])

        self.assertLess(furthest_ahead("dog"), furthest_ahead("fox"))

    def test_brow_hairs_of_the_clear_side_serve_both(self):
        kept = remembered(brow=2)
        self.assertEqual(sorted(w["side"] for w in kept["whiskers"] if w["place"] == "brow"), [-1, -1, 1, 1])


if __name__ == "__main__":
    unittest.main()
