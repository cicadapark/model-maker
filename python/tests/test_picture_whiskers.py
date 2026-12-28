"""The whiskers of a front picture on made-up heads: marked where a line went away, taken off, joined to whole hairs."""
import types
import unittest

import numpy as np

from model_maker import brow_hairs, dark_hairs, picture_whiskers, side_hairs, whisker_joining

from . import front_picture_shapes as shapes


def off_line(line, places):
    """How far (in pixels) places are from the straight line they should lie on, at most."""
    start, end = (np.array(p, float) for p in line)
    along = (end - start) / np.linalg.norm(end - start)
    off = np.asarray(places) - start
    return np.abs(off[:, 0] * along[1] - off[:, 1] * along[0]).max()


class AHead(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lines = shapes.whisker_lines()
        cls.bare = shapes.fur_head()
        cls.shown = shapes.with_lines(cls.bare, cls.lines)
        cls.head = picture_whiskers.Head(cls.shown, [cls.bare], shapes.NOSE, shapes.WIDTH)
        cls.marks, cls.clean, cls.looked = picture_whiskers.marked_and_removed(cls.head)

    def test_each_whisker_is_marked_where_it_is_drawn(self):
        # One may come in two pieces where it leaves the head's outline; whisker_joining.py joins them.
        for line in self.lines:
            pieces = [mark for mark in self.marks if off_line(line, mark["points"]) < 4]
            self.assertGreater(sum(mark["length"] for mark in pieces), 0.25)
        for mark in self.marks:
            self.assertLess(min(off_line(line, mark["points"]) for line in self.lines), 4)

    def test_they_are_gone_from_the_clean_picture_and_the_rest_stays(self):
        bare, shown, clean = (np.asarray(p).astype(float) for p in (self.bare, self.shown, self.clean))
        drawn = np.abs(shown - bare).max(-1) > 60
        self.assertLess(np.abs(clean - bare).max(-1)[drawn].mean(), 0.15 * np.abs(shown - bare).max(-1)[drawn].mean())
        self.assertTrue((clean[620:640, 495:530] == shown[620:640, 495:530]).all())      # the nose

    def test_a_line_every_cleaned_picture_still_has_counts_as_less_gone(self):
        head = picture_whiskers.Head(self.shown, [self.shown], shapes.NOSE, shapes.WIDTH)
        kept = [mark["gone"] for mark in picture_whiskers.first_marks(head)]
        went = [mark["gone"] for mark in self.marks if "gone" in mark]
        self.assertLess(max(kept, default=0), 0.7)
        self.assertGreater(min(went), 0.9)

    def test_a_brow_line_on_the_face_is_no_whisker(self):
        brow = {"points": [[380 + 4 * k, 420 + k] for k in range(40)]}
        self.assertTrue(picture_whiskers.on_face_above(self.head, brow))
        lower = {"points": [[380 - 4 * k, 660 + k] for k in range(20)]}
        self.assertFalse(picture_whiskers.on_face_above(self.head, lower))

    def test_an_arch_from_the_pad_is_a_whisker_though_it_rises_above_the_nose(self):
        across = np.linspace(0, 1, 40)
        # From beside the nose up to 0.12 head widths above it, then down again, all on the face.
        arch = {"points": np.stack([400 - 150 * across, 600 - 4 * 52 * across * (1 - across)], 1).tolist()}
        self.assertLess(min(y for _, y in arch["points"]), shapes.NOSE[1] - 0.08 * shapes.WIDTH)
        self.assertFalse(picture_whiskers.on_face_above(self.head, arch))
        # The same arch over the eye is a brow.
        brow = {"points": [[x, y - 110] for x, y in arch["points"]]}
        self.assertTrue(picture_whiskers.on_face_above(self.head, brow))

    def test_the_whole_whiskers_start_at_the_muzzle_on_both_sides(self):
        whole = whisker_joining.whole(self.marks, np.array(shapes.NOSE), shapes.WIDTH)["whole"]
        for side in (-1, 1):
            mine = [w for w in whole if w["side"] == side]
            self.assertGreaterEqual(len(mine), 3)
            for whisker in mine:
                root, tip = np.array(whisker["points"][0]), np.array(whisker["points"][-1])
                self.assertLess(abs(root[0] - 512), abs(tip[0] - 512))


class Joining(unittest.TestCase):
    def test_a_side_with_no_mark_gives_none_at_all(self):
        one = {"side": 1, "points": [[640 + 4 * k, 650.0] for k in range(50)], "length": 0.33, "strength": 1.0}
        found = whisker_joining.whole([one], np.array(shapes.NOSE), shapes.WIDTH)
        self.assertEqual((found["whole"], found["chin"]), ([], []))


class DarkHairs(unittest.TestCase):
    """The hairs hardly darker than the fur (a dog's)."""

    @classmethod
    def setUpClass(cls):
        cls.bare = shapes.fur_head()
        # Seen on one side only.
        cls.lines = [((590, 640 + 22 * k), (740, 650 + 40 * k)) for k in range(4)]
        cls.shown = shapes.with_lines(cls.bare, cls.lines, colour=(96, 70, 50), width=2)

    def test_they_are_found_mirrored_to_the_other_side_and_taken_off(self):
        nose = np.array(shapes.NOSE)
        found, clean = dark_hairs.found_and_removed(self.shown, self.shown, nose, shapes.WIDTH, light_too=False)
        sides = {side: sorted(h["points"][0][1] for h in found if h["side"] == side) for side in (-1, 1)}
        self.assertGreaterEqual(len(sides[1]), dark_hairs.LEAST_A_SIDE)
        self.assertEqual(sides[1], sides[-1])
        bare, shown, clean = (np.asarray(p).astype(float) for p in (self.bare, self.shown, clean))
        drawn = np.abs(shown - bare).max(-1) > 40
        self.assertLess(np.abs(clean - bare).max(-1)[drawn].mean(), 0.5 * np.abs(shown - bare).max(-1)[drawn].mean())

    def test_a_line_seen_only_before_the_backdrop_is_a_whisker_but_not_a_dog_s(self):
        # Two more lines, both beside the head: a long whisker's end, or the tip of a neck ruff.
        shown = shapes.with_lines(self.shown, [((850, 560 + 40 * k), (930, 575 + 45 * k)) for k in range(2)],
                                  colour=(96, 70, 50), width=2)

        def longest_reach(long_too):
            found, _ = dark_hairs.found_and_removed(shown, shown, np.array(shapes.NOSE), shapes.WIDTH, False, long_too)
            return max(x for hair in found if hair["side"] == 1 for x, _ in hair["points"])

        self.assertLess(longest_reach(long_too=False), 760)
        self.assertGreater(longest_reach(long_too=True), 900)

    def test_a_dog_s_short_lines_are_left_out_but_the_longest_three_stay(self):
        def hair(length):
            return {"places": np.linspace((0, 0), (length, 0), 20)}

        def left(*lengths):
            return [round(float(dark_hairs.size_of(h["places"]))) for h in
                    dark_hairs._without_short_lines([hair(n) for n in lengths])]

        self.assertEqual(left(40, 100, 60, 49, 90, 51), [100, 90, 60, 51])
        self.assertEqual(left(20, 100, 30, 10), [100, 30, 20])
        self.assertEqual(left(), [])

    def test_of_two_that_cross_the_clearer_stays_and_none_rises_from_below_the_nose(self):
        def hair(start, end, strength):
            return {"side": 1, "strength": strength, "places": np.linspace(start, end, 20)}

        face = types.SimpleNamespace(nose=np.array(shapes.NOSE), width=shapes.WIDTH)
        clear, crossing = hair((600, 640), (800, 700), 20.0), hair((600, 690), (790, 650), 9.0)
        below, rising = hair((600, 720), (800, 780), 9.0), hair((600, 660), (700, 640), 30.0)
        nearly = hair((640, 760), (700, 736 + 8), 9.0)      # ends just under `below`: a little longer, it crosses
        kept = dark_hairs._clear_of_each_other(face, [crossing, clear, below, rising, nearly])
        self.assertEqual([id(h) for h in kept], [id(clear), id(below)])
        # On the other side of the head nothing is crossed.
        other = dict(clear, side=-1, places=clear["places"] * [-1, 1] + [1024, 0])
        self.assertEqual(len(dark_hairs._clear_of_each_other(face, [clear, other])), 2)

    def test_a_bare_muzzle_gives_none(self):
        found, _ = dark_hairs.found_and_removed(self.bare, self.bare, np.array(shapes.NOSE), shapes.WIDTH, False)
        self.assertIsNone(found)


class OtherHairs(unittest.TestCase):
    def test_a_head_without_brow_hairs_stays_as_it_is(self):
        bare = shapes.fur_head()
        hairs, clean = brow_hairs.marked_and_removed(bare, np.array(shapes.NOSE), shapes.WIDTH)
        self.assertEqual(hairs, [])
        self.assertLess(np.abs(np.asarray(clean).astype(int) - np.asarray(bare)).max(), 4)

    def test_short_pale_hairs_on_the_side_head_go(self):
        bare = shapes.fur_head()
        # The side head looks left: the nose at the left, the cheek behind it.
        hairs = [((330 + 60 * k, 600 + 12 * k), (380 + 60 * k, 622 + 12 * k)) for k in range(4)]
        shown = shapes.with_lines(bare, hairs, colour=(250, 248, 244), width=2)
        clean, count = side_hairs.removed(shown, [250.0, 600.0], True)
        before = np.abs(np.asarray(shown).astype(float) - np.asarray(bare)).max(-1)
        after = np.abs(np.asarray(clean).astype(float) - np.asarray(bare)).max(-1)
        drawn = before > 40
        self.assertGreater(count, 0)
        self.assertLess(after[drawn].mean(), 0.4 * before[drawn].mean())


if __name__ == "__main__":
    unittest.main()
