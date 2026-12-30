"""The head and the chest painted again from a front picture, and the views joined on the head, on a made-up animal with
a painter that paints one colour (no card)."""
import dataclasses
import types
import unittest
from unittest import mock

import numpy as np
from PIL import Image, ImageDraw

from model_maker import animal_head, eye_match, head_pass, paint, paint_join, view_agreement
from model_maker.mesh_tools import corner_normals

from . import front_picture_shapes as shapes
from .test_whiskers import ellipsoid, joined

GREEN = (20, 200, 40)
HEAD = {"forward": np.array([1.0, 0, 0]), "left": np.array([0, 0, -1.0]), "nose": np.array([0.55, 0.75, 0.0]),
        "head_joint": np.array([0.3, 0.72, 0.0]), "neck_joint": np.array([0.2, 0.6, 0.0]), "head_width": 0.2,
        "head_length": 0.25}


# The animal's parts seen from its side: ((x, y), (half length, half height)).
SIDE_PARTS = (((-0.2, 0.45), (0.6, 0.2)), ((0.4, 0.75), (0.15, 0.1)), ((-0.6, 0.15), (0.04, 0.16)),
              ((0.2, 0.15), (0.04, 0.16)))


def animal():
    legs = [ellipsoid((x, 0.15, z), (0.04, 0.16, 0.04), rings=20, segments=24) for x in (-0.6, 0.2)
            for z in (0.08, -0.08)]
    return joined(ellipsoid((-0.2, 0.45, 0.0), (0.6, 0.2, 0.15)), ellipsoid((0.4, 0.75, 0.0), (0.15, 0.1, 0.1)), *legs)


def in_side_picture(x, y):
    """A place of the animal in the pixels of its side picture (300 x 300)."""
    return 180 + x * 200, 250 - y * 200


# The eye in the side picture, as shares of its width and height.
EYE = tuple(v / 300 for v in in_side_picture(0.47, 0.79))


def side_picture():
    """The animal's cut-out from its side (looking right)."""
    picture = Image.new("L", (300, 300), 0)
    draw = ImageDraw.Draw(picture)
    for (x, y), (long, high) in SIDE_PARTS:
        draw.ellipse((*in_side_picture(x - long, y + high), *in_side_picture(x + long, y - high)), fill=255)
    return np.asarray(picture) > 127


def front_picture(overlaps=True):
    """The animal from the front as a cut-out picture; `overlaps` False: a flat thing that is not this animal."""
    alpha = Image.new("L", (600, 600), 0)
    draw = ImageDraw.Draw(alpha)
    if overlaps:
        for box in ((240, 60, 360, 180), (210, 180, 390, 420), (228, 384, 276, 576), (324, 384, 372, 576)):
            draw.ellipse(box, fill=255)
    else:
        draw.rectangle((295, 60, 305, 576), fill=255)
    rgb = np.full((600, 600, 3), 120, np.uint8)
    return Image.fromarray(np.dstack([rgb, np.asarray(alpha)]))


def cloud_of(corners, triangles):
    """Points all over the skin, each from the body view that looks at it most squarely, grey."""
    middles = corners[triangles].mean(1)
    normals = corner_normals(corners, triangles)[triangles[:, 0]]
    directions = np.array(head_pass.towards_cameras(range(6)))
    view_of = (normals @ directions.T).argmax(1).astype(np.int8)
    return (middles.astype(np.float32), normals.astype(np.float32), np.full((len(middles), 3), 0.5, np.float32)), \
        {"view_of": view_of, "directions": directions}


class PaintedAgain(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.patches = [mock.patch("model_maker.paint.cameras", shapes.cameras),
                       mock.patch.object(animal_head, "measured", return_value=HEAD)]
        for patch in cls.patches:
            patch.start()
        cls.corners, cls.triangles = animal()
        cls.mask = side_picture()
        cls.cloud, cls.views = cloud_of(cls.corners, cls.triangles)
        cls.painter = shapes.OneColour(GREEN)
        cls.after, cls.views_after, cls.pictures, cls.record = cls.again(front_picture(), cls.painter)

    @classmethod
    def tearDownClass(cls):
        for patch in cls.patches:
            patch.stop()

    @classmethod
    def again(cls, front, painter):
        sharp = np.dstack([np.full((*cls.mask.shape, 3), 120, np.uint8), cls.mask.astype(np.uint8) * 255])
        references = head_pass.References(front, (300, 120), [(280, 96), (320, 96)], 60, Image.fromarray(sharp),
                                          EYE)
        return head_pass.painted_again(painter, cls.corners, cls.triangles, cls.mask, references, "an animal", 3, 20,
                                       cls.cloud, cls.views, report=lambda line: None)

    def test_three_paintings_with_the_job_s_own_words_and_seed(self):
        self.assertEqual([(asked["words"], asked["seed"]) for asked in self.painter.asked], [("an animal", 3)] * 3)

    def test_the_chest_paint_stays_in_its_box_and_in_the_front_view(self):
        count = len(self.cloud[0])
        changed = (self.after[2][:count] != self.cloud[2]).any(1)
        self.assertGreater(changed.sum(), 100)
        front_view = int(np.argmax(np.array(self.views["directions"]) @ [1, 0, 0]))
        self.assertEqual(set(self.views["view_of"][changed]), {front_view})
        # The box holds the front part of the body only: the hind legs and the back of the body keep their paint, also
        # where the front view had painted them.
        x = self.cloud[0][:, 0]
        depth = max(np.ptp(self.corners[:, 1]), np.ptp(self.corners[:, 2])) * 1.01
        behind = x < self.corners[:, 0].max() - depth
        self.assertTrue((behind & (self.views["view_of"] == front_view)).any())
        self.assertFalse((changed & behind).any())

    def test_the_head_s_views_are_added_on_the_head_only(self):
        count = len(self.cloud[0])
        self.assertTrue((self.after[0][:count] == self.cloud[0]).all())
        self.assertEqual(set(self.views_after["view_of"][count:]), set(range(6, 12)))
        self.assertEqual(len(self.views_after["directions"]), 12)
        self.assertGreater(self.after[0][count:, 0].min(), 0.2)

    def test_a_front_picture_that_does_not_fit_leaves_the_chest_as_it_was(self):
        after, _, _, record = self.again(front_picture(overlaps=False), shapes.OneColour(GREEN))
        self.assertIn("does not fit", record["body_front"]["why"])
        self.assertTrue((after[2][:len(self.cloud[0])] == self.cloud[2]).all())

    def test_a_weak_match_is_no_eye(self):
        view, middle = Image.new("RGB", (paint.SIDE, paint.SIDE)), paint.SIDE / 2
        for second, eyes in ((0.7, [0.8, 0.7]), (0.38, [0.8])):
            places = [(np.array([middle - 20, middle]), 0.8), (np.array([middle + 20, middle]), second)]
            with mock.patch("model_maker.picture_eyes._eye_in_view", return_value=None), \
                    mock.patch.object(eye_match, "_in_front_view", side_effect=places):
                found = eye_match.found(self.corners, self.triangles, view, view, None, dict.fromkeys(range(6)),
                                        lambda level, box: None)
            self.assertEqual([eye.alike for eye in found], eyes)

    def test_an_eye_the_side_view_shows_elsewhere_is_not_sure_and_a_second_one(self):
        view, middle = Image.new("RGB", (paint.SIDE, paint.SIDE)), paint.SIDE / 2

        def found(at_side):
            places = [(np.array([middle - 20, middle]), 0.8), (np.array([middle + 20, middle]), 0.8)]
            with mock.patch("model_maker.picture_eyes._eye_in_view", return_value=at_side), \
                    mock.patch.object(eye_match, "_in_front_view", side_effect=places):
                return eye_match.found(self.corners, self.triangles, view, view, None, dict.fromkeys(range(6)),
                                       lambda level, box: None)

        unseen = found(None)
        self.assertEqual([(eye.side, eye.second) for eye in unseen], [(None, None)] * 2)
        # The made-up head looks along +x and stands level: a place in the side view is (x, y).
        x, y = unseen[0].front[:2]
        for behind, sure in ((0.0, True), (1.5 * eye_match.SAME_EYE * HEAD["head_width"], False)):
            for eye in found((np.array([x - behind, y]), 0.9)):
                self.assertEqual((eye.side is not None, eye.second is not None), (sure, not sure))
                at_side = eye.side if sure else eye.second
                self.assertLess(abs(at_side[0] - (x - behind)), 0.1 * HEAD["head_width"])

    def painted_and_pair(self):
        paint = {"colours": np.zeros((3, 3)), "cloud_points": self.after[0], "cloud_normals": self.after[1],
                 "cloud_colours": self.after[2], "cloud_from": np.zeros(len(self.after[0]), np.int16),
                 "cloud_view": self.views_after["view_of"], "view_directions": self.views_after["directions"]}
        pair = [eye_match.Eye(np.asarray(HEAD["nose"]) + [-0.05, 0.06, side * 0.05], None,
                              np.array([0.0, 0, side]), (0.8, 0.5), 0.9) for side in (1, -1)]
        return paint, pair

    def test_one_sure_eye_joins_both_sides_as_two_do(self):
        """Without its mirrored place the other side would keep the side view's eye beside the front view's."""
        paint, pair = self.painted_and_pair()
        sure = [dataclasses.replace(eye, side=eye.front + [0.01, 0, 0]) for eye in pair]
        shares = []
        for matched in (sure, sure[:1]):
            out, _ = paint_join.joined(paint, self.corners, self.triangles, EYE, self.mask, (), matched)
            front = view_agreement.head_front(self.after[0], self.views_after["view_of"],
                                              self.views_after["directions"])
            shares.append([(out["cloud_view"][np.linalg.norm(out["cloud_points"] - eye.front, axis=1) < 0.03]
                            == front).mean() for eye in pair])
        np.testing.assert_allclose(shares[1], shares[0], atol=0.02)

    def test_joined_every_place_of_the_head_has_one_view(self):
        paint, pair = self.painted_and_pair()
        sure = [dataclasses.replace(eye, side=eye.front + [0.01, 0, 0]) for eye in pair]
        beside = [dataclasses.replace(eye, seen=(0.5, 0.8)) for eye in sure]
        # No eye is sure: the front view keeps them when it shows a pair, else the side view. A sure eye, also a single
        # one: the view that sees it more squarely.
        # Beside a sure eye one the side view does not show, and one it shows elsewhere.
        unseen = [sure[0], pair[1]]
        elsewhere = [sure[0], dataclasses.replace(pair[1], second=pair[1].front - [0.05, 0, 0])]
        for side_way, matched, painted_over in ((False, pair, 2), (True, pair[:1], 0), (False, sure, 0),
                                                (False, sure[:1], 1), (False, unseen, 0), (False, elsewhere, 1),
                                                (True, beside, 0)):
            nostrils = np.array([[0.52, 0.76, 0.04], [0.52, 0.76, -0.04]]) if side_way else ()
            out, record = paint_join.joined(paint, self.corners, self.triangles, EYE, self.mask, nostrils, matched)
            self.assertEqual(record["eyes_from"] == "side", side_way)
            self.assertEqual(len(record.get("side_eye_points", ())), painted_over)
            lengths = {len(out[name]) for name in (*paint_join.POINT_ARRAYS, "chosen")}
            self.assertEqual(len(lengths), 1)
            self.assertLess(lengths.pop(), len(self.after[0]))
            self.assertLessEqual(record["seam_step_after"], record["seam_step_before"] + 1e-6)
            # The unused views (from behind, above and below the head) leave no paint.
            front = view_agreement.head_front(self.after[0], self.views_after["view_of"],
                                              self.views_after["directions"])
            unused = view_agreement.unused_head_views(self.views_after["directions"], front)
            self.assertEqual(len(unused), 3)
            # Of the head views not used, only the one from above stays, when the front view keeps the eyes.
            self.assertFalse(set(out["cloud_view"]) & unused
                             - (set() if side_way else {paint_join.HEAD_FROM_ABOVE}))
            # At the nose the front view paints; far from the head nothing changed.
            at_nose = np.linalg.norm(out["cloud_points"] - HEAD["nose"], axis=1) < 0.03
            self.assertEqual(set(out["cloud_view"][at_nose]), {front})
            self.assertFalse(out["chosen"][out["cloud_points"][:, 0] < -0.1].any())

    def test_beside_a_sure_eye_one_painted_elsewhere_leaves_no_second_eye(self):
        paint, (one, other) = self.painted_and_pair()
        points = paint["cloud_points"].astype(float)
        front = view_agreement.head_front(self.after[0], self.views_after["view_of"], self.views_after["directions"])
        # The side view paints the sure eye a little behind the front view's, the other one far behind it.
        places = [(one.front, one.front - [0.01, 0, 0]), (other.front, other.front - [0.034, 0, 0])]
        colours = np.full((len(points), 3), 0.7, np.float32)
        for in_front, at_side in places:
            colours[(np.linalg.norm(points - in_front, axis=1) < 0.012) & (paint["cloud_view"] == front)] = 0.05
            colours[(np.linalg.norm(points - at_side, axis=1) < 0.014) & (paint["cloud_view"] != front)] = 0.05
        matched = [dataclasses.replace(one, side=places[0][1]), dataclasses.replace(other, second=places[1][1])]
        # The side picture has its eye 0.1 head widths ahead of where the side view paints it.
        ahead = places[1][1] + [0.1 * HEAD["head_width"], 0, 0]
        in_picture = tuple(value / 300 for value in in_side_picture(*ahead[:2]))
        out, record = paint_join.joined(dict(paint, cloud_colours=colours), self.corners, self.triangles,
                                        in_picture, self.mask, (), matched)
        self.assertEqual(record["eyes_from"], "front")
        dark = out["cloud_points"][out["cloud_colours"].mean(1) < 0.35]
        for in_front, _ in places:
            away = np.linalg.norm(dark - in_front, axis=1)
            # One point of a body view may stay.
            self.assertLess(((away > 0.02) & (away < 0.09)).sum(), 0.03 * (away < 0.012).sum())


class TheTopOfTheMuzzle(unittest.TestCase):
    def test_the_view_from_above_stays_only_there_and_only_the_front_s_way(self):
        head = {"nose": np.zeros(3), "forward": np.array([1.0, 0, 0]), "left": np.array([0.0, 0, 1.0]),
                "head_width": 1.0, "head_joint": np.array([-0.8, 0.1, 0]), "neck_joint": np.array([-1.2, -0.3, 0])}
        up = np.array([0.0, 1, 0])
        directions = np.tile([0.0, 0, 1], (12, 1))
        directions[paint_join.HEAD_FROM_ABOVE] = up
        # On the muzzle's top; beside it; on the crown; before the nose; seen at a slant.
        places = np.array([[-0.3, 0.15, 0], [-0.3, 0.15, 0.3], [-0.9, 0.3, 0], [0.1, 0.1, 0], [-0.3, 0.15, 0]])
        slant = np.array([0.0, 0.5, 0.75 ** 0.5])
        paint = {"cloud_points": places, "cloud_normals": np.array([up, up, up, up, slant]),
                 "cloud_view": np.full(5, paint_join.HEAD_FROM_ABOVE), "view_directions": directions}
        front, unused = view_agreement.HEAD_VIEWS_FROM, {paint_join.HEAD_FROM_ABOVE}
        self.assertEqual(paint_join._usable(paint, head, front, unused, False).tolist(),
                         [True, False, False, False, False])
        self.assertFalse(paint_join._usable(paint, head, front, unused, True).any())


class AnEyeNearTheNose(unittest.TestCase):
    """One side of a flat made-up head without whiskers. Its nose is near its eye, as a pig's is: the side view paints
    the eye, and the front view paints pale skin over the same place."""

    FRONT, SIDE = view_agreement.HEAD_VIEWS_FROM, view_agreement.HEAD_VIEWS_FROM + 1
    EYE = np.array([0.0, 0.1, 0.0])
    SKIN, DARK = 0.7, 0.05

    def setUp(self):
        x, y = (v.ravel() for v in np.meshgrid(np.linspace(-0.5, 0.5, 200), np.linspace(-0.3, 0.5, 160)))
        places = np.column_stack([x, y, np.zeros(len(x))])
        # The side view sees all of it, the front view from half way over the eye on, and well.
        from_front = places[x > 0]
        tilted = np.array([0.6, 0.0, 0.8])
        directions = np.zeros((12, 3))
        directions[self.SIDE], directions[self.FRONT] = tilted, tilted
        points = np.concatenate([places, from_front])
        view = np.repeat([self.SIDE, self.FRONT], [len(places), len(from_front)])
        colours = np.full((len(points), 3), self.SKIN)
        eye = np.linalg.norm(points - self.EYE, axis=1) < 0.06
        colours[eye & (view == self.SIDE)] = self.DARK
        head = dict(HEAD, nose=np.array([0.3, 0.05, 0.0]), head_joint=np.array([-1.0, 0.05, 0.0]), head_width=1.0)
        paint = {"cloud_points": points, "cloud_normals": np.tile(tilted, (len(points), 1)), "cloud_view": view,
                 "cloud_colours": colours, "view_directions": directions}
        self.at = paint_join._NearHead(paint, head, self.FRONT, "side")
        self.eyes = [(self.EYE, np.array([0, 0, 1.0]))]

    def on_eye(self, within=0.05):
        return np.linalg.norm(self.at.points - self.EYE, axis=1) < within

    def test_the_border_with_the_front_view_does_not_cut_the_eye(self):
        paint_join._views_chosen(self.at, paint_join._score(self.at, self.eyes))
        self.assertEqual(set(self.at.chosen[self.on_eye()]), {self.SIDE})
        # At the nose the front view is still the one chosen.
        at_nose = np.linalg.norm(self.at.points - self.at.head["nose"], axis=1) < 0.05
        self.assertEqual(set(self.at.chosen[at_nose]), {self.FRONT})

    def test_the_paint_round_the_nose_does_not_wipe_the_eye(self):
        # A dark spot of the side view at the nose goes; the eye, in the same zone, stays.
        self.at.left_out = np.zeros(len(self.at.points), bool)
        side = self.at.view == self.SIDE
        spot = side & (np.linalg.norm(self.at.points - [0.3, 0.15, 0.0], axis=1) < 0.03)
        self.at.colours[spot] = self.DARK
        before = self.at.colours.copy()
        self.assertGreater(paint_join._nose_filled(self.at, self.eyes), 0)
        self.assertTrue((self.at.colours[self.on_eye()] == before[self.on_eye()]).all())
        self.assertGreater(self.at.colours[spot].min(), 0.6)


class SecondEye(unittest.TestCase):
    """One side of a flat made-up head: the front view paints its eye there, and the side view its own beside it."""

    FRONT, SIDE = view_agreement.HEAD_VIEWS_FROM, view_agreement.HEAD_VIEWS_FROM + 1
    FUR, DARK = 0.6, 0.05
    EYE = np.array([0.0, 0.0, 0.1])

    def painted_over(self, patch=0.0, dark_to=0.05, front_from=0.06):
        """The points and their colours before and after. `patch`: how much the skin behind the eye, where the hair
        would come from, differs in colour from the fur round it; `dark_to`: how large the side view's eye is;
        `front_from`: where the front view's paint begins."""
        across = np.linspace(-0.7, 0.4, 260)
        x, y = (v.ravel() for v in np.meshgrid(across, np.linspace(-0.4, 0.4, 190)))
        points = np.column_stack([x, y, np.full(len(x), 0.1)])
        view = np.where(x > front_from, self.FRONT, self.SIDE)
        # Fur with hairs running across it.
        colours = np.repeat((self.FUR + 0.05 * np.sign(np.sin(y * 150)))[:, None], 3, 1)
        colours[x < -0.24] += patch
        # The side view's eye at (0, 0), the front view's at (0.1, 0).
        colours[(np.hypot(x, y) < dark_to) & (view == self.SIDE)] = self.DARK
        colours[(np.hypot(x - 0.1, y) < 0.03) & (view == self.FRONT)] = self.DARK
        at = types.SimpleNamespace(points=points, normals=np.tile([0.0, 0, 1], (len(x), 1)), view=view, width=1.0,
                                   front=self.FRONT, left_out=np.zeros(len(x), bool), colours=colours.copy(),
                                   head={"nose": np.array([0.5, -0.3, 0.0]), "forward": np.array([1.0, 0, 0])})
        changed = paint_join._side_eyes_painted_over(at, [(self.EYE, np.array([0, 0, 1.0]))])
        self.assertGreater(changed[0], 20)
        return at, colours

    def test_only_the_front_view_s_eye_stays(self):
        at, before = self.painted_over()
        dark = (before < 0.2).all(1)
        self.assertTrue((dark & (at.view == self.SIDE)).any() and (dark & (at.view == self.FRONT)).any())
        left = (at.colours < 0.4).any(1)
        self.assertFalse((left & (at.view == self.SIDE)).any())
        self.assertTrue((at.colours[at.view == self.FRONT] == before[at.view == self.FRONT]).all())
        # The fur put there has hairs, as the fur round it.
        middle = (np.linalg.norm(at.points - self.EYE, axis=1) < 0.04) & (at.view == self.SIDE)
        self.assertGreater(at.colours[middle].std(), 0.02)
        # Nothing outside the eye's reach changes.
        far = np.linalg.norm(at.points - self.EYE, axis=1) > paint_join.EYE_REACH
        self.assertTrue((at.colours[far] == before[far]).all())

    def test_a_patch_of_a_very_different_colour_gives_no_hair(self):
        spread = {}
        for patch in (0.0, -0.5):
            at, _ = self.painted_over(patch)
            middle = (np.linalg.norm(at.points - self.EYE, axis=1) < 0.04) & (at.view == self.SIDE)
            spread[patch] = at.colours[middle].std()
            self.assertGreater(at.colours[middle].min(), 0.45)      # the fur's colour, not the patch's
        self.assertLess(spread[-0.5], 0.3 * spread[0.0])

    def test_the_rim_fades_and_the_paint_towards_the_nose_stays(self):
        # All of the reach dark, on skin that only the side view painted.
        at, before = self.painted_over(dark_to=paint_join.EYE_REACH, front_from=0.3)
        away, ahead = np.linalg.norm(at.points - self.EYE, axis=1), at.points[:, 0]
        self.assertTrue((at.colours[ahead > paint_join.EYE_AHEAD[0]] == before[ahead > paint_join.EYE_AHEAD[0]]).all())
        half_way = np.abs(away - paint_join.EYE_REACH * (1 - paint_join.EYE_RIM / 2)) < 0.003
        for places, share in ((away < 0.04, 1.0), (half_way & (ahead < 0), 0.5)):
            self.assertAlmostEqual((at.colours[places].mean() - self.DARK) / (self.FUR - self.DARK), share, delta=0.08)

    def test_with_little_fur_painted_round_it_nothing_is_done(self):
        at = types.SimpleNamespace(points=np.tile(self.EYE, (30, 1)), normals=np.tile([0.0, 0, 1], (30, 1)),
                                   view=np.full(30, self.SIDE), width=1.0, front=self.FRONT,
                                   left_out=np.zeros(30, bool), colours=np.zeros((30, 3)),
                                   head={"nose": np.array([0.5, -0.3, 0.0]), "forward": np.array([1.0, 0, 0])})
        self.assertEqual(paint_join._side_eyes_painted_over(at, [(self.EYE, np.array([0, 0, 1.0]))]), [0])
        self.assertTrue((at.colours == 0).all())


class TheViews(unittest.TestCase):
    def test_a_cloud_of_six_views_is_chosen_from_as_before(self):
        self.assertIsNone(view_agreement.head_front(np.zeros((2, 3)), np.array([0, 5]), np.eye(3)))
        self.assertEqual(view_agreement.unused_head_views(np.eye(3), None), set())


class NoseInTheBox(unittest.TestCase):
    def test_a_nose_ahead_of_the_measured_one_is_inside_the_box(self):
        head = {"nose": (1.0, 0, 0), "head_joint": (0.0, 0, 0), "head_width": 0.6}
        ball = np.random.default_rng(1).normal(size=(4000, 3))
        ball = ball / np.linalg.norm(ball, axis=1)[:, None] * 0.3 + [0.7, 0, 0]
        plain = head_pass.head_box(head, ball)
        for ahead in (0.02, 0.2):
            box = head_pass.head_box(head, np.vstack([ball, [[1 + ahead, 0.02, 0]]]))
            self.assertLess((1 + ahead - box.centre[0]) / box.half, 1)
            if ahead == 0.02:
                np.testing.assert_allclose(box.centre, plain.centre)


if __name__ == "__main__":
    unittest.main()
