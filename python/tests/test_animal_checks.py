"""Checks per body plan (animal_checks): built animals of boxes, whole and with the faults the first look showed (a
legged animal on its tail or side, a fish on its side, a snake in a ring), at a cow's size and at a ladybird's."""

import unittest

import numpy as np

from model_maker import animal_checks, words

from . import shapes


def subject(name):
    animal = words.ANIMALS[name]
    return words.Subject(prompt=f"a {name}", kind="animal", noun=name, group=animal["group"], plan=animal["plan"],
                         size_m=animal["size_m"])


def scaled(shape, size):
    corners, triangles = shape
    corners = corners * (size / np.ptp(corners, axis=0).max())
    return corners - np.array([0.0, corners[:, 1].min(), 0.0]), triangles


def four_legged(cell=0.02):
    """A body on four legs, a head forward, a tail: 1.4 m long, standing on y = 0, long along X."""
    legs = [((x, 0.0, z), (x + 0.08, 0.6, z + 0.08)) for x in (-0.45, 0.35) for z in (-0.2, 0.12)]
    body = ((-0.5, 0.55, -0.2), (0.5, 0.95, 0.2))
    head = ((0.5, 0.8, -0.1), (0.8, 1.05, 0.1))
    tail = ((-0.7, 0.75, -0.03), (-0.5, 0.82, 0.03))
    return shapes.surface_of(legs + [body, head, tail], cell)


def insect(cell=0.006):
    """A body on six thin legs whose feet stand out beside it, its back up, 1 unit long (scaled to size)."""
    legs = []
    for x in (-0.3, 0.0, 0.3):
        for side in (-1, 1):
            foot = side * 0.3
            legs.append(((x - 0.01, 0.0, foot - 0.01), (x + 0.01, 0.2, foot + 0.01)))
            legs.append(((x - 0.01, 0.18, min(side * 0.12, foot)), (x + 0.01, 0.2, max(side * 0.12, foot))))
    body = ((-0.45, 0.12, -0.13), (0.45, 0.3, 0.13))
    return shapes.surface_of(legs + [body], cell)


def fish(cell=0.01):
    """A body thin across (Z), a back fin up, a tail fin: 1 unit long, upright."""
    return shapes.surface_of([((-0.4, 0.05, -0.07), (0.4, 0.3, 0.07)), ((-0.1, 0.3, -0.01), (0.15, 0.4, 0.01)),
                              ((-0.55, 0.0, -0.01), (-0.4, 0.35, 0.01))], cell)


def on_its_side(shape):
    """Turned 90 degrees about X: its up (+Y) to +Z, set on the floor."""
    corners, triangles = shape
    corners = corners @ np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]]).T
    return corners - np.array([0.0, corners[:, 1].min(), 0.0]), triangles


def on_its_tail(shape):
    """Turned 90 degrees about Z: its length (X) up, set on the floor."""
    corners, triangles = shape
    corners = corners @ np.array([[0, -1.0, 0], [1, 0, 0], [0, 0, 1]]).T
    return corners - np.array([0.0, corners[:, 1].min(), 0.0]), triangles


def snake(cell=0.01):
    """A low body in an open wave along X, 1 unit long."""
    boxes = []
    for k in range(10):
        x = -0.5 + k * 0.1
        z = 0.06 * (1 if k % 4 in (1, 2) else -1)
        boxes.append(((x, 0.0, z - 0.03), (x + 0.11, 0.05, z + 0.03)))
        boxes.append(((x + 0.07, 0.0, -0.09), (x + 0.11, 0.05, 0.09)))
    return shapes.surface_of(boxes, cell)


def ring(cell=0.01):
    """A body closed in a ring, its head raised: as the grass snake of the first look."""
    outer = [((-0.3, 0.0, -0.3), (0.3, 0.05, -0.24)), ((-0.3, 0.0, 0.24), (0.3, 0.05, 0.3)),
             ((-0.3, 0.0, -0.3), (-0.24, 0.05, 0.3)), ((0.24, 0.0, -0.3), (0.3, 0.05, 0.3)),
             ((0.24, 0.0, -0.03), (0.3, 0.3, 0.03))]
    return shapes.surface_of(outer, cell)


def failed(name, shape):
    _, checks = animal_checks.measured(subject(name), *shape)
    return [c.name for c in checks if c.counted and not c.passed]


class AWholeAnimalPassesItsPlansChecks(unittest.TestCase):
    def test_a_four_legged_animal_on_its_legs(self):
        measures, _ = animal_checks.measured(subject("cow"), *scaled(four_legged(), 2.6))
        self.assertEqual(measures["contacts"], 4, measures)
        self.assertEqual(measures["legs"], 4, measures)
        self.assertEqual(failed("cow", scaled(four_legged(), 2.6)), [])

    def test_an_insect_on_its_legs(self):
        self.assertEqual(failed("ladybird", scaled(insect(), 0.008)), [])

    def test_an_upright_fish(self):
        self.assertEqual(failed("trout", scaled(fish(), 0.4)), [])

    def test_a_snake_in_an_open_wave(self):
        self.assertEqual(failed("snake", scaled(snake(), 1.0)), [])


class TheFaultsOfTheFirstLookAreRefused(unittest.TestCase):
    def test_a_four_legged_animal_on_its_side_or_tail(self):
        self.assertIn("feet on the ground", failed("cow", scaled(on_its_side(four_legged()), 2.6)))
        self.assertIn("body clear of the ground", failed("cow", scaled(on_its_tail(four_legged()), 2.6)))

    def test_an_insect_on_its_tail_or_its_back(self):
        self.assertIn("feet on the ground", failed("honeybee", scaled(on_its_tail(insect()), 0.015)))
        upside_down = insect()
        corners = upside_down[0] * np.array([1.0, -1.0, 1.0])
        corners = corners - np.array([0.0, corners[:, 1].min(), 0.0])
        self.assertIn("feet on the ground", failed("honeybee", scaled((corners, upside_down[1][:, ::-1]), 0.015)))

    def test_a_fish_on_its_side(self):
        self.assertIn("a fish, upright and thin", failed("trout", scaled(on_its_side(fish()), 0.4)))

    def test_a_snake_in_a_ring_with_its_head_raised(self):
        self.assertIn("a snake, long and low in one piece", failed("snake", scaled(ring(), 1.0)))


class LimitsAreSharesOfTheAnimalsOwnSize(unittest.TestCase):
    def test_the_same_shape_is_judged_alike_at_a_ladybirds_size_and_a_cows(self):
        for name, shape in (("cow", four_legged()), ("honeybee", insect()), ("honeybee", on_its_tail(insect())),
                            ("trout", fish())):
            small = animal_checks.measured(subject(name), *scaled(shape, 0.008))
            large = animal_checks.measured(subject(name), *scaled(shape, 2.6))
            self.assertEqual([c.passed for c in small[1]], [c.passed for c in large[1]], name)
            for key in ("contacts", "legs", "clearance_share", "thickness_share"):
                self.assertAlmostEqual(small[0][key], large[0][key], places=3, msg=f"{name} {key}")


class OnlyAnimalsAreChecked(unittest.TestCase):
    def test_an_object_gets_no_animal_checks(self):
        chair = words.subject_of("an old looking chair")
        self.assertEqual(animal_checks.measured(chair, *shapes.chair()), ({}, []))


class NoBodyPlanCheckRefusesAMake(unittest.TestCase):
    """The body plan's checks are measured only where called on their own: the finish's shape checks
    (`inspection.shape_checks`) hold none of them, so a make that fails one is not refused by it."""

    def test_an_animal_failing_its_plans_checks_gets_none_of_them_from_the_finish(self):
        from model_maker import inspection, render

        faulted = (("cow", scaled(on_its_side(four_legged()), 2.6), "feet on the ground"),
                   ("honeybee", scaled(on_its_tail(insect()), 0.015), "feet on the ground"),
                   ("trout", scaled(on_its_side(fish()), 0.4), "a fish, upright and thin"),
                   ("snake", scaled(ring(), 1.0), "a snake, long and low in one piece"))
        for name, (corners, triangles), fault in faulted:
            with self.subTest(name):
                _, plan_checks = animal_checks.measured(subject(name), corners, triangles)
                self.assertIn(fault, [c.name for c in plan_checks if c.counted and not c.passed])
                plan_names = {c.name for c in plan_checks}
                mask = render.silhouette(corners, triangles, 15, 512)
                checks, measures, _ = inspection.shape_checks(subject(name), mask, corners, triangles)
                self.assertEqual([c.name for c in checks if c.name in plan_names], [])
                self.assertNotIn("animal", measures)
