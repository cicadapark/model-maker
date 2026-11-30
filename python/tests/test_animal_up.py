"""Which way is up for an animal (animal_up): built shapes made as a picture from above or from the side would make
them; turned so the back is up and the feet or the belly down, or kept as made."""

import os
import unittest
from unittest import mock

import numpy as np

from model_maker import animal_up, lying, words


def box(centre, half, step=0.01):
    """A box, each face a grid of points at most `step` apart (as dense as a made shape's surface): (corners,
    triangles)."""
    centre, half = np.asarray(centre, float), np.asarray(half, float)
    corners, triangles = [], []
    for axis in range(3):
        u, v = [k for k in range(3) if k != axis]
        nu, nv = (max(1, int(np.ceil(2 * half[k] / step))) for k in (u, v))
        for side in (-1.0, 1.0):
            grid = np.zeros(((nu + 1) * (nv + 1), 3))
            a, b = np.meshgrid(np.linspace(-1, 1, nu + 1), np.linspace(-1, 1, nv + 1), indexing="ij")
            grid[:, u], grid[:, v], grid[:, axis] = a.ravel() * half[u], b.ravel() * half[v], side * half[axis]
            index = np.arange(len(grid)).reshape(nu + 1, nv + 1) + sum(len(c) for c in corners)
            first, second = index[:-1, :-1].ravel(), index[1:, :-1].ravel()
            third, fourth = index[1:, 1:].ravel(), index[:-1, 1:].ravel()
            triangles.append(np.concatenate([np.stack([first, second, third], 1), np.stack([first, third, fourth], 1)]))
            corners.append(grid + centre)
    return np.vstack(corners), np.vstack(triangles)


def joined(*parts):
    corners, triangles, offset = [], [], 0
    for c, t in parts:
        corners.append(c)
        triangles.append(t + offset)
        offset += len(c)
    return np.vstack(corners), np.vstack(triangles)


def turned_to(shape, up_axis):
    """The shape with its +Y (its back, its up) turned to `up_axis` (1 for +Y, 2 for +Z), as a picture taken from
    above makes it."""
    corners, triangles = shape
    if up_axis == 1:
        return corners, triangles
    # +Y to +Z: the back faces the picture's viewer.
    return corners @ np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]]).T, triangles


def insect():
    """A flat body on six thin legs, its back up (+Y), long along X."""
    parts = [box((0, 0.16, 0), (0.5, 0.06, 0.15))]
    for x in (-0.3, 0.0, 0.3):
        for z in (-0.25, 0.25):
            parts.append(box((x, 0.06, z), (0.008, 0.06, 0.008)))
    return joined(*parts)


def lizard():
    """A long flat body with its tail, its belly near the ground, four short legs, its back up (+Y)."""
    parts = [box((0, 0.05, 0), (0.35, 0.03, 0.08)), box((0.55, 0.04, 0), (0.25, 0.02, 0.03))]
    for x in (-0.25, 0.2):
        for z in (-0.13, 0.13):
            parts.append(box((x, 0.02, z), (0.02, 0.02, 0.05)))
    return joined(*parts)


def bird():
    """A round body on two legs and a tail reaching the ground behind, its up +Y."""
    return joined(box((0, 0.35, 0), (0.12, 0.1, 0.07)), box((0.02, 0.13, -0.035), (0.01, 0.13, 0.01)),
                  box((0.02, 0.13, 0.035), (0.01, 0.13, 0.01)), box((-0.2, 0.2, 0), (0.1, 0.012, 0.03)),
                  box((-0.29, 0.1, 0), (0.01, 0.1, 0.01)))


def four_legged():
    """A long body on four legs and a head, its up +Y."""
    parts = [box((0, 0.5, 0), (0.35, 0.12, 0.12)), box((0.42, 0.62, 0), (0.08, 0.08, 0.06))]
    for x in (-0.28, 0.28):
        for z in (-0.08, 0.08):
            parts.append(box((x, 0.19, z), (0.02, 0.19, 0.02)))
    return joined(*parts)


def subject(name):
    animal = words.ANIMALS[name]
    return words.Subject(prompt=f"a {name}", kind="animal", noun=name, group=animal["group"], plan=animal["plan"])


def up_after(record):
    """Where the made shape's +Z (the side the picture saw) points after the turn."""
    return lying.rotation_of(record) @ np.array([0.0, 0.0, 1.0])


class AnAnimalPaintedFromAboveIsTurnedBackUp(unittest.TestCase):
    def test_an_insect_painted_from_above_stands_on_its_legs(self):
        corners, triangles, record = animal_up.turned(subject("honeybee"), *turned_to(insect(), 2))
        self.assertTrue(record["laid"])
        self.assertGreater(up_after(record)[1], 0.95)
        self.assertTrue(record["fitted"], record["words"])
        self.assertAlmostEqual(corners[:, 1].min(), 0.0)

    def test_a_lizard_painted_from_above_lies_on_its_belly(self):
        _, _, record = animal_up.turned(subject("gecko"), *turned_to(lizard(), 2))
        self.assertTrue(record["laid"])
        self.assertGreater(up_after(record)[1], 0.95)

    def test_a_snake_a_spider_and_a_lizard_painted_from_above_are_still_turned(self):
        for name, shape in (("adder", lizard()), ("garden spider", insect()), ("iguana", lizard())):
            with self.subTest(name):
                _, _, record = animal_up.turned(subject(name), *turned_to(shape, 2))
                self.assertTrue(record["laid"], record["words"])
                self.assertGreater(up_after(record)[1], 0.95)

    def test_its_record_maps_the_frames_as_a_laid_things_does(self):
        made = turned_to(insect(), 2)
        corners, _, record = animal_up.turned(subject("honeybee"), *made)
        np.testing.assert_allclose(lying.to_made(corners, record), made[0], atol=1e-6)
        self.assertEqual(lying.lay_check(record).name, "which way is up")


class AnAnimalMadeTheRightWayUpIsKept(unittest.TestCase):
    def test_an_insect_painted_side_on_is_kept(self):
        corners, _, record = animal_up.turned(subject("honeybee"), *insect())
        self.assertFalse(record["laid"])
        self.assertTrue(record["fitted"])
        np.testing.assert_array_equal(corners, insect()[0])

    def test_a_bird_on_its_feet_is_kept(self):
        _, _, record = animal_up.turned(subject("robin"), *bird())
        self.assertEqual((record["laid"], record["fitted"]), (False, True), record["words"])

    def test_a_bird_or_a_four_legged_animal_comes_out_as_made_whatever_its_pose(self):
        # The tuning makes (19 Nov 2026): a turn chosen by the feet laid birds made upright on their breasts.
        for name, shape in (("robin", bird()), ("crow", turned_to(bird(), 2)), ("horse", four_legged()),
                            ("goat", turned_to(four_legged(), 2))):
            with self.subTest(name):
                corners, triangles, record = animal_up.turned(subject(name), *shape)
                self.assertFalse(record["laid"], record["words"])
                self.assertEqual(record["turned_deg"], 0.0)
                np.testing.assert_array_equal(corners, shape[0])
                np.testing.assert_array_equal(triangles, shape[1])

    def test_a_bird_or_a_four_legged_animal_off_its_feet_is_kept_and_not_fitted(self):
        for name, shape in (("mallard", turned_to(bird(), 2)), ("sheep", turned_to(four_legged(), 2))):
            with self.subTest(name):
                _, _, record = animal_up.turned(subject(name), *shape)
                self.assertEqual((record["laid"], record["fitted"]), (False, False), record["words"])

    def test_a_four_legged_animal_on_its_feet_is_kept_and_fitted(self):
        _, _, record = animal_up.turned(subject("horse"), *four_legged())
        self.assertEqual((record["laid"], record["fitted"]), (False, True), record["words"])

    def test_a_lizard_painted_side_on_is_kept(self):
        _, _, record = animal_up.turned(subject("gecko"), *lizard())
        self.assertFalse(record["laid"])

    def test_a_fish_keeps_its_pictures_up_whatever_it_looks_like(self):
        for shape in (turned_to(insect(), 2), bird()):
            corners, _, record = animal_up.turned(subject("trout"), *shape)
            self.assertFalse(record["laid"])
            np.testing.assert_array_equal(corners, shape[0])


class TheGroundIsFittedToTheFeet(unittest.TestCase):
    def test_feet_are_small_separate_contacts(self):
        count, across, low_area = animal_up.contacts(*insect(), lying.DOWN)
        self.assertEqual(count, 6)
        self.assertLess(max(across), animal_up.LARGEST_FOOT_SHARE["insect"])
        self.assertLess(low_area, animal_up.LOW_AREA_SHARE)

    def test_an_insect_on_its_back_does_not_stand_on_its_feet(self):
        corners, triangles = insect()
        self.assertTrue(animal_up.on_its_feet("insect", corners, triangles, lying.DOWN))
        self.assertFalse(animal_up.on_its_feet("insect", corners, triangles, -lying.DOWN))

    def test_a_picture_never_shows_the_underside(self):
        self.assertTrue(animal_up.seen_from_above(np.array([0.0, -0.3, -0.95])))
        self.assertFalse(animal_up.seen_from_above(np.array([0.0, 0.0, 1.0])))
        self.assertFalse(animal_up.seen_from_above(np.array([0.0, 1.0, 0.0])))

    def test_an_animal_asked_for_by_name_is_turned_where_things_are_laid(self):
        # The finish lays a shape through lying.laid (inspection.judged): with the animal version switched on, an
        # animal named in a prompt reaches animal_up there, painted from above or not.
        with mock.patch.dict(os.environ, {words.ANIMALS_SWITCH: "1"}), \
                mock.patch.object(words, "GROUPS_MADE", tuple(words.GROUPS)):
            bee = words.subject_of("a honeybee")
        self.assertEqual((bee.kind, bee.plan, bee.not_yet), ("animal", "insect", ""))
        made = turned_to(insect(), 2)
        corners, _, record = lying.laid(bee, *made)
        self.assertEqual(lying.lay_check(record).name, "which way is up")
        self.assertTrue(record["laid"])
        self.assertGreater(up_after(record)[1], 0.95)
        np.testing.assert_allclose(lying.to_made(corners, record), made[0], atol=1e-6)

    def test_an_object_is_laid_as_before(self):
        book = words.subject_of("a leather-bound book")
        corners, triangles = box((0, 0.2, 0), (0.12, 0.17, 0.03))
        _, _, record = lying.laid(book, corners, triangles)
        self.assertNotIn("animal", record)
        self.assertEqual(lying.lay_check(record).name, "laid on its broad face")


if __name__ == "__main__":
    unittest.main()
