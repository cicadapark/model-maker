"""Made-up things for the tests of an animal's two pictures: a head picture with drawn whiskers, the painter's cameras,
a painter that paints one colour."""
import types

import numpy as np
from PIL import Image, ImageDraw

SIDE = 1024
NOSE, WIDTH = (512.0, 620.0), 600.0
BACKDROP = (222, 222, 222)
FUR = (168, 128, 92)


def fur_head(seed=1):
    """A round head on a plain backdrop, from the front, its fur with a soft grain."""
    picture = Image.new("RGB", (SIDE, SIDE), BACKDROP)
    draw = ImageDraw.Draw(picture)
    draw.ellipse((212, 260, 812, 900), fill=FUR)
    draw.ellipse((482, 600, 542, 640), fill=(40, 34, 34))
    grain = np.random.default_rng(seed).normal(0, 1.5, (SIDE // 4, SIDE // 4)).repeat(4, 0).repeat(4, 1)
    rgb = np.asarray(picture).astype(float) + grain[..., None]
    return Image.fromarray(rgb.clip(0, 255).astype(np.uint8))


def with_lines(picture, lines, colour=(20, 18, 18), width=3):
    """A copy of the picture with straight lines ((x0, y0), (x1, y1)) drawn on it, smooth as a painted hair is."""
    large = Image.new("L", (SIDE * 2, SIDE * 2), 0)
    draw = ImageDraw.Draw(large)
    for start, end in lines:
        draw.line([tuple(2 * v for v in start), tuple(2 * v for v in end)], fill=255, width=2 * width)
    share = np.asarray(large.resize((SIDE, SIDE), Image.BOX)).astype(float)[..., None] / 255
    return Image.fromarray((np.asarray(picture) * (1 - share) + np.array(colour) * share).round().astype(np.uint8))


def whisker_lines(count=4, length=230):
    """Whiskers on both sides, from beside the nose outward."""
    lines = []
    for side in (-1, 1):
        for k in range(count):
            root = (512 + side * 130, 640 + 26 * k)
            lines.append((root, (root[0] + side * length, root[1] - 40 + 30 * k)))
    return lines


class _Tensor(np.ndarray):
    """An array that answers .numpy(), as the painter's cameras do."""

    def numpy(self):
        return np.asarray(self)


def cameras():
    """The painter's six cameras (paint.cameras) without its code: four round the thing, one above, one below."""
    towards = [(np.cos(turn), np.sin(turn), 0.0) for turn in np.radians([-90, 0, 90, 180])]
    ups = [(0, 0, 1.0)] * 4 + [(0, 1.0, 0)] * 2
    matrices, places = np.zeros((6, 4, 4)), np.zeros((6, 4, 4))
    for view, (back, up) in enumerate(zip([*towards, (0, 0, 1.0), (0, 0, -1.0)], ups)):
        back, up = np.array(back), np.array(up)
        right = np.cross(up, back)
        matrices[view, :3, :3] = np.stack([right / 0.55, -up / 0.55, -back])      # a picture's rows count down
        matrices[view, 3, 3] = places[view, 3, 3] = 1
        places[view, :3, :3] = np.stack([right, up, back], 1)
    return types.SimpleNamespace(mvp_mtx=matrices.view(_Tensor), c2w=places.view(_Tensor))


class OneColour:
    """A view painter that paints every view in one colour, and keeps what it was asked."""

    def __init__(self, colour):
        self.colour, self.asked = colour, []

    def views(self, control, words, reference, seed, steps=0):
        self.asked.append({"control": control, "words": words, "reference": reference, "seed": seed})
        side = control.shape[1]
        return [Image.new("RGB", (side, side), self.colour) for _ in range(6)]
