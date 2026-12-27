"""The last thin light hairs on the side of the snout, taken off the side picture's head.

After the picture editor has wiped the whiskers off the side view's head, short pale hairs are often left behind the
nose. They are found as light lines narrower than a hair's width and filled with the fur beside them."""

import numpy as np
from PIL import Image
from scipy import ndimage

from . import hair_lines
from .hair_lines import COARSE_DIRECTIONS, flat, grey, response

ROUNDS = 3
# A light thing narrower than this is a hair, in pixels of the head's 1024-pixel picture.
NARROW = 5
# How much lighter than the fur beside it a hair is, and how clear its line.
LIGHTER, CLEAR = 9, 0.45
# A hair's least extent and length in pixels, and its length against its width.
LEAST_EXTENT, LEAST_LENGTH, LEAST_SLIM = 11, 20, 3.0


def _is_hair(places, angle):
    """Whether these pixels (row, column) are a slim line in this direction."""
    places = places - places.mean(0)
    along = places @ (np.sin(angle), np.cos(angle))
    across = places @ (np.cos(angle), -np.sin(angle))
    length = np.ptp(along)
    return length > LEAST_LENGTH and length > LEAST_SLIM * max(across.std() * 3.5, 1) and len(places) > 0.8 * length


def _hairs(brightness, zone, behind, looks_left):
    """Where the hairs are (a mask)."""
    disk = np.hypot(*np.mgrid[-NARROW:NARROW + 1, -NARROW:NARROW + 1]) <= NARROW
    lighter = brightness - ndimage.grey_opening(brightness, footprint=disk)
    lines = response(flat(brightness), COARSE_DIRECTIONS)
    best = lines.argmax(0)
    could_be = zone & (lighter > LIGHTER) & (ndimage.maximum_filter(lines.max(0), 3) > CLEAR)
    found = np.zeros(brightness.shape, bool)
    # Each direction by itself, so hairs that cross or touch come apart.
    for direction in range(COARSE_DIRECTIONS):
        angle = hair_lines.angle_of(direction, COARSE_DIRECTIONS)
        fall = (np.degrees(angle) if looks_left else 180 - np.degrees(angle)) % 180
        near_direction = ((best - direction + 2) % COARSE_DIRECTIONS) <= 4
        # On the snout only hairs that fall backward; behind it any direction.
        right_way = (behind > 190) | (12 < fall < 115)
        label, count = ndimage.label(could_be & right_way & near_direction, np.ones((3, 3)))
        keep = np.zeros(count + 1, bool)
        for number, box in enumerate(ndimage.find_objects(label), 1):
            if max(box[0].stop - box[0].start, box[1].stop - box[1].start) < LEAST_EXTENT:
                continue
            keep[number] = _is_hair(np.argwhere(label[box] == number).astype(float), angle)
        found |= keep[label]
    return found


def _filled(picture, hairs, turn):
    """The fur beside the hairs in their place: from near by where there is some, else from farther away."""
    free = (~hairs).astype(np.float32)
    colour, total = 0, 0
    for sigma, weight in ((3, 1.0), (7, 0.05), (16, 0.002)):
        colour = colour + weight * np.stack(
            [ndimage.gaussian_filter(picture[..., c] * free, sigma) for c in range(3)], -1)
        total = total + weight * ndimage.gaussian_filter(free, sigma)
    fur = colour / np.maximum(total, 1e-6)[..., None]
    soft = ndimage.gaussian_filter(hairs.astype(np.float32), 1.5)[..., None]
    grain = np.random.default_rng(turn).normal(0, 2.5, (*hairs.shape, 1))
    return picture * (1 - soft) + (fur + grain) * soft


def removed(head, nose, looks_left):
    """(the side view's head without its thin light hairs, the pixels filled). `nose`: its place in the picture."""
    picture = np.asarray(head.convert("RGB"), np.float32)
    height, width = picture.shape[:2]
    y, x = np.mgrid[:height, :width]
    behind, down = (x - nose[0]) * (1 if looks_left else -1), y - nose[1]
    zone = (behind > 40) & (behind < 400) & (down > 5) & (down < 260)
    gone = np.zeros((height, width), bool)
    for turn in range(ROUNDS):
        hairs = ndimage.binary_dilation(_hairs(grey(picture), zone, behind, looks_left), iterations=3)
        gone |= hairs
        if not hairs.any():
            break
        picture = _filled(picture, hairs, turn)
    return Image.fromarray(picture.clip(0, 255).round().astype(np.uint8)), int(gone.sum())
