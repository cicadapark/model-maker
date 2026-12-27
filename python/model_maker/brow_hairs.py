"""The few long hairs above a cat's eyes: marked, remembered, and taken off the head's clean picture.

They are thinner than the whiskers and lie on the coat's own pattern, so they are looked for only above the eyes,
upright and leaning outward, and only long clear lines rooted just over an eye count."""

import numpy as np
from PIL import Image
from scipy import ndimage

from . import hair_lines
from .hair_lines import both_ways, cells_of, flat, grey, length_of, occupy, response
from .picture_whiskers import moved, one_source_a_place

LOW, STRONG, GAP = 0.45, 0.8, 5
# The leaning that counts: 0 straight up, more outward, in degrees.
LEAN = (5, 58)
# Where fur from beside a hair is taken: (down, right) in pixels.
BESIDE = ((0, 20), (0, -20), (0, 28), (0, -28), (10, 22), (-10, -22), (10, -22), (-10, 22), (0, 38), (0, -38))


def _lines_above_eyes(picture, nose, width):
    height, across = picture.shape[:2]
    y, x = np.mgrid[:height, :across]
    every = response(flat(grey(picture)), length=41)
    out, up = np.abs(x - nose[0]) / width, (nose[1] - y) / width
    zone = (out > 0.10) & (out < 0.42) & (up > 0.42) & (up < 0.92)
    found, used = [], np.zeros((height, across), bool)
    for side in (-1, 1):
        lines = every.copy()
        for direction in range(hair_lines.DIRECTIONS):
            angle = hair_lines.angle_of(direction)
            if not LEAN[0] < np.degrees(np.arctan2(-side * np.cos(angle), np.sin(angle))) < LEAN[1]:
                lines[direction] = -1
        lines[:, ~(zone & (side * (x - nose[0]) > 0))] = -1
        strength, direction = lines.max(0), lines.argmax(0)
        ys, xs = np.nonzero((strength == ndimage.maximum_filter(strength, 7)) & (strength > STRONG))
        for k in np.argsort(-strength[ys, xs]):
            if used[ys[k], xs[k]]:
                continue
            places = both_ways(lines, (xs[k], ys[k]), hair_lines.angle_of(direction[ys[k], xs[k]]), LOW, GAP)
            cells = cells_of(places)
            taken = used[cells[:, 1], cells[:, 0]].mean()
            occupy(used, cells, reach=5)
            if not places[0, 1] > places[-1, 1]:
                places = places[::-1]
            strong = float(np.median(strength[cells[:, 1], cells[:, 0]]))
            found.append({"side": side, "points": places.round(1).tolist(),
                          "length": round(length_of(places) / width, 3), "strength": round(strong, 2),
                          "taken": round(float(taken), 2)})
    return sorted([hair for hair in found if hair["length"] > 0.10 and hair["taken"] < 0.3],
                  key=lambda hair: -hair["length"] * hair["strength"])


def _without(picture, hairs):
    """The picture with a soft strip along each hair filled with fur from beside it, in the colour of its place."""
    lines = []
    for hair in hairs:      # a little longer than marked at both ends
        line = np.array(hair["points"])
        before = line[0] - line[min(6, len(line) - 1)]
        after = line[-1] - line[-min(7, len(line))]
        lines.append(np.vstack([line[0] + before * 1.2, line, line[-1] + after * 1.2]))
    away = ndimage.distance_transform_edt(hair_lines.drawn(lines, picture.shape[:2], finer=8))
    soft = np.clip((8.5 - away) / 3.5, 0, 1)[..., None]
    keep = (away > 9).astype(np.float32)
    share = ndimage.gaussian_filter(keep, 7) + 1e-4
    colour = np.stack([ndimage.gaussian_filter(picture[..., c] * keep, 7) for c in range(3)], -1) / share[..., None]
    on_hair = ndimage.gaussian_filter((away < 9).astype(np.float32), 2)
    scores, sources = [], []
    for by in BESIDE:
        other = moved(colour, by)
        scores.append(9 * moved(on_hair, by) + np.abs(colour - other).mean(-1) / 40)
        sources.append(moved(picture, by) - other + colour)
    fill = one_source_a_place(scores, sources, picture)
    return np.clip(picture * (1 - soft) + fill * soft, 0, 255)


def marked_and_removed(clean, nose, width):
    """(the hairs above the eyes, the clean picture without them). `clean`: the head's picture without whiskers."""
    picture = np.asarray(clean.convert("RGB"), np.float32)

    def rooted_over_an_eye(hair):
        x, y = hair["points"][0]
        return (nose[1] - y) / width < 0.62 and abs(x - nose[0]) / width < 0.34

    hairs = [hair for hair in _lines_above_eyes(picture, nose, width)
             if hair["length"] > 0.13 and hair["strength"] >= 0.95 and rooted_over_an_eye(hair)]
    return hairs, Image.fromarray(_without(picture, hairs).round().astype(np.uint8))
