"""The whiskers of an animal's front picture: marked, taken off the picture, and looked for again at the same places.

The picture model paints whiskers one or two pixels wide. Left in the picture they end up as painted streaks and lumps
on the made animal, so they come off before the shape and the paint, and are remembered, so our own code can grow them
on the made animal where the picture showed them (grown_whiskers.py).

A mark needs two witnesses: a thin line in the head's picture, and at least one picture cleaned by the picture editor
(picture_editor.py) that has no line there. The editor's pictures are never used whole, as they change the face a
little: the head's own picture stays, and only a soft strip along each mark is filled, with fur from a cleaned picture
or from beside the mark. Then the same places are looked at again, up to `ROUNDS` times.

Lengths are in head widths (cheek to cheek) from the nose. A mark: {"side": -1 left or 1 right in the picture,
"points": [[x, y], ...] from the root to the tip, "length", ...}."""

import numpy as np
from PIL import Image
from scipy import ndimage

from . import hair_lines
from .hair_lines import both_ways, cells_of, drawn, flat, grey, length_of, occupy, off_angle, response, strongest

ROUNDS = 3
# A line is walked while it is over LOW and starts where it is over STRONG; a mark is at least SHORTEST long.
LOW, STRONG, GAP, SHORTEST = 0.5, 0.95, 6, 0.04
# A line still seen after the fill is over this.
STILL_A_LINE = 0.9


def distance(a, b):
    return np.hypot(*(np.asarray(a) - np.asarray(b)))


class Head:
    """A head's front picture and what every step asks of it."""

    def __init__(self, picture, cleaned, nose, width):
        self.picture = np.asarray(picture.convert("RGB"), np.float32)
        self.cleaned = [np.asarray(image.convert("RGB"), np.float32) for image in cleaned]
        self.nose, self.width = np.asarray(nose, float), float(width)
        self.shape = self.picture.shape[:2]
        self.lines = response(flat(grey(self.picture)))
        # In the editor's pictures only whether a line is there matters.
        self.cleaned_lines = [strongest(flat(grey(image))) for image in self.cleaned]
        self.body = self._body()
        inside = ndimage.distance_transform_edt(self.body)
        outside = ndimage.distance_transform_edt(~self.body)
        self.outside = outside
        self.to_outline = np.where(self.body, inside, outside)

    def _body(self):
        """The animal: everything but the plain backdrop joined to the picture's upper sides."""
        soft = hair_lines.smoothed_colour(self.picture, 2)
        backdrop = np.median(np.concatenate([soft[:200, :12].reshape(-1, 3), soft[:200, -12:].reshape(-1, 3)]), 0)
        off = soft - backdrop
        plain = (np.abs(off).max(-1) < 24) & (np.abs(off[..., 0] - off[..., 2]) < 9)
        # A whisker in front of the backdrop is not the animal's outline.
        plain = ~ndimage.binary_opening(~plain, iterations=5)
        plain = ndimage.binary_opening(plain, iterations=8)
        label, _ = ndimage.label(plain)
        at_sides = np.unique(np.r_[label[:300, 0], label[:300, -1]])
        return ~np.isin(label, at_sides[at_sides > 0])

    def at(self, picture_map, points):
        cells = np.array(points).round().astype(int)
        height, width = self.shape
        return picture_map[cells[:, 1].clip(0, height - 1), cells[:, 0].clip(0, width - 1)]


def _backdrop(picture):
    """The backdrop well clear of the animal, for the marks: there a hair may run in any direction."""
    soft = np.stack([ndimage.gaussian_filter(c, 3) for c in picture.transpose(2, 0, 1)])
    sides = np.concatenate([soft[:, :200, :12].reshape(3, -1), soft[:, :200, -12:].reshape(3, -1)], 1)
    colour = np.median(sides, 1)
    plain = np.sqrt(((soft - colour[:, None, None]) ** 2).sum(0)) < 42
    label, _ = ndimage.label(plain)
    plain = np.isin(label, np.unique(np.r_[label[:, 0], label[:, -1]])[1:])
    return ndimage.binary_erosion(plain, iterations=5)


def _longest_new_part(places, cells, used):
    """The longest stretch of a line that no earlier mark took; None when there is none."""
    taken = used[cells[:, 1], cells[:, 0]]
    if not taken.any():
        return places, cells
    label, count = ndimage.label(~taken)
    if not count:
        return None
    longest = label == 1 + int(np.argmax(np.bincount(label)[1:]))
    return places[longest], cells[longest]


def first_marks(head):
    """The whiskers seen in the head's picture, the strongest first."""
    nose, width = head.nose, head.width
    height, across = head.shape
    y, x = np.mgrid[:height, :across]
    least = None
    for lines in head.cleaned_lines:
        soft = ndimage.gaussian_filter(lines, 1.5)
        least = soft if least is None else np.minimum(least, soft)
    # 1 where the line went away in a cleaned picture, 0 where every picture still has it.
    gone = np.clip(1.6 - least / np.maximum(ndimage.gaussian_filter(head.lines.max(0), 1.0), 0.3) * 1.3, 0, 1)
    pad_x = nose[0] + np.where(x < nose[0], -1, 1) * 0.08 * width
    pad_y = nose[1] + 0.03 * width
    from_pad = np.hypot(y - pad_y, x - pad_x)
    away = np.arctan2(y - pad_y, x - pad_x)
    backdrop = _backdrop(head.picture)
    lines = head.lines * (0.15 + 0.85 * gone)
    for direction in range(hair_lines.DIRECTIONS):
        # On the face a whisker points away from its pad.
        wrong = off_angle(hair_lines.angle_of(direction), away) > np.radians(50)
        lines[direction][~backdrop & wrong & (from_pad > 0.16 * width)] = -1
    lines[:, backdrop] = np.maximum(lines[:, backdrop], (head.lines * gone)[:, backdrop] * 1.7)
    to_nose = np.hypot(x - nose[0], y - nose[1])
    mouth_and_chin = (np.abs(x - nose[0]) < 0.20 * width) & (y > nose[1] - 0.1 * width) & \
        (y < nose[1] + 9 * width)
    zone = (to_nose > 0.17 * width) & (y > nose[1] - 0.25 * width) & (from_pad < 0.95 * width) & ~mouth_and_chin
    soft_grey = ndimage.gaussian_filter(grey(head.picture), 1.5)
    strength, direction = lines.max(0), lines.argmax(0)
    peaks = (strength == ndimage.maximum_filter(strength, 5)) & (strength > STRONG) & zone
    ys, xs = np.nonzero(peaks)
    used = np.zeros(strength.shape, bool)
    marks = []
    for k in np.argsort(-strength[ys, xs]):
        if used[ys[k], xs[k]]:
            continue
        angle = hair_lines.angle_of(direction[ys[k], xs[k]])
        places = both_ways(lines, (xs[k], ys[k]), angle, LOW, GAP)
        part = _longest_new_part(places, cells_of(places), used)
        if part is None:
            continue
        places, cells = part
        occupy(used, cells)
        if length_of(places) < SHORTEST * width:
            continue
        root = np.array([pad_x[cells[0, 1], cells[0, 0]], pad_y])
        mark = _judged(places, cells, root, nose, width, gone, strength, backdrop, soft_grey, marks)
        if mark is not None:
            marks.append(mark)
    return marks


def _judged(places, cells, root, nose, width, gone, strength, backdrop, soft_grey, marks):
    """The mark of one line, or None when it is not a whisker: fur, the coat's rows of dark dots, the outline."""
    length = length_of(places)
    if not distance(places[0], root) < distance(places[-1], root):
        places = places[::-1]
    side = np.sign(root[0] - nose[0])
    run = places[-1] - places[0]
    tilt = np.degrees(np.arctan2(run[1], side * run[0]))      # 0 straight out, 90 straight down
    went = float(gone[cells[:, 1], cells[:, 0]].mean())
    strong = float(strength[cells[:, 1], cells[:, 0]].mean())
    if not -40 < tilt < 86 or went < 0.45 or strong < (1.0 if length < 0.09 * width else 0.72):
        return None
    over_backdrop = backdrop[cells[:, 1], cells[:, 0]].mean() > 0.6
    from_root = distance(places[0], root) / width
    light = hair_lines.beside_line(places, soft_grey)
    step_across = float(np.median(np.abs(light(9) - light(-9))))
    if abs(tilt) < 22 and abs(places[0][0] - nose[0]) < 0.16 * width:
        # It starts inside the rows of dark dots of the coat: only the part outside them is a whisker.
        outside = np.abs(places[:, 0] - nose[0]) > 0.20 * width
        if outside.sum() * hair_lines.STEP < SHORTEST * width:
            return None
        places = places[outside]
        length = length_of(places)

    def goes_on_a_mark():
        return any(min(distance(mark["points"][-1], places[0]), distance(mark["points"][0], places[-1]))
                   < 0.05 * width for mark in marks)

    fur_tip = length < 0.11 * width and from_root > 0.27 and not goes_on_a_mark()
    outline = from_root > 0.45 and step_across > 13
    chest = abs(places[0][0] - nose[0]) < 0.24 * width and places[0][1] > nose[1] + 0.24 * width
    if fur_tip or outline or chest:
        return None
    too_low = places[0][1] > nose[1] + 0.40 * width
    farthest = 0.62 if strong > 1.4 and length > 0.1 * width else 0.45
    too_far = (from_root > 0.8 or tilt > 60) if over_backdrop else from_root > farthest
    if too_low or too_far:
        return None
    return {"side": int(side), "points": _rounded(places, 2), "length": round(length / width, 3),
            "strength": round(strong, 2), "gone": round(went, 2)}


def _rounded(places, sigma):
    return ndimage.gaussian_filter1d(places, sigma, axis=0, mode="nearest").round(1).tolist()


def on_outline(head, mark, least=0.06):
    """Whether a mark runs along the animal's outline: then it is the outline, not a whisker."""
    near = float((head.at(head.to_outline, mark["points"]) < 17).mean())
    return near > 0.5 and len(mark["points"]) * hair_lines.STEP > least * head.width


def starts_at_pad(head, mark):
    """Whether a mark starts at the whisker pad's edge beside the nose and runs outward: the upper whiskers of a fox
    or a cat rise above the nose in an arch."""
    points = np.array(mark["points"]).round().astype(int)
    points = points[np.argsort(np.abs(points[:, 0] - head.nose[0]))]
    aside = abs(points[0, 0] - head.nose[0]) / head.width
    below_nose = (points[0, 1] - head.nose[1]) / head.width
    across, high = np.ptp(points, axis=0) / head.width
    return 0.12 < aside < 0.34 and below_nose > -0.13 and points[:, 1].min() > head.nose[1] - 0.2 * head.width \
        and across > 0.05 and across > 0.9 * high


def on_face_above(head, mark):
    """Whether a mark is an eye's, a lid's or a brow's line: on the face, above the nose, and not a whisker that rises
    from its pad. In front of the backdrop a whisker may be there."""
    top = np.array(mark["points"]).round().astype(int)[:, 1].min()
    return top < head.nose[1] - 0.08 * head.width and not starts_at_pad(head, mark) \
        and head.at(head.body, mark["points"]).mean() > 0.5


def chin_hairs(head, marks):
    """The dark hairs that run out from the chin's edge, only for an animal whose whiskers are dark."""
    low, strong, shortest = 0.55, 0.95, 0.035
    nose, width = head.nose, head.width
    soft_grey = ndimage.gaussian_filter(grey(head.picture), 1.0)

    def darker(places):
        light = hair_lines.beside_line(np.array(places), soft_grey)
        return float(np.median((light(5) + light(-5)) / 2 - light(0)))

    long_ones = [darker(mark["points"]) for mark in marks if mark["length"] > 0.12]
    if long_ones and np.median(long_ones) < 6:
        return []
    height, across = head.shape
    y, x = np.mgrid[:height, :across]
    chin = np.array([nose[0], nose[1] + 0.04 * width])
    # 1 on the chin's edge.
    round_chin = np.hypot((x - chin[0]) / (0.20 * width), (y - chin[1]) / (0.135 * width))
    away = np.arctan2(y - chin[1], x - chin[0])
    lines = head.lines.copy()
    for direction in range(hair_lines.DIRECTIONS):
        wrong = off_angle(hair_lines.angle_of(direction), away) > np.radians(38)
        lines[direction][wrong | (round_chin < 0.84) | (round_chin > 2.3)] = -1
    strength, direction = lines.max(0), lines.argmax(0)
    peaks = (strength == ndimage.maximum_filter(strength, 5)) & (strength > strong) & (round_chin > 0.87) & \
        (round_chin < 1.75) & (y > nose[1] + 0.07 * width)
    ys, xs = np.nonzero(peaks)
    used = np.zeros(head.shape, bool)
    for mark in marks:
        occupy(used, cells_of(np.array(mark["points"])))
    found = []
    for k in np.argsort(-strength[ys, xs]):
        if used[ys[k], xs[k]]:
            continue
        places = both_ways(lines, (xs[k], ys[k]), hair_lines.angle_of(direction[ys[k], xs[k]]), low, 3)
        occupy(used, cells_of(places))
        if len(places) < 4 or length_of(places) < shortest * width:
            continue
        if not distance(places[0], chin) < distance(places[-1], chin):
            places = places[::-1]
        if round_chin[int(places[0][1]), int(places[0][0])] > 1.5 or darker(places) < 6:
            continue
        found.append({"side": int(np.sign(places[0][0] - nose[0]) or 1), "points": _rounded(places, 1.5),
                      "length": round(length_of(places) / width, 3), "chin": True})
    return found


def _run_on(places, nose, width):
    """A mark's places with a little more at both ends: toward its root (not over the nose) and past its tip."""
    places = np.array(places)
    few = max(2, min(4, len(places) - 1))
    back = places[0] - places[min(few, len(places) - 1)]
    on = places[-1] - places[-1 - min(few, len(places) - 1)]
    back, on = (v / max(np.hypot(*v), 1e-6) for v in (back, on))
    before = [p for p in (places[0] + back * k for k in range(15, 0, -3)) if abs(p[0] - nose[0]) > 0.205 * width]
    return np.vstack([before or places[:1], places, [places[-1] + on * k for k in range(3, 46, 3)]])


def rests(picture, marks, nose, width):
    """The pieces still there along the marks: only near them and in their direction, with a much lower limit."""
    low, strong, shortest = 0.4, 0.8, 0.02
    lines = response(flat(grey(picture)))
    height, across = picture.shape[:2]
    free = np.ones((height, across), bool)
    angles = np.zeros((height, across), np.float32)
    for mark in marks:
        places = _run_on(mark["points"], nose, width)
        at = np.linspace(0, len(places) - 1, 5 * len(places))
        x, y = (np.interp(at, np.arange(len(places)), places[:, k]) for k in (0, 1))
        cells_x = np.clip(x.round().astype(int), 0, across - 1)
        cells_y = np.clip(y.round().astype(int), 0, height - 1)
        free[cells_y, cells_x] = False
        angles[cells_y, cells_x] = np.arctan2(np.gradient(y), np.gradient(x))
    away, (near_y, near_x) = ndimage.distance_transform_edt(free, return_indices=True)
    along = angles[near_y, near_x]
    for direction in range(hair_lines.DIRECTIONS):
        wrong = off_angle(hair_lines.angle_of(direction), along) > np.radians(24)
        lines[direction][(away > 9) | wrong] = -1
    strength, direction = lines.max(0), lines.argmax(0)
    ys, xs = np.nonzero((strength >= ndimage.maximum_filter(strength, 3)) & (strength > strong))
    used = np.zeros((height, across), bool)
    found = []
    for k in np.argsort(-strength[ys, xs]):
        if used[ys[k], xs[k]]:
            continue
        places = both_ways(lines, (xs[k], ys[k]), hair_lines.angle_of(direction[ys[k], xs[k]]), low, 3)
        occupy(used, cells_of(places))
        if len(places) > 2 and length_of(places) >= shortest * width:
            found.append({"points": places.round(1).tolist(), "length": round(length_of(places) / width, 3)})
    return found


def _fur_colour(picture, keep):
    """The mean colour of the untouched fur round each place: from near by where there is enough of it, else from
    farther away. Worked out at a quarter of the size, as it is smooth."""
    height, width = keep.shape
    kept = keep.reshape(height // 4, 4, width // 4, 4).mean((1, 3))
    colour = (picture * keep[..., None]).reshape(height // 4, 4, width // 4, 4, 3).mean((1, 3))
    out = None
    for sigma in (15, 6, 3):
        share = ndimage.gaussian_filter(kept, sigma)
        mean = hair_lines.smoothed_colour(colour, sigma) / np.maximum(share, 1e-4)[..., None]
        near = np.clip((share - 0.15) / 0.2, 0, 1)[..., None]
        out = mean if out is None else out * (1 - near) + mean * near
    return np.stack([np.asarray(Image.fromarray(out[..., c].astype(np.float32)).resize((width, height),
                                                                                       Image.BICUBIC))
                     for c in range(3)], -1)


# Where fur from beside a mark is taken: (down, right) in pixels.
BESIDE = ((-14, 0), (14, 0), (0, -14), (0, 14), (-24, 0), (24, 0), (-18, 18), (18, -18), (-18, -18), (18, 18),
          (-36, 0), (36, 0), (0, 30), (0, -30))


def moved(array, by):
    return ndimage.shift(array, tuple(by) + (0,) * (array.ndim - 2), order=0, mode="nearest")


def one_source_a_place(scores, sources, picture):
    """The sources put together, each place from the one with the lowest score, so its hairs stay sharp."""
    best = np.argmin(ndimage.gaussian_filter(np.stack(scores), (0, 6, 6)), 0)
    joined, total = np.zeros_like(picture), np.zeros(picture.shape[:2], np.float32)
    for k, source in enumerate(sources):
        weight = ndimage.gaussian_filter((best == k).astype(np.float32), 2)
        joined += weight[..., None] * source
        total += weight
    return joined / total[..., None]


def _filled(head, picture, marks, own_lines, first):
    """The picture with a soft strip along each mark filled: from the cleaned pictures, each in this picture's
    colours, and after the first round also from the fur beside the mark."""
    away = ndimage.distance_transform_edt(drawn([np.array(mark["points"]) for mark in marks], head.shape, finer=6))
    soft = np.clip((8.5 - away) / 3.5, 0, 1) if first else np.clip((6 - away) / 2.5, 0, 1)
    keep = (away > 9).astype(np.float32)
    here = _fur_colour(picture, keep)
    scores = [ndimage.gaussian_filter(lines, 2) for lines in head.cleaned_lines]
    sources = [image + here - _fur_colour(image, keep) for image in head.cleaned]
    if not first:
        on_mark = (away < 6).astype(np.float32)
        for by in BESIDE:
            other = moved(here, by)
            scores.append(ndimage.gaussian_filter(moved(own_lines, by), 2)
                          + 9 * ndimage.gaussian_filter(moved(on_mark, by), 2) + 0.12
                          + 5 * (np.abs(here - other).mean(-1) > 22))
            sources.append(moved(picture, by) + here - other)
    fill = one_source_a_place(scores, sources, picture)
    return picture * (1 - soft[..., None]) + fill * soft[..., None]


def _plain_backdrop(head, picture):
    """The backdrop farther than a finger from the fur is made plain: no hair at all is left there."""
    far = np.clip((head.outside - 10) / 10, 0, 1)[..., None]
    keep = (head.outside > 8).astype(np.float32)
    share = np.maximum(ndimage.gaussian_filter(keep, 14), 1e-4)[..., None]
    plain = np.stack([ndimage.gaussian_filter(picture[..., c] * keep, 14) for c in range(3)], -1) / share
    grain = np.random.default_rng(1).normal(0, 0.8, (*head.shape, 1))
    return picture * (1 - far) + (plain + grain) * far


def marked_and_removed(head):
    """(the marks, the head's picture without them as a PIL picture, what the look afterwards found)."""
    marks = [mark for mark in first_marks(head) if not on_outline(head, mark) and not on_face_above(head, mark)]
    chin = chin_hairs(head, marks)
    marks += chin
    nose, width = head.nose, head.width
    picture, own_lines, rounds = head.picture.copy(), head.lines.max(0), 0

    def is_rest(mark):
        across, down = (np.mean([place[k] for place in mark["points"]]) for k in (0, 1))
        beside_mouth = abs(across - nose[0]) > 0.15 * width
        below_mouth = bool(chin) and down > nose[1] + 0.12 * width
        return (beside_mouth or below_mouth) and not on_outline(head, mark, 0)

    for turn in range(ROUNDS):
        todo = marks if turn == 0 else [mark for mark in rests(picture, marks, nose, width) if is_rest(mark)]
        if not todo:
            break
        todo = [mark for mark in todo if not on_face_above(head, mark)]
        picture = np.clip(_filled(head, picture, todo, own_lines, first=turn == 0), 0, 255)
        own_lines = strongest(flat(grey(picture)))
        rounds += 1
    picture = _plain_backdrop(head, picture)
    after = strongest(flat(grey(picture)))
    left = [float(np.median(head.at(ndimage.maximum_filter(after, 3), mark["points"]))) for mark in marks]
    looked = {"marks": len(marks), "rounds": rounds, "still_a_line": sum(value > STILL_A_LINE for value in left)}
    return marks, Image.fromarray(picture.round().astype(np.uint8)), looked
