"""The eyes of an animal whose side view keeps them (eye_match.py), laid on its head from its own side picture.

The painter shows the whole head at once, so an eye is only 20 to 45 dots wide and comes out ragged, often with black
drops beside it. In the sharp side picture the same eye is clean. For each side of the head:

1. the painted side view is searched for the picture's eye (`_eye_in_view`): that is where the eye sits on this shape;
2. black drops beside the picture's eye are filled with the skin round them (`_without_drops`); a coat with much black
   in it (stripes, patches, shaggy fur) is left as it is;
3. the picture's eye is laid on the skin there, looked at straight from the side, in the tone of the paint round it.
   It fades into that paint. Where the skin turns away from the side it fades out, so nothing is stretched over the
   forehead, and an ear that hangs before the cheek keeps its own paint.

A side where the eye is not found keeps its paint. So does a coat of black and white patches: the picture's patches
never meet the painted ones, and of three cows only one had better eyes. Lengths are in eye widths."""

import dataclasses

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.signal import fftconvolve
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from . import animal_head, head_pass, paint as painting
from .mesh_tools import corner_normals
from .view_agreement import HEAD_VIEWS_FROM

# An eye's width as a share of the head's box in the side picture.
EYE_WIDTH = 0.06
# The picture is laid on whole up to the first of these from the eye's middle and ends at the second.
WHOLE, END = 1.5, 2.2
# A coat of black and white patches: one whose light round the eye differs by more than this (measured: at most 0.59 on
# pigs, goats, sheep, horses and a donkey, at least 0.80 on four black and white cows).
PATCHED = 0.7
# The picture fades out towards the animal's outline over this width.
EDGE = 0.3
# Up to here it is laid on however slanted the skin is, fading from 1 on: the inside of the socket.
SOCKET = 1.35
# The eye is looked for this far before and behind its expected place and this far above and below it: the shape is as
# high as its picture, but its head is often shorter or longer. A wider search finds a dark cheek or an ear.
ALONG, UP = 3, 0.6
# It is looked for at these sizes; below this likeness it is not there. The second likeness leaves out the colour they
# have in common: plain brown fur is like the fur round a brown animal's eye.
SIZES, ALIKE, ALIKE_IN_SHAPE = (0.7, 0.8, 0.9, 1, 1.1, 1.25, 1.4), 0.6, 0.5
# The piece of the picture that is looked for: this far round the eye.
ROUND = 0.7
# The largest change of tone: more is another colour (a white blaze beside a black patch), not another light.
MOST_TONE = 0.15
# Drops are filled when they are at most this share of what is laid on: more is the animal's own coat (measured: at most
# 0.03 on pigs and a sheep, 0.14 on a brown goat and a black and white cow).
MOST_DROPS = 0.06
# Two neighbours on the grid of the skin seen this far apart in depth are not the same skin (an ear before the cheek).
JUMP = 0.3
# A painted point this near a new one gives way to it.
SAME_PLACE = 0.12
# The two side views of the head and the side of it each one sees.
SIDE_VIEWS = ((0, 1), (2, -1))


@dataclasses.dataclass
class _Eye:
    """The side picture's eye. `middle`, `width`: in its pixels; `scale`: its pixels for a unit of the shape;
    `expected`: where its place in the head's box falls on the shape, seen from the side."""
    picture: np.ndarray
    middle: np.ndarray
    width: float
    scale: float
    expected: np.ndarray
    forward: int
    animal: np.ndarray
    patched: bool = False

    @property
    def size(self):
        return self.width / self.scale

    def _at(self, places, eye):
        off = (places[:, :2] - eye) * self.scale
        return [self.middle[1] - off[:, 1], self.middle[0] + off[:, 0]]

    def colours(self, places, eye):
        """The picture's colours at `places` when its eye lies at `eye` (both on the shape, seen from the side)."""
        at = self._at(places, eye)
        return np.stack([ndimage.map_coordinates(self.picture[..., c], at, order=1, mode="nearest")
                         for c in range(3)], 1)

    def on_animal(self, places, eye):
        """How far inside the animal's outline in the picture each of `places` lies: 0 at the outline and outside it,
        1 from EDGE eye widths on. The picture has only its background there."""
        inside = ndimage.map_coordinates(self.animal, self._at(places, eye), order=1, mode="constant")
        return (inside / (EDGE * self.width)).clip(0, 1)


def _places(cut, piece):
    """The rows and the columns, in the whole picture, of the `piece` that `cut` takes from it."""
    return np.indices(piece.shape[:2]) + np.array([cut[0].start, cut[1].start])[:, None, None]


def _is_patched(light, animal, middle, width):
    """Whether the coat round the eye is of black and white patches."""
    column, row, far = *np.asarray(middle).astype(int), int(3 * width)
    cut = slice(max(row - far, 0), row + far), slice(max(column - far, 0), column + far)
    light, animal = light[cut], animal[cut]
    rows, columns = _places(cut, light)
    away = np.hypot(columns - middle[0], rows - middle[1]) / width
    coat = ndimage.gaussian_filter(light * animal, 0.15 * width) / \
        np.maximum(ndimage.gaussian_filter(animal.astype(float), 0.15 * width), 0.05)
    darkest, lightest = np.percentile(coat[animal & (away > 1) & (away < END)], [10, 90])
    return lightest - darkest > PATCHED


def _picture_eye(sharp, side_eye, head_side, laid, box, moved):
    mask = sharp[..., 3] > 127
    fit = head_pass._box_in_picture(mask, laid, box.centre, box.half)
    scale = fit.half * moved[2] / box.half
    middle = np.asarray(side_eye) * [mask.shape[1], mask.shape[0]]
    from_centre = middle - [fit.column + moved[0] * fit.half, fit.row + moved[1] * fit.half]
    width = EYE_WIDTH * head_side
    return _Eye(sharp[..., :3] / 255, middle, width, scale, box.centre[:2] + from_centre * [1, -1] / scale,
                1 if box.forward[0] > 0 else -1, ndimage.distance_transform_edt(mask),
                _is_patched(sharp[..., :3].mean(-1) / 255, mask, middle, width))


def _likeness(view, eye):
    """The normalised correlation of `eye` with every place of `view`, in colour: a pink corner is no dark pupil."""
    eye, ones = eye - eye.mean(), np.ones(eye.shape[:2])
    total, squares, both = (sum(fftconvolve(view[..., c] ** power, by[..., c] if by.ndim == 3 else by, "valid")
                                for c in range(3))
                            for power, by in ((1, ones), (2, ones), (1, eye[::-1, ::-1])))
    spread = squares - total ** 2 / eye.size
    return both / np.sqrt(np.maximum(spread, 1e-6 * eye.size) * (eye ** 2).sum())


def _alike_in_shape(seen, eye):
    """The correlation of two pictures of one size with each colour's own mean left out."""
    seen, eye = seen - seen.mean((0, 1)), eye - eye.mean((0, 1))
    return float((seen * eye).sum() / np.sqrt(max((seen ** 2).sum(), 1e-6 * eye.size) * (eye ** 2).sum()))


def _colours(image):
    return np.asarray(image.convert("RGB")).astype(float)


def _eye_in_view(view, side, eye, box):
    """(where a painted side view shows the picture's eye, on the shape seen from the side; how alike), or None."""
    dots = painting.SIDE * head_pass.VIEW_SHARE / (2 * box.half)
    middle = painting.SIDE / 2
    column = middle + (eye.expected[0] - box.centre[0]) * dots * side
    row = middle - (eye.expected[1] - box.centre[1]) * dots
    whole = _colours(view)
    round_eye = ROUND * eye.width
    shown = Image.fromarray((eye.picture * 255).round().astype(np.uint8)).crop(
        [int(v) for v in (*(eye.middle - round_eye), *(eye.middle + round_eye))])
    best = (ALIKE, None)
    for size in SIZES:
        across = max(int(2 * ROUND * eye.size * dots * size), 8)
        reach = np.array([UP, ALONG]) * eye.size * dots + across / 2
        top, left = np.maximum((row, column) - reach, 0).astype(int)
        seen = whole[top:int(row + reach[0]) + 1, left:int(column + reach[1]) + 1]
        if min(seen.shape[:2]) < across:
            continue
        small = _colours(shown.resize((across, across), Image.LANCZOS))[:, ::side]
        alike = _likeness(seen, small)
        at = np.unravel_index(alike.argmax(), alike.shape)
        if alike[at] > best[0]:
            if _alike_in_shape(seen[at[0]:at[0] + across, at[1]:at[1] + across], small) < ALIKE_IN_SHAPE:
                continue
            best = float(alike[at]), (left + at[1] + across / 2, top + at[0] + across / 2)
    if best[1] is None:
        return None
    return box.centre[:2] + np.array([(best[1][0] - middle) * side, middle - best[1][1]]) / dots, best[0]


def _without_drops(eye):
    """The picture with the black drops beside its eye filled: the colour of the skin round them, with the grain of the
    clean skin near by."""
    width, reach = eye.width, int(3.2 * eye.width)
    column, row = eye.middle.astype(int)
    cut = slice(max(row - reach, 0), row + reach), slice(max(column - reach, 0), column + reach)
    skin = eye.picture[cut]
    rows, columns = _places(cut, skin)
    away = np.hypot((columns - eye.middle[0]) / (0.62 * width), (rows - eye.middle[1]) / (0.52 * width))

    def soft(values, by):
        return ndimage.gaussian_filter(values, (by, by, 0)[:values.ndim])

    light = skin.mean(-1)
    round_it = ndimage.grey_closing(light, (int(0.8 * width),) * 2)
    dark = light < 0.5 * round_it
    laid = np.hypot(columns - eye.middle[0], rows - eye.middle[1]) < END * width
    if not 0 < (dark & (away > 1))[laid].mean() <= MOST_DROPS:
        return eye
    # A tear runs down from the front corner: what is dark above or behind the eye is a wrinkle or the brow.
    dark &= (rows > eye.middle[1] - 0.1 * width) & ((columns - eye.middle[0]) * eye.forward > -0.3 * width)
    much = 1.6 * soft(ndimage.grey_dilation(dark.astype(float), size=9), 2.5)
    much = much.clip(0, 1) * np.clip((away - 1) / 0.25, 0, 1)
    pale = (round_it - light <= 0.055).astype(float)
    fill = soft(skin * pale[..., None], 0.25 * width) / np.maximum(soft(pale, 0.25 * width), 1e-3)[..., None]
    # The grain comes from the shift that brings most clean skin onto the drops, the shortest of equals.
    clean = (soft((light < 0.6 * round_it).astype(float), 0.1 * width) < 0.02) & (away > 1.6)
    grain = (skin - soft(skin, 0.12 * width)) * clean[..., None]
    steps = np.arange(-6, 7) * max(int(0.25 * width), 1)
    drops = much > 0.02

    def covered(by):
        return round(float((ndimage.shift(clean.astype(np.uint8), by, order=0) * much)[drops].sum()), 3)

    down, along = max(((d, a) for d in steps for a in steps), key=lambda by: (covered(by), -abs(by[0]) - abs(by[1])))
    fill = fill + ndimage.shift(grain, (down, along, 0), order=0)
    picture = eye.picture.copy()
    picture[cut] = (skin + (fill - skin) * much[..., None]).clip(0, 1)
    return dataclasses.replace(eye, picture=picture)


def _skin_seen(corners, triangles, normals, middle, reach, jump, side, count=140):
    """The outermost skin round `middle`, seen from one side on a grid, as far as it is one skin with the middle: (its
    places, its normals). A step in depth larger than `jump` is the end of a skin."""
    of = corners[triangles]
    near = (np.abs(of[..., :2] - middle[:2]).min(1) < 1.2 * reach).all(1) & \
        (np.abs(of[..., 2] - middle[2]).min(1) < 1.5 * reach)
    steps = np.linspace(-reach, reach, count)
    x, y = (values.ravel() for values in np.meshgrid(steps + middle[0], steps + middle[1]))
    outermost, facing = np.full(len(x), -np.inf), np.zeros((len(x), 3))
    for triangle in triangles[near]:
        a, b, c = corners[triangle]
        whole = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(whole) < 1e-12:
            continue
        of_a = ((b[1] - c[1]) * (x - c[0]) + (c[0] - b[0]) * (y - c[1])) / whole
        of_b = ((c[1] - a[1]) * (x - c[0]) + (a[0] - c[0]) * (y - c[1])) / whole
        shares = np.stack([of_a, of_b, 1 - of_a - of_b], 1)
        out = shares @ corners[triangle, 2] * side
        better = (shares >= -1e-9).all(1) & (out > outermost)
        outermost[better], facing[better] = out[better], shares[better] @ normals[triangle]
    seen = _one_skin(outermost.reshape(count, count), jump).ravel()
    facing = facing[seen]
    return np.stack([x[seen], y[seen], outermost[seen] * side], 1), \
        facing / np.maximum(np.linalg.norm(facing, axis=1), 1e-9)[:, None]


def _one_skin(depth, jump):
    """Which places of a grid of depths are joined to its middle without a step larger than `jump`."""
    number = np.arange(depth.size).reshape(depth.shape)
    pairs = []
    for here, there in (((slice(None), slice(None, -1)), (slice(None), slice(1, None))),
                        ((slice(None, -1), slice(None)), (slice(1, None), slice(None)))):
        both = np.isfinite(depth[here]) & np.isfinite(depth[there])
        near = both & (np.abs(np.where(both, depth[here], 0) - np.where(both, depth[there], 0)) < jump)
        pairs.append(np.stack([number[here][near], number[there][near]]))
    one, two = np.concatenate(pairs, 1)
    _, skin = connected_components(coo_matrix((np.ones(len(one)), (one, two)), shape=(depth.size,) * 2), directed=False)
    skin = skin.reshape(depth.shape)
    middle = tuple(slice(n // 2 - 2, n // 2 + 3) for n in depth.shape)
    if not np.isfinite(depth[middle]).any():
        return np.zeros(depth.shape, bool)
    return np.isfinite(depth) & (skin == np.bincount(skin[middle][np.isfinite(depth[middle])]).argmax())


def _in_tone(colours, painted, places, eye, ring):
    """`colours` in the tone of the paint round them: the difference on the `ring`, by direction from the eye. Also
    the mean difference."""
    count, turn = 24, 2 * np.pi
    angle = np.arctan2(places[:, 1] - eye[1], places[:, 0] - eye[0])
    whole = np.median(painted[ring], 0) - np.median(colours[ring], 0)
    tones = np.tile(whole, (count, 1))
    for k in range(count):
        here = ring & (np.abs((angle - k * turn / count + 2 * np.pi) % turn - np.pi) < 0.35)
        if here.sum() > 30:
            tone = np.median(painted[here], 0) - np.median(colours[here], 0)
            tones[k] = tone if np.abs(tone).max() < 2 * MOST_TONE else 0        # else black against white: no tone
    tones = ndimage.gaussian_filter1d(tones.clip(-MOST_TONE, MOST_TONE), 1.5, axis=0, mode="wrap")
    at = (angle + np.pi) / turn * count
    low, share = np.floor(at).astype(int), (at % 1)[:, None]
    return (colours + tones[low % count] * (1 - share) + tones[(low + 1) % count] * share).clip(0, 1), tones.mean(0)


def _fading(values):
    values = values.clip(0, 1)
    return values ** 2 * (3 - 2 * values)


def _laid_on(eye, at, side, laid, triangles, normals, points, colours, chosen, centre):
    """One side's eye. (new points, their normals, their colours, the painted points they replace); changes `colours`
    of the points in the socket that cannot be seen from the side. None when there is no skin or paint there."""
    size = eye.size
    off = np.hypot(*(laid[:, :2] - at).T) + 1e3 * ((laid[:, 2] - centre[2]) * side < 0)
    middle = np.array([*at, np.median(laid[np.argsort(off)[:12], 2])])
    places, facing = _skin_seen(laid, triangles, normals, middle, END * size, JUMP * size, side)
    away = np.hypot(*(places[:, :2] - at).T) / size
    inside = away < END
    places, facing, away = places[inside], facing[inside], away[inside]
    points_away = np.hypot(*(points[:, :2] - at).T) / size
    near = np.flatnonzero((points_away < END) & ((points[:, 2] - centre[2]) * side > 0)
                          & (np.abs(points[:, 2] - middle[2]) < 3 * size))
    used = near[chosen[near]]
    side_on = np.abs(facing[:, 2])
    ring = (away > WHOLE) & (side_on > 0.35)
    if len(used) < 100 or ring.sum() < 100:
        return None
    painted = colours[used][cKDTree(points[used]).query(places)[1]].astype(float)
    shown, tone = _in_tone(eye.colours(places, at), painted, places, at, ring)
    much = _fading((END - away) / (END - WHOLE)) * np.maximum(np.clip((side_on - 0.2) / 0.3, 0, 1),
                                                              np.clip((SOCKET - away) / (SOCKET - 1), 0, 1))
    much = much * eye.on_animal(places, at)
    laid_on = much > 0.03
    places, facing, away, much = places[laid_on], facing[laid_on], away[laid_on], much[laid_on, None]
    new = shown[laid_on] * much + painted[laid_on] * (1 - much)
    apart = cKDTree(places).query(points[near])[0]
    in_socket = near[(apart > SAME_PLACE * size) & chosen[near] & (points_away[near] < SOCKET)
                     & (cKDTree(places[away < SOCKET]).query(points[near])[0] < 0.7 * size)
                     & (np.abs(points[near, 2] - middle[2]) < 1.2 * size)]
    colours[in_socket] = (eye.colours(points[in_socket], at) + tone).clip(0, 1)
    return places, facing, new, near[apart <= SAME_PLACE * size]


def laid_on_head(paint, corners, triangles, views, sharp_side, side_eye, head_side, moved,
                 facing=None):
    """(the joined paint with the side picture's eyes on both sides of the head, a record). `paint`: what
    paint_join.joined returns; `views`: the head's painted views by their number; `sharp_side`, `side_eye`: the sharp
    side picture and its eye (shares of its size); `head_side`: the side of the head's box in that picture's pixels;
    `moved`: how the picture was laid on the head (head_pass, "side_picture_moved"); `facing`: the head's end
    (animal_head.measured)."""
    box = head_pass.head_box(animal_head.measured(corners, triangles, facing), corners)
    level = head_pass.level_turn(box.forward)
    laid = head_pass.turned(corners, level, box.centre)
    normals = corner_normals(laid, triangles)
    points = head_pass.turned(paint["cloud_points"].astype(float), level, box.centre)
    eye = _picture_eye(np.asarray(sharp_side.convert("RGBA")).astype(float), side_eye, head_side, laid, box, moved)
    if eye.patched:
        return paint, {"eyes_from_picture": 0, "alike": [], "patched_coat": True}
    clean = _without_drops(eye)
    colours, replaced = paint["cloud_colours"].copy(), np.zeros(len(points), bool)
    new, record = [], {"eyes_from_picture": 0, "alike": []}
    for number, side in SIDE_VIEWS:
        found = _eye_in_view(views[number], side, eye, box)
        record["alike"].append(None if found is None else round(found[1], 2))
        one = None if found is None else _laid_on(clean, found[0], side, laid, triangles, normals, points, colours,
                                                  paint["chosen"], box.centre)
        if one is None:
            continue
        places, facing, shown, gone = one
        replaced[gone] = True
        new.append({"cloud_points": head_pass.turned(places, level.T, box.centre), "cloud_normals": facing @ level,
                    "cloud_colours": shown, "cloud_from": np.zeros(len(places)),
                    "cloud_view": np.full(len(places), HEAD_VIEWS_FROM + number), "chosen": np.ones(len(places), bool)})
        record["eyes_from_picture"] += 1
    if not new:
        return paint, record
    out = dict(paint, cloud_colours=colours)
    for name in new[0]:
        out[name] = np.concatenate([out[name][~replaced], *(one[name].astype(out[name].dtype) for one in new)])
    return out, record
