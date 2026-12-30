"""An animal's head and front painted again, from a front picture.

The view painter paints six views of an animal from its side picture. The head is small in them, and nothing says how
the face looks from the front, so it guesses: eyes that look sideways, a face that is not the picture's. With a front
picture (two_pictures.py) three more paintings follow, each with the shape laid out as the painter does best: its
first view is the one its reference picture shows.

1. **The front of the body** (`body_painted`): the shape turned so that the first view is the front, the whole front
   picture as the reference. It gives the colours of the body's front view.
2. **The head from the side** (`head_painted`): the head alone, as large as the whole animal was, with the side
   picture's head as the reference.
3. **The head from the front**: the same head turned, with the front picture as the reference. The view of the face
   is taken from this painting, every other view of the head from the one before.

The head's six views join the colour cloud as views 6 to 11 (view_agreement.HEAD_VIEWS_FROM); paint_join.py makes one
face of them."""

import dataclasses

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree

from . import animal_head, paint
from .mesh_tools import corner_normals
from .view_agreement import HEAD_VIEWS_FROM

# The triangles kept for the head's painting: all their corners within this many half sizes of its box's middle.
CUT_REACH = 1.1
# Points within this share of the box's length from the cut edge are left out: there the painter saw the open neck.
EDGE_SHARE = 0.1
# How far across and down the painter's view reaches, against the box (the cameras see 0.55 of the unit box's half).
VIEW_SHARE = 0.5 / 0.55
# The front picture covers the body only when their outlines overlap this much.
LEAST_OVERLAP = 0.60
# The front picture's face may be laid this much narrower or wider, and its eyes this much lower or higher.
WIDER = (0.88, 1.3)
HIGHER = (0.8, 1.25)


@dataclasses.dataclass
class References:
    """What the front picture's step (two_pictures.py) hands to the paint: the animal from the front as a cut-out
    picture with its nose, its eyes and its highest row in its pixels; the sharp side picture as a cut-out; the eye in
    the side picture as shares of that picture's width and height."""
    front: Image.Image
    nose: tuple
    eyes: list
    top: int
    sharp_side: Image.Image
    side_eye: tuple


@dataclasses.dataclass
class HeadBox:
    centre: np.ndarray
    half: float
    forward: np.ndarray


# The foremost skin lies within this share of the box's half (measured: at most 0.95 on 33 animals; on a lion at 1.06
# the nose was cut off and painted grey).
INSIDE = 0.97


def head_box(head, corners):
    """The box to paint: from the nose tip to just behind the head's joint, from the chin to the top of the ears or
    horns, with both ears. `head`: animal_head.measured's."""
    nose, joint, width = np.asarray(head["nose"], float), np.asarray(head["head_joint"], float), head["head_width"]
    forward = nose - joint
    forward[1] = 0
    reach = float(np.linalg.norm(forward))
    forward /= reach
    left = np.cross([0, 1.0, 0], forward)
    off = corners - nose
    ahead, side, high = off @ forward, off @ left, off[:, 1]
    part = (ahead > -(reach + 0.2 * width)) & (np.abs(side) < 1.1 * width) & (high > -0.4 * width) & \
        (high < 1.3 * max(reach, width))
    top, wide = float(high[part].max()), float(np.percentile(np.abs(side[part]), 99.5))
    long = reach + 0.35 * width
    half = 0.54 * max(long + 0.04 * width, top + 0.45 * width, 2 * wide)
    ahead_of_nose = float(ahead[part].max())
    if long / 2 + ahead_of_nose > INSIDE * half:
        # The skin reaches farther than the measured nose: the painter shows nothing of what lies outside the box.
        long += ahead_of_nose
        half = max(half, 0.54 * (long + 0.04 * width))
        nose = nose + forward * ahead_of_nose
    centre = nose - forward * (long / 2) + np.array([0, (top - 0.45 * width) / 2, 0])
    return HeadBox(centre, half, forward)


def _about_up(angle):
    """The turn about the up axis by an angle: x' = c x + s z, z' = -s x + c z."""
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def level_turn(forward):
    """The turn about the up axis that lays the head's forward along the body's axis."""
    forward = np.asarray(forward, float) * (1, 0, 1)
    forward = forward / np.linalg.norm(forward)
    along = np.sign(forward[0]) or 1.0
    return _about_up(np.arctan2(forward[2], forward[0]) - np.arctan2(0.0, along))


def turned(points, turn, centre):
    return (points - centre) @ turn.T + centre


def cut_to_box(corners, triangles, centre, half):
    """The part of the shape in the box: (its corners, its triangles)."""
    inside = (np.abs(corners - np.asarray(centre)) < CUT_REACH * half).all(1)
    keep = inside[triangles].all(1)
    used = np.unique(triangles[keep])
    index = -np.ones(len(corners), np.int64)
    index[used] = np.arange(len(used))
    return corners[used], index[triangles[keep]]


class Framed:
    """A part of a shape framed as the painter sees a whole one: the box's middle in the middle, its half 0.5."""

    def __init__(self, corners, triangles, centre, half):
        self.centre, self.scale = np.asarray(centre, float), 0.5 / half
        self.corners, self.triangles = cut_to_box(corners, triangles, centre, half)
        self.cameras = paint.cameras()
        self._middle = np.array([self.centre[0], -self.centre[2], self.centre[1]])
        self.points = self._framed(self.corners)
        self.normals = corner_normals(self.points, self.triangles)

    def _framed(self, places):
        return (np.stack([places[:, 0], -places[:, 2], places[:, 1]], axis=1) - self._middle) * self.scale

    def unframed(self, points):
        return paint.from_standard(points, self._middle, self.scale)

    def matrix(self, view):
        return self.cameras.mvp_mtx[view].numpy().astype(np.float64)

    def seen_at(self, places, view=0):
        """The (column, row) of these places of the shape in a view."""
        columns, rows, _ = paint.projected(self._framed(np.atleast_2d(places)), self.matrix(view))
        return columns, rows

    def surface(self, view):
        return paint.surface_maps(self.points, self.normals, self.triangles, self.matrix(view))

    def control(self):
        """The painter's control pictures: each view's positions and normals."""
        out = []
        for view in range(6):
            position, normal, depth = self.surface(view)
            shown = np.isfinite(depth) & (np.abs(position) < 0.5).all(-1) & \
                (normal @ self.cameras.c2w[view, :3, 2].numpy() > -0.02)
            out.append(np.concatenate([np.where(shown[..., None], position + 0.5, 0.5),
                                       np.where(shown[..., None], normal / 2 + 0.5, 0.5)], -1))
        return np.stack(out)


def shown_by(control):
    """Where the first view of the painter's control pictures shows skin."""
    return np.abs(control[0][..., 3:] - 0.5).max(-1) > 1e-6


def towards_cameras(views):
    """Each view's direction towards its camera, in the shape's frame."""
    cameras = paint.cameras()
    return [paint.from_standard(cameras.c2w[view, :3, 2].numpy()[None], np.zeros(3), 1.0)[0] for view in views]


def turn_to_first_view(forward):
    """The turn about the up axis after which the painter's first view looks at what `forward` points to."""
    first = towards_cameras([0])[0]
    turn = _about_up(np.arctan2(forward[2], forward[0]) - np.arctan2(first[2], first[0]))
    if not (turn @ forward) @ first > 0.99:
        raise animal_head.NoHead("the shape's front cannot be turned to the painter's first view")
    return turn


# The side picture as the reference for the head from the side.

@dataclasses.dataclass
class _Laid:
    """A side picture laid on a shape: where the box's middle and half size fall in its pixels."""
    column: float
    row: float
    half: float


def _box_in_picture(mask, corners, centre, half):
    rows, columns = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
    low, high = corners.min(0), corners.max(0)
    across = (columns[-1] - columns[0]) / (high[0] - low[0])
    down = (rows[-1] - rows[0]) / (high[1] - low[1])
    return _Laid(columns[0] + (centre[0] - low[0]) * across, rows[-1] - (centre[1] - low[1]) * down,
                 half * (across + down) / 2)


def best_laid(mask, corners, centre, half, skin):
    """The move (in box halves) and size that lay the side picture's outline best on the shape's; `skin`: where the
    first view shows skin."""
    laid = _box_in_picture(mask, corners, centre, half)
    count = 128
    across = ((np.arange(count) + 0.5) / count - 0.5) * 2 * 0.55 / 0.5      # the view in box halves
    pick = (np.arange(count) * paint.SIDE) // count
    wanted = skin[pick][:, pick]
    in_box = (np.abs(across) < 1)[:, None] & (np.abs(across) < 1)[None]
    cut = mask.astype(np.float32)

    def score(right, down, size):
        at = np.meshgrid(laid.row + (down + across * size) * laid.half, laid.column + (right + across * size) * laid.half,
                         indexing="ij")
        have = (ndimage.map_coordinates(cut, at, order=0) > 0.5) & in_box
        return (have & wanted).sum() / max((have | wanted).sum(), 1) - 0.05 * (abs(right) + abs(down) + abs(size - 1))

    best, step = (0.0, 0.0, 1.0), 0.06
    while step > 0.004:
        tried = [(best[0] + a * step, best[1] + b * step, best[2] + c * step)
                 for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)]
        tried = [t for t in tried if abs(t[0]) < 0.25 and abs(t[1]) < 0.25 and 0.82 < t[2] < 1.2]
        good = max(tried, key=lambda t: score(*t))
        if score(*good) <= score(*best) + 1e-6:
            step /= 2
        else:
            best = good
    return best


def on_grey(rgba):
    """A cut-out picture (float, 0-1) on the painter's grey."""
    return rgba[..., :3] * rgba[..., 3:] + 0.5 * (1 - rgba[..., 3:])


def side_reference(picture, mask, corners, centre, half, move):
    """The side picture cut to the head's box, on grey, as the painter takes its reference."""
    laid = _box_in_picture(mask, corners, centre, half)
    column, row = laid.column + move[0] * laid.half, laid.row + move[1] * laid.half
    reach = laid.half * move[2]
    alpha = mask[..., None].astype(np.float32)
    grey = picture.astype(np.float32) / 255 * alpha + 0.5 * (1 - alpha)
    margin = 2 * int(reach)
    large = np.full((picture.shape[0] + 4 * int(reach), picture.shape[1] + 4 * int(reach), 3), 0.5, np.float32)
    large[margin:margin + picture.shape[0], margin:margin + picture.shape[1]] = grey
    box = large[int(margin + row - reach):int(margin + row + reach),
                int(margin + column - reach):int(margin + column + reach)]
    side = int(round(paint.SIDE * VIEW_SHARE))
    small = Image.fromarray((box * 255).astype(np.uint8)).resize((side, side), Image.LANCZOS)
    square = Image.new("RGB", (paint.SIDE, paint.SIDE), (128, 128, 128))
    square.paste(small, ((paint.SIDE - side) // 2, (paint.SIDE - side) // 2))
    return square


def eye_on_shape(side_eye, mask, corners, centre):
    """The side picture's eye as a point on the shape's skin."""
    rows, columns = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
    low, high = corners.min(0), corners.max(0)
    x = low[0] + (side_eye[0] * mask.shape[1] - columns[0]) / (columns[-1] - columns[0]) * (high[0] - low[0])
    y = low[1] + (rows[-1] - side_eye[1] * mask.shape[0]) / (rows[-1] - rows[0]) * (high[1] - low[1])
    away = np.hypot(corners[:, 0] - x, corners[:, 1] - y) + 1e3 * (corners[:, 2] < centre[2])
    return np.array([x, y, np.median(corners[np.argsort(away)[:12], 2])])


# The front picture as the reference for the head from the front.

def face_reference(references, framed, forward, eye):
    """The front picture on grey, laid so that its nose, its highest point and its eyes fall on the shape's. `framed`:
    the head turned to the first view; `eye`: the eye on its skin."""
    columns, rows = framed.seen_at(framed.corners)
    highest, lowest = np.argmax(framed.corners[:, 1]), np.argmin(framed.corners[:, 1])
    from_below = rows[highest] > rows[lowest]
    if from_below:
        rows = paint.SIDE - 1 - rows
    tip = int(np.argmax(framed.corners @ forward))
    zoom = (rows[tip] - rows.min()) / (references.nose[1] - references.top)
    grey = on_grey(np.asarray(references.front).astype(np.float32) / 255)
    size = round(references.front.width * zoom), round(references.front.height * zoom)
    small = Image.fromarray((grey * 255).round().astype(np.uint8)).resize(size, Image.LANCZOS)
    small = np.asarray(small).astype(np.float32)
    nose, eyes, top = np.array(references.nose) * zoom, np.array(references.eyes) * zoom, references.top * zoom
    apart, over_nose = abs(eyes[1, 0] - eyes[0, 0]) / 2, nose[1] - eyes[:, 1].mean()
    eye_column, eye_row = framed.seen_at(eye)
    if from_below:
        eye_row = paint.SIDE - 1 - eye_row
    # Half of what is missing: from the side an eye is seen farther out than from the front.
    wider = float(np.clip((1 + abs(eye_column[0] - columns[tip]) / apart) / 2, *WIDER))
    higher = float(np.clip((rows[tip] - eye_row[0]) / over_nose, *HIGHER))
    # Down: the top on the top, the eyes on the eyes, the nose on the nose. Across: one scale.
    have = np.array([-1e4 + top, top, nose[1] - over_nose, nose[1], nose[1] + 1e4])
    want = np.array([-1e4 + rows.min(), rows.min(), rows[tip] - over_nose * higher, rows[tip], rows[tip] + 1e4])
    from_rows = np.interp(np.arange(paint.SIDE), want, have)
    from_columns = nose[0] + (np.arange(paint.SIDE) - columns[tip]) / wider
    at = np.meshgrid(from_rows, from_columns, indexing="ij")
    laid = np.dstack([ndimage.map_coordinates(small[..., c], at, order=1, cval=127.5) for c in range(3)])
    return Image.fromarray(laid.round().clip(0, 255).astype(np.uint8)), {"wider": round(wider, 3),
                                                                         "higher": round(higher, 3)}


def head_painted(painter, corners, triangles, mask, references, words, seed, steps, box):
    """(the head's six views, the two reference pictures, a record). `mask`: the job's side picture's cut-out."""
    centre = box.centre
    level = level_turn(box.forward)
    laid = turned(corners, level, centre)
    eye = turned(eye_on_shape(references.side_eye, mask, corners, centre), level, centre)
    sharp = np.asarray(references.sharp_side)
    picture, sharp_mask = sharp[..., :3], sharp[..., 3] > 127
    control = Framed(laid, triangles, centre, box.half).control()
    move = best_laid(sharp_mask, laid, centre, box.half, shown_by(control))
    side_shown = side_reference(picture, sharp_mask, laid, centre, box.half, move)
    views = list(painter.views(control, words, side_shown, seed, steps))
    # Again, turned so that the first view is the front.
    forward = level @ (box.forward * (1, 0, 1))
    forward = forward / np.linalg.norm(forward)
    face_view = int(np.argmax([towards @ forward for towards in towards_cameras(range(4))]))
    quarter = turn_to_first_view(forward)
    facing = Framed(turned(laid, quarter, centre), triangles, centre, box.half)
    front_shown, how = face_reference(references, facing, quarter @ forward, turned(eye, quarter, centre))
    views[face_view] = painter.views(facing.control(), words, front_shown, seed, steps)[0]
    return views, (side_shown, front_shown), {"side_picture_moved": [round(float(v), 3) for v in move],
                                              "face_view": face_view, "front_picture": how}


def head_cloud(views, corners, triangles, box):
    """The head views' pixels as points of the colour cloud, in the shape's own frame: (points, normals, colours,
    view numbers, the views' directions)."""
    centre = box.centre
    level = level_turn(box.forward)
    framed = Framed(turned(corners, level, centre), triangles, centre, box.half)
    edges = np.sort(np.concatenate([framed.triangles[:, [0, 1]], framed.triangles[:, [1, 2]],
                                    framed.triangles[:, [2, 0]]]), 1)
    edge, count = np.unique(edges, axis=0, return_counts=True)
    open_edge = framed.corners[np.unique(edge[count == 1])] if (count == 1).any() else np.zeros((0, 3))
    points, normals, colours, numbers, directions = [], [], [], [], []
    for view in range(6):
        position, normal, depth = framed.surface(view)
        towards = framed.cameras.c2w[view, :3, 2].numpy()
        keep = np.isfinite(depth) & ((normal @ towards) >= paint.CLOUD_LEAST_FACING)
        place, facing = framed.unframed(position[keep]), paint.from_standard(normal[keep], np.zeros(3), 1.0)
        colour = np.asarray(views[view].convert("RGB")).astype(np.float64)[keep] / 255
        if len(open_edge):
            inner = cKDTree(open_edge).query(place)[0] > EDGE_SHARE * 2 * box.half
            place, facing, colour = place[inner], facing[inner], colour[inner]
        points.append((place - centre) @ level + centre)      # turned back
        normals.append(facing @ level)
        colours.append(colour)
        numbers.append(np.full(len(place), HEAD_VIEWS_FROM + view, np.int8))
        directions.append(paint.from_standard(towards[None], np.zeros(3), 1.0)[0] @ level)
    return (np.concatenate(points).astype(np.float32), np.concatenate(normals).astype(np.float32),
            np.concatenate(colours).astype(np.float32), np.concatenate(numbers), np.asarray(directions, np.float32))


# The front picture as the reference for the body's front.

def _front_fitted(own, skin, rows_from, nose_column, scale):
    """How the front picture lies best on the body's outline: (overlap, how much wider, the move to the side as a
    share of the view). The nose is not over the body's middle when the head is turned."""
    middle = float(np.flatnonzero(skin.any(0))[[0, -1]].mean())
    few = skin[::4, ::4]
    best = (-1.0, 1.0, 0.0)
    for wider in np.arange(0.7, 1.45, 0.05):
        for aside in np.linspace(-0.15, 0.15, 13):
            columns = nose_column + (np.arange(paint.SIDE) - middle - aside * paint.SIDE) * scale / wider
            at = np.meshgrid(rows_from[::4], columns[::4], indexing="ij")
            have = ndimage.map_coordinates(own.astype(np.float32), at, order=0) > 0.5
            overlap = float((have & few).sum() / (have | few).sum())
            if overlap > best[0]:
                best = (overlap, wider, float(aside))
    overlap, wider, aside = best
    return overlap, wider, nose_column + (np.arange(paint.SIDE) - middle - aside * paint.SIDE) * scale / wider


def inside_box(points, centre, half, forward):
    """Which points lie in the painted box along the animal's length. Behind it (the hind legs, the tail) the picture
    shows the backdrop, not the animal."""
    return (np.asarray(points, float) - centre) @ forward > -half * 0.97


def body_painted(painter, corners, triangles, references, head, words, seed, steps, cloud, view_of, directions):
    """The body's front view painted again from the front picture: (the cloud's colours with that view's points in the
    new colours, a record, the reference and the views painted). The colours come back as they were, with why, when
    the front picture does not fit the shape."""
    low, high = corners.min(0), corners.max(0)
    forward = np.array([np.sign(head["nose"][0] - head["head_joint"][0]) or 1.0, 0.0, 0.0])
    # As large as it can be: the height fills the view, and only the front part of the body is in the box.
    half = float(max(high[1] - low[1], high[2] - low[2]) / 2 * 1.01)
    centre = (low + high) / 2
    centre[0] = (high[0] if forward[0] > 0 else low[0]) - forward[0] * half
    quarter = turn_to_first_view(forward)
    framed = Framed(turned(corners, quarter, centre), triangles, centre, half)
    control = framed.control()
    skin = shown_by(control)
    picture = np.asarray(references.front).astype(np.float32) / 255
    own = picture[..., 3] > 0.5
    if own[-2:].any():
        return cloud[2], {"why": "the front picture ends above the feet"}, []
    rows, have = np.flatnonzero(skin.any(1)), np.flatnonzero(own.any(1))
    nose_row = framed.seen_at(turned(np.asarray(head["nose"]), quarter, centre))[1][0]
    top_row = framed.seen_at(centre + (0, corners[:, 1].max() - centre[1], 0))[1][0]
    if abs(top_row - rows[0]) > abs(paint.SIDE - 1 - top_row - rows[0]):      # rows counted from below
        nose_row = paint.SIDE - 1 - nose_row
    if not rows[0] + 4 < nose_row < rows[-1] - 4:
        return cloud[2], {"why": "the nose is not between the top and the feet"}, []
    rows_from = np.interp(np.arange(paint.SIDE), [rows[0], float(nose_row), rows[-1]],
                          [have[0], references.nose[1], have[-1]])
    rows_from[:rows[0]] = -1e4
    rows_from[rows[-1] + 1:] = 1e6
    scale = (have[-1] - have[0]) / (rows[-1] - rows[0])
    overlap, wider, columns_from = _front_fitted(own, skin, rows_from, references.nose[0], scale)
    record = {"overlap": round(overlap, 3), "wider": round(float(wider), 2)}
    if overlap < LEAST_OVERLAP:
        return cloud[2], {**record, "why": "the front picture does not fit the shape"}, []
    grey = on_grey(picture)
    at = np.meshgrid(rows_from, columns_from, indexing="ij")
    blur = max(scale / 2 - 0.5, 0) * 0.8
    shown = np.dstack([ndimage.map_coordinates(ndimage.gaussian_filter(grey[..., c], blur), at, order=1, cval=0.5)
                       for c in range(3)])
    shown = Image.fromarray((shown * 255).round().clip(0, 255).astype(np.uint8))
    views = painter.views(control, words, shown, seed, steps)
    painted = np.asarray(views[0].convert("RGB")).astype(np.float64) / 255
    points = np.asarray(cloud[0])
    front_view = int(np.argmax([towards @ forward for towards in directions[:6]]))
    mine = (np.asarray(view_of) == front_view) & inside_box(points, centre, half, forward)
    columns, rows_at = framed.seen_at(turned(points[mine].astype(float), quarter, centre))
    taken = np.stack([ndimage.map_coordinates(painted[..., c], [rows_at, columns], order=1, mode="nearest")
                      for c in range(3)], 1)
    # Brought to the broad colour of the side views where they painted the same skin.
    others = np.isin(view_of, [view for view in range(4) if view != front_view])
    apart, nearest = cKDTree(points[others]).query(points[mine], distance_upper_bound=0.012 * half)
    same = np.isfinite(apart)
    shift = np.median(np.asarray(cloud[2])[others][nearest[same]] - taken[same], 0) if same.sum() > 200 \
        else np.zeros(3)
    shift = np.clip(shift, -0.08, 0.08)
    colours = np.array(cloud[2], np.float32)
    colours[mine] = (taken + shift).clip(0, 1)
    record.update(points=int(mine.sum()), shift=[round(float(v), 3) for v in shift])
    return colours, record, [shown, *views]


def painted_again(painter, corners, triangles, mask, references, words, seed, steps, cloud, views, report=print,
                  facing=None):
    """The three paintings, joined to the colour cloud: (the cloud, its views with the head's, the pictures {name:
    picture}, a record). NoHead when the head cannot be measured: then nothing was painted. `facing`: the head's end
    (animal_head.measured)."""
    head = animal_head.measured(corners, triangles, facing)
    box = head_box(head, corners)
    chest, body_record, body_pictures = body_painted(painter, corners, triangles, references, head, words, seed,
                                                     steps, cloud, views["view_of"], np.asarray(views["directions"]))
    report("the body's front painted from the front picture" if body_pictures else
           f"the body's front stays as painted from the side picture: {body_record['why']}")
    cloud = (cloud[0], cloud[1], chest.astype(cloud[2].dtype))
    head_pictures, shown, head_record = head_painted(painter, corners, triangles, mask, references, words, seed,
                                                     steps, box)
    points, normals, colours, numbers, directions = head_cloud(head_pictures, corners, triangles, box)
    cloud = tuple(np.concatenate([old, new]) for old, new in zip(cloud, (points, normals, colours)))
    views = {**views, "view_of": np.concatenate([np.asarray(views["view_of"]), numbers]),
             "directions": np.concatenate([np.asarray(views["directions"], np.float32), directions])}
    report(f"the head painted on its own, from the side and the front picture: {len(points)} points")
    pictures = {"head-reference-side.png": shown[0], "head-reference-front.png": shown[1],
                **{f"front-{k}.png": image for k, image in enumerate(body_pictures)},
                **{f"head-{k}.png": image for k, image in enumerate(head_pictures)}}
    return cloud, views, pictures, {"body_front": body_record, "head": {
        **head_record, "points": len(points), "box": {"centre": [round(float(v), 5) for v in box.centre],
                                                      "half": round(float(box.half), 5)}}}
