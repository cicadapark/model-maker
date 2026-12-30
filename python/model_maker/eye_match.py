"""Where the painted views of a head put its eyes, which view keeps them, and the other view's paint moved onto them.

The front view and the side view of a head each paint an eye, at places that lie a little apart. No list of animals says
which one is right: it is measured.

1. *Found.* Each picture's eye is looked for in the painted view made from it: the place with the highest normalised
   correlation (`found`). Both places are points on the skin. A place less than ALIKE alike is not an eye.
2. *Sure.* Two places are one eye when they lie less than SAME_EYE head widths apart (measured on 52 animals: at most
   0.18 on the 47 with a sure eye, 0.195 on a boar later; 0.24 on a cat whose eye the two views paint that far apart;
   wrong finds: 0.31 on a rabbit, 0.34 and more where a horse's ear or mane was taken for an eye).
3. *Chosen.* A view sees skin with the normal n from the direction d by the share n.d of its size: that share of its
   dots falls on the skin, and by one over it the paint is stretched. The view with the larger mean share at the sure
   eyes keeps both (`front_sees_better`). The limit is 0, the point where both see them equally well. When no eye is
   sure, the front view keeps them if its two places are a pair (`pair_in_front`): each is the other's mirrored place
   about the plane through the nose, within MIRRORED head widths. Two places that are not a pair are not both eyes.
4. *Moved.* When the front view keeps them, the side view's paint near an eye is moved by the step d between the two
   places: the colour at q is that of q - g(q) d, with g = exp(-|q - eye|^2 / 2 w^2) (a landmark warp; Bookstein, 1989).
   The steepest slope of g is 0.61 / w, so with w above 0.61 |d| no two places change their order and nothing folds;
   w is at least STIFF |d| (`moved`). An eye found on one side only stands for both: the other lies at its mirrored
   place (`on_both_sides`), and there the side view's eye is painted over (paint_join.py). So it is where the side
   view shows an eye too far from the front view's one: moved by the other eye's step it would stay as a second eye.

Lengths are in head widths."""

import dataclasses

import numpy as np
from scipy.spatial import cKDTree

from . import animal_head, paint as painting
from .mesh_tools import corner_normals
from .view_agreement import HEAD_VIEWS_FROM

SAME_EYE = 0.2
# The least likeness of an eye (measured: 0.58 to 0.94 on 52 animals, 0.52 on a boar later; a cheek taken for
# an eye 0.38).
ALIKE = 0.5
# The warp's width: at least this, and this many times the step.
WARP, STIFF = 0.13, 1.8
# The front picture's eye is looked for with the skin this far round it, at these sizes, this far from its place.
ROUND, SIZES, REACH = 0.112, np.linspace(0.65, 1.35, 15), 0.2
# Two places are a pair when each lies this near to the other's mirrored place, in head widths (measured where
# it decides, on five of 52 animals: 0.01 to 0.04 on three cats, 0.22 and 0.25 on a horse and a rabbit).
MIRRORED = 0.13
# The skin round an eye whose mean normal counts.
SKIN = 0.08


@dataclasses.dataclass
class Eye:
    """One eye. `front`: where the front view paints it, a point on the skin; `side`: where the side view does, None
    when it is not surely the same eye; `outward`: the side's direction; `seen`: how squarely the front view and the
    side view see it; `alike`: how alike the front picture's eye and the painted one are; `second`: where the side view
    shows an eye that is not surely the same one."""
    front: np.ndarray
    side: np.ndarray
    outward: np.ndarray
    seen: tuple
    alike: float
    second: np.ndarray = None


def _unit(vector):
    return vector / max(np.linalg.norm(vector), 1e-9)


def _outermost(corners, normals, near, place, across, towards, width):
    """The skin a view towards `towards` shows at `place` (across, up)."""
    ids = np.flatnonzero(near & (normals @ towards > 0.05))
    away = np.hypot(corners[ids] @ across - place[0], corners[ids, 1] - place[1])
    ids = ids[away <= max(0.03 * width, np.sort(away)[8])]
    depth = corners[ids] @ towards
    return np.median(corners[ids[depth > depth.max() - 0.15 * width]], 0)


def _skin_normal(corners, normals, place, width):
    """The skin's mean direction round `place`; on a coarse mesh that of its three nearest corners."""
    away = np.linalg.norm(corners - place, axis=1)
    return _unit(normals[away <= max(SKIN * width, np.partition(away, 2)[2])].mean(0))


def _in_front_view(view, picture, face, which, nose, dots, width):
    """(the place of the picture's eye in the painted front view, in its dots; how alike). `nose`: the nose there."""
    from . import picture_eyes

    eye = np.asarray(face["eyes"][which], float)
    off, half = eye - np.asarray(face["nose"], float), ROUND * face["width"]
    crop = picture.crop([int(v) for v in (*(eye - half), *(eye + half))])
    best = (-1.0, None)
    for size in SIZES:
        scale = dots * width / face["width"] * size
        across = max(int(2 * half * scale), 8)
        column, row = nose + off * scale
        reach = REACH * width * dots + across / 2
        top, left = int(max(row - reach, 0)), int(max(column - reach, 0))
        seen = view[top:int(row + reach), left:int(column + reach)]
        if min(seen.shape[:2]) < across:
            continue
        alike = picture_eyes._likeness(seen, picture_eyes._colours(crop.resize((across, across))))
        at = np.unravel_index(alike.argmax(), alike.shape)
        if alike[at] > best[0]:
            best = float(alike[at]), np.array([left + at[1] + across / 2, top + at[0] + across / 2])
    return best[1], best[0]


def found(corners, triangles, front_view, front_picture, face, side_views, side_eye, facing=None):
    """The eyes: [Eye], two if both are found. `front_view`, `side_views`: the painted head views (the sides' by their
    number); `front_picture`, `face`: the head cut from the front picture and
    what animal_face found on it; `side_eye`(the shape turned level, the head's box): picture_eyes' eye of the side
    picture; `facing`: the head's end (animal_head.measured)."""
    from . import head_pass, picture_eyes

    head = animal_head.measured(corners, triangles, facing)
    box = head_pass.head_box(head, corners)
    # The head is painted turned level: everything is measured so, and the eyes are turned back.
    level = head_pass.level_turn(box.forward)
    corners = head_pass.turned(corners, level, box.centre)
    normals = corner_normals(corners, triangles)
    head_nose, joint = (head_pass.turned(head[name], level, box.centre) for name in ("nose", "head_joint"))
    side_eye = side_eye(corners, box)
    width, middle = head["head_width"], painting.SIDE / 2
    forward = level @ (box.forward * [1, 0, 1])
    forward = forward / np.linalg.norm(forward)
    right = np.cross([0, 1.0, 0], forward)
    dots = painting.SIDE * head_pass.VIEW_SHARE / (2 * box.half)
    near = np.linalg.norm(corners - joint, axis=1) < 1.8 * width
    off = head_nose - box.centre
    nose = np.array([middle + off @ right * dots, middle - off[1] * dots])
    view, eyes = picture_eyes._colours(front_view), []
    for which in (0, 1):
        at, alike = _in_front_view(view, front_picture, face, which, nose, dots, width)
        if at is None or alike < ALIKE:
            continue
        place = np.array([(at[0] - middle) / dots + box.centre @ right, (middle - at[1]) / dots + box.centre[1]])
        front = _outermost(corners, normals, near, place, right, forward, width)
        side = 1 if front[2] > head_nose[2] else -1
        number = next(number for number, of in picture_eyes.SIDE_VIEWS if of == side)
        outward = np.array([0, 0, float(side)])
        seen_there = picture_eyes._eye_in_view(side_views[number], side, side_eye, box)
        other = second = None
        if seen_there is not None:
            other = _outermost(corners, normals, near, seen_there[0], np.array([1.0, 0, 0]), outward, width)
            if np.linalg.norm(front - other) > SAME_EYE * width:
                other, second = None, other
        # The skin at both places counts: neither view's place is taken for the right one.
        normal = sum(_skin_normal(corners, normals, place, width) for place in (front, other) if place is not None)
        normal = _unit(normal)
        front, other, second = (None if place is None else head_pass.turned(place, level.T, box.centre)
                                for place in (front, other, second))
        seen = float(normal @ forward), float(normal @ outward)
        eyes.append(Eye(front, other, outward @ level, seen, alike, second))
    return eyes


def front_sees_better(eyes):
    """How much more squarely the front view sees the sure eyes than the side view does: above 0 it keeps them. None
    when no eye is sure."""
    sure = [eye.seen[0] - eye.seen[1] for eye in eyes if eye.side is not None]
    return float(np.mean(sure)) if sure else None


def _across(head):
    """The level direction across the head, square to where it looks."""
    return np.cross([0, 1.0, 0], _unit((np.asarray(head["nose"], float) - head["head_joint"]) * [1, 0, 1]))


def apart_mirrored(first, second, width):
    """How far one of two places lies from the mirrored place of the other, in widths of the head. Both (across, up)
    from the nose."""
    return float(np.hypot(first[0] + second[0], first[1] - second[1]) / width)


def pair_in_front(eyes, head):
    """Whether the front view's two places are both eyes. `head`: animal_head.measured's."""
    if len(eyes) < 2:
        return False
    across = _across(head)
    places = [(off @ across, off[1]) for off in (eye.front - head["nose"] for eye in eyes)]
    return apart_mirrored(*places, head["head_width"]) < MIRRORED


def on_both_sides(eyes, head, corners):
    """An eye for each side of the head, from eyes of which one is sure. The other one found stays when it is sure too
    or its mirrored place; else the sure one's mirrored place on the skin (`corners`) stands for it."""
    across, nose = _across(head), np.asarray(head["nose"], float)
    sure = max(eyes, key=lambda eye: (eye.side is not None, eye.alike))
    others = [eye for eye in eyes if ((eye.front - nose) @ across) * ((sure.front - nose) @ across) < 0]
    if others and (others[0].side is not None or pair_in_front(eyes, head)):
        return eyes

    def mirrored(vector):
        return vector - 2 * (vector @ across) * across

    place = nose + mirrored(sure.front - nose)
    place = corners[np.linalg.norm(corners - place, axis=1).argmin()]
    return [sure, Eye(place, None, mirrored(sure.outward), sure.seen, sure.alike, others[0].second if others else None)]


def _steps(eyes):
    """For each eye how far the side view's paint has to move; an eye that is not sure takes the other one's step,
    mirrored."""
    steps = [None if eye.side is None else eye.front - eye.side for eye in eyes]
    known = next(step for step in steps if step is not None)
    return [known - 2 * (known @ eye.outward) * eye.outward if step is None else step
            for eye, step in zip(eyes, steps)]


def moved(paint, eyes, front, width):
    """The paint with every view from an eye's side moved so that its eye lies on the front view's one. `front`: the
    front view's number."""
    points, view = paint["cloud_points"].astype(float), paint["cloud_view"]
    before, colours = paint["cloud_colours"].astype(float), paint["cloud_colours"].astype(float)
    for eye, step in zip(eyes, _steps(eyes)):
        wide = max(WARP * width, STIFF * np.linalg.norm(step))
        away = np.linalg.norm(points - eye.front, axis=1)
        near = (away < 4 * wide) & ((points - eye.front) @ eye.outward > -0.35 * width)
        for number in np.unique(view[near]):
            towards = paint["view_directions"][number].astype(float) if number >= 0 else eye.outward
            own = np.flatnonzero(near & (view == number))
            if number in (front, -1) or towards @ eye.outward < 0.3 or len(own) < 50:
                continue
            across = np.cross([0, 1.0, 0], towards)
            across /= np.linalg.norm(across)
            flat = np.stack([across, np.cross(towards, across)], 1)
            much = np.exp(-(away[own] / wide) ** 2 / 2)[:, None]
            apart, source = cKDTree(points[own] @ flat).query((points[own] - step * much) @ flat, k=4)
            weight = 1 / (apart + 1e-6 * width)
            colours[own] = (before[own][source] * weight[..., None]).sum(1) / weight.sum(1)[:, None]
    return dict(paint, cloud_colours=colours.astype(np.float32))


def record_of(eyes, width):
    """What a job's record keeps of them."""
    return [{"alike": round(eye.alike, 2), "front_sees": round(eye.seen[0], 2), "side_sees": round(eye.seen[1], 2),
             "apart": None if eye.side is None else round(float(np.linalg.norm(eye.front - eye.side) / width), 3)}
            for eye in eyes]
