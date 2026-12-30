"""Small faults of a made animal's head put right on its shape, before it is painted.

* **Stumps.** The shape model makes the picture's whiskers solid: knobs on the snout beside the nose. What a ball of
  `BALL` head widths does not fit into is taken off; lips, nose and chin are thicker and stay.
* **A flap at the eye.** A thin fold of skin between the eye and the cheek is drawn flat, as a film held at its edge.
* **The nostrils of a kind without whiskers.** The shape's own nostrils stand beside the painted ones, so two
  pairs are seen. They are closed the same way, and their places are kept: a side view may still paint a nostril there
  (paint_join.py). A pig's nostrils face forward in a disc: its rim is folded skin too, and would be cut away, so a
  snout like that (`SNOUT_DISC`) stays as it is.

Lengths are in head widths. Each fix moves corners only; the triangles stay as they are."""

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix, diags
from scipy.spatial import cKDTree

from . import animal_head

BALL = 0.040
CELL = 0.0065
# The skin counts as folded where 1 - the length of the mean normal round a place is over this.
FLAP_FOLD, NOSTRIL_FOLD = 0.5, 0.4
FLAP_REACH = 0.04
# The animals whose nostrils face forward, in a disc.
SNOUT_DISC = {"pig", "piglet", "hog", "boar", "warthog", "sow", "peccary"}
FLAP_ROUNDS, NOSTRIL_ROUNDS = 600, 1500


def _solid(places, triangles, low, high):
    """The snout as cells: True inside the skin. `places`: the corners in the head's frame."""
    size = np.ceil((high - low) / CELL).astype(int)
    shell = np.zeros(size, bool)
    abc = places[triangles]
    for a, b, c in abc[((abc.max(1) > low) & (abc.min(1) < high)).all(1)]:
        longest = max(np.linalg.norm(b - a), np.linalg.norm(c - a), np.linalg.norm(c - b))
        count = int(np.ceil(longest / CELL * 1.6)) + 1
        i, j = np.meshgrid(np.arange(count + 1), np.arange(count + 1))
        inside = i + j <= count
        points = a + (i[inside] / count)[:, None] * (b - a) + (j[inside] / count)[:, None] * (c - a)
        cells = np.floor((points - low) / CELL).astype(int)
        shell[tuple(cells[((cells >= 0) & (cells < size)).all(1)].T)] = True
    label, _ = ndimage.label(~shell)
    return label != label[-1, 0, -1]


def _opened(solid):
    """What a ball fits into."""
    margin = 12
    core = ndimage.distance_transform_edt(np.pad(solid, margin, mode="edge")) > BALL / CELL
    grown = ndimage.distance_transform_edt(~core) <= BALL / CELL + 0.5
    return grown[margin:-margin, margin:-margin, margin:-margin] & solid


def _neighbours(triangles, count):
    edges = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
    joined = coo_matrix((np.ones(2 * len(edges)), (np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]])),
                        shape=(count, count)).tocsr()
    joined.data[:] = 1
    return joined


def without_stumps(corners, triangles, head):
    """(the corners with the knobs on the snout taken off, how many corners moved)."""
    first, place = animal_head.welded(corners)
    points, faces = corners[first].copy(), place[triangles]
    width, nose = head["head_width"], head["nose"]
    frame = np.stack([head["forward"], head["left"], [0, 1.0, 0]])
    seen = (points - nose) @ frame.T / width
    # The snout only: a hanging ear begins farther back.
    back = min(0.45 * head["head_length"] / width, 0.36)
    low, high = np.array([-back - 0.12, -0.62, -0.52]), np.array([0.10, 0.62, 0.22])
    solid = _solid(seen, faces, low, high)
    off, nearest = ndimage.distance_transform_edt(~_opened(solid), return_indices=True)
    inside = (seen > low + 2 * CELL).all(1) & (seen < high - 2 * CELL).all(1)
    cells = np.floor((seen - low) / CELL).astype(int)
    out = np.zeros(len(points))
    out[inside] = off[tuple(cells[inside].T)]
    beside = np.abs(seen[:, 1])
    knob = inside & (out > 2.5) & (beside > 0.09) & (beside < 0.42) & (seen[:, 0] > -back) & (seen[:, 2] < 0.07)
    if not knob.any():
        return corners, 0
    joined = _neighbours(faces, len(points))
    mean = diags(1 / np.maximum(np.asarray(joined.sum(1)).ravel(), 1)) @ joined
    to = nearest[(slice(None),) + tuple(cells[knob].T)].T
    points[knob] = nose + ((to + 0.5) * CELL + low) * width @ frame
    round_it = knob
    for _ in range(2):
        round_it = ((joined @ round_it.astype(float)) > 0) | round_it
    for _ in range(12):
        points[round_it] = (mean @ points)[round_it]
    return points[place], int(knob.sum())


def _faces_in_head(corners, triangles, head):
    """Each triangle's middle and normal (as long as its area counts), and its place in the head's frame: sideways,
    up, behind the nose."""
    width = head["head_width"]
    middle = corners[triangles].mean(1)
    normal = np.cross(corners[triangles[:, 1]] - corners[triangles[:, 0]],
                      corners[triangles[:, 2]] - corners[triangles[:, 0]])
    off = (middle - head["nose"]) / width
    return middle, normal, off @ head["left"], off[:, 1], -(off @ head["forward"])


def _fold(middle, normal, reach):
    """How folded the skin round each place is: 0 flat, near 1 where its two faces look opposite ways."""
    area = np.linalg.norm(normal, axis=1)
    return np.array([1 - np.linalg.norm(normal[near].sum(0)) / max(area[near].sum(), 1e-15)
                     for near in cKDTree(middle).query_ball_point(middle, reach)])


def _as_film(corners, triangles, width, chosen, rounds):
    """The corners `chosen(points)` names moved to the mean of their neighbours, many times: a film held at its
    edge. Returns (the corners, how many moved)."""
    _, first, place = np.unique(np.round(corners / (1e-6 * width)).astype(np.int64), axis=0, return_index=True,
                                return_inverse=True)
    place = place.ravel()
    points = np.zeros((len(first), 3))
    points[place] = corners
    faces = place[triangles]
    film = chosen(points)
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]], faces[:, [1, 0]], faces[:, [2, 1]],
                            faces[:, [0, 2]]])
    edges = edges[film[edges[:, 0]]]
    many = np.maximum(np.bincount(edges[:, 0], minlength=len(points)), 1)
    for _ in range(rounds):
        mean = np.stack([np.bincount(edges[:, 0], points[edges[:, 1], k], len(points)) for k in range(3)], 1)
        points[film] = (mean / many[:, None])[film]
    return points[place], int(film.sum())


def without_eye_flap(corners, triangles, head):
    """(the corners with a flap of skin between eye and cheek drawn flat, how many moved)."""
    width = head["head_width"]
    middle, normal, sideways, up, behind = _faces_in_head(corners, triangles, head)
    near_eye = np.flatnonzero((behind > 0.08) & (behind < 0.45) & (up > 0.06) & (up < 0.36)
                              & (np.abs(sideways) > 0.1) & (np.abs(sideways) < 0.55))
    if not len(near_eye):
        return corners, 0
    flap = near_eye[_fold(middle[near_eye], normal[near_eye], 0.045 * width) > FLAP_FOLD]
    if not len(flap):
        return corners, 0
    flap_middles = cKDTree(middle[flap])
    return _as_film(corners, triangles, width, lambda points: flap_middles.query(points)[0] < FLAP_REACH * width,
                    FLAP_ROUNDS)


def nostrils_of(corners, triangles, head):
    """The shape's own nostrils, at most one a side of the muzzle: where the skin is folded, farthest out."""
    width = head["head_width"]
    middle, normal, sideways, up, behind = _faces_in_head(corners, triangles, head)
    muzzle = np.flatnonzero((behind > -0.05) & (behind < 0.35) & (up > -0.12) & (up < 0.25)
                            & (np.abs(sideways) > 0.1) & (np.abs(sideways) < 0.4))
    if not len(muzzle):
        return np.zeros((0, 3))
    fold = _fold(middle[muzzle], normal[muzzle], 0.07 * width)
    found = []
    for side in (-1, 1):
        here = np.flatnonzero((side * sideways[muzzle] > 0) & (fold > NOSTRIL_FOLD))
        if len(here):
            outermost = here[np.argsort(-np.abs(sideways[muzzle[here]]))[:max(1, len(here) // 3)]]
            found.append(np.median(middle[muzzle[outermost]], 0))
    return np.array(found, float).reshape(-1, 3)


def without_nostrils(corners, triangles, head, nostrils):
    """(the corners with the shape's nostrils closed, how many moved)."""
    if not len(nostrils):
        return corners, 0
    width = head["head_width"]

    def round_nostrils(points):
        near = np.zeros(len(points), bool)
        for nostril in nostrils:
            off = points - nostril
            outward = head["left"] * np.sign((nostril - head["nose"]) @ head["left"])
            deep = -(off @ outward)
            near |= (np.linalg.norm(off + deep[:, None] * outward, axis=1) < 0.09 * width) & \
                (deep > -0.12 * width) & (deep < 0.3 * width)
        return near

    return _as_film(corners, triangles, width, round_nostrils, NOSTRIL_ROUNDS)


def fixed(corners, triangles, has_whiskers, noun="", facing=None):
    """(the corners put right, the places of the nostrils closed, what was done). An animal of a kind with whiskers
    has its stumps and an eye flap taken away; every other four-legged animal its shape's nostrils closed,
    but for a snout that ends in a disc. `facing`: the head's end (animal_head.measured)."""
    head = animal_head.measured(corners, triangles, facing)
    if not has_whiskers:
        if noun in SNOUT_DISC:
            return corners, np.zeros((0, 3)), {"nostrils_closed": 0, "corners_moved": 0}
        nostrils = nostrils_of(corners, triangles, head)
        corners, moved = without_nostrils(corners, triangles, head, nostrils)
        return corners, nostrils, {"nostrils_closed": len(nostrils), "corners_moved": moved}
    corners, stumps = without_stumps(corners, triangles, head)
    corners, flap = without_eye_flap(corners, triangles, animal_head.measured(corners, triangles, facing))
    return corners, np.zeros((0, 3)), {"stump_corners": stumps, "eye_flap_corners": flap}
