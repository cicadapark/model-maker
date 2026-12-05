"""How well a skeleton fits an animal, in % (0.6 plan, step 1: the measuring stick before any joint fitting).

Every bone is the line from its parent's joint to its own; points sampled along it are judged:
* **Inside**: the share of the points inside the surface (the generalised winding number, so a mesh of several
  overlapping closed pieces is judged right too).
* **Centred**: in the slice of the surface across the bone at each point, how near the point is to the slice's
  middle (1 at the middle, 0 at the surface or beyond); a leg bone only where it is out of the body, below the belly.
* **Feet on the ground**: a `foot_*` joint within a small share of the height above the lowest point.
* **Left and right alike**: each pair of legs has the same make-up (upper and lower lengths, knee and hip heights),
  whatever the stride.
* **Knee at the bend**: each leg's middle joint lies where the leg's own centre line bends most (when it bends).

The fit is the mean of the parts that apply, each 0-1, as a share in %. Limits are shares of the animal's own size,
never metres. Bone names as the clips use them: `spine_N`, `neck`, `head`, `tail_N`, and per leg `thigh_xy`,
`calf_xy`, `foot_xy` with x f/b (front, back: the clips' names) and y l/r.
"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .animal_checks import samples

POINTS_PER_BONE = 12
# A slice across a bone: surface points within this share of the size of the point along the bone.
SLICE_SHARE = 0.02
# Directions round a bone in which its slice's nearest wall is found (even).
DIRECTIONS = 16
# A leg's slice: points nearer each other than this share of the size are one piece.
LINK_SHARE = 0.015
# Feet: a foot joint up to FOOT_LOW_SHARE of the height above the ground scores 1, falling to 0 at FOOT_HIGH_SHARE.
FOOT_LOW_SHARE = 0.05
FOOT_HIGH_SHARE = 0.15
# Left and right legs alike: a difference of this share of the leg's length (in a length or a joint's height) scores 0.
ALIKE_SHARE = 0.15
LEG_BONES = ("thigh", "calf", "foot")
# The knee: this share of the leg's length from the bend scores 0; a leg whose centre line strays less than
# STRAIGHT_SHARE of its length from the hip-to-foot line has no bend to find (scores 1).
BEND_SHARE = 0.15
STRAIGHT_SHARE = 0.03
LEG_HEIGHTS = 24
# The column over the body's middle in which the belly is found, a share of the size.
BELLY_COLUMN_SHARE = 0.05
# A leg's slice this many times its usual width has joined the body.
LEG_WIDEN = 2.2
# A knee or hock lies at least this share of the way from the foot up to the belly.
KNEE_LOWEST_SHARE = 0.2


def winding_numbers(points, corners, triangles):
    """The generalised winding number of each point (about 1 inside a closed surface, 0 outside; Jacobson et al.
    2013, by the solid angle of each triangle, Van Oosterom and Strackee 1983)."""
    a, b, c = (corners[triangles[:, k]][None, :, :] - points[:, None, :] for k in range(3))
    la, lb, lc = (np.linalg.norm(v, axis=2) for v in (a, b, c))
    det = np.einsum("pti,pti->pt", a, np.cross(b, c))
    div = (la * lb * lc + np.einsum("pti,pti->pt", a, b) * lc + np.einsum("pti,pti->pt", b, c) * la
           + np.einsum("pti,pti->pt", c, a) * lb)
    return np.arctan2(det, div).sum(1) / (2 * np.pi)


def inside(points, corners, triangles, chunk=64):
    found = [winding_numbers(points[i:i + chunk], corners, triangles) > 0.5 for i in range(0, len(points), chunk)]
    return np.concatenate(found) if found else np.zeros(0, bool)


def _segments(bones):
    """(parent index, own index, parent joint, own joint) for every bone with a parent: the line of the parent's bone."""
    heads = [np.asarray(head, float) for _, _, head in bones]
    return [(parent, index, heads[parent], heads[index]) for index, (_, parent, _) in enumerate(bones)
            if parent is not None]


def centring(point, direction, surface, size):
    """How centred `point` is in the slice of `surface` across `direction`: in each of DIRECTIONS directions round
    the bone the nearest wall, and per opposite pair the nearer over the farther (1 in the middle, near 0 at a wall).
    A neighbouring limb or the body beside the slice does not pull it, as a slice's mean would."""
    across = surface - point
    flat = across[np.abs(across @ direction) <= SLICE_SHARE * size]
    if len(flat) < 8:
        return 0.0
    flat = flat - np.outer(flat @ direction, direction)
    first = np.cross(direction, [0.0, 1.0, 0.0] if abs(direction[1]) < 0.9 else [1.0, 0.0, 0.0])
    first /= np.linalg.norm(first)
    second = np.cross(direction, first)
    angle = np.arctan2(flat @ second, flat @ first)
    distance = np.linalg.norm(flat, axis=1)
    bins = ((angle + np.pi) / (2 * np.pi) * DIRECTIONS).astype(int) % DIRECTIONS
    nearest = np.full(DIRECTIONS, np.inf)
    np.minimum.at(nearest, bins, distance)
    half = DIRECTIONS // 2
    ratios = [min(nearest[k], nearest[k + half]) / max(nearest[k], nearest[k + half])
              for k in range(half) if np.isfinite(nearest[k]) and np.isfinite(nearest[k + half])]
    return float(np.mean(ratios)) if ratios else 0.0


def _own_piece(flat, link):
    """The points of a slice in the same piece as the one nearest the line (points nearer than `link` join): a
    leg's own ring, not its neighbour's."""
    pairs = cKDTree(flat).query_pairs(link, output_type="ndarray")
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(flat), len(flat)))
    labels = connected_components(graph, directed=False)[1]
    return labels == labels[int(np.linalg.norm(flat, axis=1).argmin())]


def belly_height(surface, size):
    """The height of the body's underside: the lowest surface over the middle of the body, between the legs (None
    when nothing stands clear of the ground)."""
    middle = np.median(surface[:, [0, 2]], axis=0)
    column = np.linalg.norm(surface[:, [0, 2]] - middle, axis=1) <= BELLY_COLUMN_SHARE * size
    above = surface[column & (surface[:, 1] > 0.15 * surface[:, 1].max())]
    return float(above[:, 1].min()) if len(above) else None


def leg_bend(hip, foot, surface, size, belly):
    """Where the leg's centre line, below the belly, strays most from the hip-to-foot line, and by what share of
    the leg's length. The centre line is followed up from the foot, each slice's piece the one nearest the last."""
    length = np.linalg.norm(foot - hip)
    top = min(belly, hip[1]) if belly is not None else hip[1]
    if top - foot[1] < 4 * SLICE_SHARE * size:
        return None, 0.0
    centre = foot.copy()
    centres, widths = [], []
    for y in np.linspace(foot[1] + SLICE_SHARE * size, top - SLICE_SHARE * size, LEG_HEIGHTS):
        near = surface[np.abs(surface[:, 1] - y) <= SLICE_SHARE * size / 2]
        if len(near) < 8:
            continue
        flat = near[:, [0, 2]] - centre[[0, 2]]
        piece = near[_own_piece(flat, LINK_SHARE * size)]
        width = float(np.ptp(piece[:, [0, 2]], axis=0).max())
        if len(widths) >= 3 and width > LEG_WIDEN * np.median(widths):
            break  # the piece has joined the body
        widths.append(width)
        centre = piece.mean(0)
        centres.append(centre)
    if len(centres) < 3:
        return None, 0.0
    centres = np.asarray(centres)
    line = (foot - hip) / max(length, 1e-9)
    off = centres - hip - np.outer((centres - hip) @ line, line)
    stray = np.linalg.norm(off, axis=1)
    # Not the fetlock's or pastern's turn near the hoof: the knee (or hock) is higher up the leg.
    stray[centres[:, 1] < foot[1] + KNEE_LOWEST_SHARE * (top - foot[1])] = 0.0
    return centres[int(stray.argmax())], float(stray.max() / max(length, 1e-9))


def fit(corners, triangles, bones):
    """The fit of `bones` ([(name, parent index or None, joint position)], parents first) to the surface: the parts
    per bone and per check, and the whole as a share in %."""
    corners = np.asarray(corners, float)
    triangles = np.asarray(triangles)
    surface = samples(corners, triangles, count=60000)
    size = float(np.ptp(corners, axis=0).max())
    low = float(corners[:, 1].min())
    height = max(float(corners[:, 1].max()) - low, 1e-12)
    names = [name for name, _, _ in bones]
    joint = {name: np.asarray(head, float) for name, _, head in bones}
    parts, lines = {}, {}
    belly = belly_height(surface, size)

    for parent, index, start, end in _segments(bones):
        direction = end - start
        length = np.linalg.norm(direction)
        if length < 1e-9:
            continue
        direction /= length
        along = start + np.outer(np.linspace(0.05, 0.95, POINTS_PER_BONE), end - start)
        name = names[parent]
        within = float(inside(along, corners, triangles).mean())
        # A leg bone is judged centred only where it is out of the body: above the belly a hip lies beside the
        # body's middle by nature.
        judged = along[along[:, 1] < belly] if name.split("_")[0] in LEG_BONES and belly is not None else along
        if names[index].startswith("thigh_"):
            judged = along[:0]  # the spine-to-hip link runs from the body's middle to its side by nature
        middle = float(np.mean([centring(p, direction, surface, size) for p in judged])) if len(judged) else None
        lines.setdefault(name, []).append((length, within, middle))
    # A bone with several children (the hips' spine bone) is judged on its lines weighted by their length.
    for name, measured in lines.items():
        lengths = np.array([m[0] for m in measured])
        parts.setdefault(name, {})["inside"] = float(np.average([m[1] for m in measured], weights=lengths))
        judged = [(m[0], m[2]) for m in measured if m[2] is not None]
        if judged:
            parts[name]["centred"] = float(np.average([m[1] for m in judged], weights=[m[0] for m in judged]))

    for name in names:
        if name.startswith("foot_"):
            above = (joint[name][1] - low) / height
            score = 1.0 - (above - FOOT_LOW_SHARE) / (FOOT_HIGH_SHARE - FOOT_LOW_SHARE)
            parts.setdefault(name, {})["on_ground"] = float(np.clip(score, 0.0, 1.0))

    # Left and right alike: each pair of legs has the same make-up (upper and lower lengths, knee and hip heights).
    # Not their places: an animal standing mid-stride has one foot ahead of the other.
    for end_ in ("f", "b"):
        sides = []
        for side in ("l", "r"):
            hip, knee, foot = (joint.get(f"{part}_{end_}{side}") for part in ("thigh", "calf", "foot"))
            if hip is None or knee is None or foot is None:
                break
            sides.append((np.linalg.norm(knee - hip), np.linalg.norm(foot - knee), knee[1], hip[1]))
        if len(sides) != 2:
            continue
        leg_length = max(sum(sides[0][:2]) / 2 + sum(sides[1][:2]) / 2, 1e-9)
        miss = max(abs(a - b) for a, b in zip(*sides)) / leg_length
        score = float(np.clip(1.0 - miss / ALIKE_SHARE, 0.0, 1.0))
        for side in ("l", "r"):
            parts.setdefault(f"calf_{end_}{side}", {})["alike"] = score

    for leg in ("fl", "fr", "bl", "br"):
        hip, knee, foot = (joint.get(f"{part}_{leg}") for part in ("thigh", "calf", "foot"))
        if hip is None or knee is None or foot is None:
            continue
        bend, stray = leg_bend(hip, foot, surface, size, belly)
        if bend is None or stray < STRAIGHT_SHARE:
            score = 1.0
        else:
            score = float(np.clip(1.0 - np.linalg.norm(knee - bend) / (BEND_SHARE * np.linalg.norm(foot - hip)),
                                  0.0, 1.0))
        parts.setdefault(f"calf_{leg}", {})["at_bend"] = score

    scores = [value for checks in parts.values() for value in checks.values()]
    whole = 100.0 * float(np.mean(scores)) if scores else 0.0
    return {"fit_percent": round(whole, 1),
            "parts": {name: {k: round(v, 3) for k, v in checks.items()} for name, checks in parts.items()}}
