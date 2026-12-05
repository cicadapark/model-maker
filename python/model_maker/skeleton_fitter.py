"""Fit a skeleton to a made four-legged animal by its shape (0.6 plan, step 2, route A: geometric, our own).

The animal stands on y = 0 at its true size with its long axis along x, as model-maker writes it.
* **Facing**: the head end of the long axis holds more surface than the tail end (a head is bulky, a tail thin).
* **Legs**: the ground contacts are split into front and hind (the widest gap along the body), then left and right.
  From each foot the leg is followed upward, slice by slice, as the piece above the one below; where the piece
  widens into the body, the hip (or shoulder) is. The knee is where the leg's centre line strays most from the
  hip-to-foot line.
* **Spine**: three joints at the hind hips, the middle and the shoulders, each at the middle of the body's slice.
* **Neck, head and tail**: the branches of the solid's thinned skeleton (Lee, Kashyap and Chu 1994, in
  scikit-image) that leave the body at its head end and its tail end.

Bones are named as the clips use them (crates/model-maker-clips): `spine_1-3`, `neck`, `head`, `tail_N`, and per leg
`thigh_xy`, `calf_xy`, `foot_xy` (x: f front, b back (hind), as the clips name them; y: l left, r right; left is -z when the head looks along +x).
"""
import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

from .animal_checks import samples
from .skeleton_fit import STRAIGHT_SHARE, belly_height, leg_bend

SAMPLES = 80000
GROUND_SHARE = 0.03         # the ground band, a share of the height
LINK_SHARE = 0.015          # slice points nearer than this share of the size are one piece
STEP_SHARE = 0.02           # leg slices this share of the height apart
WIDEN = 2.2                 # a leg's piece this many times its usual width has joined the body
VOXELS = 96                 # cells along the longest side for the thinned skeleton
TAIL_BONES = (2, 6)         # a tail gets this many bones at least and at most, by its length
LEGS = ("fl", "fr", "bl", "br")
KNEE_SHARE_ALIKE = 0.08    # left and right knees this far apart (a share of the way up) are made alike
KNEE_UP = 0.45            # a straight leg's knee this share of the way up from the foot
FOOT_ZONE = 0.12            # skeleton cells below this share of the height belong to the feet
PROPORTIONS = {  # (share from hind feet to front feet, share of the top height there); typed bank animals, 3 Dec 2026
    "spine_1": (0.120, 0.781), "spine_2": (0.596, 0.760), "spine_3": (1.049, 0.724),
    "thigh_b": (0.121, 0.736), "calf_b": (-0.051, 0.340), "thigh_f": (1.033, 0.579), "calf_f": (1.007, 0.203),
    "neck": (1.227, 0.744), "head": (1.449, 0.833), "tail_1": (-0.198, 1.138), "tail_2": (-0.268, 0.919)}
HIP_RISE = 0.7             # the hip this share of the way up from where the leg joins the body to the spine


class FitRefused(ValueError):
    """The shape is not one this fitter can rig (said in plain words)."""


def _pieces(flat, link):
    pairs = cKDTree(flat).query_pairs(link, output_type="ndarray")
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(flat), len(flat)))
    return connected_components(graph, directed=False)[1]


def _facing(points, height, size, grid, cell, low):
    """+1 when the head is at the +x end, -1 at the -x end: the end with more of the animal's VOLUME beyond its feet
    (a head and neck stretch out ahead of the front feet; behind the hind feet are the rump and a thin tail). Not
    the surface: a rump is blunt and a muzzle thin (review-1), and a cat's long tail has much surface, little
    volume."""
    ground = points[points[:, 1] <= GROUND_SHARE * height]
    if len(ground) < 40:
        raise FitRefused("it does not stand on the ground")
    along = np.sort(ground[:, 0])
    gaps = np.diff(along)
    if gaps.max() < 0.08 * size:
        raise FitRefused("its front and hind feet cannot be told apart")
    cut = along[int(gaps.argmax())] + gaps.max() / 2
    low_feet, high_feet = ground[ground[:, 0] < cut][:, 0].mean(), ground[ground[:, 0] > cut][:, 0].mean()
    x = (np.argwhere(grid)[:, 0] - 1 + 0.5) * cell + low[0]
    return 1.0 if (x > high_feet).sum() > (x < low_feet).sum() else -1.0


def _feet(points, height, size, forward):
    """The four feet (x, z) on the ground: front left, front right, hind left, hind right."""
    ground = points[points[:, 1] <= GROUND_SHARE * height]
    if len(ground) < 40:
        raise FitRefused("it does not stand on the ground")
    along = np.sort(ground[:, 0])
    gaps = np.diff(along)
    cut = along[int(gaps.argmax())] + gaps.max() / 2
    if gaps.max() < 0.08 * size:
        raise FitRefused("its front and hind feet cannot be told apart")
    feet = {}
    for end, chosen in (("f", ground[:, 0] * forward > cut * forward), ("b", ground[:, 0] * forward < cut * forward)):
        group = ground[chosen]
        middle = np.median(group[:, 2])
        # Right is forward x up: +z when the head looks along +x, so left is -z (and +z when it looks along -x).
        for side, half in (("l", group[:, 2] * forward < middle * forward), ("r", group[:, 2] * forward >= middle * forward)):
            if half.sum() < 5:
                raise FitRefused(f"no {'front' if end == 'f' else 'hind'} {'left' if side == 'l' else 'right'} foot")
            feet[end + side] = group[half][:, [0, 2]].mean(0)
    return feet


def _leg(points, foot, height, size, belly):
    """The leg's centre line from the foot up to where it joins the body (it widens, or reaches the belly's height):
    [(x, y, z)], lowest first."""
    link = LINK_SHARE * size
    band = STEP_SHARE * height / 2
    centre = np.array([foot[0], foot[1]])
    line, widths = [], []
    for y in np.arange(STEP_SHARE * height, belly, STEP_SHARE * height):
        flat = points[np.abs(points[:, 1] - y) <= band][:, [0, 2]]
        if len(flat) < 8:
            break
        labels = _pieces(flat, link)
        own = labels == labels[int(np.linalg.norm(flat - centre, axis=1).argmin())]
        piece = flat[own]
        width = float(np.ptp(piece, axis=0).max())
        if len(widths) >= 3 and width > WIDEN * np.median(widths):
            break
        widths.append(width)
        centre = piece.mean(0)
        line.append((centre[0], y, centre[1]))
    if len(line) < 4:
        raise FitRefused("a leg could not be followed up to the body")
    return np.array(line)


def _knee(hip, foot, points, size, belly):
    """The knee (or hock): where the leg's own centre line bends most below the body, as the fit measure defines it;
    on a straight leg, 45 % of the way up from the foot."""
    bend, stray = leg_bend(hip, foot, points, size, belly)
    if bend is None or stray < STRAIGHT_SHARE:
        return foot + KNEE_UP * (hip - foot)
    return bend


def _knees_alike(pair, knee, foot, lines, belly):
    """A left and a right leg are built alike: when their knees sit at different shares of the way up, both take the
    share of the clearer bend (the one further from the foot-to-belly line) on their own centre lines."""
    share = {leg: (knee[leg][1] - foot[leg][1]) / max(belly - foot[leg][1], 1e-9) for leg in pair}
    if abs(share[pair[0]] - share[pair[1]]) <= KNEE_SHARE_ALIKE:
        return
    def stray(leg):
        line = lines[leg]
        axis = (line[-1] - line[0]) / max(np.linalg.norm(line[-1] - line[0]), 1e-9)
        off = knee[leg] - line[0] - ((knee[leg] - line[0]) @ axis) * axis
        return float(np.linalg.norm(off))
    clearer = max(pair, key=stray)
    for leg in pair:
        if leg != clearer:
            y = foot[leg][1] + share[clearer] * (belly - foot[leg][1])
            line = lines[leg]
            knee[leg] = np.array([np.interp(y, line[:, 1], line[:, k]) for k in range(3)])


def _body_middle(points, x, above, size):
    """The middle (y, z) of the body's slice across x, from points above `above`."""
    flat = points[(np.abs(points[:, 0] - x) <= LINK_SHARE * size) & (points[:, 1] > above)]
    if len(flat) < 8:
        return None
    labels = _pieces(flat[:, 1:], LINK_SHARE * size)
    biggest = np.bincount(labels).argmax()
    piece = flat[labels == biggest]
    return np.array([x, (piece[:, 1].min() + piece[:, 1].max()) / 2, (piece[:, 2].min() + piece[:, 2].max()) / 2])


def _solid(corners, triangles, low, high):
    """The animal as a grid of filled cells, and the cell size."""
    cell = float((high - low).max()) / VOXELS
    shape = np.ceil((high - low) / cell).astype(int) + 3
    grid = np.zeros(shape, bool)
    surface = samples(corners, triangles, count=SAMPLES * 4)
    index = np.floor((surface - low) / cell).astype(int) + 1
    grid[tuple(index.T)] = True
    grid = ndimage.binary_closing(grid, iterations=1)
    return ndimage.binary_fill_holes(grid), cell


def _branch_from(skeleton_cells, start, away, cell):
    """The thinned skeleton's path from the cell nearest `start` outward, as far along `away` as it goes."""
    tree = cKDTree(skeleton_cells)
    pairs = tree.query_pairs(1.75 * cell, output_type="ndarray")  # neighbouring cells, corners included
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(skeleton_cells),) * 2)
    graph = (graph + graph.T).tocsr()
    first = int(tree.query(start)[1])
    order, parents = breadth_first_order(graph, first, directed=False)
    reach = (skeleton_cells[order] - start) @ away
    end = int(order[int(reach.argmax())])
    path = [end]
    while path[-1] != first and parents[path[-1]] >= 0:
        path.append(int(parents[path[-1]]))
    return skeleton_cells[path[::-1]]


def fit_skeleton(corners, triangles, proportions=None):
    """The fitted skeleton: [(name, parent index or None, joint position)], parents first. `proportions`: the
    joints' proportions to use (default PROPORTIONS; a leave-one-out check passes ones measured without the animal)."""
    proportions = PROPORTIONS if proportions is None else proportions
    corners = np.asarray(corners, float)
    low, high = corners.min(0), corners.max(0)
    size = float((high - low).max())
    height = float(high[1] - low[1])
    points = samples(corners, triangles, count=SAMPLES)
    grid, cell = _solid(corners, triangles, low, high)
    forward = _facing(points, height, size, grid, cell, low)
    feet = _feet(points, height, size, forward)
    belly = belly_height(points, size)
    if belly is None:
        raise FitRefused("its body does not stand clear of the ground")
    lines = {leg: _leg(points, feet[leg], height, size, belly) for leg in LEGS}
    tops = {leg: lines[leg][-1] for leg in LEGS}

    # Route A try 2 (plan 0.6-plan/route-a2-plan.md, F-319): the joints the surface cannot show (spine, hips,
    # shoulders) and the knees' heights from body proportions; x as a share from the hind feet (0) to the front
    # feet (1), y as a share of the body's top height at that x. Means over five hand-typed bank animals.
    hind_x = (lines["bl"][0][0] + lines["br"][0][0]) / 2
    front_x = (lines["fl"][0][0] + lines["fr"][0][0]) / 2

    def top_at(x):
        # Only over the trunk, between the feet: behind the rump the top is the tail's (review-2), so a hock or tail
        # placed there takes its height share of the top at the hind feet.
        x = float(np.clip(x, min(hind_x, front_x), max(hind_x, front_x)))
        column = points[np.abs(points[:, 0] - x) <= LINK_SHARE * size]
        return float(column[:, 1].max()) if len(column) else height

    def placed(prior):
        x = hind_x + prior[0] * (front_x - hind_x)
        return x, prior[1] * top_at(x)

    spine = []
    for name in ("spine_1", "spine_2", "spine_3"):
        x, y = placed(proportions[name])
        middle = _body_middle(points, x, belly, size)
        if middle is None:
            raise FitRefused("its body could not be found between the legs")
        spine.append(np.array([x, y, middle[2]]))
    hips = {}
    for leg in LEGS:
        x, y = placed(proportions["thigh_" + leg[0]])
        hips[leg] = np.array([x, y, lines[leg][0][2]])

    thin = np.argwhere(skeletonize(grid)).astype(float)
    cells = (thin - 1 + 0.5) * cell + low

    bones = [("spine_1", None, spine[0]), ("spine_2", 0, spine[1]), ("spine_3", 1, spine[2])]
    # Neck, head and tail (route A try 2): each joint's place by proportions, moved onto the solid's thinned
    # skeleton (its medial line) at the nearest cell on the right side of the body, above the feet.
    shoulder_x, hip_x = spine[2][0], spine[0][0]
    above_feet = cells[:, 1] > FOOT_ZONE * height
    ahead_cells = cells[above_feet & ((cells[:, 0] - shoulder_x) * forward > 0)]
    behind_cells = cells[above_feet & ((cells[:, 0] - hind_x) * forward < 0)]  # behind the hind feet: not the rump

    def on_skeleton(name, candidates):
        x, y = placed(proportions[name])
        if len(candidates) == 0:
            return None
        prior = np.array([x, y, spine[0][2]])
        return candidates[int(np.linalg.norm(candidates - prior, axis=1).argmin())]

    neck, head = on_skeleton("neck", ahead_cells), on_skeleton("head", ahead_cells)
    if neck is None or head is None:
        raise FitRefused("no head beyond the shoulders")
    bones += [("neck", 2, neck), ("head", 3, head)]
    parent = 0
    for name in ("tail_1", "tail_2"):
        joint = on_skeleton(name, behind_cells)
        if joint is not None:
            bones.append((name, parent, joint))
            parent = len(bones) - 1
    foot = {leg: lines[leg][0] for leg in LEGS}  # the leg's own middle just above the ground
    knee = {}
    for leg in LEGS:
        _, y = placed(proportions["calf_" + leg[0]])
        line = lines[leg]
        knee[leg] = np.array([np.interp(y, line[:, 1], line[:, k]) for k in range(3)])  # on the leg's own middle
    for leg in LEGS:
        top = 2 if leg.startswith("f") else 0
        at = len(bones)
        bones += [(f"thigh_{leg}", top, hips[leg]), (f"calf_{leg}", at, knee[leg]), (f"foot_{leg}", at + 1, foot[leg])]
    return [(name, parent, np.asarray(head, float)) for name, parent, head in bones]
