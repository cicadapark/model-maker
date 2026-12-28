"""Whiskers for the animals that have them (N57): thin tapered tubes on the muzzle's whisker pads, added by our own
code after the checks, as one part "whiskers" in one plain colour (glb.py `parts`).

The picture's whiskers are one or two pixels wide: the cut-out and the shape model lose them, so a made cat had none.
They are placed from anatomy, not from the picture:
* **The kinds table** (`KINDS`): how many a side, in how many rows, the longest against the head's width, the colour.
  Cats: about 12 a side in 4 rows, most white; fox whiskers are black, 100-110 mm.
  The other numbers are estimates, tried on 20 made animals. Every other kind gets none.
* **The landmarks**, from the mesh and the fitted skeleton (its `spine_1`, `neck` and `head` joints): the head is the
  piece of surface round the head joint; the nose tip its foremost point; the mouth the notch of the middle profile
  below the nose; each whisker pad where a ray from inside the snout to that side leaves the skin.
* **The strands**: a 6-sided tube from a root a little under the skin, out along the skin's normal, then back and
  out to the side, drooping a little, narrowing to its tip.
* **The trim**: a strand that would run inside the body (a point past its root more than `MOST_INSIDE_M` under the
  surface) is turned outward, then shortened, until it is clear. A strand that cannot be cleared is left out with its
  mirror on the other side, so both sides have the same count.

Nothing of the body changes: the part is its own mesh.
"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .skeleton_fit import inside

NAME = "whiskers"
WHITE = (0.93, 0.91, 0.86)
BLACK = (0.08, 0.07, 0.06)
# Per kind (the prompt's animal noun): whiskers a side, rows, the longest as a share of the head's width, colour.
KINDS = {
    "cat": (12, 4, 0.85, WHITE),
    "cheetah": (10, 4, 0.65, WHITE),
    "cougar": (12, 4, 0.85, WHITE),
    "jaguar": (12, 4, 0.85, WHITE),
    "fox": (10, 4, 1.00, BLACK),
    "dog": (4, 2, 0.16, BLACK),
}
# The root's radius as a share of the animal's height: about 1.4 pixels wide when the animal is 600 pixels high (a
# real whisker, 0.1-0.2 mm, is under a fifth of a pixel there and is not seen). The tip is this share of the root.
RADIUS_SHARE = 0.0012
TIP_SHARE = 0.3
# A dog's are short, few and this thin, as front pictures of dogs show them (grown_whiskers.py's DOG_THIN).
RADIUS_SHARES = {"dog": 0.00042}
SIDES = 6
# A strand's centre line: its root, where it leaves the skin, then this many points along its curve.
CURVE_POINTS = 5
RINGS = 2 + CURVE_POINTS
TRIANGLES_A_STRAND = (RINGS - 1) * SIDES * 2 + 2 * SIDES
# The root lies this far under the skin (along the skin's normal); its depth, measured, is held to
# [LEAST_ROOT_DEPTH_M, MOST_INSIDE_M].
ROOT_DEPTH_M = 0.00075
LEAST_ROOT_DEPTH_M = 0.0005
# No point of a strand past its root lies deeper than this inside the body.
MOST_INSIDE_M = 0.001
# The centre line is checked at points this far apart.
STEP_M = 0.00025
# The trim: tries a strand gets; from TRIM_SHORTEN_FROM on, each try is also this much shorter.
TRIM_TRIES = 8
TRIM_TURN = 0.25
TRIM_SHORTEN_FROM = 3
TRIM_SHORTEN = 0.8
# The pad: this share of the way from the head joint to the nose tip, a little above the mouth.
PAD_SHARE = 0.81
PAD_ABOVE_MOUTH = 0.55
# The head: the surface within this many head lengths (neck joint to head joint) of the head joint, at least this
# share of the animal's height, and ahead of the head joint by more than -HEAD_BEHIND head lengths.
HEAD_REACH = 2.6
HEAD_LEAST_SHARE = 0.09
HEAD_BEHIND = 0.6
# The roots' grid on each pad, as shares of the head's width: rows up and down, columns along the snout (the head's
# width is measured at the head joint, cheeks and all; the pad is about a seventh of it, so the top row stays under
# the eyes).
ROWS_SPAN = 0.12
COLUMNS_SPAN = 0.15
# The rest angles (our estimate): back along the head, the rows fanned from up to down, the columns a little.
BACK_DEG = 20.0
FAN_UP_DEG = 10.0
FAN_DOWN_DEG = 20.0
COLUMN_FAN_DEG = 10.0
# The curve: droop and sweep back at the tip, as shares of the strand's length.
DROOP = 0.12
SWEEP = 0.10
# Triangles bigger than this (the farthest corner from their middle), and than BIG_TRIANGLE_TIMES the usual one, are
# checked against every point; the rest are found by a tree of their middles.
BIG_TRIANGLE_M = 0.003
BIG_TRIANGLE_TIMES = 4


def kind_of(subject):
    """The kinds table's row for a subject, or None: only the animals the table names get whiskers."""
    if getattr(subject, "kind", "") != "animal":
        return None
    return KINDS.get(getattr(subject, "noun", ""))


def most_triangles(subject):
    """The most triangles the whiskers of this subject can add (0 for a kind without them): the triangle budget keeps
    this many for them."""
    row = kind_of(subject)
    return 0 if row is None else 2 * row[0] * TRIANGLES_A_STRAND


class Body:
    """The body's surface, for the questions the whiskers ask of it: where a ray leaves it, how far a point is from it
    and whether it is inside (the generalised winding number, as the skeleton's fit uses)."""

    def __init__(self, corners, triangles):
        self.corners = np.asarray(corners, np.float64)
        self.triangles = np.asarray(triangles, np.int64).reshape(-1, 3)
        self.abc = self.corners[self.triangles]
        middle = self.abc.mean(1)
        reach = np.linalg.norm(self.abc - middle[:, None], axis=2).max(1)
        self.middle, self.reach = middle, reach
        self.limit = max(BIG_TRIANGLE_M, BIG_TRIANGLE_TIMES * float(np.median(reach))) if len(reach) else 0.0
        self.big = np.nonzero(reach > self.limit)[0]
        self.small = np.nonzero(reach <= self.limit)[0]
        self.tree = cKDTree(middle[self.small]) if len(self.small) else None

    def inside(self, points):
        return inside(np.asarray(points, np.float64).reshape(-1, 3), self.corners, self.triangles)

    def distance(self, points, cap):
        """Each point's distance to the surface, exact up to `cap` (cap where it is farther)."""
        points = np.asarray(points, np.float64).reshape(-1, 3)
        found = np.full(len(points), float(cap))
        if self.tree is not None:
            near = self.tree.query_ball_point(points, cap + self.limit)
        else:
            near = [[] for _ in points]
        pairs_p, pairs_t = [], []
        for k, near_k in enumerate(near):
            ids = self.small[np.asarray(near_k, np.int64)]
            pairs_p.append(np.full(len(ids), k))
            pairs_t.append(ids)
        # A big triangle is measured only for the points within `cap` of the sphere round it.
        for start in range(0, len(points) if len(self.big) else 0, 512):
            part = points[start:start + 512]
            gap = np.linalg.norm(part[:, None] - self.middle[self.big][None], axis=2) - self.reach[self.big][None]
            p_big, t_big = np.nonzero(gap <= cap)
            pairs_p.append(p_big + start)
            pairs_t.append(self.big[t_big])
        if pairs_p:
            p_index, t_index = np.concatenate(pairs_p), np.concatenate(pairs_t)
            if len(p_index):
                d = point_triangle_distance(points[p_index], self.abc[t_index])
                np.minimum.at(found, p_index, d)
        return np.minimum(found, cap)

    def ray_exit(self, origin, direction, among=None):
        """Where a ray from inside leaves the surface last (the skin, not an inner fold), and the surface's normal
        there turned along the ray; (None, None) when it meets nothing."""
        abc = self.abc if among is None else self.abc[among]
        t = ray_triangles(origin, direction, abc)
        hit = np.nonzero(np.isfinite(t))[0]
        if not len(hit):
            return None, None
        k = hit[np.argmax(t[hit])]
        a, b, c = abc[k]
        normal = np.cross(b - a, c - a)
        normal /= np.linalg.norm(normal)
        if normal @ direction < 0:
            normal = -normal
        return origin + t[k] * direction, normal


def ray_triangles(origin, direction, abc):
    """The distance along the ray to each triangle (Moller-Trumbore), inf where it misses."""
    a, b, c = abc[:, 0], abc[:, 1], abc[:, 2]
    e1, e2 = b - a, c - a
    p = np.cross(direction, e2)
    det = np.einsum("ij,ij->i", e1, p)
    ok = np.abs(det) > 1e-14
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    s = origin - a
    u = np.einsum("ij,ij->i", s, p) * inv
    q = np.cross(s, e1)
    v = (q @ direction) * inv
    t = np.einsum("ij,ij->i", e2, q) * inv
    hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0)
    return np.where(hit, t, np.inf)


def point_triangle_distance(points, abc):
    """The distance from each point to its triangle (the closest point on a triangle, Ericson 2005, 5.1.5)."""
    a, b, c = abc[:, 0], abc[:, 1], abc[:, 2]
    ab, ac, ap = b - a, c - a, points - a

    def dot(x, y):
        return np.einsum("ij,ij->i", x, y)

    d1, d2 = dot(ab, ap), dot(ac, ap)
    bp = points - b
    d3, d4 = dot(ab, bp), dot(ac, bp)
    cp = points - c
    d5, d6 = dot(ab, cp), dot(ac, cp)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    denominator = va + vb + vc
    safe = np.where(np.abs(denominator) > 1e-30, denominator, 1.0)
    v_in, w_in = vb / safe, vc / safe
    closest = a + ab * v_in[:, None] + ac * w_in[:, None]          # inside the face
    # The edges and corners, the later cases taking over where they hold.
    t_ab = d1 / np.where(d1 - d3 != 0, d1 - d3, 1.0)
    on_ab = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
    closest = np.where(on_ab[:, None], a + ab * t_ab[:, None], closest)
    t_ac = d2 / np.where(d2 - d6 != 0, d2 - d6, 1.0)
    on_ac = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
    closest = np.where(on_ac[:, None], a + ac * t_ac[:, None], closest)
    t_bc = (d4 - d3) / np.where((d4 - d3) + (d5 - d6) != 0, (d4 - d3) + (d5 - d6), 1.0)
    on_bc = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)
    closest = np.where(on_bc[:, None], b + (c - b) * t_bc[:, None], closest)
    closest = np.where(((d1 <= 0) & (d2 <= 0))[:, None], a, closest)
    closest = np.where(((d3 >= 0) & (d4 <= d3))[:, None], b, closest)
    closest = np.where(((d6 >= 0) & (d5 <= d6))[:, None], c, closest)
    degenerate = np.abs(denominator) <= 1e-30
    if degenerate.any():
        corners_d = np.stack([np.linalg.norm(points - x, axis=1) for x in (a, b, c)], 1).min(1)
        found = np.linalg.norm(points - closest, axis=1)
        return np.where(degenerate, corners_d, found)
    return np.linalg.norm(points - closest, axis=1)


def centre_line(path, step=STEP_M):
    """Points along a strand's centre line `step` apart, its root left out (the points past the root)."""
    path = np.asarray(path, np.float64)
    along = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    at = np.arange(step, along[-1] + 0.5 * step, step)
    at = np.clip(at, 0, along[-1])
    return np.stack([np.interp(at, along, path[:, k]) for k in range(3)], 1)


def deepest_inside(body, points):
    """How deep the deepest of the points lies inside the body (0 when none lies deeper than MOST_INSIDE_M; a point
    nearer the surface is not asked), measured as the distance to the surface up to twice MOST_INSIDE_M. Only the
    points farther than MOST_INSIDE_M from the surface count. Each of them shares the answer of the one before it when
    it lies within that point's distance (no surface lies between them), so a strand asks only one or two points
    whether they are inside."""
    points = np.asarray(points, np.float64).reshape(-1, 3)
    if not len(points):
        return 0.0
    cap = 2 * MOST_INSIDE_M
    distance = body.distance(points, cap)
    far = np.nonzero(distance > MOST_INSIDE_M)[0]
    if not len(far):
        return 0.0
    anchors, owner = [], np.empty(len(far), np.int64)
    for j, k in enumerate(far):
        # No surface lies within distance[before] of the far point before: a point nearer than that is on its side.
        if not j or np.linalg.norm(points[k] - points[far[j - 1]]) >= distance[far[j - 1]]:
            anchors.append(k)
        owner[j] = len(anchors) - 1
    deep = body.inside(points[anchors])[owner]
    return float(distance[far][deep].max()) if deep.any() else 0.0


def root_depth(body, root):
    """How deep a root lies under the surface (negative: outside)."""
    depth = float(body.distance(root[None], 0.01)[0])
    return depth if body.inside(root[None])[0] else -depth


def _welded(corners):
    _, inverse = np.unique(np.round(corners, 7), axis=0, return_inverse=True)
    return inverse.ravel()


def landmarks(corners, triangles, joints, body=None):
    """The head's landmarks from the mesh and the fitted skeleton's joints ({name: position}): {"forward", "left",
    "nose", "mouth", "pads": {"left"/"right": (point, normal, origin)}, "head_width", "head_length", "height",
    "head_triangles"}; or {"why": ...} when they cannot be found."""
    corners = np.asarray(corners, np.float64)
    triangles = np.asarray(triangles, np.int64).reshape(-1, 3)
    if not all(name in joints for name in ("spine_1", "neck", "head")):
        return {"why": "the fitted skeleton has no head, neck or spine_1 joint"}
    body = body or Body(corners, triangles)
    head_joint, neck = np.asarray(joints["head"], float), np.asarray(joints["neck"], float)
    fwd = 1.0 if head_joint[0] > np.asarray(joints["spine_1"], float)[0] else -1.0
    forward, left, up = np.array([fwd, 0.0, 0.0]), np.array([0.0, 0.0, -fwd]), np.array([0.0, 1.0, 0.0])
    length = float(np.linalg.norm(head_joint - neck))
    height = float(np.ptp(corners[:, 1]))
    near = np.linalg.norm(corners - head_joint, axis=1) < max(HEAD_REACH * length, HEAD_LEAST_SHARE * height)
    keep = near & ((corners - head_joint) @ forward > -HEAD_BEHIND * length)
    if keep.sum() < 20:
        return {"why": "too little surface round the head joint"}
    # The head: the piece of the kept surface joined to the corner nearest the head joint (corners at one place are
    # one: the texture's seams split them).
    weld = _welded(corners)
    kept_ids = np.unique(weld[keep])
    index = -np.ones(weld.max() + 1, np.int64)
    index[kept_ids] = np.arange(len(kept_ids))
    whole = keep[triangles].all(1)
    edges = index[weld[triangles[whole]]]
    graph = coo_matrix((np.ones(3 * len(edges)), (np.r_[edges[:, 0], edges[:, 1], edges[:, 2]],
                                                  np.r_[edges[:, 1], edges[:, 2], edges[:, 0]])),
                       shape=(len(kept_ids), len(kept_ids)))
    _, label = connected_components(graph, directed=False)
    kept_corners = np.nonzero(keep)[0]
    seed = kept_corners[np.argmin(np.linalg.norm(corners[kept_corners] - head_joint, axis=1))]
    head = keep & (index[weld] >= 0) & (label[np.maximum(index[weld], 0)] == label[index[weld[seed]]])
    head_corners = np.nonzero(head)[0]
    nose = corners[head_corners[np.argmax(corners[head_corners] @ forward)]]
    reach = float(np.linalg.norm(nose - head_joint))
    if reach <= 0:
        return {"why": "the nose tip is at the head joint"}
    axis = (nose - head_joint) / reach
    middle_z = float(nose[2])
    across = head_corners[np.abs((corners[head_corners] - head_joint) @ forward) < 0.35 * reach]
    width = float(np.ptp(corners[across, 2])) if len(across) else 0.0
    if width <= 0:
        return {"why": "the head has no width at its joint"}
    # The mouth: in the middle slice, the deepest notch of the front profile below the nose (the line from the nose to
    # the chin's front); without one, 45 % of the way down to the chin.
    middle = head_corners[np.abs(corners[head_corners, 2] - middle_z) < 0.06 * width]
    below = middle[(corners[middle, 1] < nose[1]) & ((corners[middle] - nose) @ forward > -0.6 * reach)]
    if len(below) < 5:
        return {"why": "no surface below the nose in the head's middle"}
    levels = np.linspace(nose[1], corners[below, 1].min(), 25)
    profile = []
    for top, bottom in zip(levels[:-1], levels[1:]):
        at = below[(corners[below, 1] <= top) & (corners[below, 1] > bottom)]
        if len(at):
            profile.append((0.5 * (top + bottom), float((corners[at] @ forward).max())))
    profile = np.array(profile)
    mouth_y, mouth_ahead = float(nose[1] - 0.45 * (nose[1] - corners[below, 1].min())), float(nose @ forward)
    if len(profile) > 4:
        chin = int(np.argmax(profile[len(profile) // 4:, 1])) + len(profile) // 4
        stretch = profile[:max(chin, 2)]
        if len(stretch) > 2:
            line = stretch[0, 1] + (stretch[:, 0] - stretch[0, 0]) * (profile[chin, 1] - stretch[0, 1]) / (
                profile[chin, 0] - stretch[0, 0] + 1e-12)
            k = int(np.argmax(line - stretch[:, 1]))
            mouth_y, mouth_ahead = float(stretch[k, 0]), float(stretch[k, 1])
    mouth = np.array([mouth_ahead * fwd, mouth_y, middle_z])
    # Each pad: a ray from inside the snout, PAD_SHARE of the way to the nose, a little above the mouth, to the side.
    head_triangles = np.nonzero(head[triangles].all(1))[0]
    pads = {}
    for side, sign in (("left", 1.0), ("right", -1.0)):
        origin = head_joint + axis * PAD_SHARE * reach
        origin = np.array([origin[0], mouth_y + PAD_ABOVE_MOUTH * (nose[1] - mouth_y), middle_z])
        for _ in range(8):
            if body.inside(origin)[0]:
                break
            origin = origin + 0.15 * (np.array([nose[0], origin[1], middle_z]) - origin) - up * 0.03 * reach
        point, normal = body.ray_exit(origin, left * sign, head_triangles)
        if point is None or not body.inside(origin)[0]:
            return {"why": f"no whisker pad found on the {side}"}
        pads[side] = (point, normal, origin)
    return {"forward": forward, "left": left, "nose": nose, "mouth": mouth, "pads": pads, "head_width": width,
            "head_length": reach, "height": height, "head_triangles": head_triangles, "head_joint": head_joint}


def tube(path, root_radius, tip_radius):
    """A tapered tube along a polyline, closed at its root, pointed at its tip: (corners, triangles)."""
    path = np.asarray(path, np.float64)
    count = len(path)
    tangent = np.gradient(path, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    across = np.cross(tangent[0], [0.0, 1.0, 0.0])
    if np.linalg.norm(across) < 1e-6:
        across = np.cross(tangent[0], [1.0, 0.0, 0.0])
    across /= np.linalg.norm(across)
    corners = []
    for i in range(count):
        u = across - (across @ tangent[i]) * tangent[i]
        u /= np.linalg.norm(u)
        v = np.cross(tangent[i], u)
        across = u
        radius = root_radius + (tip_radius - root_radius) * i / (count - 1)
        for k in range(SIDES):
            turn = 2 * np.pi * k / SIDES
            corners.append(path[i] + radius * (np.cos(turn) * u + np.sin(turn) * v))
    triangles = []
    for i in range(count - 1):
        for k in range(SIDES):
            a, b = i * SIDES + k, i * SIDES + (k + 1) % SIDES
            triangles += [(a, b, a + SIDES), (b, b + SIDES, a + SIDES)]
    root_cap = len(corners)
    corners.append(path[0] - tangent[0] * root_radius * 0.5)
    tip = len(corners)
    corners.append(path[-1] + tangent[-1] * tip_radius)
    for k in range(SIDES):
        triangles.append((root_cap, (k + 1) % SIDES, k))
        triangles.append(((count - 1) * SIDES + k, (count - 1) * SIDES + (k + 1) % SIDES, tip))
    return np.array(corners), np.array(triangles, np.int64)


def strand_path(surface, normal, root_radius, direction, length, forward):
    """A strand's centre line: the root under the skin, out along the normal, then the curve."""
    root = surface - normal * ROOT_DEPTH_M
    out = surface + normal * root_radius
    up = np.array([0.0, 1.0, 0.0])
    points = [root, out]
    for q in np.linspace(0, 1, CURVE_POINTS + 1)[1:]:
        points.append(out + direction * length * q - up * DROOP * length * q * q - forward * SWEEP * length * q * q)
    return np.array(points)


def _strand(body, marks, side, sign, row, column, rows, per_row, longest, root_radius):
    """One strand on one side: {"path", "length", "root_depth_m", "tries"}, or None when it
    cannot be rooted or cleared."""
    width, forward, left = marks["head_width"], marks["forward"], marks["left"]
    _, _, pad_origin = marks["pads"][side]
    up_down = (0.5 - row / max(rows - 1, 1)) * ROWS_SPAN * width
    along = ((column + 0.5) / per_row - 0.5) * COLUMNS_SPAN * width
    origin = pad_origin + forward * along + np.array([0.0, up_down, 0.0])
    for _ in range(10):      # a start outside the snout moves toward the pad's own start, which is inside
        if body.inside(origin)[0]:
            break
        origin = origin + 0.25 * (pad_origin - origin)
    surface, normal = body.ray_exit(origin, left * sign, marks["head_triangles"])
    if surface is None:
        return None
    lateral = left * sign
    up = np.radians(FAN_UP_DEG - (FAN_UP_DEG + FAN_DOWN_DEG) * row / max(rows - 1, 1))
    back = np.radians(BACK_DEG + COLUMN_FAN_DEG * (column / max(per_row - 1, 1) - 0.5))
    direction = np.cos(up) * (np.cos(back) * lateral - np.sin(back) * forward) + np.sin(up) * np.array([0, 1.0, 0])
    middle_rows = 1 - abs(row - (rows - 1) / 2) / ((rows - 1) / 2 + 1e-9)
    length = longest * width * min(1.0, 0.6 + 0.2 * middle_rows + 0.2 * (1 - (column + 0.5) / per_row))
    depth = root_depth(body, surface - normal * ROOT_DEPTH_M)
    if not LEAST_ROOT_DEPTH_M <= depth <= MOST_INSIDE_M:
        return None
    for attempt in range(TRIM_TRIES):
        path = strand_path(surface, normal, root_radius, direction, length, forward)
        deepest = deepest_inside(body, centre_line(path))
        if deepest <= MOST_INSIDE_M:
            return {"path": path, "length": length, "root_depth_m": depth, "tries": attempt + 1}
        direction = direction + TRIM_TURN * lateral
        direction /= np.linalg.norm(direction)
        if attempt + 1 >= TRIM_SHORTEN_FROM:
            length *= TRIM_SHORTEN
    return None


def whiskers(subject, corners, triangles, joints, longest=None, radius_share=None):
    """The whiskers of a made animal: {"part": {"name", "corners", "triangles", "colour"} or None, "record": what was
    made or why none}. `joints`: the fitted skeleton's {name: position}. `longest`: the longest whisker as a share of
    the head's width, `radius_share`: the root's radius as a share of the height, when not the tables'. The body is
    only read."""
    row = kind_of(subject)
    if row is None:
        return {"part": None, "record": None}
    count, rows, table_longest, colour = row
    longest = table_longest if longest is None else longest
    radius_share = RADIUS_SHARES.get(subject.noun, RADIUS_SHARE) if radius_share is None else radius_share
    body = Body(corners, triangles)
    marks = landmarks(corners, triangles, joints, body)
    if "why" in marks:
        return {"part": None, "record": {"part": None, "kind": subject.noun, "why": marks["why"]}}
    root_radius = radius_share * marks["height"]
    per = [count // rows + (1 if r < count % rows else 0) for r in range(rows)]
    strands, left_out = [], 0
    for r in range(rows):
        for c in range(per[r]):
            pair = [_strand(body, marks, side, sign, r, c, rows, per[r], longest, root_radius)
                    for side, sign in (("left", 1.0), ("right", -1.0))]
            if any(s is None for s in pair):
                left_out += 1
                continue
            strands += pair
    if not strands:
        return {"part": None, "record": {"part": None, "kind": subject.noun,
                                         "why": "no strand could be rooted and kept clear of the body"}}
    pieces, all_corners, all_triangles = 0, [], []
    for strand in strands:
        tube_corners, tube_triangles = tube(strand["path"], root_radius, root_radius * TIP_SHARE)
        all_triangles.append(tube_triangles + pieces)
        all_corners.append(tube_corners)
        pieces += len(tube_corners)
    part = {"name": NAME, "corners": np.vstack(all_corners), "triangles": np.vstack(all_triangles),
            "colour": colour}
    record = {"part": NAME, "kind": subject.noun, "a_side": len(strands) // 2, "rows": rows,
              "triangles": int(len(part["triangles"])), "colour": [float(x) for x in colour],
              "left_out_a_side": left_out, "root_radius_m": round(root_radius, 6),
              "root_depth_m": [round(min(s["root_depth_m"] for s in strands), 6),
                               round(max(s["root_depth_m"] for s in strands), 6)],
              "most_inside_m": MOST_INSIDE_M,
              "trimmed": sum(s["tries"] > 1 for s in strands),
              "length_m": [round(min(s["length"] for s in strands), 4), round(max(s["length"] for s in strands), 4)],
              "head_width_m": round(marks["head_width"], 4),
              "nose": [round(float(x), 4) for x in marks["nose"]],
              "made_by": "model-maker's own code (tubes on the whisker pads found on the mesh and the fitted "
                         "skeleton), after the checks"}
    return {"part": part, "record": record, "marks": marks, "strands": strands}


def made(subject, corners, triangles, skeleton, wanted=True, why_not="left out: --no-whiskers", seen=None):
    """The finish's step: the whiskers of a made animal of a kind that has them, from its fitted skeleton's record
    (skeleton_report.record_of), or why there are none (`why_not` when they are not wanted). `seen`: what the job kept
    of its front picture's whiskers (grown_whiskers.py), or None. Never raises: a step that breaks is said in the
    record, and the model is still made, without whiskers."""
    def none(why):
        return {"part": None, "record": {"part": None, "kind": subject.noun, "why": why}}

    if not wanted:
        return none(why_not)
    joints = {joint["name"]: joint["position"] for joint in (skeleton or {}).get("joints", [])}
    if not joints:
        return none("no fitted skeleton: " + str((skeleton or {}).get("refused", "none")))
    try:
        if seen is not None:
            from . import grown_whiskers

            return grown_whiskers.grown(subject, corners, triangles, joints, seen)
        return whiskers(subject, corners, triangles, joints)
    except Exception as error:   # an added part: whatever breaks in it, the model it is added to is still made
        return none(f"the whiskers step failed ({type(error).__name__}: {error})")


def picture(corners, triangles, colour_at, made, side=360):
    """The report's picture: the muzzle with its whiskers from the front, the left, the right and above, as one row;
    None when drawing it breaks (a picture never costs the model)."""
    try:
        return _picture(corners, triangles, colour_at, made, side)
    except Exception:   # a report picture: whatever breaks in it, the model is still made
        return None


def _picture(corners, triangles, colour_at, made, side):
    from PIL import Image

    from .render import BACKGROUND, shaded

    marks, part = made["marks"], made["part"]
    corners = np.asarray(corners, np.float64)
    triangles = np.asarray(triangles, np.int64).reshape(-1, 3)
    centre = marks["nose"] - marks["forward"] * 0.45 * marks["head_length"]
    reach = max(float(np.linalg.norm(part["corners"] - centre, axis=1).max()), 0.8 * marks["head_length"])
    kept = np.nonzero((np.linalg.norm(corners[triangles] - centre, axis=2) < reach).all(1))[0]
    used, local = np.unique(triangles[kept], return_inverse=True)
    body_corners, body_triangles = corners[used], local.reshape(-1, 3)
    joined = np.vstack([body_corners, part["corners"]])
    joined_triangles = np.vstack([body_triangles, part["triangles"] + len(body_corners)])
    count = len(body_triangles)
    colour = np.asarray(part["colour"], np.float64)

    def colour_of(owner, bary):
        out = np.tile(colour, (len(owner), 1))
        own = owner < count
        if own.any():
            out[own] = colour_at(kept[owner[own]], bary[own])
        return out

    facing = 90 if marks["forward"][0] > 0 else 270
    views = [(facing, 5.0), ((facing + 90) % 360, 5.0), ((facing + 270) % 360, 5.0), (facing, 89.0)]
    extent = 2.1 * reach
    pictures = [shaded(joined, joined_triangles, turn, side, colour_of, tilt_deg=tilt, extent=extent)
                for turn, tilt in views]
    sheet = Image.new("RGB", (side * len(pictures), side), BACKGROUND)
    for k, shown in enumerate(pictures):
        sheet.paste(shown, (k * side, 0))
    return sheet
