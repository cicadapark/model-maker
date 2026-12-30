"""Fit a skeleton by the typing guide (0.6 plan, step 2, route B try 2: "the fitter follows the guide").

Two typists who follow one page of rules agree on the hidden joints to about 1 % of the animal's length; this module
follows the same page in code. It reads the guide's landmarks from the animal's own side outline (the mesh seen from
the side, head to the left, as in the gridded pictures the typists got) and sets the joints by the guide's fractions:

* **Elbow corner, flank corner**: the upper front and upper rear corner of the open space under the belly.
* **Buttock**: the rearmost point of the rump with the tail left out (the rump is broad across, a tail is not).
* **Withers kink**: where the outline's top turns up into the neck; with no kink, the highest point over the forelegs.
* **Breast point**: on the chest's front edge, a set share of the way up from the elbow corner to the withers (the
  outline shows no corner there on most animals), lower where the head hangs before the chest.
* **Throat and nape**: the corner of the lower outline where the jaw meets the neck, and the upper outline a set
  share of the head's length behind the head's top (the ears' base is not in an outline); the head joint lies a
  third of the way from the nape to the throat.
* **Legs**: each leg's own outline, slice by slice: the foot where the outline first narrows above the hoof or paw,
  the hock at the rear edge's corner, the front knee where a hoofed leg has thickened again above the cannon or
  where a pawed leg's rear edge bumps above the paw.

The set shares and thresholds were chosen on the 34 guide-typed bank animals (mm-reviews fit-dev/routeb-views).
A landmark that cannot be read leaves its joints where the proportions put them (`skeleton_fitter.fit_skeleton`, with
the feet raised to their typed height share), and is named in the list of failed landmarks. Depth (z), the tail and
the bone order come from that fit as well: a side outline has no depth.

The typed joints this was made to match are anchored on the ground-read feet (the middle of each foot's ground
contact), while the guide's foot is the middle of the leg above the hoof or paw; a paw reaches forward of its leg.
`fit_by_guide` gives the joints in the animal's own frame and, beside them, the shift between the two (`anchor`).
"""
from typing import NamedTuple

import numpy as np
from scipy import ndimage

from .animal_checks import samples
from .skeleton_fitter import GROUND_SHARE, LEGS, PROPORTIONS, fit_skeleton

OUTLINE_SAMPLES = 600000    # surface points behind the outline: no cell of the picture is left empty by chance
CELLS = 320                 # cells along the animal's longest side
PAD = 3                     # empty cells kept round the outline
LEAP_SHARE = 0.03           # the chest's front edge leaping forward by this share of the length is the head's
BREAST_UP = 0.4             # the breast point this share of the way up from the elbow corner to the withers
RUMP_BROAD = 0.6            # the rump ends where it is narrower across than this share of the trunk's breadth
KINK_SHARE = 0.01           # a withers kink lies at least this share of the length below the back-to-head line
LEG_WIDTH_MOST = 0.25       # a foreleg wider than this share of the length at the elbow is not a leg alone
HOCK_ABOVE = 0.2            # the hock lies above this share of the way from the foot to the flank corner's height
CORNER_SHARE = 0.005        # a corner or bump of an edge stands out by this share of the length at least
CANNON_UP = 0.12            # a hoofed leg is thinnest above this share of the way from the foot to the elbow corner
CANNON_THIN = 0.72          # ... and there this share of its greatest width below, or less
KNEE_THICK = 1.33           # the knee is where the leg is this many times as wide as at its thinnest
WRIST_UP = 0.35             # a pawed leg's wrist lies below this share of the way from the foot to the elbow corner
NAPE_BEHIND = 0.45          # the nape lies this share of the head's length (nose to top) behind the head's top
FOOT_LEAST = 0.03           # the foot joint lies above this share of the length
FOOT_MOST = 0.075           # the foot joint lies below this share of the length
NARROWS = 0.85              # the outline "narrows" where its width falls to this share within two slices
STILL_NARROWS = 0.95        # and goes on narrowing while each slice is this share of the one below
LEG_REACH = 0.03            # a leg's next slice lies within this share of the length of the one below
LEG_STEP = 0.01             # leg slices this share of the height apart
# The fallback proportions, as `skeleton_fitter.PROPORTIONS` but from the 34 guide-typed bank animals (typing guide
# and addendum v2, 4 Dec 2026), feet-anchored: (share from hind feet to front feet, share of the top height there).
GUIDE_PROPORTIONS = dict(
    PROPORTIONS, spine_1=(0.004, 0.875), spine_2=(0.511, 0.885), spine_3=(1.019, 0.810), neck=(1.189, 0.774),
    thigh_b=(0.004, 0.814), thigh_f=(1.201, 0.604), calf_b=(-0.034, 0.301), calf_f=(0.994, 0.190),
    head=(1.416, 0.927), foot_b=(-0.004, 0.091), foot_f=(1.004, 0.089))


class _Side:
    """The side outline as filled cells: mask[column, row], head to the left, row 0 standing on the ground."""

    def __init__(self, flat, size):
        self.cell = size / CELLS
        self.left = float(flat[:, 0].min()) - PAD * self.cell
        columns = int(np.ceil((flat[:, 0].max() - self.left) / self.cell)) + PAD
        rows = int(np.ceil(flat[:, 1].max() / self.cell)) + PAD
        mask = np.zeros((columns, rows + PAD), bool)
        across = np.floor((flat[:, 0] - self.left) / self.cell).astype(int)
        up = np.clip(np.floor(flat[:, 1] / self.cell).astype(int), 0, None) + PAD
        mask[across, up] = True
        self.mask = ndimage.binary_closing(mask, structure=np.ones((3, 3), bool))[:, PAD:]
        filled = self.mask.any(axis=1)
        self.tops = np.where(filled, self.mask.shape[1] - 1 - self.mask[:, ::-1].argmax(axis=1), -1)
        self.undersides = np.where(filled, self.mask.argmax(axis=1), -1)

    def x(self, column):
        return self.left + (column + 0.5) * self.cell

    def y(self, row):
        return (row + 0.5) * self.cell

    def column(self, x):
        return int(np.clip(np.floor((x - self.left) / self.cell), 0, self.mask.shape[0] - 1))

    def back(self, x):
        """The back line's height over x: the outline's upper edge there."""
        return (self.tops[self.column(x)] + 1) * self.cell

    def run_start(self, column, row):
        """The first column of the filled run that holds (column, row), going toward the head."""
        while column > 0 and self.mask[column - 1, row]:
            column -= 1
        return column


def _under_belly(side, front_x, hind_x):
    """The open space under the belly, between the forelegs and the hind legs: its cells [(column, row)], or None."""
    # A foot may float a cell or two over the ground: the ground band is taken as closed, so the space is shut in.
    band = int(np.ceil(GROUND_SHARE * side.mask.shape[1]))
    open_cells = ~side.mask
    open_cells[:, :band] = False
    labels, _ = ndimage.label(open_cells)
    first, last = sorted((side.column(front_x), side.column(hind_x)))
    outside = labels[0, -1]
    on_ground = [label for label in np.unique(labels[first:last + 1, band]) if label not in (0, outside)]
    if not on_ground:
        return None
    largest = max(on_ground, key=lambda label: int((labels == label).sum()))
    return np.argwhere(labels == largest)


def _far_from_line(points, start, end):
    """Each point's distance from the line start-end, positive on the line's right side going from start to end."""
    along = np.asarray(end, float) - np.asarray(start, float)
    off = np.asarray(points, float) - np.asarray(start, float)
    return (off[:, 0] * along[1] - off[:, 1] * along[0]) / max(np.linalg.norm(along), 1e-9)


def _landmarks(side, points, front_x, hind_x):
    """The guide's landmarks on the outline, each (x, y) in the outline's frame; what cannot be read is left out."""
    found = {}
    space = _under_belly(side, front_x, hind_x)
    if space is None or len(space) < 30:
        return found
    elbow = space[int((space[:, 1] - space[:, 0]).argmax())]
    flank = space[int((space[:, 1] + space[:, 0]).argmax())]
    if flank[0] - elbow[0] < 0.05 * CELLS:
        return found
    found["elbow"] = (side.left + elbow[0] * side.cell, (elbow[1] + 1) * side.cell)
    found["flank"] = (side.left + (flank[0] + 1) * side.cell, (flank[1] + 1) * side.cell)
    between = np.arange(elbow[0], flank[0] + 1)
    found["_belly"] = {int(c): float(side.undersides[c] * side.cell) for c in between
                       if side.undersides[c] > 0}

    # The foreleg at the elbow corner's height: from the corner toward the head until the chest's front edge.
    elbow_row = min(elbow[1] + 1, side.mask.shape[1] - 1)
    leg_front = side.run_start(elbow[0] - 1, elbow_row) if side.mask[elbow[0] - 1, elbow_row] else None
    if leg_front is not None and 2 <= elbow[0] - leg_front <= LEG_WIDTH_MOST * CELLS:
        found["foreleg"] = (side.left + (leg_front + elbow[0]) / 2 * side.cell, found["elbow"][1])

    # The buttock: the rearmost place where the rump, at or above the flank corner, is still broad across. A tail
    # lying on the rump hides the rump's edge in the outline; across the body the tail is thin and the rump is not.
    high = points[points[:, 1] >= found["flank"][1]]
    columns = np.clip(np.floor((high[:, 0] - side.left) / side.cell).astype(int), 0, side.mask.shape[0] - 1)
    nearest, furthest = np.full(side.mask.shape[0], np.inf), np.full(side.mask.shape[0], -np.inf)
    np.minimum.at(nearest, columns, high[:, 2])
    np.maximum.at(furthest, columns, high[:, 2])
    broad = np.where(np.isfinite(nearest), furthest - nearest, 0.0)
    trunk = float(np.median(broad[between]))
    rump = flank[0] + np.flatnonzero(broad[flank[0]:] >= RUMP_BROAD * trunk)
    if len(rump):
        found["buttock"] = (side.left + (rump.max() + 1) * side.cell, found["flank"][1])

    if leg_front is None:
        return found
    # The withers kink: over the forelegs (half a leg's width to either side), the point of the outline's top
    # furthest below the straight line from the head's top to the middle of the back. With no kink there (a head
    # held low, a hump, a level back), the highest point of the back over the forelegs.
    middle = int((elbow[0] + flank[0]) // 2)
    ahead = side.tops[:leg_front]
    if not (ahead >= 0).any():
        return found
    head_top = int(ahead.argmax())
    reach = (elbow[0] - leg_front) // 2
    over_legs = np.arange(max(leg_front - reach, head_top), min(elbow[0] + reach, middle) + 1)
    top_line = np.stack([over_legs, side.tops[over_legs]], axis=1).astype(float)
    below = _far_from_line(top_line, (head_top, side.tops[head_top]), (middle, side.tops[middle]))
    deepest = int(below.argmax())
    kinked = below[deepest] >= KINK_SHARE * CELLS and 0 < deepest < len(below) - 1
    if side.tops[head_top] > side.tops[middle] and kinked:
        withers = top_line[deepest]
    else:
        highest = np.flatnonzero(top_line[:, 1] >= top_line[:, 1].max() - 1)
        withers = top_line[int(np.median(highest))]
    found["withers"] = (side.x(withers[0]), (withers[1] + 1) * side.cell)

    # The breast point: on the chest's front edge, a set share of the way up from the elbow corner's height to the
    # withers' height; lower where the head or a beard hangs before the chest there (the edge leaps forward).
    column = int((leg_front + elbow[0]) // 2)
    breast = None
    for row in range(elbow_row, int(round(elbow_row + BREAST_UP * (withers[1] - elbow_row))) + 1):
        if not side.mask[column, row]:
            break
        start = side.run_start(column, row)
        if breast is not None and breast[0] - start > LEAP_SHARE * CELLS:
            break
        breast = (start, row)
    if breast is not None:
        found["breast"] = (side.left + breast[0] * side.cell, side.y(breast[1]))
    return found


def _hidden_joints(side, marks):
    """The eight hidden joints by the guide's fractions, from the landmarks that were read: {name: (x, y)}."""
    joints = {}
    elbow, flank = marks.get("elbow"), marks.get("flank")
    if elbow is None:
        return joints
    if "buttock" in marks:
        hip_x = marks["buttock"][0] + (flank[0] - marks["buttock"][0]) / 3
        rise = side.back(hip_x) - flank[1]
        joints["thigh_b"] = (hip_x, flank[1] + 2 / 3 * rise)
        joints["spine_1"] = (hip_x, flank[1] + 0.8 * rise)   # over the hind leg the belly line is the corner's height
    if "foreleg" in marks:
        x = marks["foreleg"][0]
        joints["spine_3"] = (x, elbow[1] + 0.7 * (side.back(x) - elbow[1]))
    if "spine_1" in joints and "spine_3" in joints:
        x = (joints["spine_1"][0] + joints["spine_3"][0]) / 2
        belly = marks["_belly"].get(side.column(x))
        if belly is not None:
            joints["spine_2"] = (x, belly + 0.8 * (side.back(x) - belly))
    if "breast" in marks and "withers" in marks:
        breast, withers = marks["breast"], marks["withers"]
        joints["thigh_f"] = (breast[0] + (elbow[0] - breast[0]) / 4, elbow[1] + (withers[1] - elbow[1]) / 3)
        joints["neck"] = ((withers[0] + breast[0]) / 2, (withers[1] + breast[1]) / 2)
    return joints


def _leg_outline(points, foot, size, height, top):
    """One leg's own outline seen from the side, followed up from its foot slice by slice (the leg is the piece of
    each slice nearest the piece below): rows of (height, front edge x, rear edge x, middle z), lowest first."""
    cell = size / CELLS
    step = LEG_STEP * height
    centre = np.asarray(foot, float)
    rows = []
    for y in np.arange(step / 2, top, step):
        flat = points[np.abs(points[:, 1] - y) <= step / 2][:, [0, 2]]
        if len(flat) < 8:
            if rows:
                break
            continue
        low = flat.min(axis=0) - cell
        index = np.floor((flat - low) / cell).astype(int)
        grid = np.zeros(index.max(axis=0) + 2, bool)
        grid[tuple(index.T)] = True
        # The slice is the leg's skin, a ring: filled, so that the leg's middle lies in its own piece.
        solid = ndimage.binary_fill_holes(ndimage.binary_closing(grid, structure=np.ones((3, 3), bool)) | grid)
        labels, _ = ndimage.label(solid, structure=np.ones((3, 3), bool))
        cells = np.argwhere(labels > 0)
        apart = np.linalg.norm((cells + 0.5) * cell + low - centre, axis=1)
        if apart.min() > LEG_REACH * size:  # a foot floating over the ground: this slice holds other legs only
            if rows:
                break
            continue
        nearest = cells[int(apart.argmin())]
        piece = flat[labels[tuple(index.T)] == labels[tuple(nearest)]]
        front, rear = float(piece[:, 0].min()), float(piece[:, 0].max())
        across = (float(piece[:, 1].min()) + float(piece[:, 1].max())) / 2
        rows.append((y, front, rear, across))
        centre = np.array([(front + rear) / 2, across])
    return np.array(rows)


def _foot_row(outline, size):
    """The row of a leg's outline where it first narrows above the hoof or paw (the paw's bulge ends, the hoof's top
    edge), or None when the outline narrows nowhere sharply at a foot's height."""
    widths = outline[:, 2] - outline[:, 1]
    for row in range(1, len(outline)):
        if outline[row, 0] > FOOT_MOST * size:
            return None
        before = widths[max(row - 2, 0):row].max()
        if widths[row] <= NARROWS * before:
            while row + 1 < len(outline) and widths[row + 1] <= STILL_NARROWS * widths[row]:
                row += 1
            return row if FOOT_LEAST * size <= outline[row, 0] <= FOOT_MOST * size else None
    return None


def _hock_row(outline, foot_row, size):
    """The row of a hind leg's hock point: going up from the foot, the first place where the leg's rear edge
    reaches furthest back and then turns forward (the corner pointing backward); None when the edge only runs on
    back into the rump."""
    start = foot_row + max(2, int(HOCK_ABOVE * (len(outline) - foot_row)))
    rear = outline[:, 2]
    for row in range(start, len(outline) - 1):
        if rear[row] < rear[start:row + 1].max():
            continue
        later = rear[row + 1:]
        passed = np.flatnonzero(later > rear[row])
        until = passed[0] if len(passed) else len(later)
        if until and rear[row] - later[:until].min() >= CORNER_SHARE * size:
            level = row
            while level + 1 < len(outline) and rear[level + 1] >= rear[row] - 0.001 * size:
                level += 1
            return (row + level) // 2
    return None


def _knee_row(outline, foot_row, size):
    """The row of a foreleg's knee or wrist, where the outline bends or bulges most. A hoofed leg is thinnest well
    above the foot (the cannon) and the knee is where it has thickened again; a pawed leg is thinnest at the paw
    and the wrist shows as a bump of the rear edge just above it. None when neither shows."""
    rows = outline[foot_row:]
    if len(rows) < 8:
        return None
    widths = rows[:, 2] - rows[:, 1]
    thinnest = int(widths.argmin())
    if thinnest >= CANNON_UP * len(rows) and widths[thinnest] <= CANNON_THIN * widths[:thinnest].max():
        thick = np.flatnonzero(widths[thinnest:] >= KNEE_THICK * widths[thinnest])
        return foot_row + thinnest + int(thick[0]) if len(thick) else None
    line = np.interp(rows[:, 0], [rows[0, 0], rows[-1, 0]], [rows[0, 2], rows[-1, 2]])
    bump = int((rows[:, 2] - line).argmax())
    if 0 < bump <= WRIST_UP * len(rows) and rows[bump, 2] - line[bump] >= CORNER_SHARE * size:
        return foot_row + bump
    return None


def _head_joint(side, marks):
    """The head joint (the atlas): a third of the way from the nape point to the throat point. The throat point is
    the corner of the lower outline between the chin and the breast point (where the jaw meets the neck). The nape
    point lies on the upper outline right behind the ears: behind the head's top by a set share of the head's
    length from the nose to its top. None when the head shows no top of its own or no corner at the throat."""
    if "breast" not in marks:
        return None
    breast = side.column(marks["breast"][0])
    nose = int(np.flatnonzero(side.tops >= 0)[0])
    if breast - nose < 0.05 * CELLS:
        return None
    columns = np.arange(nose, breast + 1)
    highest = np.flatnonzero(side.tops[columns] >= side.tops[columns].max() - 1)
    top = int(np.median(highest))
    lower = np.stack([columns, side.undersides[columns]], axis=1).astype(float)
    chin = int(lower[:max(2, top), 1].argmin())
    span = lower[chin:]
    if highest.max() >= len(columns) - 2 or len(span) < 4:
        return None
    above = -_far_from_line(span, span[0], span[-1])
    corner = int(above.argmax())
    if above[corner] < CORNER_SHARE * CELLS or corner in (0, len(span) - 1):
        return None
    throat = span[corner]
    behind = int(round(nose + top + NAPE_BEHIND * top))
    if behind >= len(side.tops) or side.tops[behind] < throat[1]:
        return None
    nape = np.array([behind, side.tops[behind]], float)
    joint = nape + (throat - nape) / 3
    return (side.x(joint[0]), side.y(joint[1]))


def _middle(outline, row):
    return ((outline[row, 1] + outline[row, 2]) / 2, outline[row, 0])


def _at_height(outline, y):
    """The middle of the leg's width at the height y: (x, y)."""
    return (float(np.interp(y, outline[:, 0], (outline[:, 1] + outline[:, 2]) / 2)), y)


def _read(points, base, size, proportions):
    """The joints read by the guide from the animal's surface points, head to the left (-x): ({name: (x, y)}, the
    landmarks and joints that could not be read, the anchor shift, the landmarks, the outline). `base` holds the
    proportions' fit in the same frame. The anchor shift is the mean x of the ground-read feet (the middle of each
    foot's ground contact) minus the mean x of the guide's feet (the middle of the leg just above the hoof or
    paw): a paw reaches forward of its leg, so the two differ by up to 6 % of the length."""
    height = float(points[:, 1].max())
    side = _Side(points[:, :2], size)
    front_x = (base["foot_fl"][0] + base["foot_fr"][0]) / 2
    hind_x = (base["foot_bl"][0] + base["foot_br"][0]) / 2
    marks = _landmarks(side, points, front_x, hind_x)
    failed = [name for name in ("elbow", "flank", "foreleg", "buttock", "withers", "breast") if name not in marks]
    joints = _hidden_joints(side, marks)

    def top_at(x):
        column = side.column(float(np.clip(x, min(front_x, hind_x), max(front_x, hind_x))))
        return (side.tops[max(column - 4, 0):column + 5].max() + 1) * side.cell

    shifts = []
    for leg in LEGS:
        end = "f" if leg[0] == "f" else "b"
        corner = marks.get("elbow" if end == "f" else "flank", (0.0, base["thigh_" + leg][1]))[1]
        outline = _leg_outline(points, base["foot_" + leg][[0, 2]], size, height, corner)
        if len(outline) < 6:
            failed.append("leg_" + leg)
            continue
        row = _foot_row(outline, size)
        if row is None:
            failed.append("foot_" + leg)
            share = proportions.get("foot_" + end, GUIDE_PROPORTIONS["foot_" + end])[1]
            y = share * top_at(base["foot_" + leg][0])
            row = int(np.abs(outline[:, 0] - y).argmin())
            joints["foot_" + leg] = _at_height(outline, y)
        else:
            joints["foot_" + leg] = _middle(outline, row)
        shifts.append(base["foot_" + leg][0] - joints["foot_" + leg][0])
        knee = _hock_row(outline, row, size) if end == "b" else _knee_row(outline, row, size)
        if knee is None:   # no bend to be read: the proportions' height, on the leg's own middle
            failed.append("calf_" + leg)
            joints["calf_" + leg] = _at_height(outline, base["calf_" + leg][1])
        else:
            joints["calf_" + leg] = _middle(outline, knee)
    head = _head_joint(side, marks)
    if head is not None:
        joints["head"] = head
    for end in ("f", "b"):
        if "thigh_" + end in joints:
            joints["thigh_" + end + "l"] = joints["thigh_" + end + "r"] = joints.pop("thigh_" + end)
        else:
            failed.append("thigh_" + end)
    failed += [name for name in ("spine_1", "spine_2", "spine_3", "neck", "head") if name not in joints]
    return joints, failed, (float(np.mean(shifts)) if shifts else 0.0), marks, side


class GuideFit(NamedTuple):
    """A skeleton fitted by the guide. `bones`: [(name, parent index or None, joint position)], parents first, as
    `fit_skeleton` gives them. `failed`: the landmarks and joints the outline did not show; those joints stand
    where the proportions put them. `anchor`: add it to every x to compare the joints with typed ones, which are
    anchored on the ground-read feet (mm-reviews fit-dev/typed/round5/shift.py); the proportions were measured on
    typings anchored so, and a joint placed by them has been moved back by it into the animal's own frame."""
    bones: list
    failed: list
    anchor: float


def fit_by_guide(corners, triangles, proportions=None, facing=None):
    """The skeleton fitted by the typing guide: the joints read from the animal's own side outline; where a
    landmark cannot be read, the proportions' joint (`proportions` as for `fit_skeleton`, with `foot_f` and
    `foot_b`: the feet's height as a share of the top height; default GUIDE_PROPORTIONS). `facing`: the head's end where
    it is known, as for `fit_skeleton`."""
    proportions = GUIDE_PROPORTIONS if proportions is None else proportions
    corners = np.asarray(corners, float)
    size = float(np.ptp(corners, axis=0).max())
    fitted = fit_skeleton(corners, triangles, proportions, facing)
    base = {name: joint.copy() for name, _, joint in fitted}
    points = samples(corners, triangles, count=OUTLINE_SAMPLES)
    # The guide's picture has the head to the left: an animal facing +x is turned over for the reading.
    turn = -1.0 if base["foot_fl"][0] + base["foot_fr"][0] > base["foot_bl"][0] + base["foot_br"][0] else 1.0
    points[:, 0] *= turn
    for joint in base.values():
        joint[0] *= turn
    joints, failed, shift, _, side = _read(points, base, size, proportions)
    front_x = (base["foot_fl"][0] + base["foot_fr"][0]) / 2
    hind_x = (base["foot_bl"][0] + base["foot_br"][0]) / 2
    bones = []
    for name, parent, _ in fitted:
        joint = base[name]
        if name in joints:
            joint[:2] = joints[name]
        elif name.startswith("foot_"):   # the leg could not be followed: the ground-read foot at the typed height
            column = side.column(float(np.clip(joint[0], min(front_x, hind_x), max(front_x, hind_x))))
            top = (side.tops[max(column - 4, 0):column + 5].max() + 1) * side.cell
            joint[1] = proportions.get(name[:6], GUIDE_PROPORTIONS[name[:6]])[1] * top
        elif not name.startswith(("tail_", "calf_")):
            joint[0] -= shift
        joint[0] *= turn
        bones.append((name, parent, joint))
    return GuideFit(bones, sorted(failed), turn * shift)
