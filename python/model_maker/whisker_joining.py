"""From marked pieces to whole whiskers: each one smooth curve that starts on the muzzle and runs to its tip.

A whisker is often seen in pieces: it crosses fur of its own colour, or another whisker. Pieces that go on from each
other are joined; a whisker whose root is not seen is led back to the muzzle along its own curve; a piece that cannot
be led back is left out, so no whisker hangs in the air. Both sides of a face are alike: where one side shows much
less (pale fur hides it), the better side is used for both, mirrored, with small differences.

Lengths are in head widths. A whisker: {"side", "points" (root first), "length", "added": how much of it was not
seen}."""

import numpy as np

from .hair_lines import STEP

# Two pieces are joined over at most this gap.
MOST_GAP = 0.20
# The whisker pad: its middle beside and under the nose.
PAD = (0.19, 0.09)
# How far a whisker is led back for its root at most.
MOST_LED = 0.42
# A side this much shorter than the other is taken from the other.
ALIKE = 0.85


def unit(v):
    return v / max(np.hypot(*v), 1e-6)


def turn_between(u, v):
    return np.degrees(np.arccos(np.clip(np.dot(unit(u), unit(v)), -1, 1)))


def head_of(line):
    return line[min(5, len(line) - 1)] - line[0]


def tail_of(line):
    return line[-1] - line[-min(6, len(line))]


def bow(start, end, leaving, arriving):
    """A smooth curve's places between two points, in the directions it leaves and arrives (Hermite)."""
    apart = np.hypot(*(end - start))
    count = max(2, int(apart / STEP))
    t = np.linspace(0, 1, count + 1)[1:-1, None]
    return (2 * t ** 3 - 3 * t ** 2 + 1) * start + (t ** 3 - 2 * t ** 2 + t) * apart * unit(leaving) + \
        (-2 * t ** 3 + 3 * t ** 2) * end + (t ** 3 - t ** 2) * apart * unit(arriving)


def smooth(points):
    """(one smooth curve through a whisker's points, held at its root and tip; the largest move in pixels)."""
    points = np.asarray(points, float)
    along = np.r_[0, np.cumsum(np.hypot(*np.diff(points, axis=0).T))]
    t = along / along[-1]
    weight = np.ones(len(points))
    weight[0] = weight[-1] = 6
    degree = 3 if len(points) > 24 else 2
    curve = np.stack([np.polyval(np.polyfit(t, points[:, k], degree, w=weight), t) for k in (0, 1)], -1)
    return curve, float(np.hypot(*(curve - points).T).max())


def _outward(mark):
    """A mark's points with the end nearer the nose first."""
    line = np.array(mark["points"])
    out = mark["side"] * (line[-1, 0] - line[0, 0]) > 0
    down = abs(line[-1, 0] - line[0, 0]) < 3 and line[-1, 1] > line[0, 1]
    return line if out or down else line[::-1]


def pieces_joined(pieces, width):
    """`pieces` ([side, line]) joined, the best pair first, until no piece goes on where another points."""
    pieces = [list(piece) for piece in pieces]
    while True:
        best = None
        for i, (side, line) in enumerate(pieces):
            for j, (other_side, other) in enumerate(pieces):
                if i == j or side != other_side:
                    continue
                gap = other[0] - line[-1]
                apart = np.hypot(*gap) / width
                if apart > MOST_GAP:
                    continue
                if apart < 0.02:
                    cost = turn_between(tail_of(line), head_of(other)) / 30
                else:
                    cost = max(turn_between(tail_of(line), gap), turn_between(gap, head_of(other)),
                               turn_between(tail_of(line), head_of(other)) * 0.8) / 25
                if cost < 1 and (best is None or cost + 3 * apart < best[0]):
                    best = (cost + 3 * apart, i, j)
        if best is None:
            return pieces
        _, i, j = best
        line, other = pieces[i][1], pieces[j][1]
        pieces[i][1] = np.vstack([line, bow(line[-1], other[0], tail_of(line), head_of(other)), other])
        del pieces[j]


def _in_pad(place, pad, width, half_wide, half_high):
    off = (place - pad) / width
    return (off[0] / half_wide) ** 2 + (off[1] / half_high) ** 2 <= 1


def led_back(line, pad, width):
    """(the line with its root on the pad, whether it got there, the length added): it goes back along its own
    curve."""
    if _in_pad(line[0], pad, width, 0.10, 0.15):
        return line, True, 0.0
    few, more = min(12, len(line) - 1), min(24, len(line) - 1)
    back = unit(line[0] - line[few])
    bend = 0
    if more >= 12:
        near, far = unit(line[0] - line[more // 2]), unit(line[more // 2] - line[more])
        bend = np.arctan2(near[1], near[0]) - np.arctan2(far[1], far[0])
    bend = (bend + np.pi) % (2 * np.pi) - np.pi
    turn = np.clip(bend / (more / 2), -0.012, 0.012)
    place, angle, added = line[0].copy(), np.arctan2(back[1], back[0]), []
    for _ in range(int(MOST_LED * width / STEP)):
        angle += turn
        place = place + STEP * np.array([np.cos(angle), np.sin(angle)])
        added.append(place.copy())
        if _in_pad(place, pad, width, 0.09, 0.14):
            return np.vstack([np.array(added)[::-1], line]), True, STEP * len(added) / width
    return line, False, 0.0


def _roots_together(whiskers, nose, width):
    """All roots of one side sit together on the muzzle: a root out on the cheek goes back to the others."""
    for side in (-1, 1):
        mine = [w for w in whiskers if w["side"] == side]
        out = np.array([side * (w["points"][0][0] - nose[0]) for w in mine])
        down = np.array([w["points"][0][1] for w in mine])
        usual = np.median(out)
        near = out < usual + 0.05 * width
        low, high = down[near].min(), down[near].max()
        for whisker, away in zip(mine, out):
            if away < usual + 0.05 * width and low <= whisker["points"][0][1] <= high:
                continue
            line = np.array(whisker["points"])
            back = unit(line[0] - line[min(12, len(line) - 1)])
            far = abs(line[0, 0] - (nose[0] + side * usual))
            root = np.array([nose[0] + side * usual, np.clip(line[0, 1] + back[1] * far, low, high)])
            gap = line[0] - root
            more = np.hypot(*gap) / width
            whisker["added"] = round(whisker["added"] + more, 3)
            whisker["length"] = round(whisker["length"] + more, 3)
            whisker["points"] = np.vstack([[root], bow(root, line[0], unit(gap), head_of(line)), line]).tolist()


def _resampled(whisker, width):
    curve, _ = smooth(whisker["points"])
    at = np.linspace(0, len(curve) - 1, max(4, int(whisker["length"] * width / STEP)))
    whisker["points"] = np.stack([np.interp(at, np.arange(len(curve)), curve[:, k]) for k in (0, 1)],
                                 -1).round(1).tolist()


def _doubles_out(whiskers, width):
    """The longest first, without those that lie along a longer one for most of their length."""
    kept = []
    for whisker in sorted(whiskers, key=lambda w: -w["length"]):
        line = np.array(whisker["points"])
        shares = [(np.hypot(*(line[:, None] - np.array(k["points"])[None]).transpose(2, 0, 1)).min(1)
                   < 0.013 * width).mean() for k in kept]
        if max(shares, default=0) < 0.55:
            kept.append(whisker)
    return kept


def _chin_alike(hairs, nose, width):
    """The chin hairs rooted at the chin, smooth; the fuller side for both when the sides differ by more than two."""
    hairs = [h for h in hairs if np.hypot((h["points"][0][0] - nose[0]) / (0.20 * width),
                                          (h["points"][0][1] - nose[1] - 0.04 * width) / (0.135 * width)) < 1.25]
    hairs = [dict(h, points=smooth(h["points"])[0].round(1).tolist()) for h in hairs]
    middles = [np.mean([place[0] for place in h["points"]]) - nose[0] for h in hairs]
    left, right = sum(m < 0 for m in middles), sum(m > 0 for m in middles)
    if abs(left - right) <= 2:
        return hairs
    fuller = -1 if left > right else 1
    hairs = [h for h, m in zip(hairs, middles) if m * fuller > 0]
    return hairs + [dict(h, side=-h["side"], mirrored=True,
                         points=[[round(2 * nose[0] - x, 1), y] for x, y in h["points"]]) for h in hairs]


def _sides_alike(whiskers, nose, width):
    """The better side used for both, mirrored with small differences, when one side is much shorter or has fewer."""
    def longest(side):
        return np.mean(sorted((w["length"] for w in whiskers if w["side"] == side), reverse=True)[:5])

    lengths = {side: longest(side) for side in (-1, 1)}
    good = max(lengths, key=lengths.get)
    alike = lengths[-good] / lengths[good]
    count = {side: sum(w["side"] == side for w in whiskers) for side in (-1, 1)}
    if alike >= ALIKE and abs(count[1] - count[-1]) > 2:
        good, alike = max(count, key=count.get), 0.0
    if alike >= ALIKE:
        return whiskers
    random = np.random.default_rng(7)
    mirrored = []
    better = [w for w in whiskers if w["side"] == good]
    for whisker in better:
        line = np.array(whisker["points"])
        line[:, 0] = 2 * nose[0] - line[:, 0]
        turn, size = np.radians(random.uniform(-3, 3)), random.uniform(0.93, 1.05)
        run = (line - line[0]) * size
        root = line[0] + random.uniform(-1, 1, 2) * 0.006 * width
        line = root + np.stack([run[:, 0] * np.cos(turn) - run[:, 1] * np.sin(turn),
                                run[:, 0] * np.sin(turn) + run[:, 1] * np.cos(turn)], -1)
        mirrored.append({"side": -good, "points": line.round(1).tolist(),
                         "length": round(whisker["length"] * size, 3), "added": 0, "mirrored": True})
    return better + mirrored


def whole(marks, nose, width):
    """{"whole": the whiskers, "chin": the chin hairs} from the marks; both empty when a side shows none (then the
    tool's own table is used, whiskers.py)."""
    pieces = pieces_joined([(mark["side"], _outward(mark)) for mark in marks if not mark.get("chin")], width)
    whiskers = []
    for side, line in pieces:
        pad = np.array([nose[0] + side * PAD[0] * width, nose[1] + PAD[1] * width])
        line, rooted, added = led_back(line, pad, width)
        length = STEP * (len(line) - 1) / width
        seen = length - added
        if rooted and seen >= 0.055 and added <= max(0.10, 0.75 * seen):
            whiskers.append({"side": int(side), "points": line.round(1).tolist(), "length": round(length, 3),
                             "added": round(added, 3)})
    if not {-1, 1} <= {w["side"] for w in whiskers}:
        return {"whole": [], "chin": []}
    _roots_together(whiskers, nose, width)
    for whisker in whiskers:
        _resampled(whisker, width)
    whiskers = _doubles_out(whiskers, width)
    chin = _chin_alike([mark for mark in marks if mark.get("chin")], nose, width)
    return {"whole": _sides_alike(whiskers, nose, width), "chin": chin}
