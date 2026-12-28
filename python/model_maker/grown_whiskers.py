"""Whiskers grown on a made animal from what its front picture showed.

The picture's whiskers were marked and removed before the shape was made (picture_whiskers.py). Each one is kept as a
few values, no copy of its pixels: its side, its root's place from the nose, the angle it starts at, its bend and its
length, all in head widths (`remembered`). After the bake `grown` places them on the mesh as the part "whiskers", as
whiskers.py does with its own table: thin tubes, rooted under the skin and clear of the body.

Too few seen on a side: the count and the places come from the table, the length from the picture."""

import numpy as np

from . import whiskers

# Fewer whiskers than this on a side of the picture: the table's places are used.
LEAST_A_SIDE = 3
# Table whiskers grown this much longer than the longest one seen, at least this long, at most this share of the
# table's longest.
TABLE_LONGER, TABLE_SHORTEST, TABLE_LONGEST_SHARE = 1.6, 0.16, 0.5
# A dog's or a fox's whiskers, and those a picture hardly shows, are this much thinner; the chin's and the brow's too.
THIN, CHIN_THIN, BROW_THIN = 0.6, 0.6, 0.75
# A dog's are finer still.
DOG_THIN = 0.35
# A dog's lie back along the muzzle this many degrees more, to keep them from pointing ahead of the nose.
DOG_BACK_DEG = 25
CHIN_SHORTER = 0.75
# The most a whisker bends over its length, in radians; a thin one was followed less surely.
MOST_BEND, THIN_BEND = 1.2, 0.6
MOST_BROW = 3
# A root lies at most this share of the way from the nose tip back to the head joint. A long muzzle has its cheeks far
# behind it: there, at most this many head widths behind the nose tip.
SNOUT, LONG_SNOUT = 0.42, 0.25
# A muzzle is long when it is still this narrow (half, in head widths) .45 head widths behind the nose.
LONG_HALF_WIDTH = 0.29
CURVE_POINTS = 8
TRIES, TURN_DEG = 8, 9.0
TRIANGLES_A_STRAND = CURVE_POINTS * whiskers.SIDES * 2 + 2 * whiskers.SIDES


def _thinner(subject, thin):
    if subject.noun == "dog":
        return DOG_THIN
    return THIN if thin else 1


def _values(whisker, nose, width, thin):
    """One marked whisker as values: side, root (sideways, up) from the nose, start angle (0 straight out, + up),
    bend and length."""
    side = whisker["side"]
    points = np.array(whisker["points"], float)
    points = np.stack([side * (points[:, 0] - nose[0]), nose[1] - points[:, 1]], 1) / width
    steps = np.diff(points, axis=0)
    angle = np.unwrap(np.arctan2(steps[:, 1], steps[:, 0]))
    bend, start = np.polyfit((np.arange(len(angle)) + 0.5) / len(angle), angle, 1)
    if thin:
        start = start + (bend - np.clip(bend, -THIN_BEND, THIN_BEND)) / 2
    most = THIN_BEND if thin else MOST_BEND
    return {"side": int(side), "x": float(points[0, 0]), "y": float(points[0, 1]), "start": float(start),
            "bend": float(np.clip(bend, -most, most)), "length": float(np.hypot(*steps.T).sum())}


def _brow_pair(brow, nose):
    """The brow hairs of the side where they are clear, used for both sides."""
    if not brow:
        return []
    clearer = max((-1, 1), key=lambda side: sum(w["length"] * w["strength"] for w in brow if w["side"] == side))
    kept = sorted([w for w in brow if w["side"] == clearer], key=lambda w: -w["strength"])[:MOST_BROW]
    return kept + [{**w, "side": -clearer, "points": [[2 * nose[0] - x, y] for x, y in w["points"]]} for w in kept]


def remembered(marks, brow, nose, width, eyes, thin=False, shown_width=None):
    """What the job keeps of the picture's whiskers. `marks`: {"whole", "chin"}; `brow`: the brow hairs; `nose`,
    `width`, `eyes`: the face in the picture, in its pixels; `thin`: found as thin dark hairs (dark_hairs.py);
    `shown_width`: the widest part of the animal above its nose, in head widths of the picture."""
    seen = []
    for place, group in (("cheek", marks["whole"]), ("chin", marks["chin"]), ("brow", _brow_pair(brow, nose))):
        for whisker in group:
            value = _values(whisker, nose, width, thin)
            if place == "brow":      # rooted just above the eye
                eyes = np.asarray(eyes, float)
                value["x"] = min(value["x"], float(np.abs(eyes[:, 0] - nose[0]).mean() / width))
                value["y"] = min(value["y"], float((nose[1] - eyes[:, 1]).mean() / width) + 0.13)
            seen.append({**value, "place": place})
    return {"thin": bool(thin), "shown_width": shown_width, "whiskers": seen}


def enough_seen(kept):
    """Whether the picture showed enough whiskers on both sides to grow those."""
    cheeks = [w["side"] for w in kept["whiskers"] if w["place"] == "cheek"]
    return min(cheeks.count(-1), cheeks.count(1)) >= LEAST_A_SIDE


def most_triangles(subject, kept):
    """The most triangles the whiskers of this animal can add: the triangle budget keeps this many for them."""
    if whiskers.kind_of(subject) is None:
        return 0
    if kept is None or not enough_seen(kept):
        return whiskers.most_triangles(subject)
    return len(kept["whiskers"]) * TRIANGLES_A_STRAND


def _in_model_widths(seen, shown_width, head_corners, marks):
    """One measure for picture and model: the widest part of the head, ears and all, above the nose. Hanging ears
    count in the model's own head width, not in the picture's."""
    if not shown_width:
        return seen
    above = head_corners[head_corners[:, 1] > 0]
    ratio = float(np.clip(np.ptp(above @ marks["left"]) / marks["head_width"] / shown_width, 0.6, 1.2))
    return [{**w, "x": w["x"] * ratio, "y": w["y"] * ratio, "length": w["length"] * ratio} for w in seen]


def _is_long(head_corners, marks):
    """Whether the muzzle is long and narrow (a dog's)."""
    width = marks["head_width"]
    behind = -(head_corners @ marks["forward"]) / width
    at = (np.abs(behind - 0.45) < 0.03) & (head_corners[:, 1] < 0.05 * width)
    aside = np.abs(head_corners @ marks["left"])[at] / width
    return bool(len(aside) and aside.max() < LONG_HALF_WIDTH)


def _root_beside(body, marks, whisker, side, first, last):
    """A root on the side of a long muzzle: from its middle straight out to the skin; the farther out in the picture
    (`first` to `last`: the roots' range there), the farther back."""
    width = marks["head_width"]
    deep = (0.10 + (LONG_SNOUT - 0.10) * (whisker["x"] - first) / max(last - first, 1e-6)) * width
    for share in np.linspace(1, 0, 9):
        up = (whisker["y"] * share - 0.04 * (1 - share)) * width
        origin = marks["nose"] - marks["forward"] * deep + np.array([0, 1.0, 0]) * up
        if not body.inside([origin])[0]:
            continue
        place, normal = body.ray_exit(origin, side, marks["head_triangles"])
        if place is not None and abs((place - origin) @ side) < 0.4 * width:
            return place, normal
    return None


def _root_in_front(head, marks, whisker, side, reach):
    """A root on the snout as the picture shows it from the front, moved inwards until it lies on the snout, not on
    the cheek behind it: (place, normal), or None."""
    width, forward = marks["head_width"], marks["forward"]
    brow = whisker["place"] == "brow"
    for inward in np.linspace(1, 0.3, 15):
        lower = 0.72 if brow else inward if whisker["y"] < 0 else 1
        eye = marks["nose"] + side * whisker["x"] * inward * width + \
            np.array([0, 1.0, 0]) * whisker["y"] * lower * width + forward * width
        away = whiskers.ray_triangles(eye, -forward, head)
        hit = np.flatnonzero(np.isfinite(away))
        if len(hit) and (brow or away[hit].min() - width < reach):
            nearest = hit[np.argmin(away[hit])]
            a, b, c = head[nearest]
            normal = np.cross(b - a, c - a)
            normal /= np.linalg.norm(normal)
            return eye - forward * away[nearest], normal if normal @ forward > 0 else -normal
    return None


def _strand(body, marks, whisker, side, place, normal, radius, more_back=0):
    """One whisker's path, clear of the fur: turned forward and outward until it is, in the end also shorter. Returns
    (path, tries), or None."""
    brow = whisker["place"] == "brow"
    size = whisker["length"] * (CHIN_SHORTER if whisker["place"] == "chin" else 1) * marks["head_width"]
    back = np.radians(5 if brow else np.clip(12 + 110 * (whisker["x"] - 0.08), 10, 32) + more_back)
    along = np.linspace(0, 1, CURVE_POINTS)
    angle = whisker["start"] + whisker["bend"] * along
    seen = np.stack([np.cos(angle), np.sin(angle)], 1)
    for tried in range(TRIES):
        way = np.cos(back) * (seen[:, :1] * side + seen[:, 1:] * np.array([0, 1.0, 0])) - \
            np.sin(back) * (0.6 + 0.8 * along[:, None]) * marks["forward"]
        way /= np.linalg.norm(way, axis=1, keepdims=True)
        curve = np.vstack([[0, 0, 0], np.cumsum((way[1:] + way[:-1]) / 2, 0) / (CURVE_POINTS - 1)]) * size
        path = np.vstack([place - normal * whiskers.ROOT_DEPTH_M, place + normal * radius + curve])
        if whiskers.deepest_inside(body, whiskers.centre_line(path)) <= whiskers.MOST_INSIDE_M:
            return path, tried + 1
        back -= np.radians(TURN_DEG)
        size *= 0.85 if tried > 3 else 1
    return None


def _from_picture(subject, corners, triangles, joints, kept):
    body = whiskers.Body(corners, triangles)
    marks = whiskers.landmarks(corners, triangles, joints, body)
    if "why" in marks:
        return {"part": None, "record": {"part": None, "kind": subject.noun, "why": marks["why"]}}
    colour = whiskers.BLACK if kept["thin"] else whiskers.kind_of(subject)[3]
    usual_radius = whiskers.RADIUS_SHARE * _thinner(subject, kept["thin"]) * marks["height"]
    head = body.abc[marks["head_triangles"]]
    head_corners = body.corners[np.unique(body.triangles[marks["head_triangles"]])] - marks["nose"]
    seen = _in_model_widths(kept["whiskers"], kept["shown_width"], head_corners, marks)
    long = _is_long(head_corners, marks)
    reach = LONG_SNOUT * marks["head_width"] if long else SNOUT * marks["head_length"]
    roots = [w["x"] for w in seen if w["place"] == "cheek"]
    pieces, faces, count, strands, no_root, not_clear = [], [], 0, [], 0, 0
    for whisker in seen:
        side = marks["left"] * whisker["side"]
        radius = usual_radius * {"chin": CHIN_THIN, "brow": BROW_THIN}.get(whisker["place"], 1)
        root = None
        if long and whisker["place"] == "cheek":
            root = _root_beside(body, marks, whisker, side, min(roots), max(roots))
        root = root or _root_in_front(head, marks, whisker, side, reach)
        if root is None:
            no_root += 1
            continue
        made = _strand(body, marks, whisker, side, *root, radius, DOG_BACK_DEG if subject.noun == "dog" else 0)
        if made is None:
            not_clear += 1
            continue
        tube_corners, tube_triangles = whiskers.tube(made[0], radius, radius * whiskers.TIP_SHARE)
        pieces.append(tube_corners)
        faces.append(tube_triangles + count)
        count += len(tube_corners)
        strands.append({"path": made[0], "tries": made[1], "side": whisker["side"]})
    if not strands:
        return {"part": None, "record": {"part": None, "kind": subject.noun,
                                         "why": "no whisker of the picture could be rooted and kept clear of the body"}}
    part = {"name": whiskers.NAME, "corners": np.vstack(pieces), "triangles": np.vstack(faces), "colour": colour}
    sides = [sum(s["side"] == side for s in strands) for side in (1, -1)]
    record = {"part": whiskers.NAME, "kind": subject.noun, "from": "the front picture", "a_side": max(sides),
              "left": sides[0], "right": sides[1], "triangles": int(len(part["triangles"])),
              "colour": [float(x) for x in colour], "seen": len(seen), "no_root": no_root, "not_clear": not_clear,
              "root_radius_m": round(usual_radius, 6), "most_inside_m": whiskers.MOST_INSIDE_M,
              "trimmed": sum(s["tries"] > 1 for s in strands), "head_width_m": round(marks["head_width"], 4),
              "nose": [round(float(x), 4) for x in marks["nose"]],
              "made_by": "model-maker's own code (tubes where the front picture showed whiskers), after the checks"}
    return {"part": part, "record": record, "marks": marks, "strands": strands}


def grown(subject, corners, triangles, joints, kept):
    """The whiskers of a made animal, from what the job kept of its front picture; the same dictionary as
    whiskers.whiskers returns."""
    if enough_seen(kept):
        return _from_picture(subject, corners, triangles, joints, kept)
    shown = max([w["length"] for w in kept["whiskers"] if w["place"] != "brow"], default=0)
    most = max(TABLE_SHORTEST, TABLE_LONGEST_SHARE * whiskers.kind_of(subject)[2])
    longest = float(np.clip(TABLE_LONGER * shown, TABLE_SHORTEST, most))
    made = whiskers.whiskers(subject, corners, triangles, joints, longest=longest,
                             radius_share=_thinner(subject, True) * whiskers.RADIUS_SHARE)
    made["record"]["from"] = "the table: the front picture shows too few"
    return made
