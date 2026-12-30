"""A four-legged animal's skeleton in its report (0.6, plan step 7): the skeleton the guide fitter reads from the
animal's outline, how well it fits in %, the x-ray, and the head seen from above with the spine line and the head
line drawn, so a person can see whether the head is turned.

The skeleton is not written into the .glb: it goes beside it, in `<slug>.skeleton.json`. It is a preview of what a
later version animates.
"""
import json

import numpy as np
from PIL import Image, ImageDraw

from .animal_checks import samples
from .guide_fitter import fit_by_guide
from .render import Framing, shaded
from .skeleton_fit import fit
from .skeleton_fitter import FitRefused
from .skeleton_view import xray

# The head picture: surface points seen from above, in this many even columns along the long axis (x).
COLUMNS = 100
HEAD_SAMPLES = 60000
# The head line runs through the columns beyond the neck joint by at least this share of the way to the farthest point.
HEAD_FROM = 0.3
# The head check (12 Dec 2026): the surface ahead of the neck joint, mirrored across the body's middle plane (upright,
# through spine_1 and spine_3), is this far from the real surface on average, over the head's length, or less. Ears and
# horns are pairs, so they mirror; a head turned to one side does not. Against two blind judges on animals it was not
# tuned on: 27 of 29 alike, no straight head called turned (threshold chosen on 28 others).
HEAD_TURNED = 0.142
HEAD_CHECK_SAMPLES = 40000
SIDE = 512
SPINE_COLOUR = (30, 90, 200)
HEAD_COLOUR = (200, 30, 30)
PREVIEW_WORDS = ("Preview: the skeleton is placed by reading the animal's side outline (the tail joints and every "
                 "joint's depth by the body's usual proportions), and the fit says how well it sits in the body. It "
                 "expects the animal's length along x, as model-maker sets it down. It is not in the .glb and does "
                 "not move the animal yet; it is in the skeleton file beside it.")
HEAD_WORDS = ("Seen from above: the blue line follows the body's middle between the hips and the shoulders, the red "
              "line the head's. Two lines far out of line mean the head is turned; model-maker does not straighten it.")


def is_four_legged(subject):
    return subject.kind == "animal" and subject.plan == "four-legged"


def skeleton_of(corners, triangles, facing=None):
    """{"bones": [(name, parent, joint)], "not_read": [...], "fit": skeleton_fit.fit's result}, or {"refused": why}.
    `facing`: the head's end where the side picture shows it (skeleton_fitter.facing_by_eye)."""
    corners = np.asarray(corners, float)
    try:
        guided = fit_by_guide(corners, triangles, facing=facing)
    except FitRefused as refused:
        return {"refused": str(refused)}
    bones = [(name, parent, np.asarray(joint, float)) for name, parent, joint in guided.bones]
    return {"bones": bones, "not_read": list(guided.failed), "fit": fit(corners, triangles, bones)}


def failed_step(error):
    """The record of a skeleton step that broke: a preview never costs the made model its .glb or its report."""
    return {"refused": f"the skeleton step failed ({type(error).__name__}: {error})"}


def _midline(points):
    """Per column along x, the outline's middle z seen from above (halfway between its smallest and largest z)."""
    low, length = points[:, 0].min(), max(float(np.ptp(points[:, 0])), 1e-12)
    column = np.minimum(((points[:, 0] - low) / length * COLUMNS).astype(int), COLUMNS - 1)
    xs, zs = [], []
    for k in range(COLUMNS):
        inside = points[column == k]
        if len(inside):
            xs.append(inside[:, 0].mean())
            zs.append((inside[:, 2].min() + inside[:, 2].max()) / 2)
    return np.array(xs), np.array(zs)


def head_lines(corners, triangles, joints):
    """The spine line and the head line seen from above, each as two points (x, z) at its ends; a line with fewer
    than two columns is None."""
    points = samples(np.asarray(corners, float), triangles, count=HEAD_SAMPLES)
    xs, zs = _midline(points)
    forward = 1.0 if joints["head"][0] >= joints["spine_1"][0] else -1.0
    low, high = sorted((joints["spine_1"][0], joints["spine_3"][0]))
    neck = joints["neck"][0]
    reach = float(np.max(forward * (points[:, 0] - neck)))
    chosen = {"spine": (xs >= low) & (xs <= high), "head": forward * (xs - neck) >= HEAD_FROM * reach}
    lines = {}
    for name, pick in chosen.items():
        if pick.sum() < 2:
            lines[name] = None
            continue
        slope, offset = np.polyfit(xs[pick], zs[pick], 1)
        ends = np.array([xs[pick].min(), xs[pick].max()])
        lines[name] = np.column_stack([ends, slope * ends + offset])
    return lines


def head_picture(corners, triangles, lines, side=SIDE):
    """The animal from above, faded, the spine line in blue and the head line in red."""
    corners = np.asarray(corners, float)
    framing = Framing(corners, 0, side, 89.0)
    picture = shaded(corners, triangles, 0, side, tilt_deg=89.0).convert("RGB")
    picture = Image.blend(picture, Image.new("RGB", picture.size, (255, 255, 255)), 0.45)
    draw = ImageDraw.Draw(picture)
    top = float(corners[:, 1].max())
    for name, colour in (("spine", SPINE_COLOUR), ("head", HEAD_COLOUR)):
        ends = lines.get(name)
        if ends is None:
            continue
        xy, _ = framing.pixels(np.column_stack([ends[:, 0], np.full(2, top), ends[:, 1]]))
        draw.line([tuple(xy[0]), tuple(xy[1])], fill=colour, width=4)
    draw.text((8, 8), "above", fill=(0, 0, 0))
    return picture


def record_of(skeleton):
    """The skeleton file's content (plain JSON)."""
    if "refused" in skeleton:
        return {"refused": skeleton["refused"]}
    return {"joints": [{"name": name, "parent": None if parent is None else skeleton["bones"][parent][0],
                        "position": [round(float(v), 6) for v in joint]} for name, parent, joint in skeleton["bones"]],
            "not_read": skeleton["not_read"], "fit_percent": skeleton["fit"]["fit_percent"],
            "fit_parts": skeleton["fit"]["parts"], "note": PREVIEW_WORDS}


def head_asymmetry(points, joints):
    """How far the head's surface (the `points` ahead of the neck joint) is from its own mirror image about the body's
    middle plane, as a share of the head's length; None when there is no head ahead of the neck."""
    from scipy.spatial import cKDTree

    spine_1, spine_3, neck = (np.asarray(joints[name], float) for name in ("spine_1", "spine_3", "neck"))
    forward = spine_3 - spine_1
    forward[1] = 0.0
    if not np.linalg.norm(forward):
        return None
    forward /= np.linalg.norm(forward)
    if np.dot(np.asarray(joints["head"], float) - spine_1, forward) < 0:
        forward = -forward
    side = np.cross([0.0, 1.0, 0.0], forward)
    middle = (spine_1 + spine_3) / 2
    ahead = (points - neck) @ forward
    head = points[ahead > 0]
    length = float(ahead.max()) if len(ahead) else 0.0
    if len(head) < 50 or length <= 0:
        return None
    mirrored = head - 2 * ((head - middle) @ side)[:, None] * side
    distances, _ = cKDTree(head).query(mirrored)
    return float(distances.mean() / length)


def head_check(corners, triangles, record):
    """The "head straight" check from a fitted skeleton's record; None when the skeleton was refused or broke."""
    from .picture_checks import Check

    joints = {joint["name"]: joint["position"] for joint in (record or {}).get("joints", [])}
    if not all(name in joints for name in ("spine_1", "spine_3", "neck", "head")):
        return None
    points = samples(np.asarray(corners, float), np.asarray(triangles), count=HEAD_CHECK_SAMPLES)
    value = head_asymmetry(points, joints)
    if value is None:
        return None
    passed = value < HEAD_TURNED
    words = ("the head is straight, in line with the body (seen from above, its two sides mirror each other)" if passed
             else "the head is turned to one side (its two sides do not mirror each other about the body's middle); "
                  "make it again from new seeds with --attempt 1")
    return Check("head straight", value, HEAD_TURNED, "of the head's length", passed, words)


def made(corners, triangles, facing=None):
    """Fits the skeleton; returns (the skeleton file's record, the report's pictures {name: (picture, caption)}).
    Never raises: a step that breaks is said in the record (failed_step), with no pictures."""
    try:
        skeleton = skeleton_of(corners, triangles, facing)
        record = record_of(skeleton)
        if "refused" in skeleton:
            return record, {}
        joints = {name: joint for name, _, joint in skeleton["bones"]}
        lines = head_lines(corners, triangles, joints)
        missing = [name for name in ("spine", "head") if lines.get(name) is None]
        head_words = HEAD_WORDS + (f" The {' and '.join(missing)} line could not be drawn here." if missing else "")
        return record, {
            "skeleton-xray.png": (xray(corners, triangles, skeleton["bones"]),
                                  "the skeleton over the faded animal: from the side, an end and above (red bones, "
                                  "blue joints, green feet)"),
            "head-above.png": (head_picture(corners, triangles, lines), head_words)}
    except Exception as error:   # a preview: whatever breaks in it, the model it describes is still made
        return failed_step(error), {}


def file_written(path, record):
    with open(path, "w") as file:
        json.dump(record, file, indent=1)
