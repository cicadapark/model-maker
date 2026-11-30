"""Which way is up for an animal: the made shape turned so it rests as its group's neutral pose says (docs/animals.md),
before it is set down at its size.

The shape model makes an animal as its picture shows it, its up the picture's up (as for things: lying.py). A gecko, a
honeybee and a butterfly painted from straight above came out with their backs to the picture's viewer: set down as
made, they stood on their tails or the edges of their wings (the first look at animals, 18 Nov 2026). A picture is
painted from the side or from above, never from below, so an animal's underside faces away from the viewer (-Z) or
down the picture (-Y), somewhere between the two.

The rule, by body plan (the animals plan of 18 Nov 2026, A3):

* A fish keeps its picture's up: it swims upright, its back fin up, as painted side-on, and no ground is fitted.
* A tall animal (four-legged, a bird) is never turned: it keeps the pose it was made in, and `fitted` says whether
  that stands on separate feet (the ground fitted to its lowest contact points). Only snakes, lizards, insects and
  spiders are turned.
* A flat animal (a snake, a lizard, an insect, a spider) lies with its thinnest extent upright: on its belly, or on
  its legs, as a thing that lies rests on its broad face (lying.py). Its made pose is kept when it stands on its feet
  (an insect or a spider) or its thinnest extent is upright already (painted side-on); else it is laid on the
  likeliest stable pose that rests on a broad face, its underside away from the viewer (its back, which the picture
  saw, up).

The stable poses are lying.py's: the faces of the convex hull a shape set down slowly comes to rest on, each with its
probability. The record has lying.laid's form, so the frames of the made and the turned shape are mapped as for a
thing laid down; `fitted` says whether the ground meets it as its pose says (separate feet for a legged animal), for a
check to refuse one that does not.
"""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from . import lying

TALL_PLANS = ("four-legged", "bird")
FLAT_PLANS = ("snake", "lizard", "insect", "spider")
LEGGED_PLANS = ("four-legged", "bird", "insect", "spider")
# Separate ground contacts a legged animal stands on, at least: a bird's 2 feet; 3 of a four-legged animal's 4 or an
# insect's 6 (a hull face meets 3 of them when the feet are not all level).
FEET_AT_LEAST = {"bird": 2, "four-legged": 3, "insect": 3, "spider": 3}
# A point within this share of the animal's largest extent above the ground touches it; contacts nearer each other
# than CONTACTS_APART are one.
CONTACT_SHARE = 0.01
CONTACTS_APART_SHARE = 0.03
# A foot is small: each contact at most this share of the largest extent across. A wing or a side lying on the ground
# is a long contact (the robin on its side: 0.25; on its feet: 0.05). An insect's or a spider's foot is a leg's tip:
# the honeybee as made stood on its tail and its wing tips, contacts 0.06 across; on its legs, 0.015.
LARGEST_FOOT_SHARE = {"bird": 0.08, "four-legged": 0.08, "insect": 0.03, "spider": 0.03}
# Standing on its feet, little of an animal is near the ground: the surface within LOW_BAND_SHARE of it at most
# LOW_AREA_SHARE of the whole (the robin on its feet: 0.5 %, on its side: 9 %; the honeybee on its legs: 3 %, on its
# back with its wings on the ground: 23 %).
LOW_BAND_SHARE = 0.04
LOW_AREA_SHARE = 0.05
# The underside faces away from the viewer and down the picture: a resting direction more than this toward the viewer
# or up the picture is not one the picture can have shown from above it.
MOST_TOWARD_VIEW = 0.25
# A flat animal's broad face: its resting direction within this angle of its thinnest principal axis.
BROAD_FACE_DEG = 35.0
# Stable poses less likely than this are not chosen.
LEAST_SHARE = 0.01
MADE_DOWN = np.array([0.0, -1.0, 0.0])
PICTURE_UP = np.array([0.0, 1.0, 0.0])


def contacts(corners, triangles, down):
    """Where the shape meets the ground when `down` points to it: (the number of separate contacts, each contact's
    largest extent across as a share of the shape's largest extent, the share of the surface near the ground)."""
    turned = corners @ lying.turning(down).T
    height = turned[:, 1] - turned[:, 1].min()
    size = float(np.ptp(corners, axis=0).max())
    touching = np.nonzero(height <= CONTACT_SHARE * size)[0]
    flat = turned[touching][:, [0, 2]]
    pairs = cKDTree(flat).query_pairs(CONTACTS_APART_SHARE * size, output_type="ndarray")
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(touching), len(touching)))
    count, label = connected_components(graph, directed=False)
    across = [float(np.ptp(flat[label == k], axis=0).max()) / size for k in range(count)]
    a, b, c = (corners[triangles[:, k]] for k in range(3))
    areas = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    low = height[triangles].mean(1) <= LOW_BAND_SHARE * size
    return count, across, float(areas[low].sum() / max(areas.sum(), 1e-12))


def on_its_feet(plan, corners, triangles, down):
    """Whether the shape set down along `down` stands on separate feet, as many as its body plan has at least."""
    count, across, low_area = contacts(corners, triangles, down)
    feet = sum(1 for width in across if width <= LARGEST_FOOT_SHARE[plan])
    return count >= FEET_AT_LEAST[plan] and feet == count and low_area <= LOW_AREA_SHARE


def seen_from_above(down):
    """Whether a resting direction is one a picture painted from the side or above can have: the underside away from
    the viewer (-Z) and not up the picture (+Y)."""
    return float(down @ lying.TOWARD_VIEWER) <= MOST_TOWARD_VIEW and float(down @ PICTURE_UP) <= MOST_TOWARD_VIEW


def principal_axes(corners):
    """The shape's principal axes (rows, widest first) and its extent along each."""
    spread = corners - corners.mean(0)
    axes = np.linalg.svd(spread, full_matrices=False)[2]
    return axes, np.ptp(spread @ axes.T, axis=0)


def _angle_deg(a, b):
    return float(np.degrees(np.arccos(np.clip(abs(float(a @ b)), -1.0, 1.0))))


def resting_down(subject, corners, triangles):
    """(the direction to turn down, or None to keep the made pose; whether the ground fits the pose; why)."""
    plan = subject.plan
    if plan == "fish":
        return None, True, "a fish keeps its picture's up: upright as it swims, no ground under it"
    if plan in TALL_PLANS:
        # Never turned (the tuning makes, 19 Nov 2026): a robin, a crow and a duck made upright had feet wider than a
        # foot's limit, and the turn to a pose that "stood on its feet" laid them on their breasts, beak and toe tips
        # read as feet. A tall animal is made standing; its made pose is the best guess there is.
        if on_its_feet(plan, corners, triangles, MADE_DOWN):
            return None, True, "made standing on its feet: kept as made"
        return None, False, "a four-legged animal or a bird is never turned: kept as made"
    if plan in LEGGED_PLANS and on_its_feet(plan, corners, triangles, MADE_DOWN):
        return None, True, "made standing on its feet: kept as made"
    thinnest = principal_axes(corners)[0][-1]
    if _angle_deg(thinnest, PICTURE_UP) <= BROAD_FACE_DEG:
        return None, plan not in LEGGED_PLANS, "made lying on its broad face: kept as made"
    poses = [p for p in lying.stable_poses(corners, triangles)
             if p["share"] >= LEAST_SHARE and seen_from_above(p["down"])
             and _angle_deg(p["down"], thinnest) <= BROAD_FACE_DEG]
    if not poses:
        return None, False, "no stable pose on its broad face with its underside away from the viewer: kept as made"
    down = poses[0]["down"]
    fitted = plan not in LEGGED_PLANS or on_its_feet(plan, corners, triangles, down)
    rests = "its legs" if plan in LEGGED_PLANS else "its belly"
    return down, fitted, f"laid on {rests}, its broad face, its back (which the picture saw) up"


def turned(subject, corners, triangles):
    """The animal turned to rest as its pose says, on the floor and centred: (corners, triangles, record); the record
    as `lying.laid`'s, with `fitted` (the ground meets it as its pose says) and `check` (the name it is shown by)."""
    down, fitted, why = resting_down(subject, corners, triangles)
    base = {"animal": True, "check": "which way is up", "plan": subject.plan, "fitted": bool(fitted)}
    if down is None:
        return corners, triangles, {**base, "laid": False, "turned_deg": 0.0, "words": why}
    rotation = lying.turning(down)
    turned_corners = corners @ rotation.T
    low, high = turned_corners.min(0), turned_corners.max(0)
    shift = -np.array([(low[0] + high[0]) / 2, low[1], (low[2] + high[2]) / 2])
    turned_deg = float(np.degrees(np.arccos(np.clip(float(down @ lying.DOWN), -1, 1))))
    record = {**base, "laid": True, "turned_deg": round(turned_deg, 2), "down": [round(float(x), 4) for x in down],
              "rotation": rotation.round(9).tolist(), "shift": [float(x) for x in shift],
              "words": f"{why}; turned {turned_deg:.0f}° from how it was made"}
    return turned_corners + shift, triangles, record
