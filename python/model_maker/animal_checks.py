"""Checks per body plan for an animal (docs/animals.md; the animals plan of 18 Nov 2026, A4): what the object checks
cannot see in an animal, measured on the shape as the finish judges it (at its true size, turned by `animal_up`,
standing on y = 0). Not called by the finish (`inspection.shape_checks`): none of these checks judges or refuses a
make; they are measured only where called on their own.

* **Ground contacts**: the separate places the surface meets the ground, counted on a thin slice above it; a legged
  animal stands on its feet (as many as its plan has, a few fused or hidden allowed), a fish or a snake meets it at
  one long stretch, never on separate feet.
* **Body clear of the ground**: a four-legged animal, a bird, an insect or a spider holds its body up on its legs;
  under its centre of mass there is open space.
* **Legs**: the limbs leaving the body, counted as separate pieces of a slice low between the ground and the body.
* **A fish**: upright (its thinnest extent across, not up) and thin.
* **A snake**: long and low, in one piece.
* **Stands on its feet** (an insect or a spider): the ground fitted to separate small feet, as `animal_up` fits it.
* **Left and right alike**: the mirrored surface near itself (a looser limit than an object's: a head may turn).
* A lizard has no plan check of its own yet (its belly and tail meet the ground beside its feet): only left and
  right.

Every limit is a share of the animal's own size or height, never metres: a ladybird 8 mm long is judged as a cow
2.6 m long (the object checks' absolute limits, a 1 mm contact band and 5 mm feet, would refuse every insect).
"""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from . import animal_up, lying
from . import object_checks as O
from .picture_checks import Check

LEGGED_PLANS = ("four-legged", "bird", "insect", "spider")
LEGS = {"four-legged": 4, "bird": 2, "insect": 6, "spider": 8}
# Plans whose ground fit (animal_up's feet) is a check.
GROUND_FIT_PLANS = ("insect", "spider")
# Surface samples (area-weighted, a fixed seed: the same shape measures the same).
SAMPLES = 150000
SEED = 0
# The ground slice: points within this share of the height above the lowest; points nearer each other than
# CONTACT_APART_SHARE of the size are one contact; a contact of fewer samples than LEAST_CONTACT_SAMPLES is a speck.
GROUND_BAND_SHARE = 0.02
CONTACT_APART_SHARE = 0.03
LEAST_CONTACT_SAMPLES = 20
# A legged animal's feet: at least this many separate contacts (legs that stand close or behind each other merge in
# the slice: the pig of the first look meets the ground at 2, a front pair and a hind pair; the crow's two feet at 1).
LEAST_FEET = {"four-legged": 2, "bird": 1, "insect": 4, "spider": 5}
# A foot is small: each contact at most this share of the size across (a body, a tail or a wing on the ground is long:
# the first look's sitting duck 20 %, the owl leaning on its tail 21 %; the crow's two feet together 15 %).
LARGEST_FOOT_SHARE = {"four-legged": 0.15, "bird": 0.17, "insect": 0.15, "spider": 0.15}
# Body clear: under the centre of mass (a column this share of the size wide) the lowest surface lies at least this
# share of the height above the ground.
CLEAR_COLUMN_SHARE = 0.05
LEAST_CLEARANCE_SHARE = {"four-legged": 0.2, "bird": 0.1, "insect": 0.05, "spider": 0.05}
# Legs: the separate pieces of a slice this share of the way up from the ground to the body's underside.
LEG_SLICE_SHARE = 0.4
LEG_SLICE_HALF_SHARE = 0.03
LEG_APART_SHARE = 0.02
LEAST_LEG_SAMPLES = 20
# Counted for these plans only: a bird's two legs stand close and merge with its low feathers in the slice (the crow
# of the first look read 1), so a bird is judged by its feet and its body's clearance.
LEAST_LEGS = {"four-legged": 3, "insect": 4, "spider": 5}
# A fish: its thinnest principal extent at most this share of its length, and that axis within this much of level
# (the cosine of its angle to up).
MOST_FISH_THICKNESS_SHARE = 0.35
MOST_FISH_THIN_AXIS_UP = 0.5
# A snake: its length at least this many times its height; one main piece.
LEAST_SNAKE_LENGTH_TO_HEIGHT = 4.0
# Left and right: the mirrored surface's mean distance at most this share of the size.
MOST_ANIMAL_MIRROR_SHARE = 0.05


def samples(corners, triangles, count=SAMPLES, seed=SEED):
    """Points spread evenly over the surface (by area)."""
    a, b, c = (corners[triangles[:, k]] for k in range(3))
    areas = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(triangles), count, p=areas / areas.sum())
    u, v = rng.random(count), rng.random(count)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    return a[pick] + u[:, None] * (b[pick] - a[pick]) + v[:, None] * (c[pick] - a[pick])


def pieces(flat, apart, least):
    """The separate pieces of a slice's points (x, z): each piece's extent across, largest first."""
    if len(flat) == 0:
        return []
    pairs = cKDTree(flat).query_pairs(apart, output_type="ndarray")
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(flat), len(flat)))
    count, label = connected_components(graph, directed=False)
    sizes = np.bincount(label, minlength=count)
    kept = [k for k in np.argsort(-sizes) if sizes[k] >= least]
    return [float(np.ptp(flat[label == k], axis=0).max()) for k in kept]


def body_measures(corners, triangles):
    """The measures every plan's checks read: size, height, ground contacts, clearance under the centre of mass, the
    legs' slice, the principal extents."""
    size = float(np.ptp(corners, axis=0).max())
    low = float(corners[:, 1].min())
    height = max(float(corners[:, 1].max()) - low, 1e-12)
    points = samples(corners, triangles)
    above = points[:, 1] - low
    ground = pieces(points[above <= GROUND_BAND_SHARE * height][:, [0, 2]], CONTACT_APART_SHARE * size,
                    LEAST_CONTACT_SAMPLES)
    centre = lying.centre_of_mass(corners, triangles)
    column = np.linalg.norm(points[:, [0, 2]] - centre[[0, 2]], axis=1) <= CLEAR_COLUMN_SHARE * size
    clearance = float(above[column].min()) / height if column.any() else 0.0
    leg_height = LEG_SLICE_SHARE * max(clearance, 0.0) * height
    band = LEG_SLICE_HALF_SHARE * height
    in_slice = np.abs(above - leg_height) <= band
    legs = pieces(points[in_slice][:, [0, 2]], LEG_APART_SHARE * size, LEAST_LEG_SAMPLES) if clearance > 0 else []
    spread = corners - corners.mean(0)
    axes = np.linalg.svd(spread, full_matrices=False)[2]
    extents = np.ptp(spread @ axes.T, axis=0)
    return {"size_m": round(size, 5), "height_share": round(height / size, 4),
            "contacts": len(ground), "contacts_across": [round(w / size, 4) for w in ground[:10]],
            "clearance_share": round(clearance, 4), "legs": len(legs),
            "legs_across": [round(w / size, 4) for w in legs[:10]],
            "thickness_share": round(float(extents[-1] / extents[0]), 4),
            "thin_axis_up": round(abs(float(axes[-1][1])), 4),
            "length_to_height": round(float(max(np.ptp(corners[:, 0]), np.ptp(corners[:, 2])) / height), 3)}


def legged_checks(plan, measures):
    feet = measures["contacts"]
    widest = max(measures["contacts_across"], default=0.0)
    checks = [
        Check("feet on the ground", feet, LEAST_FEET[plan], "contacts",
              feet >= LEAST_FEET[plan] and widest <= LARGEST_FOOT_SHARE[plan],
              f"meets the ground at {feet} separate places (a {plan} animal stands on at least {LEAST_FEET[plan]} "
              f"feet), the widest {widest:.0%} of its size across (a foot at most "
              f"{LARGEST_FOOT_SHARE[plan]:.0%})"),
        Check("body clear of the ground", measures["clearance_share"] * 100, LEAST_CLEARANCE_SHARE[plan] * 100,
              "% of height", measures["clearance_share"] >= LEAST_CLEARANCE_SHARE[plan],
              f"under its centre of mass the body is {measures['clearance_share']:.0%} of its height above the "
              f"ground (at least {LEAST_CLEARANCE_SHARE[plan]:.0%}: held up on its legs)"),
    ]
    if plan in LEAST_LEGS:
        checks.append(Check("legs", measures["legs"], LEAST_LEGS[plan], "legs", measures["legs"] >= LEAST_LEGS[plan],
                            f"{measures['legs']} separate limbs between the ground and the body (a {plan} animal "
                            f"has {LEGS[plan]}; at least {LEAST_LEGS[plan]} seen apart)"))
    return checks


def ground_fit_check(plan, corners, triangles):
    """An insect or a spider stands on separate feet as `animal_up` fits the ground to them (the animals plan, A3: no
    ground fit, refused)."""
    fitted = animal_up.on_its_feet(plan, corners, triangles, lying.DOWN)
    return Check("stands on its feet", float(fitted), 1.0, "", fitted,
                 "the ground meets it at separate small feet, as its pose says" if fitted else
                 "the ground does not meet it at separate small feet (on its body, its wings or its back)")


def fish_checks(measures):
    thin, up = measures["thickness_share"], measures["thin_axis_up"]
    return [
        Check("a fish, upright and thin", thin * 100, MOST_FISH_THICKNESS_SHARE * 100, "% of length",
              thin <= MOST_FISH_THICKNESS_SHARE and up <= MOST_FISH_THIN_AXIS_UP,
              f"its thinnest extent is {thin:.0%} of its length (at most {MOST_FISH_THICKNESS_SHARE:.0%}) and lies "
              f"{'across, upright' if up <= MOST_FISH_THIN_AXIS_UP else 'up and down: the fish lies on its side'}"),
    ]


def snake_checks(measures, whole):
    ratio = measures["length_to_height"]
    return [
        Check("a snake, long and low in one piece", ratio, LEAST_SNAKE_LENGTH_TO_HEIGHT, "x height",
              ratio >= LEAST_SNAKE_LENGTH_TO_HEIGHT and whole["main_share"] >= O.LEAST_MAIN_SHARE,
              f"{ratio:.1f} times as long as it is high (at least {LEAST_SNAKE_LENGTH_TO_HEIGHT:.0f}), its main "
              f"piece {whole['main_share']:.1%} of the surface"),
    ]


def mirror_checks(corners, triangles):
    share, turn, _, far = O.mirror_measure(corners, triangles)
    return {"share": share, "turn_deg": turn, "far_share": far}, [
        Check("left and right alike", share * 100, MOST_ANIMAL_MIRROR_SHARE * 100, "% of size",
              share <= MOST_ANIMAL_MIRROR_SHARE,
              f"mirrored across its best upright plane (turned {turn:.0f}°), the surface lies {share:.2%} of its size "
              f"from itself on average (at most {MOST_ANIMAL_MIRROR_SHARE:.0%}: a head may turn)")]


def measured(subject, corners, triangles):
    """The body plan's measures and checks for an animal: (measures, checks); nothing for anything else."""
    if subject.kind != "animal" or not subject.plan:
        return {}, []
    corners = np.asarray(corners, dtype=np.float64)
    triangles = np.asarray(triangles, dtype=np.int64)
    measures = body_measures(corners, triangles)
    plan = subject.plan
    checks = []
    if plan in LEGGED_PLANS:
        checks += legged_checks(plan, measures)
    if plan in GROUND_FIT_PLANS:
        checks.append(ground_fit_check(plan, corners, triangles))
    elif plan == "fish":
        checks += fish_checks(measures)
    elif plan == "snake":
        whole = O.wholeness(corners, triangles)
        checks += snake_checks(measures, whole)
    mirror, mirror_check = mirror_checks(corners, triangles)
    measures["mirror"] = {k: round(float(v), 4) for k, v in mirror.items()}
    checks += mirror_check
    return measures, checks
