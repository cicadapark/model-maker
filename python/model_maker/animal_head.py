"""The head of a made four-legged animal, measured on its shape: the nose, the head's joint, its width and length.

The whiskers' own landmarks (whiskers.landmarks) serve where they are found; an animal without whisker pads (a cow, a
goat) is measured the same way without the mouth and the pads."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


class NoHead(Exception):
    """The shape shows no head that can be measured; the words are for the report."""


def welded(corners, digits=7):
    """(the first corner at each place, each corner's place): corners at one place are one."""
    _, first, place = np.unique(np.round(corners, digits), axis=0, return_index=True, return_inverse=True)
    return first, place.ravel()


def _without_pads(corners, triangles, joints):
    joint, neck = joints["head"], joints["neck"]
    forward = np.array([1.0 if joint[0] > joints["spine_1"][0] else -1.0, 0, 0])
    length = np.linalg.norm(joint - neck)
    near = (np.linalg.norm(corners - joint, axis=1) < max(2.6 * length, 0.42 * np.ptp(corners[:, 1]))) & \
        ((corners - joint) @ forward > -0.3 * length)
    first, place = welded(corners)
    edges = place[triangles[near[triangles].all(1)]]
    graph = coo_matrix((np.ones(2 * len(edges)), (edges[:, [0, 1]].ravel(), edges[:, [1, 2]].ravel())),
                       (len(first), len(first)))
    _, piece = connected_components(graph, directed=False)
    kept = np.flatnonzero(near)
    if not len(kept):
        raise NoHead("no surface round the head joint")
    seed = kept[np.argmin(np.linalg.norm(corners[kept] - joint, axis=1))]
    head = kept[piece[place[kept]] == piece[place[seed]]]
    nose = corners[head[np.argmax(corners[head] @ forward)]]
    reach = np.linalg.norm(nose - joint)
    across = head[np.abs((corners[head] - joint) @ forward) < 0.35 * reach]
    if reach <= 0 or not len(across):
        raise NoHead("the head has no width at its joint")
    return {"forward": forward, "left": np.array([0, 0, -forward[0]]), "nose": nose, "head_joint": joint,
            "head_length": reach,
            # Ears that stand out sideways do not count.
            "head_width": min(float(np.ptp(corners[across, 2])), 0.6 * reach)}


def measured(corners, triangles, facing=None):
    """{"forward", "left", "nose", "head_joint", "neck_joint", "head_width", "head_length", ...}; NoHead when the
    skeleton cannot be fitted or no head is found. `facing`: the head's end where the side picture shows it, +1 or -1
    (skeleton_fitter.facing_by_eye)."""
    from . import whiskers
    from .skeleton_report import skeleton_of

    skeleton = skeleton_of(corners, triangles, facing)
    if "refused" in skeleton:
        raise NoHead(skeleton["refused"])
    joints = {name: np.asarray(place, float) for name, _, place in skeleton["bones"]}
    if not {"head", "neck", "spine_1"} <= set(joints):
        raise NoHead("the fitted skeleton has no head, neck or spine_1 joint")
    head = whiskers.landmarks(corners, triangles, joints)
    if "why" in head:
        head = _without_pads(corners, triangles, joints)
    head["neck_joint"] = joints["neck"]
    return head
