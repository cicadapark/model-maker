"""The painted views joined on the head, so that one face is seen.

Twelve views have painted the animal: six the whole of it, six its head alone, larger (head_pass.py). They paint an
eye or a nostril at slightly different places. With the rule for the body (each place from the view that sees it most
squarely, view_agreement.py) two views take turns in small pieces there, and a head has two pairs of eyes. So near the
head:

1. each place takes its paint from one view, chosen by a score that is smooth over the skin (`_views_chosen`);
2. a place the chosen view could not see keeps another view's detail in the chosen view's tone;
3. where a view without a right to it still painted a piece of a second nose, the front view's colour goes on, and the
   side views' own eyes are painted over with the fur round them, so that the front view's eyes are the only ones. When
   the side views see the eyes more squarely (at the sides of the head), theirs are the ones that stay: which way an
   animal is joined is measured on it (eye_match.py), its kind is not asked;
4. the views' borders are faded into each other, and each view gets one smooth change of tone so that two views agree
   where they meet (seam levelling, Lempitsky and Ivanov, 2007). The detail of each view stays.

Lengths are in head widths."""

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import cg
from scipy.spatial import cKDTree

from . import animal_head, eye_match, view_agreement
from .view_agreement import HEAD_VIEWS_FROM

# The head view that looks down on the crown.
HEAD_FROM_ABOVE = HEAD_VIEWS_FROM + 4
# How far from the head's joint the views are joined here, and the tones levelled.
JOIN_REACH, LEVEL_REACH = 1.7, 2.6
# The front view is preferred only where it looks well at the skin: beyond, its paint is stretched.
FRONT_FROM, FRONT_WHOLE = 0.50, 0.72
# Two views are faded into each other where their scores differ by less than this.
FADE = 0.5
# Two painted points this near lie on the same skin.
SAME_SKIN = 0.012
# Beside the nose bridge the front paint is laid on up to this far from where it ends.
WEDGE = 0.12
# The side view's own eye is painted over up to this far from its middle, with fur from so many times that behind it.
EYE_REACH, FUR_BEHIND = 0.15, 2.15
# That fur fades out over this share of the reach, and towards the nose from the second to the first of these.
EYE_RIM, EYE_AHEAD = 0.35, (0.11, 0.05)
# An eye comes whole from one view: up to the first of these from its middle, and from there less and less up to the
# second. The front view's score is raised or lowered there by this much, more than any lead a view can have.
EYE_KEPT, ONE_VIEW = (0.12, 0.17), 2.5
# Hair is laid on only where its patch has the colour of the fur round the eye: from this difference on none at all.
HAIR_UNLIKE, HAIR_FADE, MOST_HAIR = 0.32, 0.10, 0.17
POINT_ARRAYS = ("cloud_points", "cloud_normals", "cloud_colours", "cloud_from", "cloud_view")


def side_eyes(corners, head, eye, mask):
    """The side picture's eye as a point on the skin of each side of the head: [(point, the side's direction)].
    `eye`: its place as shares of the picture's width and height; `mask`: the picture's cut-out."""
    rows, columns = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
    low, high = corners.min(0), corners.max(0)
    x = low[0] + (eye[0] * mask.shape[1] - columns[0]) / (columns[-1] - columns[0]) * (high[0] - low[0])
    y = low[1] + (rows[-1] - eye[1] * mask.shape[0]) / (rows[-1] - rows[0]) * (high[1] - low[1])
    found = []
    for side in (1, -1):
        outward = head["left"] * side
        on_side = np.flatnonzero(((corners - head["nose"]) @ outward > 0)
                                 & (np.linalg.norm(corners - head["nose"], axis=1) < 1.5 * head["head_width"]))
        near = on_side[np.argsort(np.hypot(corners[on_side, 0] - x, corners[on_side, 1] - y))[:12]]
        found.append((np.array([x, y, np.median(corners[near, 2])]), outward))
    return found


def _smooth_step(values):
    values = values.clip(0, 1)
    return values ** 2 * (3 - 2 * values)


def _on_top_of_muzzle(points, facing, head):
    """The top of a long muzzle, which only the head view from above sees squarely. Without that view's paint there,
    the coarser view of the whole body from above shows as a patch."""
    from_nose = (points - head["nose"]) / head["head_width"]
    up, behind = from_nose[:, 1], -(from_nose @ head["forward"])
    return (np.abs(from_nose @ head["left"]) < 0.16) & (up > 0.02) & (up < 0.34) & \
        (behind > 0.04) & (behind < 0.8) & (facing > 0.6)


def _usable(paint, head, front, unused, side_way):
    """Which painted points may be used at all: a head view's only on the head (not down the neck and chest) and only
    where it does not see the skin at a grazing angle; none of a head view that is not used, but for the view from
    above on top of the muzzle when the front view keeps the eyes."""
    points = paint["cloud_points"].astype(float)
    view, width = paint["cloud_view"], head["head_width"]
    neck = head["head_joint"] - head["neck_joint"]
    up = (points - head["head_joint"]) @ (neck / np.linalg.norm(neck)) / width
    line = head["nose"] - head["head_joint"]
    along = ((points - head["head_joint"]) @ line / (line @ line)).clip(0, 1)
    off = np.linalg.norm(points - head["head_joint"] - along[:, None] * line, axis=1) / width
    on_head = np.maximum(_smooth_step((up + 0.25) / 0.30), _smooth_step((0.78 - off) / 0.26))
    facing = np.einsum("ij,ij->i", paint["cloud_normals"], paint["view_directions"][np.maximum(view, 0)]).clip(0, 1)
    of_head = view >= HEAD_VIEWS_FROM
    left_out = np.isin(view, list(unused))
    if not side_way:
        left_out &= ~((view == HEAD_FROM_ABOVE) & _on_top_of_muzzle(points, facing, head))
    return ~(left_out | (of_head & (on_head < 0.30)) | (of_head & (facing < 0.10)))


class _NearHead:
    """The painted points round the head and what the joining asks of them."""

    def __init__(self, paint, head, front, eyes_from):
        points = paint["cloud_points"].astype(float)
        self.head, self.front = head, front
        # Which view keeps the eyes ("side", "front"; None: the front view's, the side's painted over).
        self.eyes_from, self.side_way = eyes_from, eyes_from == "side"
        self.width = head["head_width"]
        view = paint["cloud_view"]
        near = np.linalg.norm(points - head["head_joint"], axis=1) < JOIN_REACH * self.width
        self.ids = np.flatnonzero(near & (view >= 0))
        self.points = points[self.ids]
        self.normals = paint["cloud_normals"][self.ids]
        self.view = view[self.ids]
        self.directions = paint["view_directions"]
        self.colours = paint["cloud_colours"].astype(float)[self.ids]
        self.views = np.unique(self.view)
        self.from_nose = (self.points - head["nose"]) / self.width
        self.facing = np.einsum("ij,ij->i", self.normals, self.directions[self.view])
        # Set by the choice of views: each view's smooth score, the view chosen, the points left out.
        self.scores = self.chosen = self.left_out = None

    def score_of(self, view):
        return self.scores[np.searchsorted(self.views, view)]

    def same_skin(self, of, near):
        """For the points `near`: the nearest of the points `of` on the same skin, and which have one."""
        apart, nearest = cKDTree(self.points[of]).query(self.points[near],
                                                        distance_upper_bound=SAME_SKIN * self.width)
        found = np.isfinite(apart)
        found[found] = np.einsum("ij,ij->i", self.normals[near][found], self.normals[of[nearest[found]]]) > 0.5
        return found, nearest


def _at_eyes(points, eyes, width):
    """For each of `eyes` (`side_eyes`) how much every point belongs to it: 1 at the eye, 0 beside it."""
    whole, none = EYE_KEPT
    return [np.clip((none - np.linalg.norm(points - eye, axis=1) / width) / (none - whole), 0, 1)
            for eye, _ in eyes if np.isfinite(eye).all()]


def _score(at, eyes):
    """How good each point's paint is: how squarely its view sees the skin, more for a head view, more for the view
    from the front, and at the eyes (`eyes`: their places) far more for the view that keeps them."""
    head = at.head
    line = head["nose"] - head["head_joint"]
    to_nose = np.clip(((at.points - head["head_joint"]) @ line / (line @ line) - 0.62) / 0.15, 0, 1)
    front_wins = np.clip((at.facing - FRONT_FROM) / (FRONT_WHOLE - FRONT_FROM), 0, 1)
    # Eyes that the side view sees better sit at the sides of the head: there the side view decides, at the nose the
    # front view.
    of_head = np.clip((at.facing - 0.20) / 0.25, 0, 1) + (at.view == at.front) * front_wins * \
        (to_nose if at.side_way else 1)
    score = at.facing + np.where(at.view >= HEAD_VIEWS_FROM, of_head, 0)
    for here in _at_eyes(at.points, eyes, at.width) if at.eyes_from else ():
        score = score + (at.view == at.front) * ONE_VIEW * (-here if at.side_way else here)
    return score


def _views_chosen(at, score):
    """Each view's score made smooth over the skin, the best view of each place, and the points left out: those the
    chosen view painted too."""
    low, cell = at.points.min(0) - 0.2 * at.width, 0.02 * at.width
    size = tuple(np.ceil((at.points.max(0) - low + 0.2 * at.width) / cell).astype(int))
    cells = np.ravel_multi_index(np.floor((at.points - low) / cell).astype(int).T, size)
    count = int(np.prod(size))

    def soft(values):
        return ndimage.gaussian_filter(values.reshape(size).astype(np.float32), 5, mode="constant")

    skin = np.maximum(soft((np.bincount(cells, minlength=count) > 0).astype(float)), 1e-4)
    at.scores = np.full((len(at.views), len(at.points)), -9.0)
    for k, view in enumerate(at.views):
        own = at.view == view
        many = np.bincount(cells[own], minlength=count)
        # Skin a view did not paint counts as 0 for it, so the border keeps away from the ragged end of its paint.
        mean = np.bincount(cells[own], score[own], count) / np.maximum(many, 1)
        at.scores[k] = ndimage.map_coordinates(soft(mean) / skin, ((at.points - low) / cell - 0.5).T, order=1,
                                               mode="nearest")
    at.chosen = at.views[at.scores.argmax(0)]
    at.left_out = np.zeros(len(at.points), bool)
    for view in at.views:
        own, others = np.flatnonzero(at.view == view), np.flatnonzero((at.chosen == view) & (at.view != view))
        if len(own) and len(others):
            covered, _ = at.same_skin(own, others)
            at.left_out[others[covered]] = True


def _in_chosen_tone(at):
    """The colours with every place hidden from its chosen view in that view's tone: the other view's detail stays."""
    before = at.colours
    sample = np.random.default_rng(1).random(len(at.points)) < 1 / 100
    hidden = (at.chosen != at.view) & ~at.left_out

    def tone(view, places):
        near = np.flatnonzero((at.view == view) & sample & ~at.left_out)
        apart, nearest = cKDTree(at.points[near]).query(places, k=min(60, len(near)))
        reach = 0.09 * at.width
        weight = np.exp(-(apart / reach) ** 2 + (apart[:, :1] / reach) ** 2)
        return (before[near][nearest] * weight[..., None]).sum(1) / weight.sum(1)[:, None], apart[:, 0]

    colours = before.copy()
    for view in at.views:
        for other in at.views:
            here = np.flatnonzero(hidden & (at.chosen == view) & (at.view == other))
            enough = ((at.view == view) & sample).sum() > 60 and \
                ((at.view == other) & sample & ~at.left_out).sum() > 60
            if other == view or not len(here) or not enough:
                continue
            wanted, away = tone(view, at.points[here])
            own, _ = tone(other, at.points[here])
            surer = np.clip((at.score_of(view)[here] - at.score_of(other)[here]) / 0.4, 0, 1)
            change = (wanted - own).clip(-0.28, 0.28)
            colours[here] += change * (surer * np.exp(-(away / (0.15 * at.width)) ** 2))[:, None]
    at.colours = colours


def _between_front_paint(at, places, front):
    """For the points `places` (1 yes, 0 no, soft): whether there is front paint on both sides at the same height,
    toward the middle and toward the cheek."""
    few = front[::4]
    sideways = at.from_nose @ at.head["left"]
    _, first, back = np.unique(np.floor(at.points[places] / (0.012 * at.width)).astype(np.int64), axis=0,
                               return_index=True, return_inverse=True)
    some = places[first]
    both = np.zeros(len(first))
    for k, near in enumerate(cKDTree(at.points[few]).query_ball_point(at.points[some], 0.20 * at.width)):
        near = few[np.asarray(near, int)]
        near = near[np.abs(at.from_nose[near, 1] - at.from_nose[some[k], 1]) < 0.06]
        outward = (sideways[near] - sideways[some[k]]) * np.sign(sideways[some[k]])
        both[k] = (outward < -0.015).sum() >= 3 and (outward > 0.015).sum() >= 3
    apart, nearest = cKDTree(at.points[some]).query(at.points[places], k=min(12, len(first)))
    weight = np.exp(-(apart / (0.025 * at.width)) ** 2) + 1e-9
    return (both[nearest] * weight).sum(1) / weight.sum(1)


def _wedge_filled(at):
    """Beside the nose bridge, between the eyes and the nose, the front view has no paint (it sees the skin too
    slanted) and a side view paints the nose or the other eye there: the colour of the front paint round it goes
    in. Returns how many points mostly changed."""
    off, head, width = at.from_nose, at.head, at.width
    others = (at.view >= HEAD_VIEWS_FROM) & (at.view != HEAD_FROM_ABOVE) | (off[:, 1] < 0.27)
    places = np.flatnonzero((at.view != at.front) & others & ~at.left_out & (np.abs(off @ head["left"]) < 0.26)
                            & (off[:, 1] > -0.05) & (off[:, 1] < 0.5))
    front = np.flatnonzero((at.view == at.front) & ~at.left_out
                           & (np.random.default_rng(4).random(len(at.points)) < 0.06))
    if not (len(front) > 200 and len(places)):
        return 0
    apart, nearest = cKDTree(at.points[front]).query(at.points[places], k=120, distance_upper_bound=0.30 * width)
    near = np.isfinite(apart[:, 0])
    with np.errstate(invalid="ignore"):      # a place with no front paint near: left as it is
        reach = np.maximum(apart[:, :1], 0.02 * width)
        weight = np.where(np.isfinite(apart), np.exp(-((apart - apart[:, :1]) / (0.6 * reach)) ** 2), 0)
    fill = (at.colours[front][np.minimum(nearest, len(front) - 1)] * weight[..., None]).sum(1) / \
        np.maximum(weight.sum(1), 1e-9)[:, None]
    sideways, up = np.abs(off[places] @ head["left"]), off[places, 1]
    much = np.clip((WEDGE * width - apart[:, 0]) / (0.3 * WEDGE * width), 0, 1) * \
        np.clip((0.26 - sideways) / 0.06, 0, 1) * np.clip((0.5 - up) / 0.08, 0, 1) * np.clip((up + 0.05) / 0.04, 0, 1)
    much = much * _between_front_paint(at, places, front)
    at.colours[places[near]] += (fill[near] - at.colours[places[near]]) * much[near][:, None]
    return int((much > 0.5).sum())


def _nose_filled(at, eyes):
    """Round the nose tip a side view or the view from above paints a second nose beside the front view's: there the
    front paint's colour goes on. On the wide muzzle of an animal joined the side's way only dark spots
    beside the nose, above the mouth, and never an eye (a pig's is that near). `eyes`: `side_eyes`. Returns how many
    points mostly changed."""
    width = at.width
    off = at.points - at.head["nose"]
    away = np.linalg.norm(off, axis=1) / width
    reach = 0.48 if at.side_way else 0.17
    places = np.flatnonzero((at.view != at.front) & ~at.left_out & (away < reach))
    front = np.flatnonzero((at.view == at.front) & ~at.left_out & (away < 1.5 * reach))
    front = front[np.random.default_rng(5).random(len(front)) < 0.25]
    if not (len(front) > 200 and len(places)):
        return 0
    apart, nearest = cKDTree(at.points[front]).query(at.points[places], k=40)
    weight = np.exp(-((apart - apart[:, :1]) / (0.6 * np.maximum(apart[:, :1], 0.012 * width))) ** 2)
    fill = (at.colours[front][nearest] * weight[..., None]).sum(1) / weight.sum(1)[:, None]
    much = np.clip((reach - away[places]) / (0.25 * reach), 0, 1) * \
        np.clip(((0.13 if at.side_way else 0.16) * width - apart[:, 0]) / (0.05 * width), 0, 1)
    if at.side_way:
        up = off[places, 1] / width
        darker = (fill - at.colours[places]).mean(1)
        much = much * np.clip((up + 0.04) / 0.04, 0, 1) * np.clip((0.24 - up) / 0.06, 0, 1) * \
            np.clip((darker - 0.04) / 0.08, 0, 1)
        for here in _at_eyes(at.points[places], eyes, width):
            much = much * (1 - here)
    at.colours[places] += (fill - at.colours[places]) * much[:, None]
    return int((much > 0.5).sum())


def _side_eyes_painted_over(at, eyes):
    """The side view paints its eye a little beside the front view's, and two eyes are seen on one side. Its own eye
    goes: the colour of the fur round it goes on, with the hair of the patch behind it. `eyes`: `side_eyes`. Returns
    how many points were painted over on each side."""
    head, width = at.head, at.width
    changed = []
    for eye, outward in eyes:
        # Seen straight from that side.
        from_eye = at.points - eye
        from_eye = from_eye - (from_eye @ outward)[:, None] * outward
        away = np.linalg.norm(from_eye, axis=1) / width
        others = ((at.points - head["nose"]) @ outward > 0) & (at.normals @ outward > -0.2) & \
            (at.view != at.front) & ~at.left_out
        places = np.flatnonzero(others & (away < EYE_REACH))
        beyond = others & (away > 1.02 * EYE_REACH)
        fur, hair = np.flatnonzero(beyond & (away < 2.1 * EYE_REACH)), np.flatnonzero(beyond & (away < 3.6 * EYE_REACH))
        if len(fur) < 300 or len(places) < 20:
            changed.append(0)
            continue
        apart, nearest = cKDTree(from_eye[fur]).query(from_eye[places], k=200)
        weight = np.exp(-((apart - apart[:, :1]) / (0.05 * width)) ** 2)
        colour = (at.colours[fur][nearest] * weight[..., None]).sum(1) / weight.sum(1)[:, None]
        # The hair: how the patch behind the eye differs from its own mean colour.
        behind = -head["forward"] + (head["forward"] @ outward) * outward
        patch = from_eye[places] + behind / np.linalg.norm(behind) * FUR_BEHIND * EYE_REACH * width
        gap, source = cKDTree(from_eye[hair]).query(patch)
        few = hair[np.random.default_rng(7).random(len(hair)) < 0.2]
        _, nearest = cKDTree(from_eye[few]).query(patch, k=min(60, len(few)))
        patch_colour = at.colours[few][nearest].mean(1)
        # None where the patch is another colour (a stripe, a spot, an ear) or no paint is there.
        alike = np.clip((HAIR_UNLIKE - np.abs(patch_colour - colour).max(1)) / HAIR_FADE, 0, 1) * \
            np.clip(1 - gap / (0.03 * width), 0, 1)
        _, nearest = cKDTree(from_eye[places]).query(from_eye[places], k=min(60, len(places)))
        alike = alike[nearest].mean(1)
        colour = colour + (at.colours[hair][source] - patch_colour).clip(-MOST_HAIR, MOST_HAIR) * alike[:, None]
        ahead = from_eye[places] @ -(behind / np.linalg.norm(behind)) / width
        much = np.clip((EYE_REACH - away[places]) / (EYE_RIM * EYE_REACH), 0, 1)
        much = _smooth_step(much * np.clip((EYE_AHEAD[0] - ahead) / (EYE_AHEAD[0] - EYE_AHEAD[1]), 0, 1))
        at.colours[places] += (colour - at.colours[places]) * much[:, None]
        changed.append(len(places))
    return changed


def _nostrils_painted_over(at, nostrils):
    """The places of the shape's own nostrils, closed before the paint, in the skin colour of the front paint round
    them: a side view may have painted a nostril there again."""
    front = np.flatnonzero((at.view == at.front) & ~at.left_out)
    front = front[np.random.default_rng(6).random(len(front)) < 0.25]
    for nostril in nostrils:
        away = np.linalg.norm(at.points - nostril, axis=1) / at.width
        near = front[np.linalg.norm(at.points[front] - nostril, axis=1) < 0.22 * at.width]
        places = np.flatnonzero((away < 0.13) & (at.view != at.front) & ~at.left_out)
        if len(near) < 100 or not len(places):
            continue
        light = at.colours[near].mean(1)
        lighter = light > np.percentile(light, 40)
        skin = np.median(at.colours[near[lighter] if lighter.any() else near], 0)
        much = np.clip((0.13 - away[places]) / 0.05, 0, 1)
        at.colours[places] += (skin - at.colours[places]) * much[:, None]


def _borders_faded(at):
    """A narrow soft border: the two views' paint faded into each other. Returns the new colours."""
    order = np.sort(at.scores, 0)
    lead, second = order[-1] - order[-2], at.views[np.argsort(at.scores, 0)[-2]]
    faded = at.colours.copy()
    at_border = (at.view == at.chosen) & (lead < FADE)
    for view in at.views:
        own, others = np.flatnonzero(at.view == view), np.flatnonzero(at_border & (second == view))
        if not (len(own) and len(others)):
            continue
        found, nearest = at.same_skin(own, others)
        here = others[found]
        share = (0.5 + 0.5 * lead[here] / FADE)[:, None]
        faded[here] = share * at.colours[here] + (1 - share) * at.colours[own[nearest[found]]]
    return faded


def _one_view_a_place(paint, head, front, eyes_from, eyes, over, nostrils, record):
    at = _NearHead(paint, head, front, eyes_from)
    _views_chosen(at, _score(at, eyes))
    _in_chosen_tone(at)
    if not at.side_way:
        record["wedge_points"] = _wedge_filled(at)
    record["nose_points"] = _nose_filled(at, eyes)
    if over:
        record["side_eye_points"] = _side_eyes_painted_over(at, over)
    if at.side_way and len(nostrils):
        _nostrils_painted_over(at, nostrils)
    at.colours = at.colours.clip(0, 1)
    colours = paint["cloud_colours"].astype(float).clip(0, 1)
    colours[at.ids] = _borders_faded(at) if len(at.views) > 1 else at.colours
    keep = np.ones(len(colours), bool)
    keep[at.ids[at.left_out]] = False
    chosen = np.zeros(len(colours), bool)
    chosen[at.ids] = True
    out = dict(paint, cloud_colours=colours.astype(np.float32), chosen=chosen)
    for name in (*POINT_ARRAYS, "chosen"):
        out[name] = out[name][keep]
    record["points_left_out"] = int(at.left_out.sum())
    return out


def _seams_levelled(paint, head, cell=0.03, stiff=8.0, most=0.12):
    """One smooth change of colour for each view's own skin, so that two views agree where they meet. The skin is cut
    into cells of `cell`; `stiff`: how much more smoothness counts than agreement; `most`: the largest step a pair of
    cells may ask for."""
    points, view = paint["cloud_points"].astype(float), paint["cloud_view"]
    colours, width = paint["cloud_colours"].astype(float), head["head_width"]
    from_joint = np.linalg.norm(points - head["head_joint"], axis=1) / width
    near = np.flatnonzero((from_joint < LEVEL_REACH) & (view >= 0))
    places = (points[near] - points[near].min(0)) / (cell * width)
    cells = np.floor(places).astype(np.int64) + 3
    side = int(cells.max()) + 4
    code = ((cells[:, 0] * side + cells[:, 1]) * side + cells[:, 2]) * 16 + view[near]
    nodes, node_of, many = np.unique(code, return_inverse=True, return_counts=True)
    count = len(nodes)

    def mean(values):
        return np.stack([np.bincount(node_of, values[:, k], count) for k in range(3)], 1) / many[:, None]

    colour, normal, node_view = mean(colours[near]), mean(paint["cloud_normals"][near]), nodes % 16
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)
    base = nodes // 16
    of_view = {v: (np.flatnonzero(node_view == v), base[node_view == v]) for v in np.unique(node_view)}
    same, seam = [], []      # pairs of cells: neighbours in one view; the same skin in two views
    steps = range(-2, 3)
    for dx, dy, dz in ((a, b, c) for a in steps for b in steps for c in steps):
        move = (dx * side + dy) * side + dz
        for v, (ids, codes) in of_view.items():
            at = np.minimum(np.searchsorted(codes, base + move), len(codes) - 1)
            one = np.flatnonzero(codes[at] == base + move)
            other = ids[at[one]]
            alike = (normal[one] * normal[other]).sum(1) > 0.4
            one, other = one[alike], other[alike]
            own = node_view[one] == v
            if max(abs(dx), abs(dy), abs(dz)) == 1:
                same.append(np.stack([one[own], other[own]], 1))
            seam.append(np.stack([one[~own], other[~own]], 1))
    same, seam = np.concatenate(same), np.concatenate(seam)
    joined = coo_matrix((np.ones(len(same)), (same[:, 0], same[:, 1])), shape=(count, count)).tocsr()
    joined = joined + diags(np.full(count, 1.0))
    smoother = diags(1 / np.asarray(joined.sum(1)).ravel()) @ joined
    tone = colour.copy()
    for _ in range(4):      # the tone, not a spot or a line
        tone = smoother @ tone
    one, other = seam[seam[:, 0] < seam[:, 1]].T
    step = tone[other] - tone[one]
    sure = 1 / (1 + (np.abs(step).max(1) / 0.10) ** 4)
    wanted = step.clip(-most, most) * sure[:, None]
    row = np.arange(len(one))
    agree = coo_matrix((np.r_[sure, -sure], (np.r_[row, row], np.r_[one, other])), shape=(len(one), count)).tocsr()
    first, second = same[same[:, 0] < same[:, 1]].T
    row = np.arange(len(first))
    even = coo_matrix((np.r_[np.ones(len(first)), -np.ones(len(first))], (np.r_[row, row], np.r_[first, second])),
                      shape=(len(first), count)).tocsr()
    system = agree.T @ agree + stiff * (even.T @ even) + diags(np.full(count, 0.02))
    change = np.stack([cg(system, agree.T @ wanted[:, k], rtol=1e-4, maxiter=600)[0] for k in range(3)], 1)
    # Between the cells the change is read smoothly, from the nearest cells of the same view.
    new = colours[near].copy()
    middles = np.stack([base // side // side, base // side % side, base % side], 1) + 0.5
    for v, (ids, _) in of_view.items():
        own = np.flatnonzero(view[near] == v)
        apart, nearest = cKDTree(middles[ids]).query(places[own] + 3, k=min(8, len(ids)))
        nearest, apart = nearest.reshape(len(own), -1), apart.reshape(len(own), -1)
        weight = np.exp(-apart ** 2 / 1.5)
        new[own] += (weight[..., None] * change[ids][nearest]).sum(1) / weight.sum(1)[:, None]
    fade = np.clip((LEVEL_REACH - from_joint[near]) / 0.5, 0, 1)[:, None]
    colours[near] += (new - colours[near]) * fade
    left = tone[other] + change[other] - tone[one] - change[one]

    def mean_step(difference):
        return round(float((np.abs(difference) * sure[:, None]).sum() / max(sure.sum(), 1e-9) / 3), 4)

    return dict(paint, cloud_colours=colours.clip(0, 1).astype(np.float32)), \
        {"seam_step_before": mean_step(step), "seam_step_after": mean_step(left)}


def _second_eye(one, matched, of_picture):
    """Where the side view's paint would stay as a second eye beside `one`: [(place, outward)], or []. It is where that
    view shows an eye; for an eye not `matched` but set at a mirrored place, else where the side picture has its eye."""
    if one.second is not None:
        return [(one.second, one.outward)]
    if any(one is found for found in matched):
        return []
    return [(place, outward) for place, outward in of_picture if outward @ one.outward > 0]


def joined(paint, corners, triangles, eye=None, mask=None, nostrils=(), matched=(), facing=None):
    """(the paint with one view for each place of the head, a record). `paint`: the arrays of a job's painted.npz with
    head views; `eye`, `mask`: the side picture's eye (shares of its size) and its cut-out; `nostrils`: the places of
    the shape's nostrils closed before the paint; `matched`: the eyes as eye_match.found gives them. They say which view
    keeps the eyes, and with that the whole way of joining: the front view's way fills the corner between eye and nose,
    the side view's way keeps the wide muzzle. Without a sure one the front view keeps them when it shows a pair, with
    the side view's eyes painted over; else the side view does. `facing`: the head's end (animal_head.measured)."""
    paint = {name: np.asarray(paint[name]) for name in paint}
    head = animal_head.measured(corners, triangles, facing)
    better = eye_match.front_sees_better(matched)
    if better is None:
        eyes_from = None if eye_match.pair_in_front(matched, head) else "side"
    else:
        eyes_from = "front" if better > 0 else "side"
    front = view_agreement.head_front(paint["cloud_points"].astype(float), paint["cloud_view"],
                                      paint["view_directions"])
    unused = view_agreement.unused_head_views(paint["view_directions"], front)
    keep = _usable(paint, head, front, unused, eyes_from == "side")
    for name in POINT_ARRAYS:
        paint[name] = paint[name][keep]
    paint["cloud_colours"] = paint["cloud_colours"].astype(float).clip(0, 1).astype(np.float32)
    eyes = side_eyes(corners, head, eye, mask) if eye is not None else []
    record = {"points_kept": round(float(keep.mean()), 3), "eyes": eye_match.record_of(matched, head["head_width"]),
              "front_sees_eyes_better": None if better is None else round(better, 3)}
    # The side view's eyes that are painted over: with no sure eye both, with one those that would stay as a second eye.
    over = eyes if eyes_from is None else []
    if eyes_from == "front":
        both = eye_match.on_both_sides(matched, head, corners)
        at_side = [_second_eye(one, matched, eyes) for one in both]
        over = sum(at_side, [])
        eyes = [(one.front, one.outward) for one in both]
        paint = eye_match.moved(paint, [one for one, second in zip(both, at_side) if not second], front,
                                head["head_width"])
    record["eyes_from"] = eyes_from or "front, the side's painted over"
    paint = _one_view_a_place(paint, head, front, eyes_from, eyes, over, nostrils, record)
    paint, levelled = _seams_levelled(paint, head)
    return paint, {**record, **levelled}
