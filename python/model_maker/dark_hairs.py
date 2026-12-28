"""Thin dark whiskers on light fur (a dog's, a fox's), looked for when `picture_whiskers.first_marks` shows few.

Those whiskers are hardly darker than the fur beside them, and fur has many short lines. So a hair here is a thin line
darker than the fur on BOTH of its sides, not wide, nearly straight, that runs outward or down from the muzzle.
Pieces seen only in front of the backdrop are led back to the muzzle. The side where more is seen counts for both: a
whisker has its twin. A cat's whiskers can be white in front of dark and dark in front of light, so for a cat both
are looked for."""

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

# The angles a short line is looked for at, and the bins that keep crossing hairs apart.
ANGLES = 24
BINS = 8
HALF_LENGTH, BESIDE = 7, 5
MOST_A_SIDE = 12
# Fewer than this on the better side are not used.
LEAST_A_SIDE = 3
# A dog's line shorter than this share of its longest one is left out: fur, a small hair or a piece of another whisker.
SHORT_OF_LONGEST = 0.5


class _Face:
    """The head's picture and the places a whisker can be."""

    def __init__(self, picture, nose, width):
        self.rgb = np.asarray(picture.convert("RGB")).astype(np.float32)
        self.nose, self.width, self.side = nose, width, len(self.rgb)
        self.light = ndimage.gaussian_filter(self.rgb @ [0.3, 0.59, 0.11], 0.8)
        y, x = np.mgrid[:self.side, :self.side].astype(np.float32)
        self.backdrop = self._backdrop()
        self.sign = np.sign(x - nose[0])
        out, down = np.abs(x - nose[0]) / width, (y - nose[1]) / width
        on_face = (out > 0.10) & (out < 0.50) & (down > -0.10) & (down < 0.30) & ~self.backdrop
        off_face = ndimage.binary_erosion(self.backdrop, iterations=3) & (out < 1.1) & (down > -0.35) & (down < 0.45)
        self.zone = on_face | off_face

    def _backdrop(self):
        colour = np.median(self.rgb[:self.side // 12].reshape(-1, 3), 0)
        soft = np.stack([ndimage.gaussian_filter(self.rgb[..., c], 5) for c in range(3)], -1)

        def hue(z):
            return z - z.mean(-1, keepdims=True)

        plain = (np.abs(hue(soft) - hue(colour)).max(-1) < 9) & (np.abs(soft.mean(-1) - colour.mean()) < 45)
        label, _ = ndimage.label(ndimage.binary_opening(plain, iterations=6))
        at_edge = np.unique(np.r_[label[0], label[:, 0], label[:, -1]])
        return np.isin(label, at_edge[at_edge > 0])


def _darker_lines(light):
    """(how much darker a short line through each place is than both of its neighbours, its angle)."""
    best = np.full(light.shape, -99.0, np.float32)
    angles = np.zeros(light.shape, np.float32)
    middle = HALF_LENGTH + 1
    for angle in np.arange(ANGLES) * np.pi / ANGLES:
        kernel = np.zeros((2 * HALF_LENGTH + 3,) * 2, np.float32)
        for step in np.linspace(-HALF_LENGTH, HALF_LENGTH, 2 * HALF_LENGTH + 1):
            kernel[int(round(middle + step * np.sin(angle))), int(round(middle + step * np.cos(angle)))] = 1
        mean = ndimage.correlate(light, kernel / kernel.sum(), mode="nearest")
        across = np.array([np.cos(angle), -np.sin(angle)]) * BESIDE
        darker = np.minimum(ndimage.shift(mean, across, order=1, mode="nearest"),
                            ndimage.shift(mean, -across, order=1, mode="nearest")) - mean
        better = darker > best
        best[better] = darker[better]
        angles[better] = angle
    return best, angles


def _hair(face, box, inside, darker):
    """The hair a patch of line places holds (its strength, places from the muzzle outward), or None."""
    y, x = np.nonzero(inside)
    weight = darker[y, x]
    y, x = y + box[0].start, x + box[1].start
    centre = np.array([np.average(x, weights=weight), np.average(y, weights=weight)])
    off = np.stack([x, y], 1) - centre
    _, axes = np.linalg.eigh((off * weight[:, None]).T @ off / weight.sum())
    along = axes[:, 1]
    side = 1 if centre[0] > face.nose[0] else -1
    if not along[0] * side + 0.6 * along[1] > 0:
        along = -along
    across = np.array([-along[1], along[0]])
    t, bend = off @ along, off @ across
    length = np.ptp(t)
    curve = np.polyfit(t, bend, 2 if length > 24 else 1, w=np.sqrt(weight))
    miss = np.sqrt(np.average((np.polyval(curve, t) - bend) ** 2, weights=weight))
    wide = inside.sum() / max(length, 1)
    if length < 0.035 * face.width or wide > 8 or miss > 2.2:
        return None
    at = np.linspace(t.min(), t.max(), max(6, int(length / 3)))
    places = centre + at[:, None] * along + np.polyval(curve, at)[:, None] * across
    return {"side": side, "places": places, "backdrop": bool(face.backdrop[int(centre[1]), int(centre[0])]),
            "strength": float(np.median(weight)), "length": length / face.width}


def _hairs_in(face, light):
    darker, angles = _darker_lines(light)
    outward = np.degrees(np.arctan2(np.sin(angles), np.cos(angles) * face.sign))
    outward = (outward + 90) % 180 - 90      # 0 straight out, more is down; a line has no front or back
    noise = np.median(np.abs(darker[face.zone & ~face.backdrop]))
    strong = np.where(face.backdrop, 5.0, np.maximum(9.0, 4 * noise))
    weak = np.where(face.backdrop, 2.2, np.maximum(5.0, 2 * noise))
    lines = (darker > weak) & face.zone & ((outward > -35) | (outward < -86))
    found = []
    for k in range(BINS):
        turn = np.abs((angles - k * np.pi / BINS + np.pi / 2) % np.pi - np.pi / 2) < np.pi / 7
        label, _ = ndimage.label(lines & turn, np.ones((3, 3)))
        for number, box in enumerate(ndimage.find_objects(label), 1):
            inside = label[box] == number
            patch = darker[box] * inside
            if inside.sum() < 14 or (patch - strong[box] * inside).max() < 0:
                continue
            hair = _hair(face, box, inside, patch)
            if hair is not None:
                found.append(hair)
    return found


def _once(face, hairs):
    """The same hair seen in two directions counts once."""
    taken, kept = np.zeros((face.side, face.side), bool), []
    for hair in sorted(hairs, key=lambda h: -h["length"] * h["strength"]):
        x, y = hair["places"].round().astype(int).T.clip(0, face.side - 1)
        if taken[y, x].mean() > 0.4:
            continue
        own = np.zeros_like(taken)
        own[y, x] = True
        taken |= ndimage.binary_dilation(own, iterations=4)
        kept.append(hair)
    return kept


def _one_bow(places, width):
    """The places on one smooth bow, or None when they do not lie on one."""
    centre = places.mean(0)
    axes = np.linalg.svd(places - centre, full_matrices=False)[2]
    along, across = (places - centre) @ axes[0], (places - centre) @ axes[1]
    curve = np.polyfit(along, across, 2)
    if not np.abs(np.polyval(curve, along) - across).max() < 0.012 * width:
        return None
    at = np.linspace(along[0], along[-1], len(places))
    return centre + at[:, None] * axes[0] + np.polyval(curve, at)[:, None] * axes[1]


def _joined(face, hairs):
    """Two pieces of one hair joined: the end of one leads to the start of the next."""
    done = []
    for hair in sorted(hairs, key=lambda h: abs(h["places"][0, 0] - face.nose[0])):
        start = hair["places"][3] - hair["places"][0]
        for other in done:
            end = other["places"][-1] - other["places"][-4]
            gap = hair["places"][0] - other["places"][-1]
            apart = np.linalg.norm(gap)
            if other["side"] != hair["side"] or not 0 < apart < 0.07 * face.width:
                continue
            if not (gap @ end / apart / np.linalg.norm(end) > 0.95
                    and start @ end / np.linalg.norm(start) / np.linalg.norm(end) > 0.85):
                continue
            both = _one_bow(np.vstack([other["places"], hair["places"]]), face.width)
            if both is not None:
                other["places"] = both
                break
        else:
            done.append(hair)
    return done


def size_of(places):
    return np.linalg.norm(np.diff(places, axis=0), axis=1).sum()


def _starts_on_pad(face, hair):
    """Beside the nose, above the mouth, leaving outward or down, not up along the bridge."""
    places = hair["places"]
    out, down = abs(places[0, 0] - face.nose[0]) / face.width, (places[0, 1] - face.nose[1]) / face.width
    leaving = places[min(4, len(places) - 1)] - places[0]
    steep = np.degrees(np.arctan2(leaving[1], leaving[0] * hair["side"]))
    return 0.10 < out < 0.29 and -0.07 < down < 0.13 and -30 < steep < 80 and size_of(places) / face.width > 0.045


def _led_back(face, hair):
    """A hair seen only in front of the backdrop, led back to the muzzle's upper corner; how many places that adds
    is kept, as they are not in the picture."""
    places, nose, width = hair["places"], face.nose, face.width
    root = np.array([nose[0] + hair["side"] * 0.22 * width, min(places[0, 1] + 0.04 * width, nose[1] + 0.06 * width)])
    t = np.linspace(0, 1, 24)[:, None]
    along = (places[3] - places[0]) / np.linalg.norm(places[3] - places[0])
    middle = places[0] - along * np.linalg.norm(places[0] - root) * 0.5
    back = (1 - t) ** 2 * root + 2 * t * (1 - t) * middle + t ** 2 * places[0]
    return dict(hair, places=np.vstack([back, places[1:]]), led=True)


def _no_doubles(face, hairs):
    """Two lines along one hair (its light and its dark edge) count once."""
    kept = []
    for hair in sorted(hairs, key=lambda h: -float(size_of(h["places"]))):
        if not any(k["side"] == hair["side"] and np.mean(np.linalg.norm(
                k["places"][None] - hair["places"][:, None], axis=2).min(1)) < 0.014 * face.width for k in kept):
            kept.append(hair)
    return kept


def _cross(one, other):
    """Whether two lines of places cross."""
    a, a_next, b, b_next = one[:-1, None], one[1:, None], other[None, :-1], other[None, 1:]

    def turn(u, v):
        return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]

    return bool(((turn(a_next - a, b - a) * turn(a_next - a, b_next - a) < 0)
                 & (turn(b_next - b, a - b) * turn(b_next - b, a_next - b) < 0)).any())


def _clear_of_each_other(face, hairs):
    """Whiskers lie side by side: of two hairs that cross, the clearer one stays. Below the nose a whisker hangs, so a
    line that rises from there is fur."""
    kept = []
    for hair in sorted(hairs, key=lambda h: -h["strength"] * size_of(h["places"])):
        places = hair["places"]
        run, drop = places[-1] - places[0]
        rises = np.degrees(np.arctan2(-drop, run * hair["side"]))
        if (places[0, 1] - face.nose[1]) / face.width > 0.03 and rises > 5:
            continue
        # A little longer than seen: two that nearly touch cross too.
        longer = np.vstack([places, places[-1] + (places[-1] - places[-3]) * 0.5])
        if not any(k["side"] == hair["side"] and _cross(k["places"], longer) for k in kept):
            kept.append(hair)
    return kept


def _without_short_lines(hairs):
    """A dog's whiskers without the short lines; the longest LEAST_A_SIDE always stay."""
    hairs = sorted(hairs, key=lambda h: -size_of(h["places"]))
    return [h for i, h in enumerate(hairs)
            if i < LEAST_A_SIDE or size_of(h["places"]) >= SHORT_OF_LONGEST * size_of(hairs[0]["places"])]


def _taken_off(clean, hairs, side):
    """Every hair found taken off the clean picture: the fur's middle colour, with the grain of the fur beside it."""
    drawn = Image.new("L", (side, side))
    draw = ImageDraw.Draw(drawn)
    for hair in hairs:
        places = hair["places"][23:] if hair.get("led") else hair["places"]
        draw.line([tuple(place) for place in places], fill=255, width=7)
    mask = np.asarray(drawn) > 0
    colour = np.stack([ndimage.median_filter(clean[..., c], 15) for c in range(3)], -1)
    grain = clean - np.stack([ndimage.gaussian_filter(clean[..., c], 5) for c in range(3)], -1)
    grain = np.roll(grain, (0, 11), (0, 1))
    soft = ndimage.gaussian_filter(mask.astype(np.float32), 1.2)[..., None].clip(0, 1)
    soft = np.maximum(soft, mask[..., None])
    done = clean * (1 - soft) + (colour + grain.clip(-12, 12)) * soft
    return Image.fromarray(done.clip(0, 255).round().astype(np.uint8))


def found_and_removed(picture, clean, nose, width, light_too, long_too=True):
    """(the whiskers of both sides, or None when too few are seen; the clean picture without any of these hairs).
    `picture`: the head as painted; `clean`: the head without the whiskers found before; `light_too`: a cat's, which can
    be white; `long_too`: not a dog's, which are short, so that a line in front of the backdrop is a tip of its ruff."""
    face = _Face(picture, nose, width)
    hairs = []
    for light in (face.light, 255 - face.light) if light_too else (face.light,):
        hairs += _hairs_in(face, light)
    hairs = _once(face, hairs)
    on_face = _joined(face, [h for h in hairs if not h["backdrop"]])
    kept = [h for h in on_face if _starts_on_pad(face, h)]
    if long_too:
        kept += [_led_back(face, h) for h in hairs if h["backdrop"] and h["length"] > 0.05]
    single = _no_doubles(face, kept)
    if not light_too:
        single = _clear_of_each_other(face, single)

    def seen_on(side):
        return sum(size_of(h["places"]) * h["strength"] for h in single if h["side"] == side and not h.get("led"))

    better = max((-1, 1), key=seen_on)
    of_better = [h for h in single if h["side"] == better]
    used = sorted(of_better if long_too else _without_short_lines(of_better),
                  key=lambda h: -h["strength"] * len(h["places"]))[:MOST_A_SIDE]
    whiskers = []
    for side in (better, -better):
        for hair in used:
            places = hair["places"].copy()
            if side != better:
                places[:, 0] = 2 * nose[0] - places[:, 0]
            whiskers.append({"side": int(side), "length": round(float(size_of(places) / width), 3),
                             "points": [[round(float(x), 1), round(float(y), 1)] for x, y in places]})
    without = _taken_off(np.asarray(clean.convert("RGB")).astype(np.float32), kept, face.side)
    return whiskers if len(used) >= LEAST_A_SIDE else None, without
