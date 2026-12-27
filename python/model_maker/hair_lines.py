"""Thin lines in a head's picture: where a hair may be, and in which direction it runs.

Every step that marks a whisker, a brow hair or a chin hair (picture_whiskers.py, brow_hairs.py, side_hairs.py) asks
the same two questions here:

* `response(flat(grey), directions)`: for each direction and place, how much a short thin line stands out from BOTH of
  its sides. An edge stands out from one side only, so it does not count. Light and dark lines count alike, and lines
  of two widths.
* `follow(...)`: walks along a line from a place where it is strong, bending a little, until it fades.

Places are (x, y) in pixels of the head's own 1024 x 1024 picture; angles are in radians, y down."""

import numpy as np
from scipy import fft, ndimage

SIDE = 1024
# A picture's brightness: the weights of red, green and blue.
GREY_WEIGHTS = np.float32([0.3, 0.59, 0.11])
# The directions a line is looked for in, over half a turn.
DIRECTIONS = 32
# A coarser set, for "is there still a line here", where the direction does not matter.
COARSE_DIRECTIONS = 16
LINE_LENGTH = 21
# A line's half width and the distance to the two strips beside it, in pixels: a thin hair and a thicker one.
LINE_WIDTHS = ((1.2, 4), (2.2, 7))
# One step along a line, in pixels, and the turns tried at each step, in degrees.
STEP = 2.5
TURNS = np.radians([-12, -8, -5, -2, 0, 2, 5, 8, 12])
MOST_STEPS = 300


def grey(rgb):
    """The brightness (0-255) of an RGB picture given as float32."""
    return rgb @ GREY_WEIGHTS


def flat(brightness):
    """The brightness on one scale everywhere: a hair counts as much on a smooth backdrop as in rough fur."""
    middle = ndimage.gaussian_filter(brightness, 12)
    return (brightness - middle) / (ndimage.gaussian_filter((brightness - middle) ** 2, 20) ** 0.5 + 3)


def angle_of(direction, directions=DIRECTIONS):
    return np.pi * direction / directions


def off_angle(angle, other):
    """The angle between two lines (0 to a quarter turn): a line has no front or back."""
    return np.abs((angle - other + np.pi / 2) % np.pi - np.pi / 2)


def response(picture, directions=DIRECTIONS, length=LINE_LENGTH):
    """(directions, height, width): how much a line through each place stands out from both of its sides."""
    reach = length // 2 + 9
    y, x = np.mgrid[-reach:reach + 1, -reach:reach + 1]
    height, width = picture.shape
    size = tuple(fft.next_fast_len(z + 4 * reach, real=True) for z in (height, width))
    spectrum = fft.rfft2(np.pad(picture, reach, mode="reflect").astype(np.float32), size, workers=2)

    def smeared(kernel):
        kernel = (kernel / kernel.sum()).astype(np.float32)
        found = fft.irfft2(spectrum * fft.rfft2(kernel, size, workers=2), size, workers=2)
        return found[2 * reach:2 * reach + height, 2 * reach:2 * reach + width]

    every = []
    for direction in range(directions):
        angle = angle_of(direction, directions)
        along = x * np.cos(angle) + y * np.sin(angle)
        across = -x * np.sin(angle) + y * np.cos(angle)
        fade = np.exp(-(along / (length / 2.5)) ** 2)
        best = -9
        for half_width, beside in LINE_WIDTHS:
            line, one, other = (smeared(fade * np.exp(-((across - at) / half_width) ** 2)) for at in
                                (0, -beside, beside))
            light = np.minimum(line - one, line - other)
            dark = np.minimum(one - line, other - line)
            best = np.maximum(best, np.maximum(light, dark))
        every.append(best.astype(np.float32))
    return np.stack(every)


def strongest(picture, directions=COARSE_DIRECTIONS):
    """At each place the response of the best direction."""
    return response(picture, directions).max(0)


def follow(lines, start, angle, low, gap):
    """The places along a line from `start` in one direction, `STEP` apart, until it is under `low` for more than
    `gap` steps; the weak end is left out. `lines`: a response, places that must not be entered set below `low`."""
    directions, height, width = lines.shape
    place = np.array(start, float)
    walked, weak, good, turn = [place.copy()], 0, 1, 0.0
    for _ in range(MOST_STEPS):
        angles = angle + TURNS
        ahead = place + STEP * np.stack([np.cos(angles), np.sin(angles)], -1)
        if not ((ahead > 2).all(1) & (ahead[:, 0] < width - 3) & (ahead[:, 1] < height - 3)).all():
            break
        bins = (angles % np.pi / np.pi * directions).round().astype(int) % directions
        found = lines[bins, ahead[:, 1].round().astype(int), ahead[:, 0].round().astype(int)]
        # A line goes on as it went: turning costs, going on turning costs less.
        best = int(np.argmax(found - low * 1.2 * np.abs(TURNS - turn * 0.5) / 0.25))
        angle, place, turn = angles[best], ahead[best], TURNS[best]
        walked.append(place.copy())
        if found[best] > low:
            weak, good = 0, len(walked)
        else:
            weak += 1
        if weak > gap:
            break
    return walked[:good]


def both_ways(lines, start, angle, low, gap):
    """The whole line through `start`: followed one way and the other, as one array of places."""
    back = follow(lines, start, angle, low, gap)
    ahead = follow(lines, start, angle + np.pi, low, gap)
    return np.array(back[::-1] + ahead[1:])


def length_of(places):
    """The length in pixels of a line whose places are `STEP` apart."""
    return STEP * (len(places) - 1)


def cells_of(places):
    return places.round().astype(int)


def occupy(used, cells, reach=3):
    """Marks the squares round these places as taken, so a line is found once."""
    for x, y in cells:
        used[max(0, y - reach):y + reach + 1, max(0, x - reach):x + reach + 1] = True


def beside_line(places, brightness):
    """A function giving the brightness `offset` pixels to one side of each place of a line."""
    along = np.gradient(places, axis=0)
    along = along / np.maximum(np.hypot(*along.T), 1e-6)[:, None]
    across = np.stack([-along[:, 1], along[:, 0]], -1)

    def at(offset):
        return ndimage.map_coordinates(brightness, (places + across * offset)[:, ::-1].T, order=1, mode="nearest")

    return at


def drawn(lines, shape, finer):
    """False on every pixel a line crosses, True elsewhere. `finer`: samples for each place of a line."""
    height, width = shape
    free = np.ones(shape, bool)
    for places in lines:
        at = np.linspace(0, len(places) - 1, finer * len(places))
        x, y = (np.interp(at, np.arange(len(places)), places[:, k]).round().astype(int) for k in (0, 1))
        free[np.clip(y, 0, height - 1), np.clip(x, 0, width - 1)] = False
    return free


def smoothed_colour(picture, sigma):
    return np.stack([ndimage.gaussian_filter(picture[..., c], sigma) for c in range(3)], -1)
