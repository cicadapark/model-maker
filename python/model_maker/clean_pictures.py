"""The clean heads put back into the whole pictures, ready for the shape and the paint.

Three pictures come out of here:
* the side picture with the clean head in it: the shape is made from it;
* the same side picture three times as large, its head at the head picture's own sharpness: the paint's reference for
  the head from the side;
* the whole animal from the front with the clean, sharp head: the paint's reference from the front.

Each has its cut-out. The outer pixels of an animal in a picture carry some of the backdrop's light; they take the
colour of the fur just inside, so the paint gets no pale edge."""

import numpy as np
from PIL import Image
from scipy import ndimage

from . import cutout

HEAD_SIDE = 1024
SHARPER = 3


def _fade(width, height, over):
    """1 inside, falling to 0 at the edge over so many pixels."""
    across = np.minimum(np.arange(width), np.arange(width)[::-1])
    down = np.minimum(np.arange(height), np.arange(height)[::-1])
    return np.minimum(np.minimum(*np.meshgrid(across, down)) / over, 1)[..., None]


def fur_at_edge(rgb, mask, band):
    """The picture with the animal's outer `band` pixels in the colour of the fur just inside. Parts thinner than the
    band stay as they are."""
    depth = ndimage.distance_transform_edt(mask)
    core = depth > band
    to_core, nearest = ndimage.distance_transform_edt(~core, return_indices=True)
    near = rgb.astype(np.float32)[tuple(nearest)]
    soft = np.stack([ndimage.gaussian_filter(near[..., c], band / 2) for c in range(3)], -1)
    keep = np.clip(depth / band, 0, 1)[..., None] ** 2
    out = np.where(mask[..., None], rgb * keep + soft * (1 - keep), rgb)
    thin = to_core > 3 * band
    out[thin] = rgb[thin]
    return out.round().clip(0, 255).astype(np.uint8)


def with_alpha(rgb, mask):
    return Image.fromarray(np.dstack([rgb, mask.astype(np.uint8) * 255]))


def cut(cutter, picture):
    return cutout.for_shape(cutter.mask(picture))


def front_with_head(front, head, box, nose, cutter):
    """(the whole animal from the front as a cut-out picture, {"nose", "top"} in its pixels). `head`: the clean head's
    picture, which lies in `front` at `box`; `nose`: its nose. The scale is the head picture's."""
    front, head = front.convert("RGB"), head.convert("RGB")
    head_mask = cut(cutter, head)
    zoom = HEAD_SIDE / (box[2] - box[0])
    side = round(front.width * zoom)
    left, top = (round(v * zoom) for v in box[:2])
    margin = HEAD_SIDE
    large = np.asarray(front.resize((side, side), Image.LANCZOS)).astype(np.float32)
    large = np.pad(large, ((margin, margin), (margin, margin), (0, 0)), mode="edge")
    place = (slice(top + margin, top + HEAD_SIDE + margin), slice(left + margin, left + HEAD_SIDE + margin))
    fade = _fade(HEAD_SIDE, HEAD_SIDE, 40)
    large[place] = large[place] * (1 - fade) + np.asarray(head).astype(np.float32) * fade
    mask = Image.fromarray(cut(cutter, front).astype(np.uint8) * 255).resize((side, side), Image.BILINEAR)
    mask = np.pad(np.asarray(mask) > 127, margin)
    mask[place] = np.where(fade[..., 0] >= 1, head_mask, mask[place])
    rows = np.flatnonzero(mask.any(1))
    first = max(0, rows[0] - 40)
    keep = slice(first, min(len(mask), rows[-1] + 40))
    rgb, mask = large.clip(0, 255).astype(np.uint8)[keep], mask[keep]
    return with_alpha(fur_at_edge(rgb, mask, 9), mask), {"nose": [left + margin + nose[0], top + margin + nose[1] - first],
                                                         "top": int(rows[0] - first)}


def _head_laid_in(large, head, box, scale, tone, over):
    """`head` laid into `large` at `box` (times `scale`), its broad tone brought to the picture's, its border faded."""
    x0, y0, x1, y1 = (int(round(v)) * scale for v in box)
    margin = 400
    wide = np.pad(large, ((margin, margin), (margin, margin), (0, 0)), mode="edge")
    place = slice(y0 + margin, y1 + margin), slice(x0 + margin, x1 + margin)
    own = wide[place]
    new = np.asarray(head.convert("RGB").resize((x1 - x0, y1 - y0), Image.LANCZOS)).astype(float)
    new = new + np.dstack([ndimage.gaussian_filter(own[..., c] - new[..., c], tone) for c in range(3)])
    fade = _fade(x1 - x0, y1 - y0, over)
    wide[place] = own * (1 - fade) + new * fade
    return wide[margin:-margin, margin:-margin]


def side_with_head(side, head, box):
    """The side picture with its clean head."""
    laid = _head_laid_in(np.asarray(side.convert("RGB")).astype(float), head, box, 1, tone=14, over=14)
    return Image.fromarray(laid.clip(0, 255).round().astype(np.uint8))


def sharp_side(picture, mask, head, box):
    """The side picture SHARPER times as large as a cut-out picture. `head`: the clean head, laid in at its own
    sharpness (None: nothing was cleaned)."""
    size = (picture.width * SHARPER, picture.height * SHARPER)
    large = np.asarray(picture.convert("RGB").resize(size, Image.LANCZOS)).astype(float)
    if head is not None:
        large = _head_laid_in(large, head, box, SHARPER, tone=42, over=42)
    mask = Image.fromarray(mask.astype(np.uint8) * 255).resize(size, Image.BICUBIC)
    mask = np.asarray(mask) > 127
    return with_alpha(fur_at_edge(large.clip(0, 255), mask, 9), mask)
