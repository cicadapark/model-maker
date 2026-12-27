"""Where an animal's nose and eyes are, in its front picture and in its side picture.

A place is found by its likeness to examples: DINOv2 (the picture encoder of the shape model, already installed with
it) describes every patch of a picture, and patches of the same part of two animals have like descriptions. The
examples (animal_face_examples.npz) are the descriptions of the nose and the two eyes of four heads seen from the
front, and of their noses seen from the side: two cats', a cougar's and a fox's, all from pictures
model-maker's own models painted. The file holds the descriptions only, no picture.

Runs on the processor: DINOv2's first 18 layers, about five seconds for a picture."""

import os

import numpy as np
from PIL import Image

EXAMPLES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "animal_face_examples.npz")
# The encoder's layer whose descriptions are compared; the patches along a picture's side, 14 pixels each.
LAYER = 18
PATCHES = 50
PATCH_PIXELS = 14
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
# Places are given on a picture of this side.
SIDE = 1024
# The head's width (cheek to cheek) as so many times the distance between the eyes (2.0 to 2.5 on the four examples).
EYES_TO_WIDTH = 2.3
NOSE, ONE_EYE, OTHER_EYE, SIDE_NOSE = range(4)
_X, _Y = np.meshgrid((np.arange(PATCHES) + 0.5) / PATCHES * SIDE, (np.arange(PATCHES) + 0.5) / PATCHES * SIDE)


def examples(path=EXAMPLES):
    """For each part (NOSE, ONE_EYE, OTHER_EYE, SIDE_NOSE) its description on every example head."""
    with np.load(path) as kept:
        heads = [kept[name] for name in sorted(kept.files)]
    return [[head[part] for head in heads] for part in range(4)]


class Finder:
    """DINOv2's first layers, loaded once from the shape model's folder (checked by the caller)."""

    def __init__(self, triposg_folder):
        from transformers import Dinov2Model

        self.model = Dinov2Model.from_pretrained(os.path.join(triposg_folder, "image_encoder_dinov2")).eval()
        self.model.encoder.layer = self.model.encoder.layer[:LAYER]
        self.known = examples()

    def described(self, picture):
        """(PATCHES, PATCHES, n): each patch's description, of length one."""
        import torch

        side = PATCHES * PATCH_PIXELS
        small = np.asarray(picture.convert("RGB").resize((side, side), Image.LANCZOS)).astype(np.float32) / 255
        pixels = ((torch.from_numpy(small) - torch.tensor(MEAN)) / torch.tensor(STD)).permute(2, 0, 1)[None]
        with torch.no_grad():
            found = self.model(pixels, output_hidden_states=True).hidden_states[LAYER][0, 1:]
        found = found.reshape(PATCHES, PATCHES, -1)
        return (found / found.norm(dim=-1, keepdim=True)).numpy()

    def in_front(self, described):
        """(nose, left eye, right eye, their likeness) on a head seen from the front."""
        nose, nose_like = best_place(described, self.known[NOSE])
        eyes = self.known[ONE_EYE] + self.known[OTHER_EYE]
        above = _Y < nose[1] - 30
        left, left_like = best_place(described, eyes, (_X < nose[0] - 40) & above)
        right, right_like = best_place(described, eyes, (_X > nose[0] + 40) & above)
        return nose, left, right, [round(like, 2) for like in (nose_like, left_like, right_like)]


def description_at(described, place):
    """The description at a place of the picture, between the patches round it."""
    x, y = (np.array(place) / SIDE * PATCHES - 0.5).clip(0, PATCHES - 1.01)
    a, b = int(x), int(y)
    u, v = x - a, y - b
    mixed = described[b, a] * (1 - u) * (1 - v) + described[b, a + 1] * u * (1 - v) + \
        described[b + 1, a] * (1 - u) * v + described[b + 1, a + 1] * u * v
    return mixed / np.linalg.norm(mixed)


def _mean_of_neighbours(likeness):
    padded = np.pad(likeness, 1)
    total = sum(padded[1 + dy:1 + dy + PATCHES, 1 + dx:1 + dx + PATCHES] for dy in (-1, 0, 1) for dx in (-1, 0, 1))
    return total / 9


def best_place(described, known, allowed=None):
    """(the place, finer than a patch, where the mean likeness to the examples is highest, that likeness)."""
    likeness = _mean_of_neighbours(np.stack([described @ one for one in known]).mean(0))
    if allowed is not None:
        likeness[~allowed] = -1
    row, column = np.unravel_index(likeness.argmax(), likeness.shape)
    top, left = max(0, row - 1), max(0, column - 1)
    near = likeness[top:row + 2, left:column + 2]
    weight = np.exp((near - likeness[row, column]) * 40) * (near > 0)
    rows, columns = np.mgrid[top:top + near.shape[0], left:left + near.shape[1]]
    place = np.array([(weight * columns).sum() / weight.sum() + 0.5, (weight * rows).sum() / weight.sum() + 0.5])
    return place / PATCHES * SIDE, float(likeness[row, column])


def _animal(picture):
    """Which patches show the animal, not the plain backdrop."""
    small = np.asarray(picture.resize((PATCHES, PATCHES), Image.BOX)).astype(float)
    return np.abs(small - np.median(small[:3], (0, 1))).max(-1) > 25


def cropped(picture, box):
    """The box of a picture as a SIDE x SIDE picture; beyond the picture's edge its backdrop's colour goes on."""
    if min(box) < 0 or max(box) > picture.width:
        margin = 400
        colour = tuple(int(v) for v in np.median(np.asarray(picture)[:20].reshape(-1, 3), 0))
        wider = Image.new("RGB", (picture.width + 2 * margin, picture.height + 2 * margin), colour)
        wider.paste(picture, (margin, margin))
        cut = wider.crop(tuple(int(round(v)) + margin for v in box))
    else:
        cut = picture.crop(tuple(int(round(v)) for v in box))
    return cut.resize((SIDE, SIDE), Image.LANCZOS)


def _rounded(values):
    return [round(float(v), 1) for v in values]


def found(finder, front, side):
    """The two heads and the places on them: (the front picture's head, the side picture's head, the record). In the
    record, places are pixels of the heads' own pictures, `front_box` and `side_box` pixels of the whole pictures."""
    from scipy import ndimage

    front, side = front.convert("RGB"), side.convert("RGB")
    known = finder.known
    # The head in the front picture: from the nose, then twice again from what the closer look shows.
    scale = front.width / SIDE
    animal = ndimage.binary_dilation(_animal(front))
    nose, _ = best_place(finder.described(front), known[NOSE], animal & (_Y < 700))
    size, middle = 392.0, nose + (0, -0.11 * 392.0)
    for turn in range(3):
        box = (*(middle - size / 2), *(middle + size / 2))
        head = cropped(front, [v * scale for v in box])
        described = finder.described(head)
        nose, left_eye, right_eye, like = finder.in_front(described)
        corner = np.array(box[:2])
        apart = np.hypot(*((right_eye - left_eye) / SIDE * size))
        if turn < 2:
            new_size = float(np.clip(EYES_TO_WIDTH * apart / 0.57, 250, 560))
            at = corner + nose / SIDE * size
            size, middle = new_size, np.array([at[0], at[1] - 0.12 * new_size])
    width = EYES_TO_WIDTH * apart / size * SIDE
    # The head in the side picture: from the nose's place and the animal's length.
    side_scale = side.width / SIDE
    animal = _animal(side)
    tip, tip_like = best_place(finder.described(side), known[SIDE_NOSE], ndimage.binary_dilation(animal))
    columns = np.flatnonzero(animal.any(0))
    looks_left = bool(tip[0] / SIDE * PATCHES < columns.mean())
    reach = 0.33 * (columns[-1] - columns[0]) / PATCHES * SIDE
    ahead = 0.22 if looks_left else 0.78
    side_box = (tip[0] - ahead * reach, tip[1] - 0.68 * reach, tip[0] + (1 - ahead) * reach, tip[1] + 0.32 * reach)
    side_head = cropped(side, [v * side_scale for v in side_box])
    record = {"nose": _rounded(nose), "eyes": [_rounded(left_eye), _rounded(right_eye)],
              "width": round(float(width), 1), "front_box": _rounded(v * scale for v in box),
              "side_box": _rounded(v * side_scale for v in side_box), "looks_left": looks_left,
              "likeness": [*like, round(tip_like, 2)]}
    record.update(_side_places(finder, head, side_head, record))
    return head, side_head, record


def _side_places(finder, head, side_head, record):
    """The nose and the eye on the side picture's head: the eye by the animal's own two front eyes too."""
    described = finder.described(head)
    own = [description_at(described, eye) for eye in record["eyes"]]
    of_side = finder.described(side_head)
    nose, _ = best_place(of_side, finder.known[SIDE_NOSE])
    behind = (_X - nose[0]) * (1 if record["looks_left"] else -1)
    could_be = _animal(side_head) & (behind > 60) & (behind < 520) & (_Y < nose[1] - 40) & (_Y > nose[1] - 480)
    eye, _ = best_place(of_side, own * 2 + finder.known[ONE_EYE] + finder.known[OTHER_EYE], could_be)
    return {"side_nose": _rounded(nose), "side_eye": _rounded(eye)}
