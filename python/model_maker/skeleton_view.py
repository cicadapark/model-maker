"""The x-ray picture (0.6 plan, done-criterion 5): the animal's surface faded, its bones drawn over it, from the
side, the front and above, so a person sees at a glance whether every joint sits where it should."""
import numpy as np
from PIL import Image, ImageDraw

from .render import Framing, shaded

# (turn, tilt, label): an animal's long axis is x, so the camera on +z sees its side and the one on +x an end.
VIEWS = ((0, 0.0, "side (+z)"), (90, 0.0, "end (+x)"), (0, 89.0, "above"))
FADE = 0.55
BONE = (200, 30, 30)
JOINT = (20, 20, 160)
FOOT = (20, 130, 40)


def xray(corners, triangles, bones, side=512):
    """One picture of the three views side by side. `bones`: [(name, parent index or None, joint position)]."""
    corners = np.asarray(corners, float)
    joints = np.array([head for _, _, head in bones], float)
    panels = []
    for turn, tilt, label in VIEWS:
        # The same framing as the clay picture's, so the bones land on it.
        framing = Framing(corners, turn, side, tilt)
        clay = shaded(corners, triangles, turn, side, tilt_deg=tilt).convert("RGB")
        clay = Image.blend(clay, Image.new("RGB", clay.size, (255, 255, 255)), FADE)
        draw = ImageDraw.Draw(clay)
        xy, _ = framing.pixels(joints)
        for index, (name, parent, _) in enumerate(bones):
            if parent is not None:
                draw.line([tuple(xy[parent]), tuple(xy[index])], fill=BONE, width=3)
        for index, (name, _, _) in enumerate(bones):
            x, y = xy[index]
            colour = FOOT if name.startswith("foot_") else JOINT
            draw.ellipse([x - 4, y - 4, x + 4, y + 4], fill=colour)
        draw.text((8, 8), label, fill=(0, 0, 0))
        panels.append(clay)
    whole = Image.new("RGB", (side * len(panels), side), (255, 255, 255))
    for k, panel in enumerate(panels):
        whole.paste(panel, (k * side, 0))
    return whole
