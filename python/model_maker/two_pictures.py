"""A second picture for a four-legged animal (`make --two-pictures`): the animal from the front.

The animal's picture shows its side. The shape and the paint had to guess its face, and the picture's whiskers became
stumps on the shape and lines in the paint. With this step on:

1. the picture editor (picture_editor.py) paints the same animal from the front;
2. the nose and the eyes are found in both pictures (animal_face.py), and each head is cut out large;
3. an animal of a kind with whiskers: the editor paints each head again without them; what changed at a thin line is a
   whisker. It is marked, kept as a few values, and taken out of the picture (picture_whiskers.py, whisker_joining.py,
   dark_hairs.py, brow_hairs.py, side_hairs.py);
4. the clean heads go back into the pictures (clean_pictures.py). The shape is then made from the clean side picture,
   and the paint has the front picture for the face and the chest (head_pass.py). The whiskers are grown on the finished
   mesh (grown_whiskers.py).

It runs between the pictures and the shape. The job's `picture.png` and `mask.png` become the clean ones; the picture
as painted stays in pictures/. What the step makes is in two-pictures/.

When the picture editor cannot run (its files, the card's memory), the animal is not made and the same command tries
again. Anything else that fails costs an animal only its front picture: it is made from its side picture alone, as
without the option, and the job's record and the run say why. Neither stops the other jobs of a batch."""

import json
import os
import time

import numpy as np
from PIL import Image

from . import credentials, ledger, picture_editor, registry, whiskers

EDITOR_ID = credentials.PICTURE_EDITOR
FOLDER = "two-pictures"
SET_UP = "--two-pictures needs the picture editor: run ./setup.sh --with-two-pictures"
# The models this step runs, by their names for the user.
MODELS = ((EDITOR_ID, "the picture editor"), ("triposg", "TripoSG"), ("birefnet", "BiRefNet"))
FRONT_WORDS = (
    "Show this same {noun} from directly in front. The camera is at the height of its chest and looks straight at it. "
    "The {noun} stands on all four legs, its head and its body both point straight at the camera, the two front legs "
    "side by side, the body hidden behind the chest. Same fur colours and markings, same eye colour, calm closed mouth, "
    "both eyes wide open and bright, a friendly alert look. The whole {noun} is in the picture, on the same plain light "
    "grey background, in soft even light.")
NO_WHISKERS = (
    "Remove all the whiskers from this {noun}. There are no long thin hairs on the muzzle, above the eyes, on the cheeks "
    "or across the chest and the background. Keep everything else exactly the same: the same face, eyes, nose, mouth and "
    "ears, the same fur colours and markings, the same light and background.")
NO_WHISKERS_NO_DOTS = NO_WHISKERS + " The muzzle has short smooth even fur, without rows of small dark dots."
NO_BLACK_HAIRS = (
    "Remove every thin black whisker hair from this {noun}'s face. The white cheeks and the white muzzle on both sides "
    "of the nose are clean, soft, plain white fur with no black lines and no long hairs. Keep everything else exactly the "
    "same: the same {noun}, the same eyes, nose, mouth, ears, fur colours, pose, light and background.")
FRONT_SEED = 1
# The clean heads asked of the editor: (name, words, seed, painted from). A second pass over the first pass's picture
# takes what it left. The front head's are all used, in this order; of the side head's only the last.
FRONT_CLEANED = (("front-1", NO_WHISKERS, 1, "head-front"), ("front-2", NO_WHISKERS, 2, "head-front"),
                 ("front-3", NO_WHISKERS_NO_DOTS, 1, "head-front"), ("front-4", NO_WHISKERS_NO_DOTS, 2, "head-front"),
                 ("front-5", NO_WHISKERS_NO_DOTS, 11, "front-3"), ("front-6", NO_WHISKERS_NO_DOTS, 12, "front-4"))
SIDE_CLEANED = (("side-1", NO_WHISKERS_NO_DOTS, 1, "head-side"), ("side-2", NO_WHISKERS_NO_DOTS, 11, "side-1"))
# A dog's or a fox's black whiskers on pale fur: asked for by their colour.
BLACK_CLEANED = (("front-7", NO_BLACK_HAIRS, 21, "front-6"), ("front-8", NO_BLACK_HAIRS, 22, "front-6"))
BLACK_KINDS = ("fox", "dog")
CATS = ("cat", "cheetah", "cougar", "jaguar")
# Fewer whole whiskers than this on a side: the search for thin dark hairs looks again.
LEAST_WHOLE = 5


def is_for(subject):
    from .skeleton_report import is_four_legged

    return is_four_legged(subject)


def used(record):
    """Whether a job's shape and paint have the second picture."""
    return bool((record.get("two_pictures") or {}).get("used"))


def path(job, name):
    return job.path(FOLDER, name)


def not_ready(settings):
    """Why the picture editor cannot run here, or ""."""
    from . import animal_painter
    from .pipeline import MODEL_MAKER_ROOT, model_present

    try:
        animal_painter.python_of(MODEL_MAKER_ROOT)
    except animal_painter.Failed:
        return SET_UP
    return "" if model_present(settings, EDITOR_ID, EDITOR_ID) else SET_UP


def as_painted(job):
    """The job's side picture as it was painted (its `picture.png` becomes the clean one)."""
    with Image.open(job.path("pictures", f"{job['picture']['seed']}.png")) as opened:
        return opened.convert("RGB")


def mask_as_painted(job):
    """The cut-out of the side picture as it was painted."""
    with Image.open(job.path("pictures", f"{job['picture']['seed']}-mask.png")) as opened:
        return np.asarray(opened.convert("L")) > 127


def _saved(job, name, picture):
    """A picture of this step written with its content credentials."""
    os.makedirs(job.path(FOLDER), exist_ok=True)
    credentials.save_picture(picture, path(job, name), credentials.job_picture_kind(
        f"{FOLDER}/{name}", credentials.painter_of(job.record))[1])


def _kept(job, name):
    """A picture of this step made by a run before, or None (also when it cannot be read: it is made again)."""
    if not os.path.exists(path(job, name)):
        return None
    try:
        with Image.open(path(job, name)) as opened:
            return opened.copy()
    except (OSError, SyntaxError):
        return None


class _Work:
    """One animal on its way through the step."""

    def __init__(self, job):
        self.job, self.noun = job, job.subject.noun
        self.has_whiskers = whiskers.kind_of(job.subject) is not None
        self.side = self.front = self.face = None
        self.heads, self.cleaned = {}, {}

    def opened(self):
        self.side, self.front = as_painted(self.job), _kept(self.job, "front.png")

    def file(self, name):
        """This animal's name for a picture in the editor's folder (one run paints every animal's)."""
        return f"{os.path.basename(self.job.folder)[-8:]}-{name}.png"

    def cleaning(self):
        """The clean heads to ask for: [(name, words, seed, from)]."""
        if not self.has_whiskers:
            return ()
        return (*FRONT_CLEANED, *(BLACK_CLEANED if self.noun in BLACK_KINDS else ()), *SIDE_CLEANED)


def _waiting(jobs):
    return [job for job in jobs if is_for(job.subject) and "two_pictures" not in job.record
            and not job.has("shape.npz") and not job.set_aside]


def _not_made(jobs, why, report):
    """The editor cannot run: nothing is recorded of this step, so the same command tries again."""
    from .pipeline import not_made

    for job in jobs:
        job.set_aside = True
        try:
            not_made(job, why, report)
        except OSError as error:   # a full disk: the other jobs go on
            report(f"{job['slug']}: not made ({why}; {type(error).__name__}: {error})")


def _folders(settings, checked):
    """(the folders of the step's models, their files checked; "" or why one is refused, by its name)."""
    folders = []
    for model_id, name in MODELS:
        try:
            folders.append(settings.verified(model_id, model_id, checked=checked)[0])
        except (registry.RefusedFile, OSError) as error:
            again = "./setup.sh --with-two-pictures" if model_id == EDITOR_ID else "./setup.sh"
            return None, (f"--two-pictures needs {name}, whose files are not as they should be: run {again} "
                          f"({type(error).__name__}: {str(error)[:200]})")
    return folders, ""


def asked_for(jobs, settings, report, checked):
    """Before anything is painted: the names the option is not for are said, and when the editor is not here or a
    file is not the registry's, the animals that need it are not made."""
    others = [job["prompt"] for job in jobs if not is_for(job.subject) and not job.set_aside and not job.subject.not_yet]
    if others:
        report(f"--two-pictures is for four-legged animals; made as always: {', '.join(others)}")
    waiting = _waiting(jobs)
    if not waiting:
        return
    why = not_ready(settings)
    if not why:
        started = time.time()
        why = _folders(settings, checked)[1]
        ledger.loaded("picture editor's files checked", 0.0, time.time() - started)
    if why:
        _not_made(waiting, why, report)


def stage(jobs, settings, report, kept, edit=None, root=None):
    """The step for every job that wants it: a four-legged animal with a picture and no shape. `edit`: the picture
    editor (picture_editor.edited)."""
    from .pipeline import MODEL_MAKER_ROOT

    waiting = [job for job in _waiting(jobs) if job.has("picture.png")]
    if not waiting:
        return
    kept.closed("picture painter")
    folders, why = _folders(settings, kept.checked)
    if why:
        _not_made(waiting, why, report)
        return
    weights, triposg, birefnet = folders
    out = os.path.dirname(os.path.abspath(waiting[0].folder))
    editor = _Editor(edit or picture_editor.edited, weights, root or MODEL_MAKER_ROOT, out)
    work = [_Work(job) for job in waiting]
    started = time.time()

    def each(work, step):
        """`step` for every animal; one it fails for goes on with its side picture alone."""
        going = []
        for one in work:
            try:
                step(one)
                going.append(one)
            except Exception as error:   # whatever breaks in this step, the animal is still made
                _left_out(one.job, f"{type(error).__name__}: {error}", report)
        return going

    try:
        work = each(work, _Work.opened)
        fronts = editor.fronts([one for one in work if one.front is None], report)
        work = each(work, lambda one: _front_kept(one, fronts))
        from . import animal_face, cutout

        finder = animal_face.Finder(triposg)
        work = each(work, lambda one: _faces_found(one, finder))
        heads = editor.clean_heads(work, report)
        work = each(work, lambda one: _heads_kept(one, heads))
        cutter = cutout.Cutter(birefnet, device="cpu")
        shared_seconds = (time.time() - started) / len(waiting)
        each(work, lambda one: _prepared(one, cutter, editor.measures, shared_seconds, report))
    except picture_editor.Failed as error:
        _not_made(_waiting(waiting), f"{error} The animal is not made; the same command tries again, and without "
                                     "--two-pictures it is made from one picture.", report)
    except Exception as error:   # a step for all of them (a model that does not load, a full disk)
        for job in _waiting(waiting):
            _left_out(job, f"{type(error).__name__}: {error}", report)


def _left_out(job, why, report):
    """The animal is made from its side picture alone: said and recorded. When not even that can be written (a full
    disk), the job is set aside, and the same command tries again."""
    from .pipeline import written

    seed = job["picture"]["seed"]
    try:
        for name, source in (("mask.png", f"{seed}-mask.png"), ("picture.png", f"{seed}.png")):
            written(job.path(name), lambda partial, source=source: _copied(job.path("pictures", source), partial))
        job.record["two_pictures"] = {"used": False, "why": why}
        job.save()
    except OSError as error:
        job.record.pop("two_pictures", None)
        job.record["status"] = f"not made: {why}"
        job.set_aside = True
        report(f"{job['slug']}: not made ({why}; then {type(error).__name__}: {error})")
        return
    report(f"{job['slug']}: no front picture used; made from its side picture alone ({why})")


def _copied(source, target):
    import shutil

    shutil.copyfile(source, target)


class _Editor:
    """The picture editor's two runs: every animal's front, then every animal's clean heads."""

    def __init__(self, edit, weights, root, out):
        self.edit, self.weights, self.root, self.out = edit, weights, root, out
        self.measures = []

    def _run(self, asked, given):
        made, measures = self.edit(asked, given, self.weights, self.root, self.out)
        pictures = measures.get("pictures") or [{}]
        self.measures.append({
            **{key: measures.get(key) for key in ("encode_seconds", "load_seconds", "wall_seconds", "resident_peak_mb",
                                                  "versions", "card")},
            "pictures": len(asked),
            **{key: max((p.get(key) or 0) for p in pictures) for key in ("card_allocated_mb", "card_reserved_mb")}})
        return made

    def fronts(self, work, report):
        """{file name: picture}: the front of every animal in `work`."""
        if not work:
            return {}
        report(f"the front picture{'s' if len(work) > 1 else ''} painted by the picture editor: {len(work)}")
        return self._run([{"words": FRONT_WORDS.format(noun=one.noun), "seed": FRONT_SEED, "from": one.file("side"),
                           "file": one.file("front")} for one in work],
                         {one.file("side"): one.side for one in work})

    def clean_heads(self, work, report):
        """{file name: picture}: the clean heads of every animal in `work` that does not have all of its own yet."""
        asked, given = [], {}
        for one in work:
            found = {name: _kept(one.job, f"clean-{name}.png") for name, *_ in one.cleaning()}
            if all(picture is not None for picture in found.values()):
                one.cleaned = found
                continue
            asked += [{"words": words.format(noun=one.noun), "seed": seed, "from": one.file(source),
                       "file": one.file(name)} for name, words, seed, source in one.cleaning()]
            given.update({one.file(name): picture for name, picture in one.heads.items()})
        if not asked:
            return {}
        report(f"the heads painted again without whiskers by the picture editor: {len(asked)} pictures")
        return self._run(asked, given)


def _front_kept(one, made):
    if one.front is None:
        one.front = made[one.file("front")]
        _saved(one.job, "front.png", one.front)


def _heads_kept(one, made):
    for name, *_ in one.cleaning():
        if one.file(name) in made:
            one.cleaned[name] = made[one.file(name)]
            _saved(one.job, f"clean-{name}.png", one.cleaned[name])


def _faces_found(one, finder):
    from . import animal_face

    front, side, one.face = animal_face.found(finder, one.front, one.side)
    one.heads = {"head-front": front, "head-side": side}
    for name, picture in one.heads.items():
        _saved(one.job, f"{name}.png", picture)


def whiskers_taken_off(noun, head, cleaned, face):
    """(the front head without its whiskers, what is kept of them for the mesh: {"whole", "chin", "brow", "thin"}, a
    record). `cleaned`: the editor's clean heads by name."""
    from . import brow_hairs, dark_hairs, picture_whiskers, whisker_joining

    nose, width = np.array(face["nose"]), face["width"]
    names = [name for name, *_ in (*FRONT_CLEANED, *BLACK_CLEANED) if name in cleaned]
    marks, clean, looked = picture_whiskers.marked_and_removed(
        picture_whiskers.Head(head, [cleaned[name] for name in names], face["nose"], width))
    joined = whisker_joining.whole(marks, nose, width)
    found = {"whole": joined["whole"], "chin": joined["chin"], "brow": [], "thin": False}
    cat = noun in CATS
    if min(sum(w["side"] == side for w in found["whole"]) for side in (-1, 1)) < LEAST_WHOLE:
        dark, clean = dark_hairs.found_and_removed(head, clean, nose, width, light_too=cat,
                                                    long_too=noun != "dog")
        if dark is not None:
            found.update(whole=dark, chin=[], thin=not cat)
    if cat:
        found["brow"], clean = brow_hairs.marked_and_removed(clean, nose, width)
    return clean, found, {**looked, "whole": len(found["whole"]), "chin": len(found["chin"]),
                          "brow": len(found["brow"])}


def _shown_width(front, top, nose, width):
    """The widest part of the animal above its nose in the front picture, in head widths."""
    alpha = np.asarray(front)[int(top):int(nose[1]), :, 3] > 127
    columns = np.flatnonzero(alpha.sum(0) > 8)
    return float(np.ptp(columns)) / width if len(columns) else None


def _prepared(one, cutter, editor_measures, shared_seconds, report):
    """The clean pictures and what the later stages need, written; the job's record last."""
    from . import clean_pictures, grown_whiskers, side_hairs
    from .pipeline import _json_to, written

    started = time.time()
    job, face = one.job, one.face
    nose = np.array(face["nose"])
    head, side_head, marks, looked = one.heads["head-front"], None, None, None
    if one.has_whiskers:
        head, marks, looked = whiskers_taken_off(one.noun, head, one.cleaned, face)
        side_head, _ = side_hairs.removed(one.cleaned["side-2"], face["side_nose"], face["looks_left"])
    front, place = clean_pictures.front_with_head(one.front, head, face["front_box"], face["nose"], cutter)
    picture = one.side if side_head is None else clean_pictures.side_with_head(one.side, side_head, face["side_box"])
    mask = clean_pictures.cut(cutter, picture)
    sharp = clean_pictures.sharp_side(picture, mask, side_head, face["side_box"])
    edged = Image.fromarray(clean_pictures.fur_at_edge(np.asarray(picture), mask, 3))
    eyes = [[place["nose"][0] + eye[0] - nose[0], place["nose"][1] + eye[1] - nose[1]] for eye in face["eyes"]]
    box, size = face["side_box"], face["side_box"][2] - face["side_box"][0]
    side_eye = [(box[k] + face["side_eye"][k] / clean_pictures.HEAD_SIDE * size) / one.side.size[k] for k in (0, 1)]
    _saved(job, "front-clean.png", front)
    _saved(job, "side-sharp.png", sharp)
    if marks is not None:
        thin = marks["thin"]
        remembered = grown_whiskers.remembered(marks, marks["brow"], face["nose"], face["width"], face["eyes"], thin,
                                               _shown_width(front, place["top"], place["nose"], face["width"])
                                               if thin else None)
        written(path(job, "whiskers.json"), lambda partial: _json_to(partial, remembered))
    models = credentials.job_picture_kind(f"{FOLDER}/clean.png", credentials.painter_of(job.record))[1]
    written(job.path("mask.png"), lambda partial: credentials.save_picture(
        Image.fromarray(mask.astype(np.uint8) * 255), partial, models))
    written(job.path("picture.png"), lambda partial: credentials.save_picture(edged, partial, models))
    job.record["two_pictures"] = {
        "used": True, "editor": EDITOR_ID, "face": face, "whiskers_seen": looked,
        "front": {"nose": [float(v) for v in place["nose"]], "eyes": eyes, "top": place["top"]}, "side_eye": side_eye,
        "editor_process": editor_measures}
    job.timed("two_pictures", shared_seconds + time.time() - started)
    report(f"{job['slug']}: its front picture is ready"
           + (f"; whiskers seen: {looked['whole']} on the cheeks, {looked['chin']} under the chin, {looked['brow']} above "
              "the eyes" if looked else ""))


def references(job):
    """What the paint takes from this step (head_pass.References)."""
    from .head_pass import References

    kept = job.record["two_pictures"]
    return References(_kept(job, "front-clean.png"), kept["front"]["nose"], kept["front"]["eyes"], kept["front"]["top"],
                      _kept(job, "side-sharp.png"), kept["side_eye"])


def remembered_whiskers(job):
    """What the job keeps of its front picture's whiskers (grown_whiskers.remembered), or None."""
    if not used(job.record) or not os.path.exists(path(job, "whiskers.json")):
        return None
    with open(path(job, "whiskers.json")) as file:
        return json.load(file)
