"""From a prompt to a checked, painted .glb, in stages. Each object has its own folder (its job), and each stage
writes its results there, so a stage done is not done again and a batch runs stage by stage: every picture first
(the picture model loaded once), then every shape, then every painting, then the CPU's part (bake, checks, export,
report). Each stage's time is kept per object.

    pictures: several tries painted, each checked; the best kept (another round when none passes)
    shape:    the shape from the picture, brought to its triangle budget, set to its size, checked; another shape
              seed when a check fails, the best kept
    paint:    six views painted to fit the shape, back onto it
    finish:   the texture baked (its coverage checked), the .glb with its marks, the sidecar, the report
"""

import datetime
import hashlib
import json
import os
import shutil
import subprocess
import time

import numpy as np
from PIL import Image

from . import credentials, ledger, memory, registry, words
from .kept import Kept

MODEL_FOLDERS = {"flux1-schnell": "flux1-schnell", "birefnet": "birefnet", "triposg": "triposg",
                 "mv-adapter": "mv-adapter", "sdxl-base-1.0": "sdxl-base-1.0", "sdxl-vae": "sdxl-vae-fp16-fix",
                 "siglip2-so400m": "siglip2-so400m-patch14-384", "ernie-image-turbo": "ernie-image-turbo",
                 "flux2-klein-4b": "flux2-klein-4b"}
MODELS_USED = list(credentials.OBJECT_MODELS)
# SigLIP 2: whether each try shows the thing asked for (subject_judge), and for a thing with a lid, cover or doors,
# whether they are shut or open as asked (state_judge). A thing with a lid, cover or doors is not made without it; the
# rest are, their tries unjudged (setup lets it be declined).
STATE_MODEL = "siglip2-so400m"
DEFAULT_TRIES = 4
# One more round of tries when none of the first passes; then the best is taken and the job says it failed.
MOST_PICTURE_ROUNDS = 2
DEFAULT_SHAPE_TRIES = 2
SHAPE_FIRST_SEED = 42
PAINT_SEED = 0
# model-maker's own folder (the checkout or the unpacked release): setup puts its tools under it (.tools/llama-*).
MODEL_MAKER_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_TRIANGLES = 60000
# `make --triangles`: the budgets it takes (a game or video asset needs fewer than the default).
LEAST_TRIANGLES = 1000
MOST_TRIANGLES = 200000
# Every job's random generators start here (`same_random_state`).
JOB_RANDOM_SEED = 20261110
DEFAULT_TEXTURE = 2048


class Settings:
    def __init__(self, models=None, sources=None, tries=DEFAULT_TRIES, shape_tries=DEFAULT_SHAPE_TRIES,
                 triangles=DEFAULT_TRIANGLES, texture=DEFAULT_TEXTURE, verify=True, verify_full=False,
                 lead=words.DEFAULT_LEAD, paint_steps=None, picture_rounds=MOST_PICTURE_ROUNDS, touch_up_views=None, touch_up_strength=None,
                 require_lettering=False, require_question_judge=False, attempt=0, safety_question=False,
                 triangles_kept=False, whiskers=True, two_pictures=False):
        from .paint import STEPS
        from .touch_up import MOST_VIEWS, STRENGTH

        self.models = models or os.environ.get("MODEL_MAKER_MODELS", "models")
        self.sources = sources or os.environ.get("MODEL_MAKER_SOURCES", "sources")
        self.tries, self.shape_tries = tries, shape_tries
        self.triangles, self.texture, self.verify = triangles, texture, verify
        # `make --triangles N`: the budget held after the shape's repair too (within_budget); without it, as before.
        self.triangles_kept = triangles_kept
        # Whiskers on the animals that have them (whiskers.py); `make --no-whiskers` leaves them out.
        self.whiskers = whiskers
        # A four-legged animal painted from the front too (two_pictures.py): `make --two-pictures`.
        self.two_pictures = two_pictures
        self.lead, self.paint_steps, self.picture_rounds = lead, paint_steps or STEPS, picture_rounds
        self.touch_up_views = MOST_VIEWS if touch_up_views is None else touch_up_views
        self.touch_up_strength = STRENGTH if touch_up_strength is None else touch_up_strength
        # The measured run reads every picture for painted lettering: without a usable tesseract its jobs are not
        # made, and a try it could not read is not chosen (lettering.py).
        self.require_lettering = require_lettering
        # The question judge (question_judge.py): optional; a run that requires it counts a job it could not judge
        # as failing. `question_judge` is the running judge during a finish stage, else None, and
        # `question_judge_unavailable` why there is none.
        self.require_question_judge = require_question_judge
        # The chosen picture asked the safety question before its shape (question_judge.SAFETY_QUESTION).
        self.safety_question = safety_question
        self.question_judge, self.question_judge_unavailable = None, ""
        # Which attempt at the object this run is (0 the first): each later attempt's pictures, shapes and views are
        # painted from seeds after every seed the attempts before it used, so a refused object made again is new.
        self.attempt = attempt
        self.checked = set()
        # The kept record of files summed before (verified_record.py): none with --verify-full or MODEL_MAKER_VERIFY=full,
        # which sum every file again (the next run without it fills the record again).
        from . import verified_record

        self.verify_full = verify_full or verified_record.full_wanted()
        self.record = None if self.verify_full or not verify else verified_record.Record()

    def folder(self, name):
        return os.path.join(self.models, MODEL_FOLDERS[name])

    def verified(self, model_id, *names, checked=None):
        """The models' folders, each listed file checked against the registry first (`checked`: the files already
        checked, skipped; the warm process keeps one set for its life, a cold run this Settings' own). Without the
        check (`--no-verify`), unlisted code in them is still refused."""
        for name in names:
            if self.verify:
                registry.verify_folder(model_id, self.folder(name), checked=self.checked if checked is None else checked,
                                       record=self.record)
            else:
                registry.refuse_unlisted(model_id, self.folder(name))
        if self.record is not None:
            self.record.save()
        return [self.folder(name) for name in names]


class JobMismatch(Exception):
    """A job folder that holds another prompt's job, or the same prompt's made with other options."""


def job_folder(out, prompt, size_m=None, stands=None, symmetric=None, attempt=0, triangles=None, two_pictures=False):
    """A job's folder under `out`: its prompt's slug and a short hash of the prompt as read and the options given, so
    two prompts or two sizes never share a folder (by the slug alone, "a long wooden dining table, dark oak" and "...,
    pale pine" would share one, and every prompt with no Latin letters would be "object": the second `make` would
    return the first's model as its own)."""
    key = json.dumps([words.cleaned(prompt), size_m, stands, symmetric])
    if attempt:
        # A later attempt is its own job (the same folder would hand back the first attempt's object).
        key = json.dumps([words.cleaned(prompt), size_m, stands, symmetric, attempt])
    if triangles is not None:
        # A budget given (`make --triangles`) is its own job too; without one the folder stays as it was.
        key = json.dumps([*json.loads(key), {"triangles": triangles}])
    if two_pictures:
        # So is a job with a second picture (`make --two-pictures`).
        key = json.dumps([*json.loads(key), {"two_pictures": True}])
    return os.path.join(out, f"{words.slug_of(prompt)}-{hashlib.sha256(key.encode()).hexdigest()[:8]}")


class Job:
    """One object's folder and its record (job.json)."""

    def __init__(self, folder, prompt=None, size_m=None, stands=None, symmetric=None, settings=None, typed=None):
        self.folder = folder
        self.set_aside = False
        path = os.path.join(folder, "job.json")
        if os.path.exists(path):
            with open(path) as file:
                self.record = json.load(file)
            if prompt is not None:
                self.same_order(prompt, size_m, stands, symmetric)
                self.same_tries(settings)
            if settings is not None:
                self.whiskers_as(settings)
            return
        if prompt is None:
            raise FileNotFoundError(f"{path}: no job here")
        subject = words.subject_of(prompt)
        if stands is not None:
            subject.stands = stands
            subject.why["stands"] = f"{'stands' if stands else 'does not stand'}: set by --stands"
        if symmetric is not None:
            subject.symmetric = (subject.symmetric or ("across" if subject.is_weapon else "mirror")) if symmetric \
                else ""
            subject.why["symmetric"] = f"{'checked' if symmetric else 'not checked'}: set by --symmetric"
        # An object the tables do not list, with the animal version switched on: its size asked of the language
        # model, once, here (facts.py); kept in the record, so the job made again never asks.
        from . import facts as asked_facts

        facts = asked_facts.for_new_job(subject, size_m, settings)
        if facts is not None:
            subject.size_m = facts["size_m"]
            subject.why["size"] = f"{facts['size_m']:g} m: {facts['size_from']}"
        # The prompt as asked (cleaned): for a pair the subject holds the words for one ("a boot"), the job keeps
        # "a pair of boots" (its name, the folder's check, the judge's reading).
        asked = words.cleaned(prompt)
        self.record = {"prompt": asked, "slug": words.slug_of(asked), "subject": subject.__dict__,
                       "size_m": float(size_m or subject.size_m), "seconds": {}, "status": "started",
                       "made_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                       "options": {"size_m": size_m, "stands": stands, "symmetric": symmetric}}
        if facts is not None:
            self.record["facts"] = facts
        # A line corrected before the make (__main__.line_to_make): the line as typed, beside the one made.
        if typed is not None and words.cleaned(typed) != asked:
            self.record["typed"] = typed.strip()
        if settings is not None:
            self.record["settings"] = ledger.settings_of(settings)
        os.makedirs(folder, exist_ok=True)
        self.save()

    def same_order(self, prompt, size_m, stands, symmetric):
        """Refuses a folder whose job was made from another prompt or with other options."""
        asked = {"prompt": words.cleaned(prompt), "size_m": size_m, "stands": stands, "symmetric": symmetric}
        kept = {"prompt": self.record["prompt"], **self.record.get("options", {"size_m": size_m, "stands": stands,
                                                                               "symmetric": symmetric})}
        if "options" not in self.record and size_m is not None and float(size_m) != self.record["size_m"]:
            kept["size_m"] = self.record["size_m"]
        if asked != kept:
            raise JobMismatch(f"{self.folder} holds the job {kept}, not {asked}: give another --out")

    def whiskers_as(self, settings):
        """This run's --no-whiskers kept in the record, so the finish (and `finish` later) holds it. A record without
        settings gets them with only this key; a run without the option takes the key out of the record's settings."""
        if not getattr(settings, "whiskers", True):
            self.record.setdefault("settings", {})["whiskers"] = False
        elif self.record.get("settings") is not None:
            self.record["settings"].pop("whiskers", None)

    def same_tries(self, settings):
        """Refuses a folder whose pictures were painted with another --tries. The tries are not in the folder's name
        and a stage done is not run again, so the run would return the object of the first pictures as made with
        these. A record made before the settings were kept is taken as it is."""
        recorded = self.record.get("settings", {}).get("tries")
        if settings is None or recorded is None or recorded == settings.tries or not self.has("picture.png"):
            return
        raise JobMismatch(f"{self.folder} was made with --tries {recorded}, not {settings.tries}, and its pictures "
                          f"are painted: give --tries {recorded} to go on with it, --attempt N to make it again from "
                          f"new seeds, or another --out")

    def __getitem__(self, key):
        return self.record[key]

    @property
    def subject(self):
        subject = words.Subject(**self.record["subject"])
        # A choice the record predates is read from the words as they are read now.
        if "lies" not in self.record["subject"]:
            now = words.subject_of(self.record["prompt"])
            subject.lies = now.lies and subject.noun == now.noun
            if "lies" in now.why:
                subject.why["lies"] = now.why["lies"]
        return subject

    def path(self, *parts):
        return os.path.join(self.folder, *parts)

    def has(self, name):
        return os.path.exists(self.path(name))

    def save(self):
        with open(self.path("job.json.new"), "w") as file:
            json.dump(self.record, file, indent=1, default=float)
        os.replace(self.path("job.json.new"), self.path("job.json"))

    def timed(self, stage, seconds):
        self.record["seconds"][stage] = round(seconds, 1)
        self.save()


def _json_to(path, value):
    with open(path, "w") as file:
        json.dump(value, file, indent=1, default=float)


def _bytes_to(path, data):
    with open(path, "wb") as file:
        file.write(data)


def written(path, write):
    """`write(partial)` to a file beside `path`, then moved onto `path` in one step, so a kill mid-write leaves no
    file that looks finished (a stage is done when its file is there, so a cut-short archive would make every later
    run skip the stage and crash on it)."""
    base, ending = os.path.splitext(path)
    partial = f"{base}.partial{ending}"
    write(partial)
    os.replace(partial, path)


def same_random_state():
    """Every job, cold (`make`) or warm (the warm process's next job), starts from the same random state: torch's
    generators (the CPU's and every card's), numpy's and Python's own, seeded alike. Every model's own sampling is
    seeded by the job (the picture's, the shape's, the paint's), so this only makes sure that any draw nothing seeds
    is the same both ways; a new process's own torch state is random (torch seeds itself from the system), so a warm
    job could not copy a cold one's otherwise."""
    import random

    random.seed(JOB_RANDOM_SEED)
    np.random.seed(JOB_RANDOM_SEED)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(JOB_RANDOM_SEED)


def needs_card(stage):
    """Stops a card stage ("pictures", "shape", "paint") that cannot run on this computer's device, saying why (no
    card; the picture model's 4-bit loading only on CUDA): `device.stage_refusal`."""
    from . import device

    try:
        why = device.stage_refusal(stage, device.current())
    except device.DeviceError as error:
        raise SystemExit(str(error)) from None
    if why:
        raise SystemExit(why)


def loaded(models, stage, what, report):
    """A stage's models loaded: said and written to the ledger. A warm process that had them loads nothing and writes
    nothing (docs/metrics.md)."""
    if models.loaded_any:
        report(f"{what} loaded in {models.loaded_seconds:.0f} s")
        ledger.loaded(stage, models.loaded_seconds, models.checked_seconds)


def set_aside(job, stage, error, report):
    """A batch's job whose stage raised: its record says so and the later stages leave it (its ledger line, "aborted",
    is written already); the other jobs go on."""
    job.set_aside = True
    job.record["status"] = f"aborted at {stage}: {type(error).__name__}: {error}"[:400]
    job.save()
    report(f"{job['slug']}: {job.record['status']}")


def each_job(todo, stage, settings, work, report, keep_going, after=None):
    """`work(job, found)` for each job, in its ledger stage. Without `keep_going` (`make`, the warm process) an error
    ends the run; in a batch the job is set aside and the others go on, so later prompts still get their lines, and
    the batch its `run` line and times."""
    for job in todo:
        # Each job's stage starts from the one random state, so a batch's job is drawn as a `make`'s is (a batch
        # interleaves the stages of its jobs, so one state set once would not do).
        same_random_state()
        try:
            with ledger.stage(job, stage, settings) as found:
                result = work(job, found)
        except Exception as error:
            if not keep_going:
                memory.give_back()
                raise
            set_aside(job, stage, error, report)
            memory.give_back()
            continue
        # The job's arrays are dropped with its stage (each stage reads its job's files from its folder), and the
        # memory they held handed back, so a batch's memory does not grow with its jobs.
        memory.give_back()
        if after is not None:
            after(job, result)


def loading(todo, stage, settings, report, keep_going, load):
    """A stage's models loaded by `load()`; when that raises (out of the card's memory, a file refused), every job
    waiting for them gets an "aborted" line, and in a batch is set aside: None is returned."""
    try:
        return load()
    except Exception as error:
        for job in todo:
            ledger.aborted(job, stage, error, settings)
        if not keep_going:
            raise
        for job in todo:
            set_aside(job, stage, error, report)
        return None


def pictures_stage(jobs, settings, report=print, kept=None, keep_going=False):
    from . import animal_pictures

    todo = [j for j in jobs if not j.has("picture.png")]
    if not todo:
        return
    needs_card("pictures")
    # An animal's pictures are the animal painter's, chosen by the question judge (animal_pictures). The animals'
    # first: the painter's process needs nearly a whole 12 GB card, and once this process has used the card it keeps
    # about 190 MiB there until it ends (measured on the 3060: 11,709 MiB free after the objects' pictures, all
    # caches freed; the painter needs 11,900). Each job's pictures are drawn as before (same_random_state).
    animals = [j for j in todo if animal_pictures.is_animal(j)]
    todo = [j for j in todo if not animal_pictures.is_animal(j)]
    if animals:
        animal_pictures.stage(animals, settings, report, (kept or Kept()).counting(), keep_going)
    if todo:
        object_pictures(todo, settings, report, kept, keep_going)


def object_pictures(todo, settings, report, kept, keep_going):
    # A cold run's models are this stage's alone; a warm process's are kept between jobs (see kept).
    models = (kept or Kept()).counting()

    def load():
        judge = models.state_judge(settings) if model_present(settings, STATE_MODEL, STATE_MODEL) else None
        return models.picture_painter(settings), models.cutter(settings), judge

    found = loading(todo, "pictures", settings, report, keep_going, load)
    if found is None:
        return
    paint, cutter, judge = found
    loaded(models, "pictures", "picture models", report)
    if judge is None:
        report(NO_SUBJECT_JUDGE)
    from . import lettering

    if not lettering.reader().usable:
        report(f"{NO_LETTERING_READER}: {lettering.reader().why}")
    each_job(todo, "pictures", settings, lambda job, found: picture_job(job, settings, paint, cutter, judge, found,
                                                                        report), report, keep_going)
    models.done_with("pictures")


def picture_job(job, settings, paint, cutter, judge, found, report):
    from . import lettering, painter, picture_checks, state_judge, subject_judge, upright

    started = time.time()
    subject = job.subject
    prompt = words.picture_prompt(subject, settings.lead)
    # Each try's cut-out is read for letters the words do not ask for (11 November 2026: release 1's unseen "an iron
    # anvil" was chosen with made-up words painted on its side; docs/history/lettering.md).
    lettering_asked = words.lettering_asked(subject.prompt)
    first = painter.seed_of(prompt) + settings.attempt * settings.picture_rounds * settings.tries
    os.makedirs(job.path("pictures"), exist_ok=True)
    # Each try is judged to show the thing asked for, and any quality its words name, and one that does not is not
    # chosen (10 November 2026: every war hammer chosen had an axe-like head, which this check refuses:
    # docs/history/war-hammers.md; a curved dagger painted straight: docs/history/several-and-qualities.md, "Qualities
    # the words name").
    directions = subject_judge.directions_of(judge, subject) if judge else None
    made = []
    for round_number in range(settings.picture_rounds):
        seeds = range(first + round_number * settings.tries, first + (round_number + 1) * settings.tries)
        tried = painter.tries(paint, cutter, prompt, seeds, report)
        if directions is not None:
            for seed, picture, mask, result in tried:
                subject_judge.add_subject_check(result, subject, *subject_judge.judged(judge, picture, mask,
                                                                                        directions))
                report(f"picture {seed}: {result.checks[-1].words}")
        if subject.state:
            wanted, unwanted = words.state_texts(subject)
            for seed, picture, mask, result in tried:
                state_judge.add_state_check(result, subject, judge.share(picture, mask, wanted, unwanted))
                report(f"picture {seed}: {result.checks[-1].words}")
        for seed, picture, mask, result in tried:
            check = lettering.add_lettering_check(result, np.asarray(picture.convert("RGB")), mask, lettering_asked,
                                                  settings.require_lettering)
            report(f"picture {seed}: {check.words}")
        if subject.weapon_kind == "hafted":
            # Ranked, never refused: the finish stands the weapon upright whatever the picture (upright).
            for seed, picture, mask, result in tried:
                result.checks.append(upright.standing_check(mask))
        made += tried
        if any(result.passed for _, _, _, result in made):
            break
    rounds = round_number + 1
    # Each picture with its content credentials (credentials.py): made by AI, and by which models.
    for seed, picture, mask, result in made:
        credentials.save_picture(picture, job.path("pictures", f"{seed}.png"), credentials.PICTURE_MODELS)
        credentials.save_picture(Image.fromarray(mask.astype(np.uint8) * 255), job.path("pictures", f"{seed}-mask.png"),
                                 credentials.CUT_OUT_MODELS)
    best = picture_checks.best_try([result for _, _, _, result in made])
    seed, picture, mask, result = made[best]
    chosen_lettering = next(c for c in result.checks if c.name == lettering.NAME)
    job.record["picture"] = {"prompt": prompt, "lead": settings.lead, "seed": seed, "passed": result.passed,
                             "state_judged": bool(subject.state), "subject_judged": directions is not None,
                             "lettering_judged": lettering.was_read(chosen_lettering),
                             "lettering_asked": lettering_asked, "rounds": rounds,
                             "tries": {str(s): r.as_dict() for s, _, _, r in made}}
    job.record["lettering"] = lettering_record(chosen_lettering, "pictures")
    job.timed("pictures", time.time() - started)
    # The record and the cut-out first, the picture (which marks the stage done) last, each whole or not at all.
    written(job.path("mask.png"), lambda path: shutil.copyfile(job.path("pictures", f"{seed}-mask.png"), path))
    written(job.path("picture.png"), lambda path: shutil.copyfile(job.path("pictures", f"{seed}.png"), path))
    found.update({"tries": len(made), "tries_passing": sum(r.passed for _, _, _, r in made), "rounds": rounds,
                  "chosen_passed": result.passed,
                  "faults": sorted({c.name for _, _, _, r in made for c in r.checks if not c.passed and c.counted})})
    report(f"{job['slug']}: picture {seed} chosen ({'passes' if result.passed else 'fails'} its checks)")


def lettering_record(check, read_at, version=None):
    """Whether the chosen picture was read for painted lettering, by which tesseract, at which stage, and why not:
    carried into the provenance, the report and the ledger, so a job not read is never taken for one read and
    passed (`tools/trial/summary.py` does not count it as a pass)."""
    from . import lettering

    judged = lettering.was_read(check) if check is not None else False
    if version is None and judged:
        version = lettering.reader().version
    return {"judged": judged, "tesseract": version if judged else None, "read_at": read_at,
            "why": "" if judged else (check.words if check is not None else
                                      f"{lettering.NOT_JUDGED} (the job was made before the check)")}


def shape_stage(jobs, settings, report=print, kept=None, keep_going=False):
    todo = [j for j in jobs if not j.has("shape.npz")]
    if not todo:
        return
    needs_card("shape")
    # Loaded before the first job's stage, so its time is a load, not counted in the first shape's time.
    models = (kept or Kept()).counting()
    shape_net = loading(todo, "shape", settings, report, keep_going, lambda: models.shape_models(settings))
    if shape_net is None:
        return
    loaded(models, "shape", "shape model", report)
    each_job(todo, "shape", settings, lambda job, found: shape_job(job, settings, shape_net, found, report), report,
             keep_going)
    models.done_with("shape")


def wants_whiskers(record):
    """Whether a job's finish adds whiskers to an animal that has them: not when it was made with --no-whiskers."""
    return (record.get("settings") or {}).get("whiskers", True)


def whiskers_wanted(record, subject, seen=None):
    """(whether the finish adds whiskers, why not): not to a kind without them, not with --no-whiskers, and not when a
    budget given (`make --triangles`) would leave the body under LEAST_TRIANGLES: then the body keeps all of it.
    `seen`: the whiskers its front picture showed (two_pictures.remembered_whiskers)."""
    from . import grown_whiskers, whiskers

    if whiskers.kind_of(subject) is None:
        return False, "a kind without whiskers"
    if not wants_whiskers(record):
        return False, "left out: --no-whiskers"
    budget = record.get("settings") or {}
    if budget.get("triangles_kept") and budget.get("triangles") is not None and \
            budget["triangles"] - grown_whiskers.most_triangles(subject, seen) < LEAST_TRIANGLES:
        return False, f"left out: --triangles {budget['triangles']} leaves no room for them"
    return True, ""


def within_budget(record, corners, triangles, colours, kept_for_parts=0):
    """`make --triangles N` (N104): the mesh the bake gets at most N triangles. The shape stage brings the shape to N,
    but the finish's own steps can add some after it (the levelling's cut through the base: a gift box at 20,000 came
    to 20,074), so here, after the levelling and before the bake makes the UVs and texture, it is simplified to N
    again. The corners kept are a subset, so each keeps its colour. `kept_for_parts`: triangles the parts our code adds
    after the checks may take (an animal's whiskers), kept out of the body's share. The budget is read from the job's
    own record, so a finish made again holds it too; a job made without --triangles is not touched. Returns (corners,
    triangles, colours, what was done or None)."""
    settings = record.get("settings") or {}
    most = settings.get("triangles")
    if not settings.get("triangles_kept") or most is None:
        return corners, triangles, colours, None
    most -= kept_for_parts
    if len(triangles) <= most:
        return corners, triangles, colours, None
    from . import simplify

    kept_corners, kept_triangles, used, how = simplify.simplified(corners, triangles, most)
    return kept_corners, kept_triangles, colours[used], {"triangles_before": int(len(triangles)),
                                                         "triangles": int(len(kept_triangles)), "by": how,
                                                         **({"kept_for_parts": kept_for_parts} if kept_for_parts
                                                            else {})}


def shape_job(job, settings, shape_net, found, report):
    from . import cutout, inspection, mesh_repair, object_checks, simplify

    started = time.time()
    rgb = np.asarray(Image.open(job.path("picture.png")).convert("RGB"))
    mask = np.asarray(Image.open(job.path("mask.png"))) > 127
    subject = job.subject
    tries = []
    for k in range(settings.shape_tries):
        seed = SHAPE_FIRST_SEED + settings.attempt * settings.shape_tries + k
        dense_corners, dense_triangles, specks = shape_net.make(rgb, cutout.for_shape(mask), seed=seed)
        corners, triangles, _, simplifier = simplify.simplified(dense_corners, dense_triangles, settings.triangles)
        corners = object_checks.set_down(corners.astype(np.float64), job["size_m"], along_length=subject.is_weapon)
        corners, triangles, _ = mesh_repair.repaired(corners, triangles)
        # Judged as the finish will judge it (inspection.judged: carved, laid, levelled); the shape is kept as made.
        judgement = inspection.judged(subject, mask, corners, triangles, rgb)
        checks, measures = judgement.checks, judgement.measures
        measures["specks_left_out"] = len(specks)
        # Which simplifier brought it to its budget: edge collapses keep the shape, the grid fallback may step a thin
        # part's outline.
        measures["simplified_by"] = simplifier
        written(job.path(f"shape-{seed}.npz"), lambda path: np.savez_compressed(path, corners=corners,
                                                                                triangles=triangles))
        tries.append({"seed": seed, "checks": [c.as_dict() for c in checks], "measures": measures,
                      "score": list(inspection.score(checks, measures)),
                      "dense_triangles": int(len(dense_triangles))})
        counted = [c for c in checks if c.counted]
        report(f"{job['slug']}: shape {seed}: {sum(c.passed for c in counted)} of {len(counted)} checks pass")
        if all(c.passed for c in counted):
            break
    best = max(tries, key=lambda t: tuple(t["score"]))
    job.record["shape"] = {"seed": best["seed"], "tries": tries}
    from . import two_pictures

    write_shape = shape_put_right(job, best["seed"], report) if two_pictures.used(job.record) else \
        lambda path: shutil.copyfile(job.path(f"shape-{best['seed']}.npz"), path)
    job.timed("shape", time.time() - started)
    # The record first, the shape (which marks the stage done) last, whole or not at all.
    written(job.path("shape.npz"), write_shape)
    found.update({"tries": len(tries), "seed": best["seed"],
                  "first_passed": all(c["passed"] for c in tries[0]["checks"] if c.get("counted", True)),
                  "faults": sorted({c["name"] for t in tries for c in t["checks"]
                                    if not c["passed"] and c.get("counted", True)})})


def left_as_made(job, what, error, report):
    """The words for a step of the second picture that failed for one animal: said, and kept in its record. Such a
    step never costs the animal; it goes on as it is made without the step."""
    why = str(error) if type(error).__name__ == "NoHead" else f"{type(error).__name__}: {error}"
    report(f"{job['slug']}: {what}: {why}")
    return {"why": why}


def head_end(job):
    """At which end of the shape the side picture shows the head: +1 (+x), -1 (-x), or None when it was not asked."""
    return job.record.get("shape", {}).get("head_end", {}).get("at")


def head_end_measured(job, corners, triangles, report):
    """Keeps in the job's record at which end the side picture's eye lies (skeleton_fitter.facing_by_eye)."""
    from . import head_pass, skeleton_fitter

    try:
        mask = np.asarray(Image.open(job.path("mask.png"))) > 127
        eye = head_pass.eye_on_shape(job.record["two_pictures"]["side_eye"], mask, corners, corners.mean(0))
        at, beyond = skeleton_fitter.facing_by_eye(corners, triangles, eye[0])
        job.record["shape"]["head_end"] = {"at": at, "eye_beyond_feet": round(beyond, 2)}
        if at is None:
            report(f"{job['slug']}: the side picture's eye lies between the feet: the shape says where the head is")
    except Exception as error:  # noqa: BLE001 - said, and the shape says where the head is
        job.record["shape"]["head_end"] = left_as_made(job, "the side picture does not say where the head is", error,
                                                       report)


def shape_put_right(job, seed, report):
    """How the kept shape is written for an animal with a second picture: the small faults of its head put right first
    (shape_fixes.py). A head that cannot be measured leaves the shape as made."""
    from . import shape_fixes, whiskers

    made = np.load(job.path(f"shape-{seed}.npz"))
    corners, triangles = made["corners"], made["triangles"]
    head_end_measured(job, corners.astype(np.float64), triangles.astype(np.int64), report)
    try:
        fixed, nostrils, record = shape_fixes.fixed(corners.astype(np.float64), triangles.astype(np.int64),
                                                    whiskers.kind_of(job.subject) is not None,
                                                    getattr(job.subject, "noun", ""), head_end(job))
        report(f"{job['slug']}: the shape's head: {record}")
    except Exception as error:  # noqa: BLE001 - said, and the shape stays as made
        fixed, nostrils = corners, np.zeros((0, 3))
        record = left_as_made(job, "the shape's head stays as made", error, report)
    job.record["shape"]["head_fixes"] = record
    return lambda path: np.savez_compressed(path, corners=fixed.astype(corners.dtype), triangles=triangles,
                                            nostrils=nostrils)


def paint_stage(jobs, settings, report=print, kept=None, keep_going=False):
    todo = [j for j in jobs if not j.has("painted.npz")]
    if not todo:
        return
    needs_card("paint")
    models = (kept or Kept()).counting()
    painter = loading(todo, "paint", settings, report, keep_going, lambda: models.view_painter(settings))
    if painter is None:
        return
    loaded(models, "paint", "view painter", report)
    inpainter = LazyInpainter(models, settings, report)

    def work(job, found):
        inpainter.load_seconds = 0.0
        found["steps"] = settings.paint_steps
        paint_job(job, settings, painter, report, inpainter)
        found["touch_up_views"] = len(job.record["paint"].get("touch_up", {}).get("views", []))
        # The inpainter's loading is a load, not the paint's time (it has its own ledger line).
        found[ledger.NOT_THE_STAGES] = inpainter.load_seconds

    each_job(todo, "paint", settings, work, report, keep_going)
    models.done_with("paint")


class LazyInpainter:
    """The touch-up's inpainter, loaded the first time a job needs it (a warm process's, the first time any job
    did)."""

    def __init__(self, models, settings, report):
        self.models, self.settings, self.report = models, settings, report
        self.load_seconds = 0.0

    def __call__(self, *args):
        made = self.models.counting().inpainter(self.settings)
        loaded(self.models, "touch-up", "inpainter", self.report)
        # Its files' check and its loading are not the paint's time.
        self.load_seconds += self.models.loaded_seconds + self.models.checked_seconds
        return made(*args)


def paint_job(job, settings, painter, report, inpainter=None):
    from . import touch_up, two_pictures

    started = time.time()
    shape = np.load(job.path("shape.npz"))
    rgb = np.asarray(Image.open(job.path("picture.png")).convert("RGB"))
    mask = np.asarray(Image.open(job.path("mask.png"))) > 127
    colours, known, cloud, views, record = painted_views(job, painter, shape, rgb, mask, settings, report)
    job.record["paint"] = {"steps": settings.paint_steps, "six_views": record}
    head_painted = False
    if two_pictures.used(job.record):
        cloud, views, head_painted = painted_from_front(job, painter, shape, mask, cloud, views, settings, report)
    sources = np.zeros(len(cloud[0]), dtype=np.int16)
    if inpainter is not None and settings.touch_up_views:
        # What the six views missed, painted from views chosen to see it, the fill judged (see touch_up).
        cloud, touched, sources = touch_up.touched_up(
            inpainter, shape["corners"].astype(np.float64), shape["triangles"], colours, cloud,
            words.paint_prompt(job.subject), seed=PAINT_SEED, most=settings.touch_up_views, report=report,
            views_out=job.path("views"), models=job_models(job))
        touched["strength"] = settings.touch_up_strength
        job.record["paint"]["touch_up"] = touched
    paint = {
        "colours": colours.astype(np.float32), "known": known, "cloud_points": cloud[0], "cloud_normals": cloud[1],
        "cloud_colours": cloud[2], "cloud_from": sources,
        # Each point's view (-1 the touch-up's), and each view's direction towards its camera: the bake leaves a
        # view's point out where another view painted the place more squarely (view_agreement).
        "cloud_view": np.concatenate([views["view_of"], np.full(len(sources) - len(views["view_of"]), -1, np.int8)]),
        "view_directions": views["directions"]}
    if head_painted:
        paint = joined_on_the_head(job, paint, shape, mask, report)
    job.timed("paint", time.time() - started - getattr(inpainter, "load_seconds", 0.0))
    # The record first, the paint (which marks the stage done) last, whole or not at all.
    written(job.path("painted.npz"), lambda path: np.savez_compressed(path, **paint))


def painted_from_front(job, painter, shape, mask, cloud, views, settings, report):
    """An animal with a second picture: the front of its body and its head painted again from it (head_pass.py).
    Returns (the cloud, its views, whether they were). A head that cannot be measured leaves the paint as it was."""
    from . import credentials, head_pass, two_pictures

    started = time.time()
    try:
        cloud, views, pictures, record = head_pass.painted_again(
            painter, shape["corners"].astype(np.float64), shape["triangles"].astype(np.int64), mask,
            two_pictures.references(job), words.paint_prompt(job.subject), job.record["paint"]["six_views"]["kept_seed"],
            settings.paint_steps, cloud, views, report, head_end(job))
    except Exception as error:  # noqa: BLE001 - said, and the paint stays as it was
        job.record["paint"]["from_front"] = left_as_made(job, "the head is not painted again", error, report)
        return cloud, views, False
    for name, image in pictures.items():
        credentials.save_picture(image, job.path("views", name), job_models(job))
    job.record["paint"]["from_front"] = {**record, "seconds": round(time.time() - started, 1)}
    return cloud, views, True


def joined_on_the_head(job, paint, shape, mask, report):
    """The paint with one view for each place of the head (paint_join.py); without the head's own views when they
    cannot be joined."""
    from . import paint_join, view_agreement

    try:
        matched = eyes_matched(job, shape)
    except Exception as error:  # noqa: BLE001 - said, and the side view keeps the eyes
        matched = ()
        job.record["paint"]["eyes_matched"] = left_as_made(job, "the eyes are not measured", error, report)
    try:
        paint, record = paint_join.joined(paint, shape["corners"].astype(np.float64),
                                          shape["triangles"].astype(np.int64),
                                          job.record["two_pictures"]["side_eye"], mask, shape["nostrils"], matched,
                                          head_end(job))
    except Exception as error:  # noqa: BLE001 - said, and the head keeps the paint of the whole body's views
        job.record["paint"]["joined"] = left_as_made(job, "the head's own views are left out", error, report)
        of_body = paint["cloud_view"] < view_agreement.HEAD_VIEWS_FROM
        return {**paint, **{name: paint[name][of_body] for name in paint_join.POINT_ARRAYS},
                "view_directions": paint["view_directions"][:view_agreement.HEAD_VIEWS_FROM]}
    job.record["paint"]["joined"] = record
    report(f"{job['slug']}: the painted views joined on the head: {record}")
    if record.get("eyes_from") == "side":
        return eyes_from_the_picture(job, paint, shape, report)
    return paint


def side_picture_and_views(job):
    """The sharp side picture, how wide the head's box is in it, and the painted side views of the head."""
    from . import clean_pictures, picture_eyes, two_pictures

    sharp, views = two_pictures.references(job).sharp_side, {}
    box = job.record["two_pictures"]["face"]["side_box"]
    for number, _ in picture_eyes.SIDE_VIEWS:
        with Image.open(job.path("views", f"head-{number}.png")) as view:
            views[number] = view.convert("RGB")
    return sharp, (box[2] - box[0]) * clean_pictures.SHARPER, views


def eyes_matched(job, shape):
    """Both eyes as the front view and the side views of the head paint them (eye_match.py)."""
    from . import eye_match, picture_eyes

    kept, laid = job.record["two_pictures"], job.record["paint"]["from_front"]["head"]
    sharp, head_side, side_views = side_picture_and_views(job)

    def side_eye(level, box):
        return picture_eyes._picture_eye(np.asarray(sharp.convert("RGBA")).astype(float), kept["side_eye"], head_side,
                                         level, box, laid["side_picture_moved"])

    with Image.open(job.path("views", f"head-{laid['face_view']}.png")) as view, \
            Image.open(job.path("two-pictures", "head-front.png")) as picture:
        return eye_match.found(shape["corners"].astype(np.float64), shape["triangles"].astype(np.int64),
                               view.convert("RGB"), picture.convert("RGB"), kept["face"], side_views, side_eye,
                               head_end(job))


def eyes_from_the_picture(job, paint, shape, report):
    """An animal whose eyes the side view sees better: the eyes of its side picture on both sides of its head
    (picture_eyes.py). When that fails, the painted eyes stay."""
    from . import picture_eyes

    try:
        sharp, head_side, views = side_picture_and_views(job)
        paint, record = picture_eyes.laid_on_head(
            paint, shape["corners"].astype(np.float64), shape["triangles"].astype(np.int64), views, sharp,
            job.record["two_pictures"]["side_eye"], head_side,
            job.record["paint"]["from_front"]["head"]["side_picture_moved"], head_end(job))
    except Exception as error:  # noqa: BLE001 - said, and the painted eyes stay
        record = left_as_made(job, "the painted eyes stay", error, report)
    job.record["paint"]["eyes"] = record
    return paint


def job_models(job):
    """The models that made a job's object, its pictures' painter the one its record names (an animal's: the animal
    painter; an object's: the list as it always was)."""
    return credentials.painted_by(credentials.OBJECT_MODELS, credentials.painter_of(job.record),
                                  credentials.is_edited(job.record))


def painted_views(job, painter, shape, rgb, mask, settings, report):
    """The six views painted, and painted again from the next seed while a side view is out of family with its
    neighbours (`view_agreement.REPAINT_FROM`), at most `view_agreement.MOST_REPAINTS` times; the try that agrees best
    is kept, its views in views/ and every try's in views/seed-N/. Returns (colours, known, cloud, its views, the
    record: each try's seed and agreement, the seed kept, the kept try's side views lifted and by how much)."""
    from . import paint, upright, view_agreement

    # A hafted weapon is painted standing upright, as the finish turns it (upright); its paint is kept in the frame
    # the shape was made in.
    turn = upright.rotation_for_paint(shape["corners"].astype(np.float64), shape["triangles"]) \
        if job.subject.weapon_kind == "hafted" else None
    tries, made = [], []
    for repaint in range(view_agreement.MOST_REPAINTS + 1):
        seed = PAINT_SEED + settings.attempt * (view_agreement.MOST_REPAINTS + 1) + repaint
        found = paint.painted(painter, shape["corners"], shape["triangles"], rgb, mask, words.paint_prompt(job.subject),
                              seed=seed, views_out=job.path("views", f"seed-{seed}"), report=report,
                              steps=settings.paint_steps, with_views=True, turn=turn, models=job_models(job))
        # Judged on the painter's own views: a dark side lifted still counts as out of family.
        agreement = view_agreement.measured(found[2][0], found[2][1], found[3].get("unlifted", found[2][2]),
                                            found[3]["view_of"])
        tries.append({"seed": seed, **agreement})
        made.append(found)
        report(f"views from seed {seed}: the most unlike side view {agreement['worst']:.0%} unlike its neighbours")
        if agreement["worst"] < view_agreement.REPAINT_FROM:
            break
    kept = view_agreement.kept_try(tries)
    chosen = job.path("views", f"seed-{tries[kept]['seed']}")
    for name in sorted(os.listdir(chosen)):
        shutil.copyfile(os.path.join(chosen, name), job.path("views", name))
    record = {"tries": tries, "kept_seed": tries[kept]["seed"], "repaint_from": view_agreement.REPAINT_FROM,
              "lifted": made[kept][3].get("lifted", [])}
    return (*made[kept], record)


def repository_version():
    """The repository's version: `git describe` in a checkout; in a tarball made by `git archive` (a release's
    download), the commit git wrote into `version.txt` (its `export-subst` attribute); else "unknown"."""
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        done = subprocess.run(["git", "-C", here, "describe", "--always", "--dirty"], capture_output=True, text=True,
                              check=True)
        return done.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        pass
    try:
        with open(os.path.join(here, "version.txt")) as file:
            written = file.read().strip()
    except OSError:
        return "unknown"
    return written if written and "$Format" not in written else "unknown"


def finish_stage(jobs, settings, report=print, keep_going=False):
    """The CPU's part: bake, checks, export, sidecar, report. Runs again whenever asked (it is quick)."""

    def work(job, _):
        started = time.time()
        grouped, measures = finished(job, settings, report)
        # Saved with the finish's time, last: the batch's run started again skips a job finished from this paint.
        job.record["finished_from"] = made_stamp(job)
        job.timed("finish", time.time() - started)
        return grouped, measures

    def after(job, result):
        # The job's line after its stage's, as before.
        ledger.finished(job, settings, *result)
        report(f"{job['slug']}: {job.record['status']} ({job.path(job['slug'] + '.glb')})")

    from . import question_judge

    where = question_judge.found(MODEL_MAKER_ROOT, settings.models)
    judge, unavailable = None, ""
    if not where.usable:
        unavailable = where.why
        report(f"{question_judge.NAME}: {where.why}")
    else:
        # Started on its own: a job's error later is the job's, never taken for a failed start.
        try:
            judge = question_judge.Judge(where).__enter__()
        except (RuntimeError, OSError) as error:
            unavailable = f"the question judge did not start: {error}"
            report(f"{question_judge.NAME}: {question_judge.NOT_JUDGED} ({unavailable})")
    settings.question_judge, settings.question_judge_unavailable = judge, unavailable
    try:
        each_job(jobs, "finish", settings, work, report, keep_going, after)
    finally:
        settings.question_judge, settings.question_judge_unavailable = None, ""
        if judge is not None:
            judge.__exit__(None, None, None)


def judged_fill(folder, painted, touch_record, made_corners, made_triangles):
    """The touch-up's fill judged as the finished model shows it: (its measures, the picture of the worst view or
    None). The fill the touch-up kept is judged as kept (`touch_up.fill_fit`). A place it left out (or never painted)
    shows the colour spread to it from round it, so it is judged by the paint round it on the finished model
    (`touch_up.left_out_places`): a large place whose ring is not one colour is a smear. The fill as the inpainter
    painted it, before what was foreign was left out, is shown beside them and not counted: those pixels never reach
    the model (kept in the record, or measured again from the saved tries for a record made before that)."""
    from . import touch_up

    sources = touch_up.fill_sources(painted, touch_record)
    made_cloud = tuple(painted[k].astype(np.float64) for k in ("cloud_points", "cloud_normals", "cloud_colours"))
    filled = sources is not None and (sources > 0).any()
    least = touch_up.filled_misfit(*made_cloud, sources) if filled else None
    fit = touch_up.fill_fit(*made_cloud, sources if sources is not None else np.zeros(len(made_cloud[0])),
                            made_corners, touch_record["views"], least=least)
    fit["judged"] = "as kept"
    fit["left_out"] = touch_up.left_out_places(made_corners, made_triangles,
                                               np.asarray(painted["colours"], dtype=np.float64), made_cloud,
                                               touch_record["views"])
    if touch_record.get("judged"):
        views = os.path.join(folder, "views")
        found = touch_up.as_painted(touch_record) or (
            touch_up.replayed_as_painted(made_corners, made_triangles, painted, touch_record, views)
            if os.path.isdir(views) else None)
        if found is not None:
            fit["as_painted"] = {"views": found[0], "patches": found[1]}
    fill_shown = None
    if filled or fit["left_out"]["largest_place"] > 0:
        worst = touch_up.worst_view(fit)
        view = touch_record["views"][worst]
        fill_shown = (touch_up.fill_picture(made_corners, made_triangles, made_cloud, sources, view["turn_deg"],
                                            view["tilt_deg"], least=least, colours=painted["colours"]),
                      f"the touch-up's view {worst} ({view['turn_deg']}° round, {view['tilt_deg']:.0f}° above) on the "
                      f"finished model: its kept fill green where its colour is found in the paint round it, red "
                      f"foreign ({(fit['views'] or [0.0])[min(worst, len(fit['views']) - 1)]:.1%} of this view's kept "
                      f"fill); places left unpainted larger than {touch_up.LARGEST_FOREIGN_PATCH:.0%} of the object's "
                      f"size ringed, magenta a smear (neither the paint round it nor the colour spread into it one "
                      f"colour), blue not")
    return fit, fill_shown


def finished(job, settings, report=print):
    from . import bake, glb, inspection, likeness, lying, picture_checks as P, render
    from . import lettering, skeleton_report, state_judge, subject_judge, two_pictures, view_agreement
    from . import report as pages
    from .mesh_tools import corner_normals

    subject = job.subject
    shape = np.load(job.path("shape.npz"))
    made_corners, made_triangles = shape["corners"].astype(np.float64), shape["triangles"].astype(np.int64)
    mask = np.asarray(Image.open(job.path("mask.png"))) > 127
    # Repaired, carved, laid, levelled and checked as the shape stage judged its tries (inspection.judged); the made
    # shape is kept as it was.
    picture = Image.open(job.path("picture.png")).convert("RGB")
    judgement = inspection.judged(subject, mask, made_corners, made_triangles, np.asarray(picture))
    corners, triangles, laid, level = judgement.corners, judgement.triangles, judgement.laid, judgement.level
    checks, measures, overlay = judgement.checks, judgement.measures, judgement.overlay
    painted = None
    views_agree = None
    body_spacing = None
    if job.has("painted.npz"):
        painted = np.load(job.path("painted.npz"))
        colours, cloud = judgement.paint_followed(made_corners, painted)
        if "cloud_view" in painted.files:
            # One view per place: where two views see a surface, the squarer one's points only (view_agreement).
            keep = view_agreement.one_view_per_place(painted["cloud_points"], painted["cloud_normals"],
                                                     painted["cloud_view"], painted["view_directions"])
            if "chosen" in painted.files:
                # A head painted from two pictures: its views are joined already (paint_join.py).
                keep = keep | painted["chosen"]
            cloud = tuple(np.asarray(part)[keep] for part in cloud)
            view_of = painted["cloud_view"]
            if (view_of >= view_agreement.HEAD_VIEWS_FROM).any():
                # The head's own views are far denser: how far the bake reaches comes from the views of the whole.
                of_body = ((view_of >= 0) & (view_of < view_agreement.HEAD_VIEWS_FROM))[keep]
                body_spacing = bake.cloud_spacing(np.asarray(cloud[0], np.float64)[of_body])
            views_agree = (job.record.get("paint", {}).get("six_views") or
                           {"tries": [{"seed": PAINT_SEED, **view_agreement.measured(
                               painted["cloud_points"], painted["cloud_normals"], painted["cloud_colours"],
                               painted["cloud_view"])}], "kept_seed": PAINT_SEED})
            views_agree = {**views_agree, "points_kept": round(float(keep.mean()), 4)}
    else:
        report(f"{job['slug']}: not painted; baked in plain clay")
        colours, cloud = np.full((len(corners), 3), 0.75), None
    # An animal with whiskers (whiskers.py): their triangles come out of a budget given (`make --triangles`).
    from . import grown_whiskers, two_pictures
    from . import whiskers as whisker_part

    seen_whiskers = two_pictures.remembered_whiskers(job)
    with_whiskers, whiskers_why = whiskers_wanted(job.record, subject, seen_whiskers)
    corners, triangles, colours, cut = within_budget(job.record, corners, triangles, colours,
                                                     grown_whiskers.most_triangles(subject, seen_whiskers)
                                                     if with_whiskers else 0)
    if cut is not None:
        measures["budget_cut"] = cut
    baked = bake.baked(corners, triangles, colours, cloud, settings.texture, spacing=body_spacing)
    paint_checks = [inspection.coverage_check(baked["coverage"], baked["coverage_all_texels"])] if cloud is not None \
        else []
    views = [job.path("views", f"view-{k}.png") for k in range(6)]
    if cloud is not None and all(os.path.exists(path) for path in views):
        # The coverage counts a texel painted whatever its colour: a view that came back black would pass it.
        shares = [inspection.black_share(np.asarray(Image.open(path).convert("RGB")) / 255) for path in views]
        measures["views_black"] = shares
        paint_checks.append(inspection.views_check(shares))
    if views_agree is not None:
        measures["views_agree"] = views_agree
        paint_checks.append(inspection.views_agree_check(views_agree))
    fill_shown = None
    touch_record = job.record.get("paint", {}).get("touch_up")
    if cloud is not None and (touch_record or {}).get("views"):
        fit, fill_shown = judged_fill(job.folder, painted, touch_record, made_corners, made_triangles)
        measures["fill"] = fit
        paint_checks.append(inspection.fill_check(fit))
    measures["bake"] = {"coverage": baked["coverage"], "coverage_all_texels": baked["coverage_all_texels"],
                        "texels_per_m": baked["texels_per_m"],
                        "overlap": baked["overlap"], "side": settings.texture}
    triangle_uvs = baked["uvs"][baked["triangles"]]
    painted_at = render.texture_lookup(triangle_uvs, baked["texture"])
    likeness_picture = None
    if cloud is not None:
        outline = measures["outline"]
        difference, within, likeness_picture = likeness.likeness(
            np.asarray(picture), mask, lying.to_made(baked["corners"], laid), baked["triangles"], painted_at,
            outline["turn_deg"], outline["tilt_deg"], outline.get("distance"))
        measures["likeness"] = {"mean_delta_e": difference, "share_within_10": within}
    normals = corner_normals(corners, triangles)[baked["original"]]
    marks = inspection.marks_of(measures)
    # A bow's string, by our own code after the checks (they judge the shape model's work): see weapon_checks.
    parts = []
    if subject.weapon_kind == "bow":
        from .weapon_checks import STRING_COLOUR, STRING_RADIUS_M, bow_string

        string = bow_string(corners, triangles)
        if "corners" in string:
            parts.append({"name": "string", "corners": string["corners"], "triangles": string["triangles"],
                          "colour": STRING_COLOUR})
            measures["string"] = {"made_by": "model-maker's own code (a cord between the tips found)",
                                  "from": string["from"], "to": string["to"], "brace_m": string["brace_m"],
                                  "radius_m": STRING_RADIUS_M}
        else:
            measures["string"] = {"drawn": False, "brace_m": string["brace_m"], "why": string["why"]}
    # The chosen picture checked again, so a measure corrected since it was painted counts; SigLIP 2's verdicts (the
    # thing asked for, and the state) need its model and are kept from when the picture was chosen. The lettering
    # needs no card and is read again, with the words as read now; without a usable tesseract here, the reading made
    # when the picture was chosen is kept (and a job never read says so).
    picture_result = P.checked(np.asarray(picture), mask)
    chosen = job.record.get("picture", {})
    chosen_try = chosen.get("tries", {}).get(str(chosen.get("seed")), {})
    for name in (subject_judge.NAME, state_judge.NAME):
        kept_check = state_judge.check_from_record(chosen_try, name)
        if kept_check is not None:
            picture_result.checks.append(kept_check)
    required = bool((job.record.get("settings") or {}).get("require_lettering"))
    if lettering.reader().usable:
        # An animal made from two pictures: the picture it was chosen by is read, not the clean one that took its place
        # (the wrinkles of a good pig were read as letters there, with no other try left to choose).
        read = (np.asarray(two_pictures.as_painted(job)), two_pictures.mask_as_painted(job)) \
            if two_pictures.used(job.record) else (np.asarray(picture), mask)
        lettering_check = lettering.add_lettering_check(picture_result, *read, words.lettering_asked(subject.prompt),
                                                        required)
        job.record["lettering"] = lettering_record(lettering_check, "finish")
    else:
        kept_check = state_judge.check_from_record(chosen_try, lettering.NAME)
        if kept_check is not None:
            picture_result.checks.append(kept_check)
        if kept_check is None:
            # Made before the check, and no reader here to read it now.
            job.record["lettering"] = {"judged": False, "tesseract": None, "read_at": "finish",
                                       "why": lettering.reader().why}
        elif not lettering.was_read(kept_check):
            job.record["lettering"] = lettering_record(kept_check, "pictures")
        elif "lettering" not in job.record:
            # Read when the picture was chosen, before the reading was recorded apart: its version not known.
            job.record["lettering"] = {"judged": True, "tesseract": None, "read_at": "pictures", "why": ""}
    # The finished object, painted, from eight sides: shown in the report, and asked whether it is the thing named.
    turntable = render.turntable(baked["corners"], baked["triangles"], painted_at)
    from . import question_judge

    # Required by this run or by the run that made the job (a measured job finished again stays required).
    required_judge = settings.require_question_judge or bool(
        (job.record.get("settings") or {}).get("require_question_judge"))
    # The turntable shows the one made: a pair's ("a pair of iron gauntlets") is asked about one ("an iron gauntlet").
    asked_check, job.record["question_judge"] = question_judge.object_check(
        settings.question_judge, turntable, job.subject.prompt, required_judge,
        getattr(settings, "question_judge_unavailable", ""))
    # The pictures asked the same, as a note (asked here, where the judge runs, not beside the picture model).
    tries = {}
    for seed in job.record.get("picture", {}).get("tries", {}):
        if os.path.exists(job.path("pictures", f"{seed}.png")):
            with Image.open(job.path("pictures", f"{seed}.png")) as found:
                tries[str(seed)] = found.convert("RGB")
    chosen_seed = str(job.record.get("picture", {}).get("seed"))
    if settings.question_judge is not None:
        try:
            # The pictures show one: a pair's ("two iron candlesticks") are painted from the words for one.
            painted = job.subject.prompt
            note = question_judge.picture_note(settings.question_judge, tries, chosen_seed, painted)
            job.record["question_judge"]["pictures"] = note
            if note.get("none_reaches"):
                report(f"{job['slug']}: note: to the question judge none of its pictures shows {painted}; if "
                       f"the object is another thing, say what it looks like (\"{painted}, <its parts>\")")
        except question_judge.ASK_ERRORS as error:
            job.record["question_judge"]["pictures"] = {"judged": False, "why": f"{type(error).__name__}: {error}"}
    paint_checks = [*paint_checks, asked_check]
    # A four-legged animal's skeleton (0.6, a preview), fitted on the .glb's own corners before the verdict: its head
    # is checked on it ("head straight", with the shape's checks; skeleton_report.head_check). Shown in the report and
    # kept beside the .glb below; the .glb itself carries no joints yet.
    skeleton = skeleton_pictures = None
    if skeleton_report.is_four_legged(subject):
        skeleton, skeleton_pictures = skeleton_report.made(baked["corners"], baked["triangles"],
                                                             head_end(job))
        head = skeleton_report.head_check(baked["corners"], baked["triangles"], skeleton)
        if head is not None:
            checks = [*checks, head]
    # Whiskers, by our own code after the checks (they judge the models' work), from the fitted skeleton: one part in
    # one plain colour; the body's own data is only read. The record names the part, or why there is none.
    whiskers_made = None
    if whisker_part.kind_of(subject) is not None:
        whiskers_made = whisker_part.made(subject, baked["corners"], baked["triangles"], skeleton, with_whiskers,
                                          whiskers_why, seen_whiskers)
        job.record["whiskers"] = measures["whiskers"] = whiskers_made["record"]
        if whiskers_made["part"] is not None:
            parts.append(whiskers_made["part"])
    grouped = {"picture": [c.as_dict() for c in picture_result.checks], "shape": [c.as_dict() for c in checks],
               "paint": [c.as_dict() for c in paint_checks]}
    every = [c for group in grouped.values() for c in group]
    every = [c for c in every if c.get("counted", True)]
    job.record["status"] = "passes every check" if all(c["passed"] for c in every) else \
        "fails: " + "; ".join(c["name"] for c in every if not c["passed"])
    judged_by_siglip = chosen.get("state_judged") or chosen.get("subject_judged")
    models_used = registry.used_record(list(credentials.painted_by(MODELS_USED, credentials.painter_of(job.record),
                                                              credentials.is_edited(job.record)))
                                       + ([STATE_MODEL] if judged_by_siglip else []))
    slug = job["slug"]
    provenance = {
        "made_by": "model-maker", "version": repository_version(), "made_at": job["made_at"],
        "prompt": job["prompt"], **({"typed": job.record["typed"]} if "typed" in job.record else {}),
        "picture_words": job.record.get("picture", {}).get("prompt"),
        "paint_words": words.paint_prompt(subject),
        "paint_steps": job.record.get("paint", {}).get("steps"),
        "picture_lead": job.record.get("picture", {}).get("lead", "floating"),
        "seeds": {"picture": job.record.get("picture", {}).get("seed"),
                  "shape": job.record.get("shape", {}).get("seed"),
                  "paint": (job.record.get("paint", {}).get("six_views") or {}).get("kept_seed", PAINT_SEED),
                  **({"front_picture": two_pictures.FRONT_SEED} if two_pictures.used(job.record) else {})},
        "subject": {k: v for k, v in job["subject"].items() if k != "prompt"},
        "size_m": job["size_m"], "models": models_used,
        # Which simplifier brought the kept shape to its budget (the tool's words; None for a job made before it was
        # recorded).
        "simplified_by": next((t["measures"].get("simplified_by") for t in job.record.get("shape", {}).get("tries", [])
                               if t["seed"] == job.record.get("shape", {}).get("seed")), None),
        "levelled": level if level else {"trimmed": False, "words": "not a thing that stands: not levelled"},
        "laid": laid,
        "carved": measures["carved"],
        "note": "Made by AI models from a text prompt. The use restrictions of the CreativeML Open RAIL++-M licence "
                "(Stable Diffusion XL, its Attachment A) apply to this model.",
        "marks": {name: {"at": [round(float(x), 4) for x in where], "up": [round(float(x), 4) for x in up]}
                  for name, (where, up, _) in marks.items()},
        "status": job.record["status"], "checks": grouped, "seconds": job["seconds"],
        # Whether the chosen picture was read for painted lettering, and by which tesseract (lettering.py): a job not
        # read passes nothing about lettering.
        "lettering_judged": job.record["lettering"]["judged"],
        "tesseract_version": job.record["lettering"]["tesseract"],
        "lettering": job.record["lettering"],
        # Whether the finished object was asked if it is the thing named, and its answer (question_judge.py).
        "question_judge": job.record["question_judge"],
        # An unlisted object's facts asked of the language model, and what of them was used (facts.py).
        **({"facts": job.record["facts"]} if "facts" in job.record else {}),
        "measures": json.loads(json.dumps(measures, default=float)),
    }
    pictures = {"picture.png": (pages.thumbnail(picture, 360), "the picture it was made from"),
                "picture-cut.png": (pages.thumbnail(pages.mask_picture(mask), 360), "its cut-out")}
    if two_pictures.used(job.record):
        pictures["picture-front.png"] = (pages.thumbnail(Image.open(two_pictures.path(job, "front.png")), 360),
                                         "the same animal from the front, painted by the picture editor")
    for seed, result in job.record.get("picture", {}).get("tries", {}).items():
        if os.path.exists(job.path("pictures", f"{seed}.png")):
            words_said = "passes" if result["passed"] else "fails: " + "; ".join(
                c["name"] for c in result["checks"] if not c["passed"] and c.get("counted", True))
            pictures[f"try-{seed}.png"] = (pages.thumbnail(Image.open(job.path("pictures", f"{seed}.png")), 180),
                                           f"try {seed}: {words_said}")
    pictures["outline.png"] = (overlay, "outlines: green both, red the picture's alone, blue the model's alone")
    pictures["turntable.png"] = (turntable, "painted, turned in steps of 45° from the front")
    pictures["bare.png"] = (render.turntable(corners, triangles), "the bare shape, the same turns")
    pictures["coverage.png"] = (pages.thumbnail(baked["coverage_picture"], 360),
                                "the texture: green painted by a view, red colour spread from neighbours")
    if fill_shown is not None:
        pictures["fill.png"] = fill_shown
    if likeness_picture is not None:
        found = measures["likeness"]
        pictures["coverage-likeness.png"] = (
            likeness_picture, f"likeness: the picture, the painted model from the same view, their difference (green "
            f"alike, red unlike); mean colour difference {found['mean_delta_e']:.1f}, "
            f"{found['share_within_10']:.0%} of it within 10")
    if measures.get("weapon"):
        pictures["marks.png"] = (pages.drawn_marks(baked["corners"], baked["triangles"], painted_at, measures),
                                 "the grip (blue line, the ring where the hand goes) and the tip (red)")
    for k in range(6):
        if job.has(os.path.join("views", f"view-{k}.png")):
            pictures[f"views-{k}.png"] = (pages.thumbnail(Image.open(job.path("views", f"view-{k}.png")), 200),
                                          f"painted view {k}")
    if measures.get("whiskers", {}).get("part"):
        shown = whisker_part.picture(baked["corners"], baked["triangles"], painted_at, whiskers_made)
        if shown is not None:
            pictures["whiskers.png"] = (shown, f"the whiskers our code added ({measures['whiskers']['a_side']} a "
                                               f"side, {measures['whiskers']['triangles']} triangles): the muzzle "
                                               "from the front, the left, the right and above")
    # The skeleton fitted above: its pictures in the report, its file beside the .glb.
    if skeleton is not None:
        pictures.update(skeleton_pictures)
        written(job.path(f"{slug}.skeleton.json"), lambda path: skeleton_report.file_written(path, skeleton))
    # Every picture of the job with its content credentials: the report's written signed, any made before model-maker
    # signed its pictures signed now (their pixels as they are); the sidecar and the report say what holds.
    pages.pictures_written(job.path("report"), pictures, signed=True, painter=credentials.painter_of(job.record),
                           edited=credentials.is_edited(job.record))
    marking = credentials.marked_pictures(credentials.job_pictures(job.folder), job.folder)
    provenance["content_credentials"] = marking
    written(job.path(f"{slug}.provenance.json"), lambda path: _json_to(path, provenance))
    # The .glb's texture is a picture the models painted: signed too. The .glb itself says plainly what made it.
    data = glb.glb_bytes(slug, baked["corners"], baked["triangles"], normals, baked["uvs"], baked["texture"],
                         marks=marks, parts=parts, pair=job.subject.pair,
                         pair_footwear=job.subject.noun in glb.FOOTWEAR or any(
                             f in job.subject.prompt.lower().split() for f in glb.FOOTWEAR),
                         extras={"made_by": "model-maker", "prompt": job["prompt"], "pair": job.subject.pair,
                                              "provenance": f"{slug}.provenance.json",
                                              "status": job.record["status"],
                                              "made_with_ai": MADE_WITH_AI_NOTE,
                                              "generator": {"name": credentials.GENERATOR,
                                                            "version": provenance["version"]}},
                         texture_signed=lambda texture: credentials.signed_bytes(
                             texture, "image/png", credentials.TRAINED, job_models(job)))
    written(job.path(f"{slug}.glb"), lambda path: _bytes_to(path, data))
    pages.written(job.path("report"), job.record, grouped, measures, pictures, models_used, marking,
                  pictures_done=True, skeleton=skeleton)
    job.save()
    return grouped, measures


# The .glb's plain note (asset.extras): a mesh need not be marked, but saying it costs nothing.
MADE_WITH_AI_NOTE = "This 3-D object was made by AI models (its sidecar names them), with model-maker's own code."


# A thing with a lid, a cover or doors is not made without the state judge (setup lets SigLIP 2 be declined).
NEEDS_STATE_MODEL = ("needs SigLIP 2, which judges whether a lid, a cover or doors are shut or open as asked; it is not "
                     "downloaded here (run ./setup.sh again and accept it)")


# Without SigLIP 2 the other things are made, each try unjudged against its prompt; the run says so.
NO_SUBJECT_JUDGE = ("SigLIP 2 is not downloaded: the pictures are not checked to show the thing asked for (run "
                    "./setup.sh again and accept it)")
# Without a usable tesseract (optional) the pictures are not read for painted lettering; the run and each try say so.
NO_LETTERING_READER = ("tesseract cannot read the pictures for painted lettering (optional, recommended: version 5 or "
                       "newer with its English data; docs/setup.md says how to install it)")
# A run that requires the reader (`--require-lettering`, the measured run) makes no job without it.
NEEDS_LETTERING_READER = ("the run requires tesseract to read the pictures for painted lettering "
                          "(--require-lettering), and it cannot")
# A run that requires the question judge (`--require-question-judge`, the measured run) makes no job without it.
NEEDS_QUESTION_JUDGE = "the run requires the question judge (--require-question-judge), and it is not here"


def model_present(settings, name, model_id):
    """Whether every file the registry lists for a model is in its folder (its sums are checked when it loads)."""
    folder = settings.folder(name)
    return all(os.path.isfile(os.path.join(folder, path)) for path in registry.sums_of(registry.models()[model_id]))


def safety_checked(jobs, settings, report):
    """Each job's chosen picture asked the safety question once, before its shape (question_judge.SAFETY_QUESTION);
    a picture over its limit ends the job as not made, its pictures removed. Without the judge, the job goes on and
    its record says it was not asked."""
    from . import question_judge

    waiting = [job for job in jobs if "safety" not in job.record and job.has("picture.png")]
    if not waiting:
        return
    where = question_judge.found(MODEL_MAKER_ROOT, settings.models)
    if not where.usable:
        for job in waiting:
            job.record["safety"] = {"asked": False, "why": where.why}
            job.save()
        return
    with question_judge.Judge(where) as judge:
        for job in waiting:
            with Image.open(job.path("picture.png")) as picture:
                try:
                    refused, share = question_judge.safety_answer(judge, picture.convert("RGB"))
                except question_judge.ASK_ERRORS as error:
                    job.record["safety"] = {"asked": False, "why": f"{type(error).__name__}: {error}"}
                    job.save()
                    continue
            job.record["safety"] = {"asked": True, "share": share, "limit": question_judge.SAFETY_LIMIT,
                                    "refused": refused}
            job.save()
            if refused:
                for name in os.listdir(job.folder):
                    if name.endswith(".png") or name == "pictures":
                        target = os.path.join(job.folder, name)
                        shutil.rmtree(target) if os.path.isdir(target) else os.remove(target)
                not_made(job, question_judge.SAFETY_ANSWER, report)
                job.set_aside = True


def not_made(job, why, report):
    job.record["status"] = f"not made: {why}"
    job.save()
    ledger.not_made(job, why)
    report(f"{job['prompt']}: {why}")


def no_picture_passed(job, settings, report):
    """A job none of whose pictures passed its checks ends there: the finish would fail it on them, after the shape
    and the paint had spent some 6 minutes of the card. Its line says which failed."""
    chosen = job.record["picture"]
    checks = chosen.get("tries", {}).get(str(chosen.get("seed")), {}).get("checks", [])
    failed = [c["name"] for c in checks if not c["passed"] and c.get("counted", True)]
    job.record["status"] = "fails: " + "; ".join(failed or ["the picture's checks"])
    job.save()
    job.set_aside = True
    ledger.finished(job, settings, {"picture": checks}, {})
    report(f"{job['slug']}: no picture passed its checks; not shaped ({job.record['status']})")


# A run stopped before a stage the computer's memory cannot hold (75, try again later, is a missing model's).
NOT_ENOUGH_MEMORY_EXIT = 74


class NotEnoughMemory(Exception):
    """A stage not started for want of the computer's memory (memory.room_for); the batch stops, and goes on from that
    stage when started again with the same --out."""


# A stage is wanted for a job whose file that stage writes last is not there yet (each written whole or not at all:
# `written`); the finish whenever it has not finished since its paint.
STAGE_FILES = {"pictures": "picture.png", "shape": "shape.npz", "paint": "painted.npz"}


def made_stamp(job):
    """What the finish is made from, as a stamp: the paint's file (or, unpainted, the shape's), its size and time, and
    --no-whiskers when the job's record says it for a kind that has whiskers, so a batch run again with that choice
    changed finishes such a job again (and no other)."""
    from . import whiskers

    left_out = " no-whiskers" if not wants_whiskers(job.record) and whiskers.kind_of(job.subject) is not None else ""
    for name in ("painted.npz", "shape.npz"):
        if job.has(name):
            found = os.stat(job.path(name))
            return f"{name} {found.st_size} {found.st_mtime_ns}{left_out}"
    return None


def baked_side(job):
    """The texture side the job's finish baked, from its sidecar; None when that is not known."""
    try:
        with open(job.path(f"{job['slug']}.provenance.json")) as file:
            return json.load(file).get("measures", {}).get("bake", {}).get("side")
    except (OSError, ValueError, AttributeError):
        return None


def finished_since_paint(job, texture=None):
    """Whether the job was finished from the paint (or shape) it has now, its model written, and (`texture` given)
    baked at that side: a batch run again with another --texture bakes again, as `make` does. A finish whose side is
    not known is kept."""
    if not (job.record.get("finished_from") is not None and job.record.get("finished_from") == made_stamp(job)
            and job.has(f"{job['slug']}.glb")):
        return False
    side = baked_side(job) if texture is not None else None
    return side is None or side == texture


def stage_wanted(job, stage, texture=None):
    if stage in STAGE_FILES:
        return not job.has(STAGE_FILES[stage])
    return not finished_since_paint(job, texture)


def check_memory(stage, out, report):
    """A stage this batch's folder measured a need for, which the memory cannot hold now, is not started: killed by the
    system's out-of-memory killer, a batch loses what it was doing; stopped here, it is started again with the same
    --out and goes on from this stage. Against the trials' needs alone it only warns (memory.py)."""
    measured = memory.measured_needs(out).get(stage) if out else None
    if measured:
        room, why = memory.room_for(stage, measured)
        if not room:
            raise NotEnoughMemory(f"{why}, as this batch measured it: not started. The jobs' finished stages are "
                                  f"kept; free some memory and run the same command again to go on from here.")
        return
    room, why = memory.room_for(stage, memory.KNOWN_NEEDS_MB[stage])
    if not room:
        report(f"memory: {why}, as measured on our trials' machine; going on. If the system stops this run for want "
               f"of memory, close other programs and run the same command again: finished stages are kept.")


def run(jobs, settings, report=print, stages=("pictures", "shape", "paint", "finish"), kept=None, keep_going=False):
    """Each stage over the jobs, but for things not made yet (each says why, and is left as it is). `kept`: the warm
    process's models, kept between jobs (see kept); a cold run loads each stage's own. `keep_going` (a batch): a job
    whose stage raises is set aside and the rest go on."""
    # Which certificate signs the pictures' content credentials, said once a run (the test one: untrusted).
    report(credentials.current().words)
    for job in jobs:
        if job.subject.not_yet:
            not_made(job, job.subject.not_yet, report)
    jobs = [job for job in jobs if not job.subject.not_yet]
    # Without SigLIP 2 a chest's picture cannot be judged; such jobs are not made, the rest are (the missing folder
    # must not end a whole batch before any job).
    if "pictures" in stages and not model_present(settings, STATE_MODEL, STATE_MODEL):
        for job in jobs:
            if job.subject.state and not job.has("picture.png"):
                not_made(job, NEEDS_STATE_MODEL, report)
                job.set_aside = True
    # The measured run reads every picture for lettering: without a usable reader its jobs are not made.
    if "pictures" in stages and settings.require_lettering:
        from . import lettering

        if not lettering.reader().usable:
            for job in jobs:
                if not job.set_aside and not job.has("picture.png"):
                    not_made(job, f"{NEEDS_LETTERING_READER}: {lettering.reader().why}", report)
                    job.set_aside = True
    # A run that requires the question judge makes nothing it could not judge: without it, its jobs are not made
    # (rather than shaped and painted, then failed).
    if settings.require_question_judge:
        from . import question_judge

        where = question_judge.found(MODEL_MAKER_ROOT, settings.models)
        why = where.why
        if where.usable:
            # Present is not enough: a server that cannot run here would fail every job after its card's work.
            runs, said = question_judge.server_runs(where)
            why = "" if runs else f"its llama-server does not run here ({said})"
        if why:
            for job in jobs:
                if not job.set_aside and not job.has("picture.png"):
                    not_made(job, f"{NEEDS_QUESTION_JUDGE}: {why}", report)
                    job.set_aside = True
    if getattr(settings, "two_pictures", False) and "shape" in stages:
        from . import two_pictures

        # Said before anything is painted: an animal asked for with two pictures is not quietly made with one.
        two_pictures.asked_for(jobs, settings, report, (kept or Kept()).checked)
    # The batch's folder: where each stage's measured need of the computer's memory is kept (memory.py).
    out = os.path.dirname(os.path.abspath(jobs[0].folder)) if jobs else None
    for stage in stages:
        jobs = [job for job in jobs if not job.set_aside]
        if stage in ("shape", "paint"):
            for job in jobs:
                if not job.has("shape.npz") and job.record.get("picture", {}).get("passed") is False:
                    no_picture_passed(job, settings, report)
            jobs = [job for job in jobs if not job.set_aside]
        if stage == "shape" and settings.safety_question:
            safety_checked(jobs, settings, report)
            jobs = [job for job in jobs if not job.set_aside]
        if stage == "shape" and getattr(settings, "two_pictures", False):
            from . import two_pictures

            two_pictures.stage(jobs, settings, report, (kept or Kept()).counting())
            jobs = [job for job in jobs if not job.set_aside]
        if not any(stage_wanted(job, stage, settings.texture) or (stage == "finish" and not keep_going)
                   for job in jobs):
            continue
        check_memory(stage, out, report)
        memory.reset_peak()
        if stage == "finish":
            # A batch started again finishes only the jobs not finished from their present paint at this texture
            # side; `make` finishes its job every time (it is quick, and the command a user runs again to see a change).
            wanted = [job for job in jobs if not keep_going or stage_wanted(job, "finish", settings.texture)]
            finish_stage(wanted, settings, report, keep_going)
        else:
            {"pictures": pictures_stage, "shape": shape_stage, "paint": paint_stage}[stage](jobs, settings, report, kept,
                                                                                         keep_going)
        memory.give_back()
        peak, held = memory.peak_mb(), memory.in_use_mb()
        if peak is not None and out is not None:
            memory.record_need(out, stage, peak)
            report(f"memory: the {stage} stage's peak {peak / 1024:.1f} GB; {held / 1024:.1f} GB held after it")
        if peak is not None:
            ledger.stage_memory(os.path.basename(out) if out else None, stage, len(jobs), peak, held)
