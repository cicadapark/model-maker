"""An animal's pictures: painted by the animal painter, cut and checked, and the one to make chosen by the question
judge, at a stricter limit than an object's note.

Measured on fresh four-legged names (21 Nov 2026): four pictures a name from the animal painter, the question judge
asked "Does this picture show <the animal>?" of each whole picture, the highest yes kept when it reaches 0.90 (among the
pictures that pass the cut-out checks first: a right animal is not lost to a shadow on its best picture), the name
refused under it. At 0.90 the wrong kind kept fell from 39 % to 20 % of names on other painters' pictures, and 8 of
12 fresh names were kept right, 1 wrong. So an animal gets exactly one round of four pictures (more rounds were never
measured: each raises the chance that a wrong picture reaches the limit), and never the object painter's.

Order of events, so the card and the computer's memory hold one big model at a time: the object painter closed; the
animal painter's process paints every animal job's pictures and ends; the cutter (and SigLIP 2, when downloaded) cut
and check each picture, recorded as for an object, then closed; the question judge starts on the CPU and is asked of
every picture; then the choice."""

import os
import time

import numpy as np
from PIL import Image

from . import animal_painter, credentials, ledger, question_judge, registry, words

PAINTER_ID = credentials.ANIMAL_PAINTER
LIMIT = 0.90
TRIES = 4
NOT_KNOWN = "The painter does not seem to know this animal well enough; nothing was made."
NOT_ALL_JUDGED = "The animal's pictures could not all be judged; nothing was made. Run the same command again."
NEEDS_JUDGE = "Animals need the question judge, which chooses the animal's picture: run ./setup.sh --with-animals."


def is_animal(job):
    return job.subject.kind == "animal"


def seeds_of(picture_words, attempt=0):
    from . import painter

    first = painter.seed_of(picture_words) + attempt * TRIES
    return list(range(first, first + TRIES))


def chosen(scores, limit=LIMIT, passing=None):
    """The seed kept: the highest yes at or above the limit, the lower seed on a tie; None under it. `scores`: {seed:
    yes share}; a missing answer (None) is an error for the caller, never a choice. `passing`: the seeds whose picture
    passes its checks (the cut-out's): the choice is made among them first, so a right animal is not lost to a
    shadow on its best-scored picture; when none of them reaches the limit, among all (that picture then fails its
    checks, as before). The limit is the same either way."""
    if passing is not None:
        among = {seed: share for seed, share in scores.items() if seed in passing}
        kept = chosen(among, limit) if among else None
        if kept is not None:
            return kept
    best = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[0]
    return best[0] if best[1] >= limit else None


def refused(job, why, report):
    from .pipeline import not_made

    not_made(job, why, report)
    job.set_aside = True


def stage(todo, settings, report, kept, keep_going, root=None, judge_class=None, paint=None):
    """The animal jobs of the pictures stage (`todo`: jobs whose subject is an animal and that have no picture)."""
    from . import pipeline

    root = root or pipeline.MODEL_MAKER_ROOT
    from . import device

    try:
        why = device.animal_refusal(device.current())
    except device.DeviceError as error:
        why = str(error)
    if why:  # the child is never started off an NVIDIA card under Linux
        for job in todo:
            refused(job, why, report)
        return
    where = question_judge.found(root, settings.models)
    if not where.usable:
        for job in todo:
            refused(job, NEEDS_JUDGE, report)
        return
    kept.closed("picture painter")
    checking = time.time()
    try:
        weights = settings.verified(PAINTER_ID, PAINTER_ID, checked=kept.checked)[0]
    except (registry.RefusedFile, OSError) as error:  # a missing or changed file: said once for every animal job
        for job in todo:
            refused(job, "Animals are not set up: run ./setup.sh --with-animals "
                         f"({type(error).__name__}: {str(error)[:200]})", report)
        return
    # The painter's 22 GiB checked before its process starts, under no other clock.
    ledger.loaded("animal painter's files checked", 0.0, time.time() - checking)
    asked = []
    for job in todo:
        picture_words = words.picture_prompt(job.subject, settings.lead)
        job.animal = {"words": picture_words, "seeds": seeds_of(picture_words, settings.attempt)}
        asked += [{"words": picture_words, "seed": seed} for seed in job.animal["seeds"]]
    out = os.path.dirname(os.path.abspath(todo[0].folder))
    started = time.time()
    try:
        made, measures = (paint or animal_painter.paint)(asked, weights, root, out)
    except animal_painter.Failed as error:
        for job in todo:
            refused(job, str(error), report)
        return
    painted_seconds = time.time() - started
    pictures = {}
    for picture, image in made:
        pictures.setdefault(picture["words"], {})[picture["seed"]] = image
    checked = cut_and_check(todo, pictures, settings, kept, report)
    scores = judged(todo, pictures, where, report, judge_class)
    for job in todo:
        if job.set_aside:
            continue
        pipeline.each_job([job], "pictures", settings,
                          lambda job, found: kept_picture(job, pictures[job.animal["words"]], checked[job.folder],
                                                          scores[job.folder], measures,
                                                          painted_seconds / len(todo), settings, found, report),
                          report, keep_going)


def cut_and_check(todo, pictures, settings, kept, report):
    """Each picture's cut-out and checks, as an object's are (recorded; they do not choose): {job folder: {seed:
    (mask, result)}}. The cutter and SigLIP 2 are closed after."""
    from . import lettering, picture_checks, subject_judge
    from .pipeline import STATE_MODEL, model_present

    cutter = kept.cutter(settings)
    judge = kept.state_judge(settings) if model_present(settings, STATE_MODEL, STATE_MODEL) else None
    found = {}
    for job in todo:
        subject = job.subject
        directions = subject_judge.directions_of(judge, subject) if judge else None
        job.animal["subject_judged"] = directions is not None
        found[job.folder] = {}
        for seed, picture in pictures[job.animal["words"]].items():
            mask = cutter.mask(picture)
            result = picture_checks.checked(np.asarray(picture), mask)
            if directions is not None:
                subject_judge.add_subject_check(result, subject, *subject_judge.judged(judge, picture, mask,
                                                                                        directions))
            lettering.add_lettering_check(result, np.asarray(picture), mask, words.lettering_asked(subject.prompt),
                                          settings.require_lettering)
            found[job.folder][seed] = (mask, result)
            report(f"{job['slug']}: picture {seed}: {'passes' if result.passed else 'fails: ' + '; '.join(result.faults())}")
    kept.done_with("pictures")
    return found


def judged(todo, pictures, where, report, judge_class=None):
    """The question judge's yes for every picture: {job folder: {seed: share}}; a job any of whose answers is missing
    after the judge's one restart is refused (its scores None)."""
    scores = {}
    with (judge_class or question_judge.Judge)(where) as judge:
        for job in todo:
            question = question_judge.PICTURE_QUESTION.format(prompt=question_judge.asked_words(job["prompt"]))
            job.animal["question"] = question
            asked = {}
            try:
                for seed, picture in sorted(pictures[job.animal["words"]].items()):
                    asked[seed] = judge.ask_or_restart(question_judge.as_data(picture), question).share
            except question_judge.ASK_ERRORS:
                asked = {}
            if len(asked) != TRIES or any(share is None for share in asked.values()):
                refused(job, NOT_ALL_JUDGED, report)
                scores[job.folder] = None
                continue
            scores[job.folder] = asked
            report(f"{job['slug']}: the judge's yes " + ", ".join(f"{s} {v:.2f}" for s, v in asked.items()))
    return scores


def kept_picture(job, pictures, checked, scores, measures, painted_seconds, settings, found, report):
    """The judge's choice kept as the job's picture, every try saved with the animal painter's credentials; or the
    job refused when no picture reaches the limit."""
    from .pipeline import lettering_record, written

    from . import lettering

    started = time.time()
    picture_models = credentials.painted_by(credentials.PICTURE_MODELS, PAINTER_ID)
    cut_models = credentials.painted_by(credentials.CUT_OUT_MODELS, PAINTER_ID)
    os.makedirs(job.path("pictures"), exist_ok=True)
    for seed, picture in pictures.items():
        mask = checked[seed][0]
        credentials.save_picture(picture, job.path("pictures", f"{seed}.png"), picture_models)
        credentials.save_picture(Image.fromarray(mask.astype(np.uint8) * 255), job.path("pictures", f"{seed}-mask.png"),
                                 cut_models)
    passing = {s for s in pictures if checked[s][1].passed}
    seed = chosen(scores, passing=passing)
    child = {key: measures.get(key) for key in ("encode_seconds", "load_seconds", "resident_peak_mb", "versions",
                                                "card", "wall_seconds", "reserve_cap_fraction", "pinned_peak_mb")}
    child["card_allocated_mb"] = max(p["card_allocated_mb"] for p in measures["pictures"])
    child["card_reserved_mb"] = max(p["card_reserved_mb"] for p in measures["pictures"])
    found.update({"tries": len(pictures), "painter": PAINTER_ID, "judge_limit": LIMIT,
                  "best_yes": round(max(scores.values()), 4), "child_card_allocated_mb": child["card_allocated_mb"],
                  "child_card_reserved_mb": child["card_reserved_mb"]})
    record = {"prompt": job.animal["words"], "lead": settings.lead, "painter": PAINTER_ID, "chosen_by": "question judge",
              "question": job.animal["question"], "limit": LIMIT, "scores": {str(s): v for s, v in scores.items()},
              "rounds": 1, "painter_process": child, "chosen_among": "passing" if seed in passing else "all",
              "tries": {str(s): checked[s][1].as_dict() for s in pictures}}
    if seed is None:
        record.update({"seed": None, "passed": False})
        job.record["picture"] = record
        job.timed("pictures", painted_seconds + time.time() - started)
        from .pipeline import not_made

        not_made(job, NOT_KNOWN, report)
        job.set_aside = True
        found["chosen_passed"] = False
        return
    mask, result = checked[seed]
    chosen_lettering = next(c for c in result.checks if c.name == lettering.NAME)
    record.update({"seed": seed, "passed": result.passed, "state_judged": False,
                   "subject_judged": job.animal["subject_judged"],
                   "lettering_judged": lettering.was_read(chosen_lettering),
                   "lettering_asked": words.lettering_asked(job.subject.prompt)})
    job.record["picture"] = record
    job.record["lettering"] = lettering_record(chosen_lettering, "pictures")
    job.timed("pictures", painted_seconds + time.time() - started)
    written(job.path("mask.png"), lambda path: _copy(job.path("pictures", f"{seed}-mask.png"), path))
    written(job.path("picture.png"), lambda path: _copy(job.path("pictures", f"{seed}.png"), path))
    found.update({"chosen_passed": result.passed, "tries_passing": sum(checked[s][1].passed for s in pictures)})
    report(f"{job['slug']}: picture {seed} chosen by the judge (yes {scores[seed]:.2f}; "
           f"{'passes' if result.passed else 'fails'} its checks)")


def _copy(source, path):
    import shutil

    shutil.copyfile(source, path)
