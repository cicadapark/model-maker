"""model-maker's command line.

    model-maker make "an old looking chair" [--out DIR] [--size 0.9] [--tries 4] [--as-typed] ...
                                                         a line that names nothing known is corrected first, and
                                                         says so (rough.py); --as-typed makes it as typed
    model-maker batch PROMPTS.txt --out DIR [...]       many prompts, stage by stage, a time per object
    model-maker finish DIR [DIR ...]                     the CPU's part again for made jobs (bake, checks, report)
    model-maker inspect MESH --picture PNG --prompt TEXT --out DIR [--size M] [--mask PNG] [--recut]
                                                         the object checks on a mesh made elsewhere (CPU)
    model-maker picture-check PNG --prompt TEXT --out DIR [--mask PNG]
                                                         does the picture show what the prompt asks for (CPU)
    model-maker words "a double-bitted battle axe"       how a prompt is read: its kind and which checks apply
    model-maker bug-report JOB_FOLDER [--out FILE] [--with-model]
                                                         one file for a problem report, nothing personal in it
    model-maker reproduce REPORT_FILE --out DIR          a report's job made again here, and compared with it
    model-maker credentials [--make-test] [--read PICTURE ...]
                                                         which certificate signs the pictures' content credentials

The models are read from --models (or MODEL_MAKER_MODELS), the view painter's code (MV-Adapter) from --sources (or
MODEL_MAKER_SOURCES): see docs/objects.md. Every picture is written with its content credentials (C2PA), signed with
--signing-key and --signing-cert (or MODEL_MAKER_SIGNING_KEY and MODEL_MAKER_SIGNING_CERT), else with a test
certificate made on this computer: see docs/objects.md, "Content credentials".
"""

import argparse
import csv
import json
import os
import sys
import time

# Offline, as the package's __init__ already set it (the `model-maker` command sets it too); kept here in case this
# module is ever run apart from its package. Set, not defaulted (docs/objects.md, "Offline").
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
# No bytecode cached beside the models' own code: their folders hold only what the registry lists (registry.py).
sys.dont_write_bytecode = True

from . import facts, pipeline, two_pictures, words  # noqa: E402


def yes_no(text):
    if text in ("yes", "no"):
        return text == "yes"
    raise argparse.ArgumentTypeError("yes or no")


def attempt_number(text):
    """--attempt: 0 for the first attempt, 1 for the next; a negative one would draw the seeds before the first's."""
    try:
        number = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError("a whole number, 0 or more") from None
    if number < 0:
        raise argparse.ArgumentTypeError("0 or more (0: the first attempt)")
    return number


def triangle_budget(text):
    """--triangles: the most triangles the finished model has."""
    least, most = pipeline.LEAST_TRIANGLES, pipeline.MOST_TRIANGLES
    try:
        number = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"a whole number of triangles, from {least} to {most}") from None
    if not least <= number <= most:
        raise argparse.ArgumentTypeError(f"{number} is outside what a make takes: from {least} to {most} triangles")
    return number


def common(parser):
    parser.add_argument("--models", help="the models' folder (default MODEL_MAKER_MODELS or ./models)")
    parser.add_argument("--attempt", type=attempt_number, default=0,
                        help="make a refused object again from new seeds: 1 for the second attempt, 2 for the third "
                             "(0, the first, by default)")
    parser.add_argument("--sources", help="the view painter's code, MV-Adapter (default MODEL_MAKER_SOURCES or "
                        "./sources)")
    parser.add_argument("--tries", type=int, default=pipeline.DEFAULT_TRIES, help="pictures painted per round")
    parser.add_argument("--texture", type=int, default=pipeline.DEFAULT_TEXTURE, help="the texture's side in texels")
    parser.add_argument("--verify-full", action="store_true",
                        help="sum every model file again, not only those changed since they were last summed "
                             "(also MODEL_MAKER_VERIFY=full)")
    parser.add_argument("--no-verify", action="store_true",
                        help="skip the models' sha256 check (it was done before); unlisted code and "
                             "configurations are still refused")
    parser.add_argument("--stages", default="pictures,shape,paint,finish",
                        help="which stages to run (a stage done is kept)")
    parser.add_argument("--require-lettering", action="store_true",
                        help="read every picture for painted lettering: without tesseract 5 or newer and its English "
                        "data a job is not made (the measured run uses it)")
    parser.add_argument("--require-question-judge", action="store_true",
                        help="ask every finished object whether it is the thing named: without the question judge "
                        "(./setup.sh --with-question-judge) a job counts as failing that check (the measured run uses it)")
    parser.add_argument("--safety-question", type=yes_no, default=False,
                        help="yes/no: ask the question judge whether the chosen picture shows a weapon, a hate symbol, "
                             "sexual content, a real person or a brand, before its shape is made (docs/objects.md)")
    parser.add_argument("--no-whiskers", action="store_true",
                        help="leave out the whiskers model-maker adds to a cat, cheetah, cougar, jaguar, fox or dog")
    parser.add_argument("--two-pictures", action="store_true",
                        help="a four-legged animal: paint it from the front too and use both pictures, for its face, "
                             "its chest and its whiskers (./setup.sh --with-two-pictures first; docs/animals.md)")
    parser.add_argument("--as-typed", action="store_true",
                        help="make each line as typed: no correction of a line that names nothing model-maker knows "
                             "(by default 'a sowrd' is made as 'a sword', and the run says so)")
    signing_options(parser)


def signing_options(parser):
    parser.add_argument("--signing-key", help="the PEM private key that signs the pictures' content credentials "
                        "(default MODEL_MAKER_SIGNING_KEY; else a test certificate made on this computer)")
    parser.add_argument("--signing-cert", help="its certificate chain, PEM, the signer's own first (default "
                        "MODEL_MAKER_SIGNING_CERT)")


def use_signing(args):
    """The key and certificate that sign every picture of this run; a pair that does not work ends it here."""
    from . import credentials

    missing = credentials.missing_packages()
    if missing:
        print(f"model-maker: {', '.join(missing)} not installed: the pictures' content credentials need them (new in "
              f"0.2.1). Run ./setup.sh again.", file=sys.stderr)
        sys.exit(2)
    try:
        credentials.use(credentials.chosen(getattr(args, "signing_key", None), getattr(args, "signing_cert", None)))
    except credentials.NotSigned as error:
        print(f"model-maker: {error}", file=sys.stderr)
        sys.exit(2)


def warn_unverified(args):
    if args.no_verify:
        print("model-maker: --no-verify: the models' files are not checked against their sha256 sums (code and "
              "configurations the registry does not list are still refused)", file=sys.stderr)


def settings_of(args):
    warn_unverified(args)
    use_signing(args)
    # The shape tries, lead words, picture rounds, paint steps and touch-up are pipeline.Settings' own defaults: they
    # are not in the job folder's hash, so as options a second run with another value found its stages done and
    # returned the first object. The trials and `reproduce` set them in Python. `make --triangles` is the exception:
    # a budget given has its own job folder (pipeline.job_folder) and is held in the finish (pipeline.within_budget).
    return pipeline.Settings(models=args.models, sources=args.sources, tries=args.tries, texture=args.texture,
                             verify=not args.no_verify, verify_full=getattr(args, "verify_full", False),
                             require_lettering=args.require_lettering,
                             require_question_judge=args.require_question_judge, attempt=args.attempt,
                             safety_question=args.safety_question,
                             triangles=getattr(args, "triangles", None) or pipeline.DEFAULT_TRIANGLES,
                             triangles_kept=getattr(args, "triangles", None) is not None,
                             whiskers=not getattr(args, "no_whiskers", False),
                             two_pictures=getattr(args, "two_pictures", False))


# Where a make's time goes: MODEL_MAKER_TIMES=1 puts the time since the command started before each line, so
# time no stage clock holds can be read from the log. Off by default: the lines stay as programs reading them expect.
_STARTED = time.monotonic()


def report(line):
    if os.environ.get("MODEL_MAKER_TIMES") == "1":
        elapsed = time.monotonic() - _STARTED
        line = f"[{int(elapsed // 60):02d}:{elapsed % 60:04.1f}] {line}"
    print(line, flush=True)


def make(args):
    from .parent import die_with_parent

    # Started by another program that named itself (MODEL_MAKER_WORKER_PID): dies with it.
    die_with_parent()
    prompt = line_to_make(args.prompt, args.as_typed)
    # The typed line goes with it only when it was corrected: a line made as typed is made exactly as before.
    typed = {"typed": args.prompt} if prompt != args.prompt else {}
    code, _ = made(prompt, args.out, args.size, args.stands, args.symmetric, settings_of(args),
                   args.stages.split(","), **typed)
    return code


def line_to_make(typed, as_typed=False, say=print):
    """The line a make goes on with: as typed, or, when the reading names nothing in it, the line rough.py reads it as
    ("a sowrd": "a sword"), said once. A line refused as typed stays as typed, so it is refused as before."""
    if as_typed or words.subject_of(typed).not_yet:
        return typed
    from . import rough

    corrected = rough.suggested_line(typed)
    if corrected is None:
        return typed
    say(f'Corrected "{typed.strip()}" to "{corrected}"')
    return corrected


def made(prompt, out, size, stands, symmetric, settings, stages, kept=None, typed=None):
    """One object made into `out/<its slug>/`: (the command's exit code, the job or None). `kept`: models kept between
    jobs by a process that makes many (see kept.py); the run is warm when it holds any already. `typed`: the line as
    typed, kept in job.json when the make goes on with a corrected one."""
    from . import ledger

    # Begun before anything else, so even a thing not made has its own run (not the last job's).
    ledger.run_began(1, warm=bool(kept is not None and kept.models))
    pipeline.same_random_state()
    subject = words.subject_of(prompt)
    if subject.not_yet:
        print(subject.not_yet)
        # A prompt refused has its own line, so every prompt asked is counted.
        ledger.refused(subject.prompt, out, subject.not_yet)
        return 2, None
    folder = pipeline.job_folder(out, prompt, size, stands, symmetric, getattr(settings, "attempt", 0),
                                 settings.triangles if getattr(settings, "triangles_kept", False) else None,
                                 two_pictures=getattr(settings, "two_pictures", False) and two_pictures.is_for(subject))
    try:
        job = pipeline.Job(folder, prompt, size, stands, symmetric, settings=settings, typed=typed)
    finally:
        # The language model asked for an unlisted thing's size is stopped before the card's stages.
        facts.close(settings)
    started = time.time()
    try:
        pipeline.run([job], settings, report, stages, kept)
    except pipeline.NotEnoughMemory as short:
        print(f"model-maker: {short}", file=sys.stderr)
        return pipeline.NOT_ENOUGH_MEMORY_EXIT, None
    print(f"{job['prompt']}: {job.record['status']}{unread_words(job)} in {time.time() - started:.0f} s; "
          f"{os.path.join(folder, job['slug'] + '.glb')}, report {os.path.join(folder, 'report', 'report.html')}")
    return (0 if job.record["status"] == "passes every check" else 1), job


def unread_words(job):
    """What a job's status leaves out: its chosen picture not read for painted lettering."""
    lettering = job.record.get("lettering")
    return "" if lettering is None or lettering["judged"] else " (not read for painted lettering)"


def prompts_in(path):
    with open(path) as file:
        return [line.strip() for line in file if line.strip() and not line.lstrip().startswith("#")]


def batch(args):
    from . import ledger

    settings = settings_of(args)
    jobs = {}
    try:
        for typed in prompts_in(args.prompts):
            prompt = line_to_make(typed, args.as_typed)
            folder = pipeline.job_folder(args.out, prompt, args.size, attempt=settings.attempt,
                                         two_pictures=settings.two_pictures
                                         and two_pictures.is_for(words.subject_of(prompt)))
            if folder in jobs:
                # The same prompt twice is one job, counted once (two Jobs on one folder would overwrite each other).
                print(f"{prompt}: asked again; made once ({folder})")
                continue
            jobs[folder] = pipeline.Job(folder, prompt, args.size, settings=settings, typed=typed)
    finally:
        # One language model for every unlisted thing's size, stopped before the card's stages.
        facts.close(settings)
    jobs = list(jobs.values())
    ledger.run_began(max(1, sum(not job.subject.not_yet for job in jobs)))
    started = time.time()
    # A job whose stage fails is set aside with its own ledger line; the batch goes on, and its times are written.
    try:
        pipeline.run(jobs, settings, report, args.stages.split(","), keep_going=True)
    except pipeline.NotEnoughMemory as short:
        print(f"model-maker: {short}", file=sys.stderr)
        ledger.run_ended([job.record["id"] for job in jobs if "id" in job.record])
        return pipeline.NOT_ENOUGH_MEMORY_EXIT
    # The batch's whole time and loading, once, for its jobs to share (docs/metrics.md).
    ledger.run_ended([job.record["id"] for job in jobs if "id" in job.record])
    with open(os.path.join(args.out, "times.csv"), "w", newline="") as file:
        out = csv.writer(file)
        out.writerow(["prompt", "status", "pictures_s", "shape_s", "paint_s", "finish_s", "total_s"])
        for job in jobs:
            s = job["seconds"]
            out.writerow([job["prompt"], job.record["status"], *(s.get(k, "") for k in
                                                                  ("pictures", "shape", "paint", "finish")),
                          round(sum(s.values()), 1)])
    passed = sum(job.record["status"] == "passes every check" for job in jobs)
    unread = sum(job.record["status"] == "passes every check" and bool(unread_words(job)) for job in jobs)
    print(f"{passed} of {len(jobs)} pass every check"
          f"{f' ({unread} of them not read for painted lettering)' if unread else ''}; "
          f"{time.time() - started:.0f} s in all; "
          f"{os.path.join(args.out, 'times.csv')}")
    return 0


def finish(args):
    use_signing(args)
    jobs = [pipeline.Job(folder) for folder in args.folders]
    # The ledger keeps each job's own settings (its record's); only the texture is this run's.
    pipeline.finish_stage(jobs, pipeline.Settings(texture=args.texture, verify=False), report, keep_going=True)
    return 0


def repair_texture(args):
    from . import bake, credentials, glb

    use_signing(args)
    with open(args.model, "rb") as file:
        data = file.read()
    corners, triangles, uvs, texture = glb.painted_mesh(data)
    mended = bake.repaired(corners, triangles, uvs, texture)
    signed = credentials.signed_bytes(glb.png_bytes(mended), "image/png", credentials.TRAINED,
                                      credentials.OBJECT_MODELS)
    credentials.write_whole(args.out, glb.with_image(data, signed))
    print(args.out)
    return 0


def inspect(args):
    from .inspect_mesh import inspected

    path = inspected(args.mesh, args.picture, args.prompt, args.out, args.size, args.mask, args.recut)
    print(path)
    return 0


def check_picture(args):
    from .subject_judge import picture_check

    record = picture_check(args.picture, args.prompt, args.out, args.mask)
    for check in record["checks"]:
        print(f"{'passes' if check['passed'] else 'FAILS '} {check['name']}: {check['words']}")
    print(record["status"])
    return 0


def read_words(args):
    subject = words.subject_of(args.prompt)
    print(json.dumps({**subject.__dict__, "slug": subject.slug, "picture_words": words.picture_prompt(subject)},
                     indent=1))
    return 0


def bug_report(args):
    from . import bug_report as reports

    return reports.main_bug_report(args)


def reproduce(args):
    from . import bug_report as reports

    warn_unverified(args)
    use_signing(args)

    def remake(order, out):
        settings = pipeline.Settings(models=args.models, sources=args.sources, verify=not args.no_verify,
                                     **order.settings)
        settings.facts_answers = order.facts
        _, job = made(order.prompt, out, order.size_m, order.stands, order.symmetric, settings,
                      ["pictures", "shape", "paint", "finish"])
        return job.folder if job is not None else None

    try:
        reports.reproduce(args.report, args.out, remake)
    except reports.Refused as refused:
        print(f"model-maker reproduce: {refused}", file=sys.stderr)
        return 1
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog="model-maker", description="Make a checked 3-D object from a prompt.")
    steps = parser.add_subparsers(dest="step", required=True)
    one = steps.add_parser("make", help="make one 3-D object")
    one.add_argument("prompt")
    one.add_argument("--out", default="made",
                     help="the folder its job's folder goes in, made/<name>-<id>/ by default (the id: a hash of the "
                          "prompt and options)")
    one.add_argument("--size", type=float, help="its largest side in metres (an object held in the hand: its length)")
    one.add_argument("--stands", type=yes_no, help="yes/no: check that it stands on its base")
    one.add_argument("--symmetric", type=yes_no, help="yes/no: check its mirror symmetry")
    one.add_argument("--triangles", type=triangle_budget, metavar="N",
                     help=f"at most N triangles in the model, from {pipeline.LEAST_TRIANGLES} to "
                          f"{pipeline.MOST_TRIANGLES} (without it about {pipeline.DEFAULT_TRIANGLES}): fewer for a game "
                          f"or video")
    common(one)
    many = steps.add_parser("batch", help="make every prompt of a file (one a line), stage by stage")
    many.add_argument("prompts")
    many.add_argument("--out", required=True, help="the folder the jobs' folders and times.csv go in; run "
                      "again with the same --out, a batch goes on where it stopped (each job's finished stages kept)")
    many.add_argument("--size", type=float, help="every object's largest side (default: each its usual)")
    common(many)
    again = steps.add_parser("finish", help="bake, check, export and report made jobs again (CPU)")
    again.add_argument("folders", nargs="+")
    again.add_argument("--texture", type=int, default=pipeline.DEFAULT_TEXTURE)
    signing_options(again)
    look = steps.add_parser("inspect", help="the object checks on a mesh made elsewhere (CPU)")
    look.add_argument("mesh")
    look.add_argument("--picture", required=True)
    look.add_argument("--mask", help="the picture's cut-out (white the object); else the picture's transparency or "
                      "its backdrop's colour")
    look.add_argument("--prompt", required=True)
    look.add_argument("--out", required=True)
    look.add_argument("--size", type=float)
    look.add_argument("--recut", action="store_true",
                      help="cut the picture again with our own BiRefNet (CPU) and judge by that cut-out; the --mask "
                           "sent must agree with it")
    seen = steps.add_parser("picture-check", help="does the picture show what the prompt asks for (SigLIP 2, CPU)")
    seen.add_argument("picture")
    seen.add_argument("--prompt", required=True)
    seen.add_argument("--out", required=True)
    seen.add_argument("--mask", help="the picture's cut-out (white the object), for the second view, a crop round it")
    said = steps.add_parser("words", help="how a prompt is read")
    said.add_argument("prompt")
    told = steps.add_parser("bug-report", help="one file for a problem report: the job's record, sidecar, report and "
                            "versions, nothing personal")
    told.add_argument("folder", help="the job's folder (the one with its .glb and report/)")
    told.add_argument("--out", help="the file to write, .zip or .tar.gz (default bug-report-<name>-<id>.zip here)")
    told.add_argument("--with-model", action="store_true", help="put the .glb in too")
    told.add_argument("--ledger", help="the ledger (jobs.jsonl, or its folder) if not the usual one")
    again_made = steps.add_parser("reproduce", help="make a bug report's job again here and compare (needs a card)")
    again_made.add_argument("report", help="the bug report file (.zip or .tar.gz)")
    again_made.add_argument("--out", required=True, help="where the remake and the comparison go")
    again_made.add_argument("--models", help="the models' folder (default MODEL_MAKER_MODELS or ./models)")
    again_made.add_argument("--sources", help="the view painter's code, MV-Adapter (default MODEL_MAKER_SOURCES or "
                            "./sources)")
    again_made.add_argument("--no-verify", action="store_true", help="skip the models' sha256 check")
    signing_options(again_made)
    mended = steps.add_parser("repair-texture", help="a finished .glb's texture mended where triangles thinner than a "
                              "texel read black or a neighbour's colour, written as a new .glb (CPU)")
    mended.add_argument("model", help="the .glb model-maker made")
    mended.add_argument("--out", required=True, help="the .glb to write")
    signing_options(mended)
    steps.add_parser("credentials", help="which certificate signs the pictures' content credentials, and what a "
                     "picture's say (its own options: model-maker credentials --help)")
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["credentials"]:
        from . import credentials

        return credentials.main(argv[1:])
    args = parser.parse_args(argv)
    from .registry import MODEL_MISSING_EXIT, ModelMissing

    try:
        return {"make": make, "batch": batch, "finish": finish, "inspect": inspect, "words": read_words,
                "picture-check": check_picture, "bug-report": bug_report, "reproduce": reproduce,
                "repair-texture": repair_texture}[args.step](args)
    except ModelMissing as missing:
        print(f"model-maker: {missing}", file=sys.stderr)
        return MODEL_MISSING_EXIT
    except pipeline.JobMismatch as other_order:
        # A folder made for another order (or with another --tries): nothing is made, and the message says the ways out.
        print(f"model-maker: {other_order}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
