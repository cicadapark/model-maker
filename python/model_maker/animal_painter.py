"""The animal painter, from model-maker's side: its own process in its own environment, asked for pictures, checked.

Animals are painted by a second picture model that needs newer libraries than model-maker's own (python/
animal-painter.lock), so it runs as a separate process (animal_painter_child.py) from the environment
`./setup.sh --with-animals` (on Windows `model-maker.exe setup --with-animals`) makes (.venv-animals). This module starts it with a fixed argument list and a clean
environment, gives it one request for every picture, waits for it within a time limit, trusts nothing it says it made
until the sums are computed again here, and waits until it has left the graphics card. Any failure is a plain-words
error for the animal jobs; never a picture from the object painter instead."""

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time

from . import processes
from .question_judge import _dies_with_parent

SETTINGS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "animal_painter.json")
CHILD_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "animal_painter_child.py")
ENVIRONMENT = ".venv-animals"
# The free card memory an animal's pictures need, in MiB as nvidia-smi reports it: the painter's process held 11,862
# MiB on a 12 GB card for its whole painting (test b, four animals; its own count 11,502 MB reserved), rounded up.
FREE_CARD_NEED_MB = 11_900
START_SECONDS = 300
SECONDS_A_PICTURE = 120
CARD_FREE_SECONDS = 10
# On Windows the painter (the venv redirector's child) ends a moment after what was started is stopped, and until then
# its open files and working folder keep the work folder from being removed.
REMOVE_SECONDS = 30
BAD_REQUEST, OUT_OF_MEMORY = 2, 3


# The name its messages give it; the picture editor (picture_editor.py) runs the same way under its own.
NAME = "The animal painter"


class Failed(Exception):
    """The animal painter could not paint; the words are for the user."""


def settings():
    with open(SETTINGS_FILE) as file:
        return json.load(file)


def set_up_command(windows=processes.WINDOWS):
    """The command that sets animals up on this system."""
    return "model-maker.exe setup --with-animals" if windows else "./setup.sh --with-animals"


def python_of(root, windows=processes.WINDOWS):
    """The animal painter's environment's Python, or Failed when animals were not set up."""
    if windows:
        python = os.path.join(root, ENVIRONMENT, "Scripts", "python.exe")
        ready = os.path.isfile(python)
    else:
        python = os.path.join(root, ENVIRONMENT, "bin", "python")
        ready = os.path.isfile(python) and os.access(python, os.X_OK)
    if not ready:
        raise Failed(f"Animals are not set up: run {set_up_command(windows)} (it adds the animal painter, a 23 GB "
                     "download, and its own environment).")
    return python


def child_environment(work, windows=processes.WINDOWS, environ=None):
    """A new environment for the child, nothing inherited but the card it may use: offline, its caches in its own
    folder, no Python variable that could change what it imports. On Windows also what Windows itself needs for a
    program to start (SystemRoot, its System32 folder as PATH); PyTorch's expandable segments are Linux's only."""
    environ = os.environ if environ is None else environ
    environment = {"HF_HOME": os.path.join(work, "hf"), "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                   "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
    if windows:
        system_root = environ.get("SystemRoot") or environ.get("SYSTEMROOT") or r"C:\Windows"
        system32 = os.path.join(system_root, "System32")
        # Its own folder for every per-user place (NVIDIA's compute cache, expanduser); the system drive and the
        # processor's name, which Python's platform module reads.
        environment.update({"SystemRoot": system_root, "SystemDrive": os.path.splitdrive(system_root)[0] or "C:",
                            "PATH": system32, "TEMP": work, "TMP": work, "USERPROFILE": work, "APPDATA": work,
                            "LOCALAPPDATA": work,
                            "PROCESSOR_ARCHITECTURE": environ.get("PROCESSOR_ARCHITECTURE") or "AMD64",
                            # PyTorch's compiler cache names its folder by the user (getpass.getuser(), which on
                            # Windows has no fallback without USERNAME): without both, importing torch._dynamo failed
                            # once and then asserted "already registered" (the Windows card run, 30 Nov).
                            "USERNAME": "model-maker",
                            # With the reserve cap in the child (WINDOWS_RESERVE_MIB, F-290): the allocator frees its
                            # cache early, before the cap is reached (expandable segments are Linux's only).
                            "PYTORCH_CUDA_ALLOC_CONF": "garbage_collection_threshold:0.8",
                            "TORCHINDUCTOR_CACHE_DIR": os.path.join(work, "torchinductor")})
    else:
        environment.update({"PATH": "/usr/bin:/bin", "HOME": work, "TMPDIR": work, "LANG": "C.UTF-8",
                            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    if environ.get("CUDA_VISIBLE_DEVICES") is not None:
        environment["CUDA_VISIBLE_DEVICES"] = environ["CUDA_VISIBLE_DEVICES"]
    return environment


def free_card_mb(query=None):
    """The free memory of the card the child will use, in MB (nvidia-smi), or None when it cannot be read."""
    command = ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"]
    try:
        found = (query or subprocess.run)(command, capture_output=True, text=True, timeout=20)
        values = [int(line.strip()) for line in found.stdout.splitlines() if line.strip()]
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    if not values:
        return None
    # The child counts cards in nvidia-smi's order (CUDA_DEVICE_ORDER=PCI_BUS_ID); a card named otherwise (a UUID) is
    # not checked here.
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
    if not visible:
        return values[0]
    return values[int(visible)] if visible.isdigit() and int(visible) < len(values) else None


def own_card_mb(query=None):
    """This process's memory on the card in MiB (nvidia-smi's compute processes), or None when it is not listed (a
    container may show other process numbers)."""
    command = ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"]
    try:
        found = (query or subprocess.run)(command, capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return None
    for line in found.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) == 2 and parts[0] == str(os.getpid()) and parts[1].isdigit():
            return int(parts[1])
    return None


def room_on_card(free_mb, need_mb=FREE_CARD_NEED_MB, query=None, what="An animal"):
    """Failed when the card has too little free memory for the painter. The words name this run itself only when
    what it holds on the card is the cause (a process that used the card for objects keeps some until it ends)."""
    if free_mb is None or free_mb >= need_mb:
        return
    own_mb = own_card_mb(query)
    if own_mb and free_mb + own_mb >= need_mb:
        raise Failed(f"{what} needs {need_mb:,} MiB of free card memory; {free_mb:,} MiB is free, and this "
                     f"model-maker run itself holds {own_mb:,} MiB of the card from the objects it made before. "
                     "Make the animal in a run of its own.")
    raise Failed(f"{what} needs {need_mb:,} MiB of free card memory; {free_mb:,} MiB is free. "
                 "Close other programs using the card and run the same command again.")


def on_card(pid, query=None):
    """Whether the process holds memory on a graphics card (nvidia-smi's compute processes)."""
    command = ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"]
    try:
        found = (query or subprocess.run)(command, capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return False
    return str(pid) in {line.strip() for line in found.stdout.splitlines()}


def wait_card_free(pid, seconds=CARD_FREE_SECONDS, query=None, sleep=time.sleep, who=NAME):
    """Wait until the ended child no longer holds the card. Inside a container nvidia-smi may not list its processes:
    then this passes at once, which is harmless, as the child has already exited."""
    deadline = time.time() + seconds
    while on_card(pid, query):
        if time.time() >= deadline:  # >=: Windows' clock moves in steps of about 16 ms
            raise Failed(f"{who} ended but still holds the graphics card; run the same command again.")
        sleep(0.5)


def child_pid(work, started):
    """The painter's own process number as it wrote it (animal_painter_child.PID_FILE), else the process started: on
    Windows the environment's python.exe is a redirector whose child is the painter, and only that one holds the
    card."""
    try:
        with open(os.path.join(work, "child.pid")) as file:
            return int(file.read().strip())
    except (OSError, ValueError):
        return started


def removed(folder, seconds=REMOVE_SECONDS, sleep=time.sleep):
    """`folder` removed, tried again until `seconds` have passed (see REMOVE_SECONDS); whether it is gone."""
    deadline = time.time() + seconds
    while True:
        shutil.rmtree(folder, ignore_errors=True)
        if not os.path.exists(folder) or time.time() >= deadline:
            return not os.path.exists(folder)
        sleep(0.25)


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def last_words(log):
    try:
        with open(log, errors="replace") as file:
            lines = [line.strip() for line in file if line.strip()]
        return lines[-1][:300] if lines else "nothing said"
    except OSError:
        return "no log"


KEPT_LOG = "animal-painter-failed.log"


def kept_log(log, under, name=KEPT_LOG):
    """The failed painter's whole log copied beside its work folder (which is removed): the cause of an error is often
    lines above its last one (30 Nov: Windows' import error said "look up to see it"). Its path, or None."""
    try:
        kept = os.path.join(under, name)
        shutil.copyfile(log, kept)
        return kept
    except OSError:
        return None


def checked_pictures(work, asked, side, who=NAME):
    """The pictures the child says it made, each checked here: present, its sum as computed here, a side x side RGB
    picture. Returns [(asked picture, loaded picture)] in the asked order, and the child's result."""
    from PIL import Image

    path = os.path.join(work, "result.json")
    try:
        with open(path) as file:
            result = json.load(file)
        reported = {p["file"]: p for p in result["pictures"]}
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise Failed(f"{who}'s result could not be read ({type(error).__name__}).") from error
    made = []
    for picture in asked:
        file = os.path.join(work, picture["file"])
        said = reported.get(picture["file"])
        if said is None or not os.path.isfile(file):
            raise Failed(f"{who} did not make the picture for seed {picture['seed']}.")
        if sha256_of(file) != said.get("sha256"):
            raise Failed(f"{who}'s picture for seed {picture['seed']} is not the one it reported.")
        try:
            with Image.open(file, formats=("PNG",)) as opened:
                loaded = opened.convert("RGB") if opened.mode != "RGB" else opened.copy()
        except OSError as error:
            raise Failed(f"{who}'s picture for seed {picture['seed']} cannot be read.") from error
        if loaded.size != (side, side):
            raise Failed(f"{who}'s picture for seed {picture['seed']} is {loaded.size[0]} x "
                         f"{loaded.size[1]}, not {side} x {side}.")
        made.append((picture, loaded))
    return made, result


def child_run(who, python, child, work, request, seconds, under, popen=subprocess.Popen, query=None, log_name=KEPT_LOG):
    """One run of a picture model's own process: `request` written to its work folder, the child started, waited for
    within `seconds`, and gone from the card. Failed, in plain words with `who` for its name, in every other ending."""
    request_file = os.path.join(work, "request.json")
    with open(request_file, "w") as file:
        json.dump(request, file)
    log = os.path.join(work, "painter.log")
    with open(log, "wb") as said:
        process = popen([python, "-I", "-B", child, "--request", request_file, "--out", work],
                        stdin=subprocess.DEVNULL, stdout=said, stderr=subprocess.STDOUT, cwd=work,
                        env=child_environment(work), **processes.start_options(_dies_with_parent))
    processes.tie_to_this_process(process)
    try:
        code = process.wait(timeout=seconds)
    except subprocess.TimeoutExpired:
        processes.stop(process)
        raise Failed(f"{who} did not finish in {seconds} s; nothing was made.") from None
    except BaseException:
        processes.stop(process)
        raise
    if code == OUT_OF_MEMORY:
        raise Failed(f"{who} ran out of card memory. Close other programs using the card and run the "
                     "same command again.")
    if code != 0:
        kept = kept_log(log, under, log_name)
        raise Failed(f"{who} failed (exit {code}): {last_words(log)}" + (f" (its whole log: {kept})" if kept else ""))
    wait_card_free(child_pid(work, process.pid), query=query, who=who)


def work_folder(under, prefix):
    """A new private folder for a child, as an absolute path: the child runs in it, so a relative one would point
    nowhere from inside it."""
    work = os.path.abspath(tempfile.mkdtemp(prefix=prefix, dir=under))
    os.chmod(work, 0o700)
    return work


def paint(pictures, weights, root, under, popen=subprocess.Popen, query=None, child=CHILD_FILE):
    """The animal painter's pictures for `pictures` ([{"words", "seed"}]), painted in one run of its process from
    the weights folder `weights` (already checked against the registry). `root`: model-maker's folder (its
    environment's Python); `under`: the folder the child's own work folder is made in, removed in every ending.
    Returns ([(picture, PIL picture)], the child's measures)."""
    python = python_of(root)
    painter_settings = settings()
    room_on_card(free_card_mb(query), query=query)
    work = work_folder(under, "animal-painter-")
    try:
        asked = [{"words": p["words"], "seed": int(p["seed"]), "file": f"picture-{k:03d}.png"}
                 for k, p in enumerate(pictures)]
        started = time.time()
        child_run(NAME, python, child, work,
                  {"format": 1, "weights": os.path.abspath(weights), "settings": painter_settings, "pictures": asked},
                  START_SECONDS + SECONDS_A_PICTURE * len(asked), under, popen, query)
        made, result = checked_pictures(work, asked, painter_settings["side"])
        result["wall_seconds"] = round(time.time() - started, 1)
        return made, result
    finally:
        removed(work)
