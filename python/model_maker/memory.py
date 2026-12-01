"""The computer's memory as a batch uses it: what this process holds, its peak, what is free, and the guard that
refuses to start a stage the memory cannot hold (docs/history/long-batch.md).

A stage's need is measured as it runs: the process's peak resident memory while the stage ran (the kernel's
high-water mark, reset at the stage's start where the kernel allows it). Each batch writes the needs it measured
into its own folder (`memory.json`), and a batch started again in that folder (a resumed one) is refused a stage its
own measured need does not fit. `KNOWN_NEEDS_MB`, measured on the trials' machine, only warns: it is the peak with
droppable file pages counted, and PCs with less memory than it ran 0.2.0.

On Linux the numbers are the kernel's own (/proc), as they were measured. Elsewhere (Windows, macOS) they come from
psutil where it is installed (Windows: the memory now and free, and the peak), and on macOS from the system's own
physical footprint (now and peak); a peak cannot be reset there, so it counts from the process's start. Without either, each says None and the guard lets the
stage start, saying the memory is not known.
"""

import json
import os
import sys

# Each stage's peak, measured on the 16 GB card's batch of eight (2026-11-12-030-batch, the process's resident memory,
# MB, rounded up): the picture model (FLUX.1 kept in the computer's memory between its steps on the card), the shape
# model, the view painter with the inpainter, and the finish's CPU work. A batch measures its own (`record_need`).
KNOWN_NEEDS_MB = {"pictures": 22400, "shape": 13700, "paint": 20200, "finish": 2800}
# The need as measured, with nothing added: the peak resident memory already counts the model files' pages mapped in,
# which the kernel can drop and read again, so it is a little over the memory a stage cannot do without. Measured on
# the 16 GB card's container: its picture stage peaked at 21.6 GB in a run that began with 24.2 GB free, and never had
# less than 6.8 GB free.
HEADROOM = 1.0
NEEDS_FILE = "memory.json"
# Set to 0 to start a stage whatever memory is free (a machine whose memory the kernel cannot report).
CHECK_VARIABLE = "MODEL_MAKER_MEMORY_CHECK"


def _status(field):
    try:
        with open("/proc/self/status") as file:
            for line in file:
                if line.startswith(field + ":"):
                    return int(line.split()[1]) // 1024
    except OSError:
        pass
    return None


def _psutil():
    try:
        import psutil
    except ImportError:
        return None
    return psutil


def _process_info():
    """psutil's memory figures for this process, or None without psutil."""
    psutil = _psutil()
    if psutil is None:
        return None
    try:
        return psutil.Process().memory_info()
    except (OSError, psutil.Error):
        return None


def _macos_self():
    """On macOS, this process's memory (MB) as the system counts it: (its physical footprint now, its highest
    footprint since it started, else getrusage's peak resident size); (None, None) elsewhere. The footprint, not the
    resident size: macOS keeps freed pages counted as resident until another program needs them."""
    if sys.platform != "darwin":
        return None, None
    from . import processes

    now, peak = processes.macos_footprint_mb(os.getpid())
    if peak is None:
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 2 ** 20
    return now, peak


def in_use_mb():
    """This process's memory now (MB): resident on Linux and Windows, the physical footprint on macOS; None where
    neither the kernel nor psutil says."""
    found = _status("VmRSS")
    if found is None:
        found = _macos_self()[0]
    if found is None:
        info = _process_info()
        found = info.rss // 2 ** 20 if info is not None else None
    return found


def peak_mb():
    """This process's peak memory (MB) since it started or since `reset_peak`, or None. Windows keeps its peak
    working set (psutil's peak_wset); macOS its highest physical footprint (`_macos_self`), which cannot be reset, so
    it counts from the process's start."""
    found = _status("VmHWM")
    if found is None:
        found = _macos_self()[1]
    if found is None:
        peak = getattr(_process_info(), "peak_wset", None)
        found = peak // 2 ** 20 if peak is not None else None
    return found


def reset_peak():
    """The peak set back to what is resident now (Linux 4.0 and later: writing 5 to clear_refs); False when not
    allowed, and the peak then counts from the process's start."""
    try:
        with open("/proc/self/clear_refs", "w") as file:
            file.write("5")
        return True
    except OSError:
        return False


def free_mb():
    """The memory a new allocation can have without the kernel swapping or killing (MemAvailable, MB), or None.
    Elsewhere than Linux, psutil's "available", its counterpart there."""
    try:
        with open("/proc/meminfo") as file:
            for line in file:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) // 1024
    except OSError:
        pass
    psutil = _psutil()
    if psutil is not None:
        try:
            return psutil.virtual_memory().available // 2 ** 20
        except (OSError, psutil.Error):
            pass
    return None


def give_back():
    """Freed memory handed back to the system. A stage's models closed and a job's arrays dropped are freed, but glibc
    keeps a freed heap for the process unless told (malloc_trim), and torch keeps the pinned memory it has freed for
    its next copy to the card: measured, closing the shape model left 3.5 of its 4.6 GB held, and malloc_trim gave all
    but 0.3 GB back (docs/history/long-batch.md). On macOS the allocator keeps freed large blocks in a cache for
    reuse; malloc_zone_pressure_relief hands them back. On Windows nothing more is asked."""
    import gc

    from . import device

    device.send_visitors_home()
    gc.collect()
    device.release_cached(host_too=True)
    try:
        import ctypes

        if sys.platform.startswith("linux"):
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        elif sys.platform == "darwin":
            # The default zone (where malloc's large blocks live), then every zone (NULL), as much as each can (goal 0).
            system = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
            system.malloc_default_zone.restype = ctypes.c_void_p
            system.malloc_zone_pressure_relief.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
            system.malloc_zone_pressure_relief(system.malloc_default_zone(), 0)
            system.malloc_zone_pressure_relief(None, 0)
    except (OSError, AttributeError):
        pass


def measured_needs(folder):
    """Each stage's need (MB) as a batch in `folder` measured it before; {} when none was."""
    try:
        with open(os.path.join(folder, NEEDS_FILE)) as file:
            return {stage: int(need) for stage, need in json.load(file).items()}
    except (OSError, ValueError, TypeError, AttributeError):
        return {}


def needs(folder):
    """Each stage's need (MB): the larger of `KNOWN_NEEDS_MB` and what a batch in `folder` measured before."""
    found = dict(KNOWN_NEEDS_MB)
    try:
        with open(os.path.join(folder, NEEDS_FILE)) as file:
            measured = json.load(file)
    except (OSError, ValueError):
        measured = {}
    for stage, need in measured.items():
        found[stage] = max(found.get(stage, 0), int(need))
    return found


def record_need(folder, stage, need_mb):
    """A stage's measured need written into the batch's folder (the larger of it and what was there)."""
    path = os.path.join(folder, NEEDS_FILE)
    try:
        with open(path) as file:
            measured = json.load(file)
    except (OSError, ValueError):
        measured = {}
    measured[stage] = max(int(measured.get(stage, 0)), int(need_mb))
    with open(path + ".partial", "w") as file:
        json.dump(measured, file, indent=1)
    os.replace(path + ".partial", path)


def room_for(stage, need_mb):
    """(whether the stage may start, the words why): it may when the memory free now and what this process holds
    (it is the process that grows) cover the need with `HEADROOM`, or when the check is off or cannot be made."""
    if os.environ.get(CHECK_VARIABLE, "1") == "0":
        return True, f"the memory check is off ({CHECK_VARIABLE}=0)"
    free, held = free_mb(), in_use_mb()
    if free is None or held is None or not need_mb:
        return True, "the memory free is not known here"
    wanted = need_mb * HEADROOM
    have = free + held
    words = (f"the {stage} stage needs about {wanted / 1024:.1f} GB of the computer's memory; "
             f"{have / 1024:.1f} GB is free to this run ({free / 1024:.1f} GB free, {held / 1024:.1f} GB its own)")
    return have >= wanted, words
