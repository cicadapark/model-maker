"""The animal painter's own process: paints the pictures a request names and exits.

It runs from the animal painter's environment (.venv-animals: python/animal-painter.lock), started by
model_maker/animal_painter.py as

    .venv-animals/bin/python -I -B animal_painter_child.py --request REQUEST.json --out FOLDER

(on Windows .venv-animals/Scripts/python.exe)
and imports only the standard library, torch, diffusers and pillow (never model_maker: the two environments hold
different versions). Its steps are the ones the animal pictures were measured with: the text encoder alone on the
card, every prompt encoded, the encoder freed; then the painter, its transformer stored in 8-bit floats and computed
in bf16; each picture from a CPU generator seeded with its seed. Weights are read from the request's folder only
(already checked against the registry by the caller), safetensors only, no code from the hub, no prompt enhancer.

The request (JSON): {"format": 1, "weights": FOLDER, "settings": {...animal_painter.json...},
"pictures": [{"words": ..., "seed": N, "file": NAME.png}, ...]}. A file name is a bare name ending in .png.
Writes each picture whole (a .part file renamed), then result.json last. Exit codes: 0 done; 2 a bad request; 3 out of
the card's memory; 4 any other failure (the log's last line says which)."""

import argparse
import ctypes
import hashlib
import json
import os
import re
import sys
import time

FORMAT = 1
FILE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,80}\.png$")
SETTINGS_KEYS = {"registry_id", "folder", "pipeline", "steps", "guidance", "side", "store_fp8", "use_prompt_enhancer"}
BAD_REQUEST, OUT_OF_MEMORY, FAILED = 2, 3, 4


class BadRequest(Exception):
    pass


def painter_settings_are_right(settings):
    if not isinstance(settings, dict) or set(settings) != SETTINGS_KEYS:
        raise BadRequest("the settings are not the animal painter's")
    if settings["pipeline"] != "ErnieImagePipeline" or settings["use_prompt_enhancer"]:
        raise BadRequest("only the measured pipeline, without its prompt enhancer")


def checked_request(request, settings_are_right=None, picture_keys=frozenset({"words", "seed", "file"})):
    """The request, or BadRequest saying what is wrong with it. `settings_are_right`, `picture_keys`: the picture
    editor's own."""
    if not isinstance(request, dict) or request.get("format") != FORMAT:
        raise BadRequest(f"not a format {FORMAT} request")
    for key in ("weights", "settings", "pictures"):
        if key not in request:
            raise BadRequest(f"no {key}")
    (settings_are_right or painter_settings_are_right)(request["settings"])
    if not isinstance(request["weights"], str) or not os.path.isabs(request["weights"]):
        raise BadRequest("the weights folder is not an absolute path")
    pictures = request["pictures"]
    if not isinstance(pictures, list) or not pictures:
        raise BadRequest("no pictures asked for")
    names = set()
    for picture in pictures:
        if not isinstance(picture, dict) or set(picture) != picture_keys:
            raise BadRequest(f"a picture is not {{{', '.join(sorted(picture_keys))}}}")
        if not isinstance(picture["words"], str) or not picture["words"].strip():
            raise BadRequest("a picture has no words")
        if not isinstance(picture["seed"], int) or isinstance(picture["seed"], bool) or not 0 <= picture["seed"] < 2 ** 63:
            raise BadRequest("a seed is not a whole number")
        if not isinstance(picture["file"], str) or not FILE_NAME.match(picture["file"]):
            raise BadRequest(f"not a bare picture file name: {picture['file']!r}")
        if picture["file"] in names:
            raise BadRequest(f"a file name twice: {picture['file']}")
        names.add(picture["file"])
    return request


def written_whole(path, write):
    part = path + ".part"
    write(part)
    os.replace(part, path)


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def to_device(value, device):
    import torch

    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {k: to_device(v, device) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(to_device(v, device) for v in value)
    return value


def free_card():
    import gc

    import torch

    gc.collect()
    torch.cuda.empty_cache()


def encoded(pipe_class, weights, words_list):
    """Every prompt's encoding, made with the text encoder alone on the card, kept in the computer's memory."""
    import torch

    pipe = pipe_class.from_pretrained(weights, transformer=None, vae=None, torch_dtype=torch.bfloat16,
                                      local_files_only=True, use_safetensors=True, pe=None, pe_tokenizer=None)
    pipe.text_encoder.to("cuda")
    out = {}
    with torch.no_grad():
        for words in words_list:
            out[words] = to_device({"prompt_embeds": pipe.encode_prompt(prompt=words, device="cuda")}, "cpu")
    del pipe
    free_card()
    return out


def painter(pipe_class, weights, settings):
    import torch

    pipe = pipe_class.from_pretrained(weights, text_encoder=None, tokenizer=None, torch_dtype=torch.bfloat16,
                                      local_files_only=True, use_safetensors=True, pe=None, pe_tokenizer=None)
    if settings["store_fp8"]:
        pipe.transformer.enable_layerwise_casting(storage_dtype=torch.float8_e4m3fn, compute_dtype=torch.bfloat16)
    pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    return pipe


# Windows only (F-290): PyTorch's allocator there has no expandable segments, and its cache grew past the 12 GB card
# (reserved 12,746 MiB, allocated 10,309) into Windows' shared GPU memory, which is main memory: a silent spill that
# made the pictures 1.7-2.5 times slower. A cap on what it may reserve keeps it on the card; a picture that cannot fit
# then fails with a plain out-of-memory error instead. Linux is untouched.
WINDOWS_RESERVE_MIB = 11_700


def capped_on_windows(torch, windows=os.name == "nt"):
    """On Windows, the share of the card this process may reserve (WINDOWS_RESERVE_MIB of its memory); None elsewhere."""
    if not windows or not torch.cuda.is_available():
        return None
    total_mib = torch.cuda.get_device_properties(0).total_memory / 2 ** 20
    fraction = min(1.0, WINDOWS_RESERVE_MIB / total_mib)
    torch.cuda.set_per_process_memory_fraction(fraction, 0)
    return round(fraction, 4)


def painted(request, out):
    import diffusers
    import torch

    reserve_cap = capped_on_windows(torch)
    settings, weights = request["settings"], request["weights"]
    pipe_class = getattr(diffusers, settings["pipeline"])
    started = time.time()
    encodings = encoded(pipe_class, weights, sorted({p["words"] for p in request["pictures"]}))
    encode_seconds = time.time() - started
    pipe = painter(pipe_class, weights, settings)
    load_seconds = time.time() - started - encode_seconds
    side = settings["side"]
    made = []
    for picture in request["pictures"]:
        torch.cuda.reset_peak_memory_stats()
        began = time.time()
        with torch.no_grad():
            image = pipe(**to_device(encodings[picture["words"]], "cuda"), height=side, width=side,
                         num_inference_steps=settings["steps"], guidance_scale=settings["guidance"],
                         generator=torch.Generator("cpu").manual_seed(picture["seed"]),
                         use_pe=False).images[0]
        made.append(kept_whole(image, picture, out, began))
    return {"format": FORMAT, "pictures": made, "encode_seconds": round(encode_seconds, 1),
            "load_seconds": round(load_seconds, 1), **run_measures(), "reserve_cap_fraction": reserve_cap}


def kept_whole(image, picture, out, began):
    """A made picture written whole, and what the caller checks and records of it."""
    import torch

    path = os.path.join(out, picture["file"])
    written_whole(path, lambda part: image.save(part, format="PNG"))
    made = {"file": picture["file"], "seed": picture["seed"], "sha256": sha256_of(path),
            "seconds": round(time.time() - began, 2),
            "card_allocated_mb": round(torch.cuda.max_memory_allocated() / 2 ** 20),
            "card_reserved_mb": round(torch.cuda.max_memory_reserved() / 2 ** 20)}
    print(json.dumps(made), flush=True)
    return made


def run_measures():
    """What the caller records of this process: its peaks of memory, its libraries, its card."""
    import diffusers
    import torch
    import transformers

    return {"resident_peak_mb": resident_peak_mb(), "pinned_peak_mb": pinned_peak_mb(torch),
            "versions": {"torch": torch.__version__, "diffusers": diffusers.__version__,
                         "transformers": transformers.__version__},
            "card": torch.cuda.get_device_name(0)}


PID_FILE = "child.pid"


def pinned_peak_mb(torch):
    """The most memory of the computer PyTorch's host allocator held page-locked in this process (MiB), or None where
    this PyTorch does not say. Windows counts it as the process's shared GPU memory (F-292)."""
    try:
        return round(torch.cuda.host_memory_stats().get("reserved_bytes.peak", 0) / 2 ** 20)
    except (AttributeError, RuntimeError):
        return None


class _MemoryCounters(ctypes.Structure):
    """PROCESS_MEMORY_COUNTERS (psapi.h), Windows' memory counts of a process."""
    _fields_ = [("cb", ctypes.c_uint32), ("PageFaultCount", ctypes.c_uint32),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]


def resident_peak_mb(windows=os.name == "nt"):
    """This process's peak resident memory in MB: getrusage's on Linux; on Windows (no `resource` module) the peak
    working set, or None when it cannot be read."""
    if not windows:
        import resource

        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    counters = _MemoryCounters()
    counters.cb = ctypes.sizeof(counters)
    try:
        kernel32, psapi = ctypes.windll.kernel32, ctypes.windll.psapi
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p  # a HANDLE: the pseudo-handle -1, kept whole
        psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(_MemoryCounters), ctypes.c_uint32]
        psapi.GetProcessMemoryInfo.restype = ctypes.c_int
        if not psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            return None
    except (AttributeError, OSError):
        return None
    return round(counters.PeakWorkingSetSize / 2 ** 20)


def main(argv=None, who="animal painter", check=checked_request, make=None):
    """The process: a request read and checked, its pictures made, the result written last. `who`, `check` and `make`
    are the picture editor's own when it runs this way (picture_editor_child.py)."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--request", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    try:
        with open(args.request) as file:
            request = check(json.load(file))
        if not os.path.isdir(args.out):
            raise BadRequest("the output folder is not there")
        if not os.path.isdir(request["weights"]):
            raise BadRequest("the weights folder is not there")
    except (OSError, ValueError, BadRequest) as error:
        print(f"{who}: bad request: {error}", file=sys.stderr, flush=True)
        return BAD_REQUEST
    # Its own process number, for the caller's wait until the card is left: on Windows the environment's python.exe
    # is a redirector that starts this interpreter as its own child, so the process the caller started is not this.
    with open(os.path.join(args.out, PID_FILE), "w") as file:
        file.write(str(os.getpid()))
    try:
        result = (make or painted)(request, args.out)
    except Exception as error:  # noqa: BLE001 - the caller reads the exit code and this line, never a traceback
        out_of_memory = type(error).__name__ == "OutOfMemoryError" or "out of memory" in str(error).lower()
        print(f"{who}: {'out of the card memory' if out_of_memory else 'failed'}: "
              f"{type(error).__name__}: {str(error).splitlines()[0][:300] if str(error) else ''}",
              file=sys.stderr, flush=True)
        return OUT_OF_MEMORY if out_of_memory else FAILED
    def write_result(part):
        with open(part, "w") as file:
            json.dump(result, file, indent=1)

    written_whole(os.path.join(args.out, "result.json"), write_result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
