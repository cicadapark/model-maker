"""The picture editor's own process: paints the pictures a request names again, as its words ask, and exits.

It runs from the animal painter's environment, started by model_maker/picture_editor.py as

    .venv-animals/bin/python -I -B picture_editor_child.py --request REQUEST.json --out FOLDER

The request, the result and the exit codes are the animal painter's (animal_painter_child.py, beside this file), with
two more things: "given", the names of the pictures the caller put into the folder, and for each picture asked for
"from", the picture it is painted from: one of the given ones, or one asked for earlier in the list. The text encoder is
alone on the card first and every prompt is encoded; then the painter, in bf16, paints each picture from a CPU generator
seeded with its seed."""

import os
import sys
import time

# The animal painter's process beside this file, for what both share. Its folder is not left on the path: a module of
# model-maker's must not be found in the place of a library's.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import animal_painter_child as shared  # noqa: E402

sys.path.pop(0)

SETTINGS_KEYS = {"registry_id", "folder", "pipeline", "steps", "guidance", "side"}


def settings_are_right(settings):
    if not isinstance(settings, dict) or set(settings) != SETTINGS_KEYS:
        raise shared.BadRequest("the settings are not the picture editor's")
    if settings["pipeline"] != "Flux2KleinPipeline":
        raise shared.BadRequest("only the measured pipeline")


def checked_request(request):
    """The request, or BadRequest saying what is wrong with it."""
    request = shared.checked_request(request, settings_are_right, frozenset({"words", "seed", "file", "from"}))
    given = request.get("given")
    if not isinstance(given, list) or not all(isinstance(name, str) and shared.FILE_NAME.match(name) for name in given):
        raise shared.BadRequest("the given pictures are not bare picture file names")
    there = set(given)
    for picture in request["pictures"]:
        if not isinstance(picture["from"], str) or picture["from"] not in there:
            raise shared.BadRequest(f"painted from a picture that is not there yet: {picture['from']!r}")
        if picture["file"] in there:
            raise shared.BadRequest(f"a file name twice: {picture['file']}")
        there.add(picture["file"])
    return request


def encoded(pipe_class, weights, words_list):
    """Every prompt's encoding, made with the text encoder alone on the card, kept in the computer's memory."""
    import torch

    pipe = pipe_class.from_pretrained(weights, transformer=None, vae=None, torch_dtype=torch.bfloat16,
                                      local_files_only=True, use_safetensors=True)
    pipe.text_encoder.to("cuda")
    with torch.no_grad():
        out = {words: pipe.encode_prompt(prompt=words, device="cuda")[0].cpu() for words in words_list}
    del pipe
    shared.free_card()
    return out


def painted(request, out):
    import diffusers
    import torch
    from PIL import Image

    reserve_cap = shared.capped_on_windows(torch)
    settings, weights = request["settings"], request["weights"]
    pipe_class = getattr(diffusers, settings["pipeline"])
    started = time.time()
    encodings = encoded(pipe_class, weights, sorted({p["words"] for p in request["pictures"]}))
    encode_seconds = time.time() - started
    pipe = pipe_class.from_pretrained(weights, text_encoder=None, tokenizer=None, torch_dtype=torch.bfloat16,
                                      local_files_only=True, use_safetensors=True).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    load_seconds = time.time() - started - encode_seconds
    made = []
    for picture in request["pictures"]:
        torch.cuda.reset_peak_memory_stats()
        began = time.time()
        with Image.open(os.path.join(out, picture["from"])) as opened:
            source = opened.convert("RGB")
        with torch.no_grad():
            image = pipe(image=[source], prompt_embeds=encodings[picture["words"]].to("cuda"),
                         height=settings["side"], width=settings["side"], num_inference_steps=settings["steps"],
                         guidance_scale=settings["guidance"],
                         generator=torch.Generator("cpu").manual_seed(picture["seed"])).images[0]
        made.append(shared.kept_whole(image, picture, out, began))
    return {"format": shared.FORMAT, "pictures": made, "encode_seconds": round(encode_seconds, 1),
            "load_seconds": round(load_seconds, 1), **shared.run_measures(), "reserve_cap_fraction": reserve_cap}


if __name__ == "__main__":
    sys.exit(shared.main(who="picture editor", check=checked_request, make=painted))
