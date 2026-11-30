"""The size of an object the tables do not list, asked of the language model (stage 1 of "facts for any object from
a model, not tables"; the animal version, behind its switch: off, nothing here is asked and every job is as before).

Asked once, before the picture, for an object whose words name no thing the tables know, when no `--size` is given:
the question judge's own model and server (question_judge.py), text only, in the words and the answer schema the
facts trial (F0) measured, its thinking off, temperature 0, seed 0. Of its answer only the size is used: its longest
side in metres when it lies within 0.01-100 m, else today's 0.5 m; its size class (`big_as`) is recorded only. F0b, on
120 fresh unlisted things written down before any answer: the metres alone inside the range or within x1.5 for 119,
beyond x3 for none; checked against the size class, right metres fell back to 0.5 m (beyond x3 for 10), so the ruling
of 18 Nov dropped that guard. How a thing stands, lies, mirrors or is held stays on the tables and today's defaults
(F0: they missed their rules).

The answer, where it came from and what was used are kept in the job's record (job.json, "facts"), its sidecar and its
report. A job made again from its folder uses its record and never asks again; answers differ between computers, so
a set made on two machines reads one stored facts file (MODEL_MAKER_FACTS: a JSON file of prompt -> answer, written
with each answer asked).
"""

import json
import os
import time
import urllib.request

from . import words

SOURCE_MODEL = "the language model"
SOURCE_FILE = "the stored facts file"
SOURCE_KEPT = "the answer kept by the job remade"
FACTS_FILE = "MODEL_MAKER_FACTS"
# The size classes the question offers (its answer is recorded, not used: F0b) and the metres each holds.
RUNGS = {"a coin": (0.005, 0.05), "a hand": (0.05, 0.3), "a shoe box": (0.15, 0.6), "a chair": (0.5, 2.0),
         "a door": (1.2, 3.0), "a car": (2.5, 8.0), "a house": (5.0, 100.0)}
LEAST_SIZE_M, MOST_SIZE_M = 0.01, 100.0
STANDS, LIES, LOOSE = "stands", "lies flat", "leans, hangs or lies loose"
HELD_KINDS = ("blade", "curved blade", "hafted", "spear", "bow", "shield", "long-handled tool", "none")
OPENING = ("lid", "cover", "doors", "drawers", "none")
LIVING = ("object", "animal", "person or creature")
ANIMAL_GROUPS = ("four-legged", "bird", "fish", "snake or lizard", "insect or spider", "other", "none")

# The question exactly as F0 asked it (its schema, system words and four worked examples): a limit belongs to the
# words it was measured with.
SCHEMA = {
    "type": "object",
    "properties": {
        "thing": {"type": "string", "maxLength": 40},
        "what": {"type": "string", "maxLength": 100},
        "big_as": {"enum": list(RUNGS)},
        "longest_m": {"type": "number"},
        "rests": {"enum": [STANDS, LIES, LOOSE]},
        "mirror": {"enum": ["yes", "no"]},
        "left_and_right": {"enum": ["yes", "no"]},
        "held": {"enum": list(HELD_KINDS)},
        "opens": {"enum": list(OPENING)},
        "living": {"enum": list(LIVING)},
        "animal_group": {"enum": list(ANIMAL_GROUPS)},
    },
    "required": ["thing", "what", "big_as", "longest_m", "rests", "mirror", "left_and_right", "held", "opens",
                 "living", "animal_group"],
    "additionalProperties": False,
}

SYSTEM = (
    "You give the facts of the one thing a short description asks for, for a program that makes that thing as a 3-D "
    "model. Answer with JSON only. First the thing: its head noun (1-3 words) and what it is (at most 12 words). Then "
    "its facts, as the thing usually is, whole, as the description says:\n"
    "big_as: which of these it is closest to in size: a coin, a hand, a shoe box, a chair, a door, a car, a house.\n"
    "longest_m: its longest side in metres.\n"
    "rests: \"stands\" if, set on a floor, it stays upright on a base of its own; \"lies flat\" if, set down, it rests "
    "on its broadest face; otherwise \"leans, hangs or lies loose\".\n"
    "mirror: \"yes\" if its left half is the mirror of its right half as made, whole and in order; else \"no\".\n"
    "left_and_right: \"yes\" if it is one of a pair in which a left one differs from a right one; else \"no\".\n"
    "held: if it is a weapon, or a tool shaped like one, held in the hand: \"blade\" (a straight blade), \"curved "
    "blade\", \"hafted\" (a head on a haft or handle), \"spear\", \"bow\", \"shield\"; \"long-handled tool\" for a "
    "tool on a long handle (a broom, a shovel, a rake); else \"none\".\n"
    "opens: the part of it that opens: \"lid\", \"cover\", \"doors\", \"drawers\", or \"none\".\n"
    "living: \"object\" (anything made or found, also a statue, toy or carving of a living thing), \"animal\" (a real "
    "animal), or \"person or creature\" (a person or a fantasy creature).\n"
    "animal_group: for an animal: \"four-legged\", \"bird\", \"fish\", \"snake or lizard\", \"insect or spider\" or "
    "\"other\"; else \"none\".")


def _example(thing, what, big_as, longest_m, rests, mirror, left_and_right, held, opens):
    return {"thing": thing, "what": what, "big_as": big_as, "longest_m": longest_m, "rests": rests, "mirror": mirror,
            "left_and_right": left_and_right, "held": held, "opens": opens, "living": "object",
            "animal_group": "none"}


EXAMPLES = [
    ("a chair", _example("chair", "a seat for one person with a back and four legs", "a chair", 0.95, STANDS, "yes",
                         "no", "none", "none")),
    ("a broom", _example("broom", "a bundle of bristles bound to a long wooden handle, for sweeping", "a chair", 1.3,
                         LOOSE, "no", "no", "long-handled tool", "none")),
    ("a book", _example("book", "pages bound between two covers", "a hand", 0.25, LIES, "yes", "no", "none",
                        "cover")),
    ("a battle axe", _example("battle axe", "a heavy axe blade on a wooden haft, made for fighting", "a chair", 0.9,
                              LOOSE, "no", "no", "hafted", "none")),
]
ANSWER_TOKENS = 200


def request_body(prompt):
    said = [{"role": "system", "content": SYSTEM}]
    for asked, answer in EXAMPLES:
        said += [{"role": "user", "content": asked}, {"role": "assistant", "content": json.dumps(answer)}]
    return {"messages": said + [{"role": "user", "content": prompt}], "temperature": 0.0, "seed": 0,
            "max_tokens": ANSWER_TOKENS,
            "response_format": {"type": "json_schema", "json_schema": {"name": "facts", "schema": SCHEMA}},
            "chat_template_kwargs": {"enable_thinking": False}, "cache_prompt": True}


def well_formed(answer):
    """Whether an answer (the server's, or one read from a file) is the schema's: every field, each of its kind."""
    if not isinstance(answer, dict) or set(answer) != set(SCHEMA["required"]):
        return False
    for name, rule in SCHEMA["properties"].items():
        value = answer[name]
        if "enum" in rule and value not in rule["enum"]:
            return False
        if rule.get("type") == "string" and not (isinstance(value, str) and len(value) <= rule["maxLength"]):
            return False
        if rule.get("type") == "number" and (isinstance(value, bool) or not isinstance(value, (int, float))):
            return False
    return True


def size_of(answer):
    """(the size used, in metres; the words saying where it came from). The model's longest side when it lies within
    0.01-100 m, else today's default, and why. Its size class is not used (the F0b ruling, 18 Nov 2026)."""
    size = answer["longest_m"]
    if not LEAST_SIZE_M <= size <= MOST_SIZE_M:
        return words.UNKNOWN_SIZE_M, (f"today's {words.UNKNOWN_SIZE_M} m for a thing not listed: {SOURCE_MODEL} said "
                                      f"{size:g} m, outside {LEAST_SIZE_M:g}-{MOST_SIZE_M:g} m")
    return float(size), f"{SOURCE_MODEL}: {size:g} m, its longest side"


def wanted(subject, size_given):
    """Whether a new job's size is asked: the animal version switched on, one object (not an animal, a character or a
    thing held as a weapon) whose words name no thing the tables know, no size given."""
    return (words.animals_switched_on() and subject.kind == "object" and not subject.noun and not subject.not_yet
            and not subject.several and size_given is None)


class Unavailable(Exception):
    """The language model cannot be asked here (not installed, not started, its files not the registry's, no answer
    of the schema's shape)."""


class Asker:
    """The question judge's server without its vision part, started at the first question and stopped by `close`."""

    def __init__(self, root, models):
        self.root, self.models, self.judge, self.identity, self.failed = root, models, None, None, ""

    def ask(self, prompt):
        """(the answer, what answered); Unavailable when it cannot be asked."""
        from . import question_judge

        if self.failed:
            raise Unavailable(self.failed)
        if self.judge is None:
            self._start(question_judge)
        request = urllib.request.Request(
            self.judge.url("/v1/chat/completions"), data=json.dumps(request_body(prompt)).encode(),
            headers={"Content-Type": "application/json"})
        started = time.time()
        try:
            with urllib.request.urlopen(request, timeout=question_judge.ANSWER_SECONDS) as said:
                answer = json.loads(json.load(said)["choices"][0]["message"]["content"])
        except question_judge.ASK_ERRORS as error:
            raise Unavailable(f"no answer ({type(error).__name__}: {error})") from error
        if not well_formed(answer):
            raise Unavailable("its answer is not of the schema's shape")
        return answer, {**self.identity, "seconds": round(time.time() - started, 1)}

    def _start(self, question_judge):
        where = question_judge.found(self.root, self.models)
        if not where.usable:
            self.failed = f"{SOURCE_MODEL} is not installed (./setup.sh --with-question-judge)"
            raise Unavailable(self.failed)
        model_sha256 = question_judge.sha256_of(where.model)
        if question_judge.registry_sums().get(question_judge.MODEL_FILE) != model_sha256:
            self.failed = f"{SOURCE_MODEL}'s file is not the registry's (setup/fetch_models.py --verify)"
            raise Unavailable(self.failed)
        judge = question_judge.Judge(where, vision=False)
        try:
            judge.start()
        except (RuntimeError, OSError) as error:
            self.failed = f"{SOURCE_MODEL} did not start: {error}"
            raise Unavailable(self.failed) from error
        self.judge = judge
        self.identity = {"llama_tag": question_judge.LLAMA_TAG, "model": question_judge.MODEL_FILE,
                         "model_sha256": model_sha256, "threads": judge.threads}

    def close(self):
        if self.judge is not None:
            self.judge.__exit__(None, None, None)
            self.judge = None


def stored_answers(path):
    """The stored facts file's answers by prompt ({} when there is none); an answer not of the schema's shape is
    left out (asked again)."""
    if not path or not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as file:
        kept = json.load(file)
    return {prompt: answer for prompt, answer in kept.items() if well_formed(answer)} if isinstance(kept, dict) else {}


def store_answer(path, prompt, answer):
    kept = stored_answers(path)
    kept[prompt] = answer
    with open(path + ".new", "w", encoding="utf-8") as file:
        json.dump(kept, file, indent=1, sort_keys=True)
    os.replace(path + ".new", path)


def asker_of(settings):
    """The settings' asker (made at the first question and kept for the run's other new jobs)."""
    from .pipeline import MODEL_MAKER_ROOT

    asker = getattr(settings, "facts_asker", None)
    if asker is None:
        models = getattr(settings, "models", None) or os.environ.get("MODEL_MAKER_MODELS", "models")
        asker = Asker(MODEL_MAKER_ROOT, models)
        if settings is not None:
            settings.facts_asker = asker
    return asker


def close(settings):
    """Stops the settings' asker, if one was started (before the card's stages: its memory is the card's then)."""
    asker = getattr(settings, "facts_asker", None)
    if asker is not None:
        asker.close()


def for_new_job(subject, size_given, settings):
    """The facts record of a new job (None when nothing is asked): the answer, where it came from, the size used and
    the words saying so. Read from the stored facts file when it holds the prompt, else asked (and stored there)."""
    if not wanted(subject, size_given):
        return None
    prompt = subject.prompt
    path = os.environ.get(FACTS_FILE, "")
    # A remade job's own answer first (bug_report.py's remake), then the stored facts file's.
    kept = (getattr(settings, "facts_answers", None) or {}).get(prompt)
    answer, source, said_by = (kept, SOURCE_KEPT, {}) if kept is not None else \
        (stored_answers(path).get(prompt), SOURCE_FILE, {})
    if answer is None:
        asker = asker_of(settings)
        try:
            answer, said_by = asker.ask(prompt)
            source = SOURCE_MODEL
        except Unavailable as why:
            return {"asked": prompt, "answer": None, "source": None, "used": [], "size_m": words.UNKNOWN_SIZE_M,
                    "size_from": f"today's {words.UNKNOWN_SIZE_M} m for a thing not listed: {why}"}
        finally:
            if settings is None:
                asker.close()
        if path:
            store_answer(path, prompt, answer)
    size, size_from = size_of(answer)
    return {"asked": prompt, "answer": answer, "source": source, **({"answered_by": said_by} if said_by else {}),
            "used": ["size"] if size_from.startswith(SOURCE_MODEL) else [], "size_m": size, "size_from": size_from}
