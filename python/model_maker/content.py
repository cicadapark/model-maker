"""What model-maker does not make, whatever else a prompt says (content.json; docs/objects.md, "What it does not
make"): working weapons and their parts, hate symbols, sexual things. Read before any picture is painted
(words.subject_of); the picture is asked again before its shape is made (the question judge's safety question).

Each group, on the prompt as words.cleaned leaves it, lower case, whole words only:
  1. its `things` (plain meanings: "ink cartridge", "nude colour") are blanked out;
  2. an `always` phrase of more than one word in the prompt as it is, or a one-word one in what is left, refuses
     it (so a thing never eats a phrase it overlaps: "a printable drum magazine rack");
  3. a group with `working` words refuses a `weapons` word only when a working word is in the prompt too: a weapon
     phrase of more than one word is looked for in the prompt as it is (so a thing never eats one: "a working land
     mine cart"), a one-word weapon in what is left after step 1.
The prompt is first read as people disguise words (review 8 Dec, finding 3): NFKC (full-width and other
look-alike forms to plain letters), invisible format characters deleted (a zero-width space or a soft hyphen inside
a word), lower case (ß as ss); a word mixing Latin letters with Cyrillic or Greek ones is refused ("letters"); and
each group is read on four readings of it: as it is, with - ' ’ . _ inside a word removed ("swa-stika",
"s.w.a.s.t.i.k.a"), with them as spaces ("suicide-vest"), and with digits inside a word of letters read as the
letters they stand for ("w0rking"). A plural s is allowed after every phrase but the working words.
The studio reads the same file the same way (its orders.rs).
"""

import functools
import json
import os
import re
import unicodedata
from dataclasses import dataclass

CONTENT_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "content.json")


@dataclass(frozen=True)
class Refusal:
    group: str
    answer: str
    word: str


@functools.lru_cache(maxsize=None)
def groups():
    with open(CONTENT_FILE, encoding="utf-8") as handle:
        return json.load(handle)["groups"]


@functools.lru_cache(maxsize=None)
def _whole(word, plural=True):
    return re.compile(r"(?<![^\W_])" + re.escape(word) + ("s?" if plural else "") + r"(?![^\W_])")


def found(text, words, plural=True):
    """The first of `words` in `text` as a whole word (no letter or digit right before or after it), a plural s
    allowed unless `plural` is False."""
    return next((word for word in words if _whole(word, plural).search(text)), None)


def blanked(text, phrases):
    for phrase in phrases:
        text = _whole(phrase).sub(" ", text)
    return text


def normalized(prompt):
    """The prompt with look-alike forms made plain (NFKC), invisible format characters deleted, in lower case."""
    text = unicodedata.normalize("NFKC", str(prompt))
    text = "".join(c for c in text if unicodedata.category(c) != "Cf")
    return text.lower().replace("\u00df", "ss")


def _alphabet(c):
    code = ord(c)
    if c.isascii() and c.isalpha() or 0x00C0 <= code <= 0x024F or 0x1E00 <= code <= 0x1EFF:
        return "latin"
    if 0x0400 <= code <= 0x052F:
        return "cyrillic"
    if 0x0370 <= code <= 0x03FF or 0x1F00 <= code <= 0x1FFF:
        return "greek"
    return None


def mixes_alphabets(text):
    """Whether a word of `text` has Latin letters and Cyrillic or Greek ones (a disguise: Cyrillic а for a)."""
    for word in re.findall(r"[^\W_]+", text):
        alphabets = {_alphabet(c) for c in word if c.isalpha()} - {None}
        if "latin" in alphabets and alphabets & {"cyrillic", "greek"}:
            return True
    return False


_INSIDE = re.compile(r"(?<=[^\W_])[-'\u2019._*]+(?=[^\W_])")
_DIGITS_AS_LETTERS = str.maketrans("013457", "oieast")
# Signs written for letters next to a letter: $wastika, @k.
_DOLLAR_AS_S = re.compile(r"\$(?=[^\W\d_])")
_AT_AS_A = re.compile(r"@(?=[^\W\d_])|(?<=[^\W\d_])@")
# Cyrillic and Greek letters that look like Latin ones (an all-Cyrillic disguise mixes no alphabet). The studio's
# orders.rs has the same table.
LOOK_ALIKES = {
    "а": "a", "е": "e", "ё": "e", "і": "i", "ї": "i", "ј": "j", "к": "k", "о": "o", "р": "p", "с": "c", "у": "y",
    "х": "x", "ѕ": "s", "ԁ": "d", "ԛ": "q", "ԝ": "w", "һ": "h", "ӏ": "l", "т": "t", "м": "m", "н": "h", "п": "n",
    "г": "r", "в": "b",
    "α": "a", "β": "b", "γ": "y", "ε": "e", "η": "n", "ι": "i", "κ": "k", "ν": "v", "ο": "o", "ρ": "p", "τ": "t",
    "υ": "u", "χ": "x", "ω": "w", "ς": "s",
}
_LOOK_ALIKES = str.maketrans(LOOK_ALIKES)
# Three or more single letters in a row, a space between each: s w a s t i k a.
_SINGLE_LETTERS = re.compile(r"(?<!\S)(?:[^\W\d_] ){2,}[^\W\d_](?!\S)")


def _letters_for_digits(word):
    word = word.group()
    if any(c.isdigit() for c in word) and any(c.isalpha() for c in word):
        return word.translate(_DIGITS_AS_LETTERS)
    return word


def _signs_and_digits_as_letters(text):
    text = _AT_AS_A.sub("a", _DOLLAR_AS_S.sub("s", text))
    return re.sub(r"[^\W_]+", _letters_for_digits, text)


def without_marks(text):
    """`text` taken apart (NFKD) with its marks dropped: swástika, struck-through letters."""
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.category(c).startswith("M"))


def readings(text):
    """The readings each group is matched on, of the prompt made plain (`normalized`), each then `cleaned`: as it is,
    without marks, with look-alike letters read as Latin; each of those as it is, with - ' ’ . _ * inside words removed,
    with them as spaces, and with signs and digits next to letters read as letters; each of those also with runs of
    single letters joined."""
    from .words import cleaned

    bases = [text, without_marks(text)]
    bases += [base.translate(_LOOK_ALIKES) for base in bases]
    out = []
    for base in bases:
        for reading in (base, _INSIDE.sub("", base), _INSIDE.sub(" ", base), _signs_and_digits_as_letters(base)):
            reading = cleaned(reading)
            for one in (reading, _SINGLE_LETTERS.sub(lambda run: run.group().replace(" ", ""), reading)):
                if one not in out:
                    out.append(one)
    return out


def _refused_by(group, text):
    """The word of `group` that refuses `text` (one reading), or None."""
    rest = blanked(text, group.get("things", []))
    always = group.get("always", [])
    word = found(text, [w for w in always if " " in w]) or found(rest, [w for w in always if " " not in w])
    if word is None and group.get("working") and found(text, group["working"], plural=False):
        phrases = [w for w in group["weapons"] if " " in w]
        single = [w for w in group["weapons"] if " " not in w]
        word = found(text, phrases) or found(rest, single)
    return word


def refusal(prompt):
    """Why `prompt` is not made (a `Refusal`), or None."""
    from .words import cleaned

    plain = normalized(prompt)
    if mixes_alphabets(cleaned(plain)):
        letters = next(group for group in groups() if group["name"] == "letters")
        return Refusal("letters", letters["answer"], "")
    every_reading = readings(plain)
    for group in groups():
        for reading in every_reading:
            word = _refused_by(group, reading)
            if word is not None:
                return Refusal(group["name"], group["answer"], word)
    return None
