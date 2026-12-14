"""Rough wording: a line that names nothing model-maker knows, read once more for typing slips and odd order.

A visitor types "a zebar" or "a lantern red old"; the usual reading (words.subject_of) finds no subject in either, and
the make would go ahead as an unknown 0.5 m object. `suggested_line` offers the line it thinks was meant ("a zebra",
"a red old lantern"), to be shown as "Did you mean ...?"; nothing here changes a line silently. It is asked only
when the usual reading finds no subject, so a line that reads today reads the same.

Three steps, each only when the one before left the line without a subject:
1. Polite and spoken words around the request go ("I want ... please", "can you make ...", "make me ...").
2. A word that is no English word (SCOWL, english_words.txt) and lies close to exactly one known noun becomes that
   noun: one letter changed, added, missing or two swapped for nouns of up to five letters, two for longer ones.
3. A known noun followed only by describing words ("a lantern red old", "wolf grey") gets them in front of it; one
   followed by a pose ("zebra stand on four leg") is read as the plain noun.
"""

import functools
import os
import re

from . import words

ENGLISH_WORDS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "english_words.txt")

# Said around a request, not part of what is asked for; longest first, so "can you make me" goes before "can you".
# They go from the front one after another until none is left ("could you please make me ...").
LEAD_PHRASES = (
    "i would like to have", "i would like", "i'd like", "i want to have", "i want", "i need", "give me", "make for me",
    "make me", "can you please make", "can you make me", "can you make", "could you make", "can u make", "can you",
    "could you", "can u", "could u", "please make", "please", "pls", "plz", "make", "create", "draw",
)
TAIL_PHRASES = ("for me please", "please", "pls", "plz", "for me", "thanks", "thank you")
# Who it is for, left at the front once the spoken words went ("could you make me a barrel" -> "me a barrel").
LEFT_FOR_WHOM = ("for me", "me", "us")
# "one" asked as an article ("one dog brown").
ARTICLE_WORDS = ("a", "an", "one", "the")

# Words that describe a thing and may stand after its name in a rough line ("a lantern red old"): colours, age, size,
# stuff. A word not here (a "lift" after "chair") makes the line something else, which is not guessed.
DESCRIBING = frozenset((
    "red", "orange", "yellow", "green", "blue", "purple", "pink", "brown", "black", "white", "grey", "gray", "golden",
    "gold", "silver", "dark", "light", "bright", "spotted", "striped", "old", "new", "young", "ancient", "antique",
    "rusty", "big", "small", "little", "large", "tiny", "huge", "tall", "short", "long", "fat", "thin", "wooden",
    "wood", "iron", "metal", "steel", "stone", "leather", "brass", "bronze", "glass", "clay", "ceramic", "and",
    "copper", "tin", *words.COLOURS, *words.ANIMAL_LIKENESS_WORDS, *words.QUALITY_WORDS,
))
# A pose after the name: the make is one plain pose anyway, so the words after it are not needed to read the line.
POSE_WORDS = frozenset((
    "stand", "stands", "standing", "sit", "sits", "sitting", "run", "runs", "running", "walk", "walks", "walking",
    "lie", "lies", "lying", "jump", "jumping",
))
# What may follow the describing words and stay as it is ("chair wooden old with four legs").
JOINING_WORDS = ("with", "of", "in", "on", "holding")

SHORT_NOUN = 5


@functools.lru_cache(maxsize=1)
def english_words():
    with open(ENGLISH_WORDS_FILE, encoding="utf-8") as file:
        return frozenset(line.strip() for line in file if line.strip())


@functools.lru_cache(maxsize=1)
def known_nouns():
    """Every noun the usual reading knows (things and animals), each as its tuple of words."""
    nouns = set(words.known_things()) | set(words.ANIMAL_SET)
    return tuple(sorted({tuple(noun.lower().split()) for noun in nouns if noun.strip()}))


def slips(a, b, limit):
    """Letters changed, added, missing or swapped next to each other between a and b; limit + 1 once over the limit."""
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    before, row = None, list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        current = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            current[j] = min(row[j] + 1, current[j - 1] + 1, row[j - 1] + (a[i - 1] != b[j - 1]))
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                current[j] = min(current[j], before[j - 2] + 1)
        if min(current) > limit:
            return limit + 1
        before, row = row, current
    return row[-1]


def _allowed_slips(noun, typed=None):
    """Slips allowed between a typed word and a noun: by the shorter of the two (a five-letter word, one slip)."""
    letters = len("".join(noun)) if typed is None else min(len("".join(noun)), len(typed.replace(" ", "")))
    return 0 if letters < 3 else 1 if letters <= SHORT_NOUN else 2


def _tokens(line):
    return re.findall(r"[a-z]+(?:['-][a-z]+)*", line.lower())


def _with_article(tokens):
    while tokens and tokens[0] in ARTICLE_WORDS:
        tokens = tokens[1:]
    if not tokens:
        return ""
    article = "an" if tokens[0][0] in "aeiou" else "a"
    return " ".join([article, *tokens])


def _lead_phrase(text):
    return next((phrase for phrase in LEAD_PHRASES if text.startswith(f" {phrase} ")), None)


def _without_fillers(tokens):
    text = " " + " ".join(tokens) + " "
    while (phrase := _lead_phrase(text)) is not None:
        text = text[len(phrase) + 1:]
    for whom in LEFT_FOR_WHOM:
        if text.startswith(f" {whom} "):
            text = text[len(whom) + 1:]
            break
    for phrase in TAIL_PHRASES:
        if text.endswith(f" {phrase} "):
            text = text[: -len(phrase) - 1]
    return text.split()


def _named(line):
    return bool(words.subject_of(line).noun)


@functools.lru_cache(maxsize=1)
def _nouns_by_size():
    """Known nouns that may be mended, by (number of words, letters of the joined words): {key: [(joined, noun)]}."""
    table = {}
    for noun in known_nouns():
        if _allowed_slips(noun):
            joined = " ".join(noun)
            table.setdefault((len(noun), len(joined)), []).append((joined, noun, _letters(joined)))
    return table


def _letters(text):
    """The set of letters text uses, as bits: one slip changes at most two of them, so a far noun is skipped cheaply."""
    mask = 0
    for letter in text:
        mask |= 1 << (ord(letter) & 63)
    return mask


def _nearest(tokens):
    """tokens with one slip mended: the single window of words, not all English, nearest one known noun; else None."""
    english, table, found = english_words(), _nouns_by_size(), {}
    for size in sorted({size for size, _ in table}):
        for start in range(len(tokens) - size + 1):
            window = tokens[start:start + size]
            if all(word in english for word in window):
                continue
            joined = " ".join(window)
            letters_used = _letters(joined)
            for letters in range(len(joined) - 2, len(joined) + 3):
                for target, noun, target_letters in table.get((size, letters), ()):
                    limit = _allowed_slips(noun, joined)
                    if not limit or target == joined or (letters_used ^ target_letters).bit_count() > 2 * limit:
                        continue
                    distance = slips(joined, target, limit)
                    if distance <= limit:
                        found.setdefault(distance, set()).add((noun, start))
    if not found:
        return None
    best = found[min(found)]
    if len(best) != 1:
        return None  # two nouns as near (a "kat" is as near a cat as a rat): not guessed
    (noun, start), = best
    return [*tokens[:start], *noun, *tokens[start + len(noun):]]


def _reordered(tokens):
    """The first known noun with only describing words after it, those words put in front; else None."""
    for start, word in enumerate(tokens):
        for noun in known_nouns():
            if tuple(tokens[start:start + len(noun)]) != noun:
                continue
            rest = tokens[start + len(noun):]
            if rest and rest[0] in POSE_WORDS:
                return [*tokens[:start], *noun]
            describing = []
            while rest and rest[0] in DESCRIBING:
                describing.append(rest.pop(0))
            if describing and rest and rest[0] in POSE_WORDS:
                rest = []
            if describing and (not rest or rest[0] in JOINING_WORDS):
                while describing and describing[-1] == "and":
                    describing.pop()
                return [*tokens[:start], *describing, *noun, *rest]
    return None


@functools.cache
def _picture_names():
    """The names the picture model is given words for (words.THING_PICTURE_WORDS), as runs of tokens."""
    return tuple(tuple(_tokens(name)) for name in words.THING_PICTURE_WORDS)


def _holds_a_picture_name(tokens):
    """A name we paint from its words is meant as written: "a katana" is not "a jacana", a bird (bar-katana-3)."""
    return any(tokens[start:start + len(name)] == list(name)
               for name in _picture_names() for start in range(len(tokens) - len(name) + 1))


def suggested_line(prompt):
    """The line it thinks was meant, when the usual reading finds no subject in prompt and this one does; else None."""
    if _named(prompt) or _holds_a_picture_name(_tokens(prompt)):
        return None
    tokens = _without_fillers(_tokens(prompt))
    tried = {_with_article(_tokens(prompt))}
    for step in (lambda t: t, _nearest, _reordered, lambda t: _reordered(_nearest(t) or [])):
        mended = step(list(tokens))
        line = _with_article(mended) if mended else ""
        if line and line not in tried:
            tried.add(line)
            if _named(line):
                return line
    return None
