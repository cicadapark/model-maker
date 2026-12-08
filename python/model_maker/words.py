"""What a prompt asks for, read from its words: what kind of 3-D object (held in the hand or not), which checks apply
to it, its usual size, and the words the picture model is given.

Nothing here guesses beyond the words. A word list decides each choice, so a user can see why a check ran or did
not (the report says which word decided it), and `model-maker make --stands no` or `--symmetric no` overrides it.
"""

import functools
import json
import os
import re
from dataclasses import dataclass, field

# A prompt is at most this many characters; the rest is not read.
MOST_PROMPT_CHARACTERS = 300

# The picture model is told about the light before the subject: its text encoder weighs the first words most, and
# an object painted in light from one side keeps that shadow in its colours, and a shadow under it becomes a dark
# slab in the shape.
LEAD = ("lit evenly from every side like a catalogue scan, no shadow anywhere, floating in empty space with no floor "
        "and no ground shadow, on a seamless pale grey backdrop: one single object alone, the whole of it in view:")
# The first trial (2026-11-09): with LEAD, 37 of 76 tries passed the picture checks, most failing for a floor or a
# shadow; "floating" drew objects hanging above a floor with their shadow on it (the chest, the shield, the book).
# Other leads, measured against it on the card before one becomes the default (tools/trial/picture_words.sh).
LEADS = {
    "floating": LEAD,
    "isolated": ("one single object isolated on a plain seamless light grey background, flat even light from every "
                 "side, no floor, no horizon, no ground, no shadow at all, the whole object in view:"),
    "cutout": ("one single object shown alone as a cut-out on a flat plain light grey background, evenly lit from "
               "every side, no shadow, no floor and no horizon, the whole object in view:"),
}
DEFAULT_LEAD = "floating"
# Asked for "slightly from above", the first trial's chair came from the front at eye level: its far legs ended higher
# in the picture, and the shape model made them 3 cm short (both shape seeds), so it settled 3.6 degrees back. Seen
# from well above, every foot shows where it stands.
OBJECT_VIEW = "centred, seen from the front and a little to one side, looking down on it from about thirty degrees above"
# A long weapon is painted upright, its length up the picture, its flat side to the viewer: the shape model then
# sees its whole length and the blade's width, and the checks find its length along the up axis.
WEAPON_VIEW = "standing upright, its point or head at the top, seen straight from the side, the whole length in view"
# A head on a haft is painted without "point": asked for "its point or head at the top", the picture model gave every
# war hammer of the trials a spike on top and an axe-like blade (docs/history/war-hammers.md). A blade and a spear
# keep WEAPON_VIEW: their tip is a point.
HAFTED_VIEW = "standing upright, its head at the top, seen straight from the side, the whole length in view"
# A bow is painted facing the viewer, its curve in view: painted edge-on (the first trial), its bend was out of sight
# and the shape model gave it an S-shaped wiggle in that direction (a 39 degree kink, limbs that did not mirror).
BOW_VIEW = "standing upright, facing the viewer so its whole curve shows from tip to tip, the whole length in view"
# A long-handled tool stands as it is used to: a broom's bristles down.
TOOL_VIEW = "standing upright on its working end, its handle up, seen straight from the side, the whole length in view"
SHIELD_VIEW ="seen straight from the front, its face to the viewer, upright"
STYLE = "clean silhouette, true materials, crisp detail, no text, no signature, no hands, no people"
# Words that ask for lettering on the thing ("a sign that says OPEN", "a book with a title on its cover"): then the
# picture is painted without "no text, no signature", and the picture check "no painted lettering" does not refuse
# letters (lettering.py). A word that only names a thing that often bears letters ("a sign", "a plaque", "a coin") does
# not ask for them; "writing" and "brand" are left out, for "a writing desk" and "a brand new sword". A word is read
# with a plural s ("say" reads "says"). The picture judge's "text" distractor has its own, wider words
# (SUBJECT_DISTRACTORS): a sign may show letters, so a picture of one is not refused as text; but made-up letters on it
# are refused here unless the words ask for some. A word in capitals ("a tombstone with RIP") or in quotes ("a sign
# 'inn'") asks too (`lettering_asked`).
LETTERING_WORDS = ("say", "saying", "read", "reading", "written", "writing on", "inscribed", "inscription",
                   "engraved", "lettering", "letter", "lettered", "text", "title", "titled", "label",
                   "labelled", "labeled", "word", "name", "called", "signed", "signature", "logo", "motto", "initials",
                   "monogram", "number", "numbered", "numeral", "rune", "runes", "runic", "glyph", "hieroglyph",
                   "script", "calligraphy", "slogan", "branded", "printed", "stamped", "marked")
# A lettering word does not ask in these places (each found from the word on, in the prompt as read, lowered):
# "an engraved silver cup" is ornament, "engraved with" asks; "a well-read book"; "a reading lamp", "a lamp for
# reading"; "a pile of letters" is post, "a letter opener" a knife; "a number of coins"; "a title deed".
LETTERING_NOT_ASKING = {
    "engraved": (r"engraved(?!\s+(?:with|on|in|into|along|across|round|around)\b)",),
    "read": (r"(?<=-)reads?\b",),
    "reading": (r"(?<![a-z])(?:a|an|the|for|of|while|when)\s+reading\b",
                r"reading\s+(?:lamp|light|glasses|spectacles|chair|desk|table|nook|room|stand|corner|bench)",),
    "letter": (r"letters?\s+(?:opener|box|rack|holder|tray|case|knife|scale)s?\b",
               r"(?<![a-z])of\s+(?:the\s+)?letters?\b"),
    "number": (r"numbers?\s+of\b",),
    "title": (r"titles?\s+deeds?\b",),
}
# The words that deny a lettering word after them ("a sign with no text", "a crate without any lettering", "neither
# text nor logo", "free of text"); a denial reaches only across the words in LETTERING_DENIAL_REACHES and the other
# lettering words of a list ("no text, logo or signature"): "a box with no lid, labelled FRAGILE", "a no smoking
# label" and "a sign without paint that says inn" ask. "Free" denies when "of" or "from" follows it; a lettering word
# followed by "-free" or "-less" ("a text-free sign") is denied.
LETTERING_DENIALS = ("not", "never", "cannot", "can't", "cant", "won't", "isn't", "wasn't", "doesn't", "don't",
                     "no", "without", "neither", "nor")
LETTERING_DENIAL_REACHES = ("any", "a", "an", "the", "its", "their", "his", "her", "yet", "ever", "be", "been", "one",
                            "single", "visible", "readable", "legible", "or", "and", "say", "says", "that", "which")
# Words in quotes (straight or curly, opened after no letter, so "a smith's hammer" holds none).
QUOTED = re.compile(r"(?<![A-Za-z])[\"'\u2018\u201c]([^\"'\u2018\u2019\u201c\u201d]*[A-Za-z0-9]"
                    r"[^\"'\u2018\u2019\u201c\u201d]*)[\"'\u2019\u201d](?![A-Za-z])")
# Capitals that do not ask for lettering: things named by their letters.
CAPITALS_NOT_ASKING = ("TV", "LED", "USB", "DVD", "CD", "PC", "UFO", "DIY", "OK")
LETTERED_STYLE = "clean silhouette, true materials, crisp detail, no hands, no people"

# Each kind of weapon, its words (longest first wins), and its usual length in metres (a person's weapons: a sword
# about a metre, a longbow about a person's height, a spear above it).
WEAPON_KINDS = {
    # A straight blade: its line straight, mirror-symmetric across the blade.
    "blade": {
        "greatsword": 1.4, "longsword": 1.1, "broadsword": 1.0, "sword": 0.95, "rapier": 1.05, "dagger": 0.4,
        "knife": 0.3, "dirk": 0.45, "shortsword": 0.7, "short sword": 0.7,
    },
    # A curved blade: no straight line asked, its curve without a kink.
    "curved blade": {"sabre": 0.95, "saber": 0.95, "scimitar": 0.9, "falchion": 0.85, "cutlass": 0.8, "sickle": 0.5},
    # A head on a haft: the haft straight.
    "hafted": {
        "battle axe": 0.9, "battleaxe": 0.9, "axe": 0.8, "hatchet": 0.4, "war hammer": 0.8, "warhammer": 0.8,
        "hammer": 0.6, "mace": 0.7, "club": 0.8, "flail": 0.8, "morning star": 0.8, "halberd": 2.0, "glaive": 2.0,
        "poleaxe": 1.8, "pick": 0.9, "staff": 1.8, "quarterstaff": 1.9, "maul": 1.0, "sledgehammer": 0.9,
        "sledge hammer": 0.9, "mallet": 0.35,
    },
    "spear": {"spear": 2.0, "pike": 3.0, "lance": 3.0, "javelin": 1.2, "trident": 1.8},
    # A bow is curved by design: its curve without a kink, mirror-symmetric about its grip.
    "bow": {"longbow": 1.8, "shortbow": 1.1, "recurve bow": 1.3, "bow": 1.4},
    "shield": {"shield": 0.7, "buckler": 0.4},
}
# What a kind's head looks like, said to the picture model after the user's words, as STATE_PICTURE_WORDS says a lid
# is shut: asked for "a war hammer" alone, the picture model painted an axe-like blade with a square poll or a spike in
# every try of the trials (the concept is mixed: many war hammers pictured have a blade or beak behind the face). The
# words name no material, so "a wooden mallet" stays wooden. FLUX.1 [schnell] runs with no guidance, so nothing can be
# asked away: the head is described as it should look. Measured in docs/history/war-hammers.md.
HEAD_PICTURE_WORDS = {
    "hammer": "its head a heavy blunt block with a flat square striking face",
    # Asked for "a short iron mace" or "a wooden club" alone, every try of the sealed run and of the 0.3.0 trial was a
    # long rod with a small knob, or a cane (0 maces of 32 tries, 0 clubs of 24); with these words, 26 maces of 32 and
    # 13 clubs of 24 (docs/trials/2026-11-11-030-diagnosis.md).
    "mace": ("a short one-handed weapon, its heavy head a ball ringed with flanges or spikes, much wider than its "
             "handle, the handle short, about as long as a forearm"),
    "club": "a short thick cudgel, much thicker and heavier at its top than at its grip, about as long as an arm",
}
# Things the picture model does not know by their name alone, described by what shows (Black Forest Labs' prompting
# guide: describe the visible details that set a subject apart rather than relying on its name), said after the user's
# words when the prompt names one. Asked for "a wooden spinning wheel" or "an old spinning wheel", it painted a wheel on
# a stand in 15 tries of 16 (none with a spindle); with these words, a spinning wheel in 16 of 16. A water wheel: a
# ring of paddles in 4 tries of 16, 11 of 16 with these words (docs/trials/2026-11-11-030-diagnosis.md).
THING_PICTURE_WORDS = {
    "spinning wheel": ("a machine for spinning yarn: a long sloping bench on three legs, a large spoked wheel at one "
                       "end turned by a foot treadle below it, a small spindle and bobbin at the other end"),
    "water wheel": ("the big wheel of a water mill: its rim lined all round with many flat wooden paddles standing "
                    "out from it, on a thick axle"),
}
# More of them, kept as data with their measurements (picture_words.json; docs/names-the-picture-model-misses.md).
PICTURE_WORDS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "picture_words.json")


def _measured_picture_words():
    with open(PICTURE_WORDS_FILE, encoding="utf-8") as file:
        return {entry["name"]: entry["words"] for entry in json.load(file)["entries"]}


THING_PICTURE_WORDS = {**THING_PICTURE_WORDS, **_measured_picture_words()}
HEAD_KINDS = {"war hammer": "hammer", "warhammer": "hammer", "hammer": "hammer", "maul": "hammer",
              "mallet": "hammer", "sledgehammer": "hammer", "sledge hammer": "hammer", "mace": "mace", "club": "club"}
# Kinds of thing not made yet, and why, said to whoever asks for one. Bows (the second trial, 2026-11-09): painted
# edge-on, the shape model made the bow wave; asked to face the viewer, the picture model still painted it in profile
# with its string, and the shape model filled the space between bow and string into a flat plate.
NOT_YET = {
    "bow": ("Bows are not made yet: the picture model does not paint a bow from the side that shows its curve, and the "
            "shape model fills the space between a bow and its string. They come in a later release."),
}
# Words that make "bow" or "staff" not a weapon (a bow tie, a ship's bow).
NOT_WEAPON = ("bow tie", "ship", "violin", "cello", "rainbow", "elbow", "bowl")

# Things that stand on their own base, with their usual largest size in metres. A bench is a seat for several, about
# 1.5 m long (0.5 m till 18 Nov 2026: the facts trial F0 pointed at it, a ruling fixed it from common knowledge).
STANDING = {
    "chair": 0.95, "armchair": 1.0, "throne": 1.5, "stool": 0.5, "bench": 1.5, "table": 0.75, "desk": 0.8,
    "barrel": 0.9, "keg": 0.5, "cask": 0.7, "crate": 0.6, "chest": 0.8, "trunk": 0.8, "box": 0.4, "cabinet": 1.6,
    "wardrobe": 1.9, "bookshelf": 1.8, "shelf": 1.5, "bed": 2.0, "bed frame": 2.0, "jug": 0.3, "jar": 0.25, "pot": 0.3, "vase": 0.4,
    "urn": 0.5, "bottle": 0.3, "flask": 0.2, "mug": 0.12, "cup": 0.1, "goblet": 0.2, "tankard": 0.18, "bowl": 0.2,
    "bucket": 0.35, "basket": 0.4, "lantern": 0.35, "lamp": 0.4, "candle": 0.25, "candlestick": 0.3,
    "candelabra": 0.5, "book": 0.25, "anvil": 0.5, "cauldron": 0.6, "statue": 1.2, "bust": 0.5, "clock": 0.4,
    "globe": 0.5, "pedestal": 1.0, "chess": 0.1, "chess board": 0.45, "chessboard": 0.45, "coin": 0.03, "plate": 0.25, "tray": 0.45, "teapot": 0.2,
    "kettle": 0.25, "stump": 0.5, "rock": 0.6, "sandal": 0.27,
    "boulder": 1.2, "mushroom": 0.3, "well": 1.6, "fountain": 1.5, "signpost": 2.2, "mailbox": 1.2,
    # Things of today (16 Nov 2026: model-maker is not only for old things; these were all made 0.5 m and unchecked).
    "sofa": 2.0, "couch": 2.0, "office chair": 1.1, "floor lamp": 1.6, "desk lamp": 0.45, "toaster": 0.3,
    "microwave": 0.5, "microwave oven": 0.5, "oven": 0.6, "espresso machine": 0.4, "coffee machine": 0.4,
    "coffee maker": 0.35, "blender": 0.4, "fridge": 1.8, "refrigerator": 1.8, "washing machine": 0.85,
    "vending machine": 1.8, "television": 0.8, "tv": 0.8, "monitor": 0.6, "computer": 0.45, "laptop": 0.35,
    "laptop computer": 0.35, "printer": 0.45, "speaker": 0.3, "radio": 0.3, "traffic cone": 0.7,
    "fire extinguisher": 0.6, "water cooler": 1.1, "trash can": 0.7, "bin": 0.6, "robot vacuum": 0.35,
    "robot vacuum cleaner": 0.35, "bread bin": 0.35,
    "suitcase": 0.7, "phone booth": 2.3,
}
# Things among those that stand that lie on their broad face: set down, they rest on whichever face they fall on, and
# the shape model, which makes a thing as its picture shows it, may make one standing on an edge (the fix-check's book,
# painted from well above, came out tilted toward the viewer and settled 54.8 degrees). The finish lays such a thing on
# its likeliest resting face (lying.py); a thing that stands on a base of its own (a chair) is never laid down.
# A sandal lies on its sole (the pair trial of 16 Nov 2026: made standing on its heel on both cards).
# A robot vacuum lies on its broad face (things of today, 16 Nov 2026: made standing on its edge on both cards).
LYING = {"book", "coin", "plate", "tray", "chess board", "chessboard", "sandal", "smartphone", "phone", "mobile phone",
         "tablet", "keyboard", "remote control", "robot vacuum", "robot vacuum cleaner"}
# Words that stand a thing that lies on its edge or end on purpose ("a book standing upright"): it is left as made.
UPRIGHT_WORDS = ("standing", "upright", "on its edge", "on edge", "on its end", "on end", "on its spine")
# Words that make "plate" not a dish ("plate armour").
NOT_PLATE = ("armour", "armor", "mail")
# Things that do not stand on their own (they lean, hang or lie loose), with their usual largest size.
NOT_STANDING = {
    "broom": 1.3, "shovel": 1.2, "spade": 1.1, "rake": 1.5, "pitchfork": 1.6, "hoe": 1.4, "scythe": 1.6,
    "saw": 0.7, "wrench": 0.3, "key": 0.12, "rope": 0.6, "chain": 0.6, "flag": 1.5, "banner": 1.5, "rug": 2.0,
    "carpet": 2.0, "painting": 0.8, "mirror": 0.8, "wreath": 0.5, "necklace": 0.4, "ring": 0.03, "crown": 0.2,
    "hat": 0.35, "helmet": 0.3, "boot": 0.3, "glove": 0.25, "bag": 0.4, "sack": 0.6, "scroll": 0.3, "map": 0.5,
    "wand": 0.35, "torch": 0.5, "pipe": 0.25, "feather": 0.3, "bone": 0.4, "skull": 0.2, "horn": 0.4,
    # Things of today (see STANDING).
    "smartphone": 0.15, "phone": 0.15, "mobile phone": 0.15, "tablet": 0.25, "headphones": 0.2, "controller": 0.16,
    "game controller": 0.16, "remote control": 0.2, "computer mouse": 0.12, "keyboard": 0.45, "camera": 0.15,
    "drone": 0.4, "bicycle": 1.7, "bike": 1.7, "skateboard": 0.8, "scooter": 1.1, "guitar": 1.0,
    "electric guitar": 1.0, "umbrella": 0.9, "backpack": 0.5, "sunglasses": 0.15, "shoe": 0.3, "sneaker": 0.3,
    "running shoe": 0.3, "vacuum cleaner": 1.1,
}
# Long-handled tools have a shaft and a grip as a hafted weapon does: those checks apply.
HANDLED_TOOLS = {"broom", "shovel", "spade", "rake", "pitchfork", "hoe", "scythe"}
# A thing made by hand to a plan is mirror-symmetric unless its words say it is broken or lying in disorder.
NOT_SYMMETRIC_WORDS = (
    "broken", "tipped", "fallen", "toppled", "leaning", "melted", "crumpled", "spilled", "pile", "heap", "tangled",
    "twisted", "half-burnt", "burnt", "cracked", "smashed", "torn", "open", "opened", "asymmetric", "lopsided",
)
# Things whose shape is mostly not mirror-symmetric even when whole.
NOT_SYMMETRIC_THINGS = {
    "broom", "rock", "boulder", "stump", "rope", "chain", "flag", "banner", "feather", "bone", "horn", "scythe",
    "saw", "wrench", "key", "pipe", "boot", "glove", "bag", "sack", "scroll", "map", "torch", "teapot", "kettle",
    "pick", "sickle", "hatchet", "axe", "battle axe", "battleaxe", "war hammer", "warhammer", "hammer", "flail",
    "halberd", "glaive", "poleaxe", "club", "statue", "bust", "mushroom", "signpost",
    "guitar", "electric guitar", "bicycle", "bike", "scooter", "camera", "coffee machine", "espresso machine",
    "coffee maker", "vacuum cleaner", "shoe", "sneaker", "running shoe",
}
# Two-sided heads make a hafted weapon mirror-symmetric across its haft.
TWO_SIDED_WORDS = ("double-bitted", "double bitted", "double-headed", "double headed", "double-bladed",
                   "double bladed", "two-headed", "labrys")
# Things with a lid, a cover or doors, shut or open, and which part opens. On the third trial (2026-11-10) the picture
# model painted "a wooden treasure chest" once of four with its lid up (that try was chosen: the views could not paint
# its inside) and "a leather-bound book, closed" open in two of four (one chosen; it would not stand). So a thing is
# shut unless its words open it, the picture model is told so, and the picture judge checks it (state_judge).
OPENING_PARTS = {"chest": "lid", "trunk": "lid", "box": "lid", "crate": "lid", "book": "cover", "cabinet": "doors",
                 "wardrobe": "doors"}
OPEN_WORDS = ("open", "opened", "ajar")
SHUT_WORDS = ("closed", "shut", "locked")
STATE_PICTURE_WORDS = {
    "lid": {"closed": "its lid shut", "open": "its lid open"},
    "cover": {"closed": "lying shut, only its cover showing", "open": "lying open, its pages showing"},
    "doors": {"closed": "its doors shut", "open": "its doors open"},
}
# What the picture judge compares: pairs of descriptions, the same evidence seen shut and seen open ({noun} is the
# thing's word). Each names what the state looks like, not only its name (classification by description: Menon and
# Vondrick 2023, CuPL): the bare wordings ("a closed book", "a photo of a closed book") scored the noun's usual look, so
# a book painted open with leather-coloured halves scored 0.88 shut (a trial on the 12 GB card). Each keeps
# the noun, which carries most of what such descriptions are worth. See docs/objects.md.
STATE_JUDGE_TEXTS = {
    "lid": [("a closed {noun}, its lid down on top of it", "an open {noun}, its lid raised up behind it"),
            ("a closed {noun}, its inside hidden", "an open {noun}, its inside showing")],
    "cover": [("a closed {noun}, its front cover one flat panel with no fold across it",
               "an open {noun}, its two halves side by side with a fold down the middle"),
              ("a closed {noun}, the edges of its pages in one even block",
               "an open {noun}, the edges of its pages split in two at the middle"),
              ("a closed {noun}, its covers pressed together", "an open {noun}, its covers spread apart"),
              ("a closed {noun}, no pages showing", "an open {noun}, its pages showing"),
              ("a closed {noun}, its spine straight", "an open {noun}, bent open along its spine")],
    "doors": [("a closed {noun}, its doors shut flat across its front", "an open {noun}, its doors swung out"),
              ("a closed {noun}, its inside hidden", "an open {noun}, its inside showing")],
}
# Several things in one prompt. Release 1 makes one object in one piece, and the picture checks hold a picture to one
# piece: in release 1's unseen run "a pair of leather boots" was painted as two boots in three tries of four, and the
# fourth, one boot, was chosen and made. So a prompt that asks for more than one thing is answered before anything is
# painted, with the one thing to ask for instead. It asks for several when its head phrase (the words before "of",
# "with", "for", ...) names a known thing in the plural ("leather boots"), counts ("two chairs", "3 swords"), groups
# ("a pair of boots", "a set of knives") or joins two known things ("a sword and a shield"). A count joined to the
# next word or followed by a participle is a description ("a two-handed sword", "a three legged stool"), and the
# plural of a thing after "of" or "with" is what it holds or is made of ("a bag of coins", "a pile of rocks", "a
# chest of drawers"). A pile, heap, stack or bundle is one object (it is not mirror-symmetric: NOT_SYMMETRIC_WORDS).
SEVERAL_THINGS = "model-maker makes one object at a time, and these words ask for more than one. Try one: \"{one}\"."
SEVERAL_THINGS_NO_ONE = ("model-maker makes one object at a time, and these words ask for more than one. Ask for one "
                         "of them.")
COUNT_WORDS = ("two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "dozen",
               "several", "many", "multiple", "numerous", "few", "couple")
GROUP_WORDS = ("pair", "pairs", "set", "sets", "collection", "group", "assortment", "selection", "row", "couple")
# Things one object although named as a pair or a set ("a pair of scissors", "a set of drawers").
ONE_THING_IN_PAIRS = (
    "scissors", "shears", "tongs", "pliers", "pincers", "tweezers", "snips", "clippers", "secateurs", "nutcrackers",
    "glasses", "spectacles", "goggles", "binoculars", "trousers", "pants", "breeches", "shorts", "jeans", "tights",
    "bellows", "compasses", "calipers", "callipers", "dividers", "handcuffs", "manacles", "shackles", "drawers",
    "shelves", "stairs", "steps", "scales", "bagpipes", "gallows", "antlers", "headphones", "sunglasses", "earmuffs",
)
# Plurals after a count that measure, not count: "a 100 years old chest".
MEASURES = ("years", "days", "weeks", "months", "hours", "centuries", "decades", "inches", "feet", "metres", "meters",
            "centimetres", "centimeters", "millimetres", "millimeters", "yards", "miles", "pounds", "kilos",
            "kilograms", "grams", "gallons", "litres", "liters", "cms", "mms", "lbs", "kgs")
# A plural not made by adding s: a known thing's own.
IRREGULAR_PLURALS = {"staff": ("staves",), "quarterstaff": ("quarterstaves",)}
# Qualities a prompt names that decide a thing's shape or look ("a curved dagger", "a round box"), each judged in the
# picture as a state is (state_judge): the picture must show the quality asked for at least three times as likely as
# its opposite. In release 1's unseen run "a short curved dagger" was painted straight in four tries of four and one was
# made: nothing checked the word "curved". A quality counts when its word is in the head phrase, not denied ("not
# curved"), not joined to the next word ("a round-bottomed flask") and not followed by a participle ("a tall backed
# chair"): there it describes a part. Each quality has contrast pairs: the same evidence both ways, the thing's name
# kept in each (classification by description, as STATE_JUDGE_TEXTS). Only the qualities whose pairs held on labelled
# pictures are judged; "straight", "square", "tall", "squat", "broken" and "rusty" were measured and left out
# (docs/history/several-and-qualities.md, "Qualities the words name").
QUALITY_WORDS = {"curved": "curved", "round": "round", "circular": "round"}
QUALITY_OPPOSITES = {"curved": "straight", "round": "square"}
# Words that contradict a quality: with both said ("a round square table"), the quality is not judged.
QUALITY_CONTRADICTED_BY = {"curved": ("straight",), "round": ("square", "rectangular", "oblong")}
QUALITY_JUDGE_TEXTS = {
    "curved": [("a curved {noun}, its whole length bending in one smooth arc",
                "a straight {noun}, its whole length one straight line"),
               ("a {noun} with a curved outline, bent like a crescent",
                "a {noun} with a straight outline, its edges parallel lines")],
    "round": [("a round {noun}, its outline a circle", "a square {noun}, its outline a square with four corners"),
              ("a round {noun} with no corners, curved all the way round",
               "a square {noun} with straight sides meeting at corners")],
}
# A quality the thing's own word already has is not judged again: a sabre, a scimitar or a sickle is curved by its
# kind, and the thing asked for is judged with its kind's description ("a curved blade with a hilt"). Painted as a
# crook, the two sickles of the trial labelled curved scored 0.60 and 0.73 on the curved pair.
QUALITY_OF_THE_KIND = {"curved": {"sabre", "saber", "scimitar", "falchion", "cutlass", "sickle", "scythe"}}
# Things whose quality the picture judge cannot see, measured: of 7 hunting knives labelled curved, the curved pair
# refused 5 (0.07 to 0.56; a knife's curve is in its short blade, its handle straight), and a second wording, tried on
# two of them, refused them too. A curved knife is still a curved blade, painted with its curve in view; its picture is
# not held to the curve.
QUALITY_NOT_JUDGED = {"curved": {"knife"}}
# A curved blade (a sabre, or a blade the words call curved) is painted facing the viewer with its curve in view, as a
# bow is: with the blade view ("standing upright ... seen straight from the side"), 1 of 24 tries of a curved dagger,
# a curved hunting knife and a curved iron sword was curved, and 0 of 8 of "a curved steel sabre"; with these words
# and view, 5 of 24 (docs/history/several-and-qualities.md, "Qualities the words name").
CURVED_BLADE_VIEW = ("standing upright, its point at the top, seen from the side so its whole curve shows, the whole "
                     "length in view")
CURVED_BLADE_WORDS = "its blade curving in one smooth arc like a sabre's"
# The judge's kind for a blade the words call curved (SUBJECT_KINDS' row with this word).
CURVED_BLADE_KIND = "sabre"
# The thing's word in the judge's descriptions when no known word names it.
UNKNOWN_THING = "object"
# Animals come in a later release, characters (people and fantasy creatures) after them. A prompt whose head
# noun is one of these is answered so and not made; "a statue of a knight", "a wolf skull", "a fish skeleton" and "a
# king's crown" are objects. A prompt that names both ("a knight on a horse", "a horse with a knight") is a character:
# the later release; and so is an animal made a fantasy creature ("a zombie dog"). A person only described ("a horse
# for a knight", "a horse and a statue of a knight") leaves an animal an animal.
ANIMALS_LATER = ("Animals come in a later release; this one makes 3-D objects. "
                 "For a statue or a carving of one, say so: \"a stone statue of a horse\".")
# The groups this version makes; an animal of another of the five groups is read in its group and answered by name,
# nothing made. Four-legged animals only, painted by the animal painter and chosen by the question judge
# (animal_pictures): on fresh names it kept 8 of 12 right and 1 wrong (21 Nov 2026). Birds and fish failed their count
# with the object painter (19 Nov 2026) and are not measured with the animal painter: they wait for their own count
# (docs/animals.md, "What the version makes").
GROUPS_MADE = ("four-legged",)
# Each group's name in an answer.
GROUP_NAMES = {"four-legged": "Four-legged animals", "bird": "Birds", "fish": "Fish",
               "snake-or-lizard": "Snakes and lizards", "insect-or-spider": "Insects and spiders"}
# The animal version's answers, when it is switched on (ANIMALS_SWITCH).
ANIMAL_KINDS_LATER = "{kinds} come later; this version makes four-legged animals."
ANIMAL_POSES_LATER = ("Poses come later; this version makes each animal in one plain pose, standing or resting. "
                      "Try \"{one}\".")
ANIMAL_NOT_NAMED = "Say which animal: \"a sheep\", \"a wolf\"."
SEVERAL_ANIMALS = "model-maker makes one animal at a time. Try one: \"{one}\"."
ANIMAL_WITH_THING = ("An animal with a thing comes later; ask for the animal alone, \"{one}\", and for the thing on its "
                     "own.")
CHARACTERS_LATER = ("People and fantasy creatures come after the animals; this one makes 3-D objects. "
                    "For a statue or a carving of one, say so: \"a stone statue of a dragon\".")
# People and fantasy creatures: after the animals.
CHARACTER_WORDS = (
    "person", "people", "man", "men", "woman", "women", "boy", "girl", "child", "children", "baby", "lady", "human",
    "humanoid", "character", "hero", "heroine", "adventurer", "king", "queen", "prince", "princess", "knight",
    "warrior", "soldier", "guard", "archer", "wizard", "witch", "mage", "sorcerer", "priest", "monk", "nun", "farmer",
    "merchant", "blacksmith", "pirate", "sailor", "hunter", "thief", "bandit", "villager", "peasant", "rider", "elf",
    "elves", "dwarf", "dwarves", "gnome", "halfling", "orc", "goblin", "troll", "ogre", "giant", "dragon", "wyvern",
    "griffin", "unicorn", "demon", "angel", "ghost", "zombie", "skeleton", "vampire", "werewolf", "mermaid", "fairy",
    "golem", "robot", "monster", "creature", "beast", "cowboy", "cowgirl", "jockey", "horseman", "horsemen",
)
# The animal version (docs/animals.md): the animals known by name, each with its group, body plan, true size and
# neutral pose, and the kinds that come later (animal_words.json). The version is on from 0.5.0; the environment
# variable ANIMALS_SWITCH set to 0, off, no or false switches it off, and every animal is answered ANIMALS_LATER.
ANIMALS_SWITCH = "MODEL_MAKER_ANIMALS"
# The five groups, each with its body plans, and each body plan's neutral pose (read from animal_words.json).
GROUPS, ANIMAL_POSES = {}, {}
ANIMAL_WORDS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "animal_words.json")


def _animal_table():
    with open(ANIMAL_WORDS_FILE, encoding="utf-8") as file:
        table = json.load(file)
    GROUPS.update(table["groups"])
    ANIMAL_POSES.update(table["poses"])
    group_of_plan = {plan: group for group, plans in table["groups"].items() for plan in plans}
    animals = {name: {"plan": entry[0], "group": group_of_plan[entry[0]], "size_m": float(entry[1]),
                      "pose": entry[2] if len(entry) > 2 else table["poses"][entry[0]]}
               for name, entry in table["animals"].items()}
    later = {name: kinds for kinds, names in table["later"].items() for name in names}
    return animals, later


ANIMALS, ANIMALS_LATER_BY_NAME = _animal_table()
# Real animals: a later release (the words before the animal version's table, then the table's names).
ANIMAL_WORDS = (
    "animal", "wolf", "wolves", "dog", "puppy", "cat", "kitten", "horse", "pony", "cow", "bull", "pig", "sheep",
    "goat", "deer", "stag", "bear", "fox", "rabbit", "lion", "tiger", "elephant", "monkey", "ape", "bird", "eagle",
    "owl", "raven", "crow", "chicken", "rooster", "fish", "shark", "whale", "dolphin", "snake", "serpent", "lizard",
    "frog", "toad", "turtle", "spider", "scorpion", "insect", "beetle", "rat", "squirrel", "boar",
)
# Words for animals of no one kind, answered "say which animal" (ANIMAL_NOT_NAMED) as "an animal" is.
ANIMALS_OF_NO_KIND = ("mammal", "rodent", "reptile", "amphibian", "bovine", "feline", "cattle", "livestock",
                      "poultry", "critter", "pet")
ANIMAL_WORDS = ANIMAL_WORDS + ANIMALS_OF_NO_KIND
# Plurals not made by adding s, each read as its animal (and so as several of it).
ANIMAL_PLURALS = {"wolves": "wolf", "geese": "goose", "oxen": "ox"}
ANIMAL_WORDS = ANIMAL_WORDS + tuple(sorted(({*ANIMALS, *ANIMALS_LATER_BY_NAME, *ANIMAL_PLURALS} - set(ANIMAL_WORDS))))
# Names that are also things, left out of the table alone so the thing is made: asked for alone, "a bat" (a baseball
# bat), "a crane" (a machine), "a mouse" (a computer's), "a seal" (of wax), "a kite" (a toy; "a red kite" too), "a bass"
# (a guitar or a drum), "a ray" (of light) and "a pike" (the weapon, WEAPON_KINDS) are objects: of two readings, the
# object is preferred (the animals plan of 18 Nov 2026, A1). The animal is asked for by a longer name in the table ("a
# fruit bat", "a common crane", "a field mouse", "a grey seal", "a sea bass", "a stingray", "a northern pike").
ANIMAL_OR_THING = ("bat", "crane", "mouse", "seal", "kite", "bass", "ray", "pike", "rook", "cardinal", "ram", "skate",
                   "sole", "kiwi", "mustang", "boxer")
# An unknown one-word name ending in a word of a group is an animal of that group, made at the group's size (the
# animals plan of 18 Nov 2026, section 1: "unknown noun: the group's default"): "a lyrebird", "a sawfly", "a wolfhound",
# "a milksnake"; a worm comes later. The part before the ending is at least three letters ("a chopper", "a shopper" are
# things), the word is no thing model-maker knows, and the words of ANIMAL_ENDING_EXCEPTIONS are not animals.
ANIMAL_NAME_ENDINGS = (("fish", "fish"), ("bird", "bird"), ("fowl", "bird"), ("finch", "bird"), ("lark", "bird"),
                       ("hawk", "bird"), ("gull", "bird"), ("wren", "bird"), ("thrush", "bird"), ("dove", "bird"),
                       ("pigeon", "bird"), ("heron", "bird"), ("eagle", "bird"), ("beak", "bird"),
                       ("hound", "four-legged"), ("mouse", "four-legged"), ("hog", "four-legged"),
                       ("goat", "four-legged"), ("horse", "four-legged"), ("wolf", "four-legged"),
                       ("fox", "four-legged"), ("fly", "insect"), ("bug", "insect"), ("hopper", "insect"),
                       ("moth", "insect"), ("wasp", "insect"), ("snake", "snake"), ("worm", "Worms and caterpillars"))
ANIMAL_ENDING_EXCEPTIONS = ("selfish", "oafish", "wolfish", "dwarfish", "standoffish", "firebird", "thunderbird",
                            "jailbird", "humbug", "clodhopper", "behemoth", "bookworm", "tomahawk", "mohawk",
                            "quahog", "sawhorse", "clotheshorse", "hobbyhorse", "werewolf", "outfox")
LEAST_ENDING_PREFIX = 3
# Each body plan's size for an animal known only by its name's ending (the animals plan, section 1).
PLAN_DEFAULT_SIZES_M = {"four-legged": 1.0, "bird": 0.3, "fish": 0.4, "snake": 1.0, "lizard": 0.3, "insect": 0.03,
                        "spider": 0.03}
# Animal names that are a thing in some places: "fly" after "fishing", "dry", "wet" or "trout", or before "fishing"
# (a fishing fly, a fly fishing reel); "perch" after another creature's name (a parrot perch, a bird perch). A perch
# alone is the fish (it is one of the capability set's prompts); a fly alone the insect: no thing model-maker knows is
# called so.
THING_SENSES = {"fly": {"after": ("fishing", "dry", "wet", "trout"), "before": ("fishing",)},
                "perch": {"after_a_creature": True}}
# Words before an animal's name that make it a likeness of one, an object: "a stone lion", "a rubber duck", "a wooden
# horse", "a glass swan". Of the two readings ("a wooden horse" may be a horse made of wood or a toy), the object is
# preferred (the animals plan, A1). Not "wood": before an animal's name it names a kind ("a wood duck", "a wood ibis",
# "a wood pigeon"); "a wooden duck" is the likeness. Not a colour: "a golden eagle", "a silver fox" are animals. A word
# joined to the next ("a stone-grey horse") describes its colour.
ANIMAL_LIKENESS_WORDS = ("stone", "wooden", "bronze", "brass", "porcelain", "ceramic", "clay", "glass",
                         "marble", "plastic", "rubber", "plush", "metal", "iron", "steel", "tin", "pewter", "cast",
                         "crystal", "jade", "ivory", "origami", "paper", "cardboard", "lego", "china", "granite",
                         "terracotta", "wax", "felt", "knitted", "crocheted", "carousel", "inflatable", "balloon",
                         "chocolate", "gingerbread", "concrete", "cuddly")
# Participles after a creature's name that make it what something else is like, the next word the thing: "a bee shaped
# brooch", "a dog headed cane", whatever the thing is ("a cat shaped lamp" is read so already, a lamp being known).
LIKE_PARTICIPLES = ("shaped", "themed", "patterned", "styled", "inspired", "headed", "printed", "topped", "embossed",
                    "decorated")
# Colours joined by "and" are one description ("a black and white cow"), not two things asked for.
COLOURS = ("black", "white", "grey", "gray", "brown", "red", "orange", "yellow", "green", "blue", "purple", "pink",
           "golden", "gold", "silver", "tan", "ginger", "cream", "spotted", "striped", "dark", "light")
COLOUR_PAIR = re.compile(rf"\b({'|'.join(COLOURS)}) (and|&) ({'|'.join(COLOURS)})\b")
# Every living thing model-maker does not make yet: the head noun is looked for among these.
CREATURE_WORDS = CHARACTER_WORDS + ANIMAL_WORDS
# Words before an animal's name that make it a fantasy creature, after the animals: "a zombie dog", "a skeleton
# horse", "a ghost cat", "a robot dog" (but "a giant spider" and "a guard dog" are animals).
UNNATURAL_WORDS = ("zombie", "skeleton", "skeletal", "ghost", "ghostly", "spectral", "undead", "robot", "robotic",
                   "demon", "demonic", "vampire")
ANIMAL_SET = frozenset(ANIMAL_WORDS)
CREATURE_SET = frozenset(CREATURE_WORDS)
# The animals' names that hold a person's or a fantasy creature's word, longest first.
ANIMAL_NAMES_WITH_A_PERSON = tuple(sorted((name for name in ANIMAL_WORDS if len(name.split()) > 1 and any(
    word in CHARACTER_WORDS or word in UNNATURAL_WORDS for word in name.split())), key=len, reverse=True))
_ANIMAL_LIKENESS = re.compile(rf"(?<![a-z\-])(?:{'|'.join(ANIMAL_LIKENESS_WORDS)})(?![a-z\-])")
# A creature's word that, after an animal's name or before "of" and one, names what is left of the animal, an object:
# "a fish skeleton", "the skeleton of a horse", as "a wolf skull" is a skull ("a skeleton" alone is a character).
REMAINS_WORDS = ("skeleton",)
# A phrase after one ending in these names what the likeness shows, not something asked for: "a horse and a statue of
# a knight" asks for a horse.
LIKENESS_WORDS = ("statue", "statuette", "figurine", "sculpture", "carving", "toy", "doll", "puppet", "ornament",
                  "model", "replica", "effigy", "bust", "picture", "painting", "drawing", "image", "portrait",
                  "engraving", "relief", "shape", "likeness")
# A phrase after these describes what comes before it, and asks for nothing: "a horse for a knight", "a cat sitting
# on a throne like a king" ask for an animal.
DESCRIBING_WORDS = ("for", "like")
# A phrase after these names the creature that a head of no known word rides or stands on: "a sheriff on a horse"
# asks for the horse. Not "with": "a pendant with an owl" carries a picture of one.
CARRIED_ON_WORDS = ("on",)
# Words that make a creature's likeness an object: "a dragon statue", "a chess knight", "a rocking horse"; and things
# named after a person's word: "a hand guard" (a guard for a hand, not a guard).
NOT_A_CHARACTER_WORDS = ("statue", "statuette", "figurine", "sculpture", "carving", "carved", "toy", "chess",
                         "rocking", "plush", "stuffed", "puppet", "ornament", "weathervane", "hand guard", "arm guard",
                         "shin guard", "knee guard", "neck guard", "mouth guard", "finger guard", "fire guard",
                         "cross guard", "teddy", "hobby horse", "garden gnome", "pommel horse", "vaulting horse",
                         "clothes horse", "scratching post")
# What the picture-against-prompt judge (subject_judge) compares a picture with: the prompt itself, against every other
# kind of thing release 1 makes and a few things a picture might show instead of the one asked for. Each kind is its
# words (any of them in a prompt makes it the prompt's own kind, not a contrast) and one description of its look that
# keeps its name first (classification by description: Menon and Vondrick 2023; see docs/history/picture-check.md). Near
# kinds that a prompt may name by either word share a row (a jug and a vase), so a jug is never refused for looking like
# a vase.
SUBJECT_KINDS = (
    (("chair", "armchair", "throne"), "a chair, a seat with a back rest and legs"),
    (("stool",), "a stool, a small seat on legs with no back rest"),
    (("bench",), "a bench, a long seat for several people"),
    (("table", "desk"), "a table, a flat top standing on legs"),
    (("barrel", "keg", "cask"), "a barrel, a round wooden cask bound with hoops"),
    (("chest", "trunk", "box", "crate", "coffer"), "a chest, a box with a lid"),
    (("cabinet", "wardrobe", "cupboard", "bookshelf", "shelf", "dresser"), "a cabinet, tall furniture with doors"),
    (("bed", "bed frame"), "a bed, a frame with a mattress to sleep on"),
    (("jug", "pitcher", "jar", "pot", "vase", "urn", "amphora"), "a jug, a round vessel with a handle and a spout"),
    (("bottle", "flask", "potion", "vial"), "a bottle, a narrow-necked vessel with a stopper"),
    (("mug", "cup", "goblet", "tankard", "chalice"), "a cup, a small vessel to drink from"),
    (("bowl",), "a bowl, a round open dish"),
    (("plate", "tray", "dish"), "a plate, a flat round dish"),
    (("bucket", "pail"), "a bucket, an open pail with a hoop handle"),
    (("basket",), "a basket, woven from wicker"),
    (("cauldron", "kettle", "teapot"), "a cauldron, a big round metal pot"),
    (("lantern", "lamp"), "a lantern, a lamp in a frame with glass sides and a handle on top"),
    (("candle", "candlestick", "candelabra"), "a candle, a stick of wax with a wick, in a holder"),
    (("book", "tome"), "a book, its pages bound between two covers"),
    (("scroll", "map", "parchment"), "a scroll, a rolled sheet of parchment"),
    (("anvil",), "an anvil, a heavy iron block with a horn"),
    (("statue", "statuette", "bust", "figurine", "sculpture"), "a statue, a figure carved in stone or cast in metal"),
    (("clock",), "a clock, a dial with hands"),
    (("globe",), "a globe, a ball with a map of the world on a stand"),
    (("coin",), "a coin, a small round disc of metal"),
    (("rock", "boulder", "stone"), "a rock, a rough lump of stone"),
    (("stump", "log"), "a stump, a cut piece of tree trunk with roots"),
    (("mushroom",), "a mushroom, a cap on a stalk"),
    (("well", "fountain"), "a well, a round stone wall round a shaft"),
    (("signpost", "sign"), "a signpost, a post with a board on it"),
    (("sword", "longsword", "greatsword", "broadsword", "rapier", "shortsword", "short sword", "dagger", "knife",
      "dirk", "blade"), "a sword, a long straight blade with a hilt"),
    (("sabre", "saber", "scimitar", "falchion", "cutlass"), "a sabre, a curved blade with a hilt"),
    (("axe", "battle axe", "battleaxe", "hatchet", "halberd", "glaive", "poleaxe", "polearm", "bardiche"),
     "an axe, a broad blade on a wooden handle"),
    (("hammer", "war hammer", "warhammer", "maul", "mallet", "sledgehammer", "sledge hammer"),
     "a hammer, a heavy block of a head on a handle"),
    (("mace", "flail", "morning star", "club"), "a mace, a heavy spiked or flanged head on a short handle"),
    (("spear", "pike", "lance", "javelin", "trident"), "a spear, a long pole with a pointed blade at its tip"),
    (("staff", "quarterstaff", "wand", "rod"), "a staff, a long plain wooden pole"),
    (("bow", "longbow", "shortbow", "crossbow"), "a bow, a curved limb of wood with a string"),
    (("shield", "buckler"), "a shield, a broad plate held on the arm"),
    (("broom",), "a broom, bristles bound to a long handle"),
    (("shovel", "spade"), "a shovel, a broad scoop on a long handle"),
    (("rake", "pitchfork", "hoe"), "a pitchfork, long tines on a long handle"),
    (("scythe", "sickle"), "a scythe, a long curved blade on a pole"),
    (("helmet", "helm"), "a helmet, a metal cover for the head"),
    (("crown", "tiara"), "a crown, a ring of gold with points"),
    (("hat",), "a hat, a cloth cover for the head with a brim"),
    (("boot", "shoe"), "a boot, footwear of leather"),
    (("bag", "sack", "pouch", "backpack"), "a bag, a sack of cloth or leather"),
    (("key",), "a key, a small metal bar with teeth"),
    (("ring", "necklace", "amulet"), "a ring, a piece of jewellery"),
    (("torch",), "a torch, a wooden stick with a flame at its top"),
    (("skull", "bone"), "a skull, the bones of a head"),
)
# What a picture might show instead of a thing: each with its description and the words of a prompt that ask for it
# (then it is no contrast: "a stone statue of a knight" may look like a person).
SUBJECT_DISTRACTORS = {
    "a person": ("a person, a living human being with a face, arms and legs", CREATURE_WORDS),
    "an animal": ("an animal, a living creature with a head and legs", CREATURE_WORDS),
    "text": ("text, written words and letters on a plain background",
             ("text", "letter", "letters", "lettering", "word", "words", "writing", "written", "inscription",
              "inscribed", "rune", "runes", "sign", "label", "glyph", "glyphs")),
    "an empty backdrop": ("an empty plain grey backdrop with nothing on it", ()),
    "several things": ("several different objects together in a pile",
                       ("pile", "heap", "stack", "set", "pair", "collection", "several", "group", "bundle")),
}


def subject_contrast(subject):
    """The picture-against-prompt judge's classes: (the words for the thing asked for, {each other kind's name: its
    words}). The thing asked for is the prompt itself and, when one of its words is a kind, that kind's description;
    every kind a word of the prompt names is left out of the others, and so is a distractor the prompt asks for."""
    text = subject.prompt.lower()
    asked = [f"a photo of {subject.prompt}"]
    others = {}
    # A blade the words call curved ("a curved dagger") is judged as a curved blade, a sabre's kind, not against it:
    # with the straight blade's description and the sabre's as a contrast, the trial's curved daggers scored 0.03 to
    # 0.69 as the thing asked for, the likeliest other "a sabre" (docs/history/several-and-qualities.md, "Qualities
    # the words name").
    curved_blade = subject.weapon_kind == "curved blade" and subject.noun not in WEAPON_KINDS["curved blade"]
    for nouns, description in SUBJECT_KINDS:
        own = subject.noun in nouns and not curved_blade
        if curved_blade and CURVED_BLADE_KIND in nouns:
            own = True
        if own or subject.noun in nouns or any(_found(text, noun) for noun in nouns):
            if own:
                asked.append(f"{subject.prompt}, {description.split(', ', 1)[1]}")
            continue
        others[description.split(", ", 1)[0]] = [description]
    for name, (description, asked_by) in SUBJECT_DISTRACTORS.items():
        if not any(_found(text, word) for word in asked_by):
            others[name] = [description]
    return asked, others


# A word after a creature's name that still leaves it the subject: "a dragon sleeping", "a bear standing". A word ends
# in -ed or -ing as a participle only when what is left holds a vowel (the Porter stemmer's condition for taking the
# ending off, its step 1b: "sleeping", "spiked", but not "red", "sled", "shed", "king", "wing", "string").
PARTICIPLE = re.compile(r"[a-z]*[aeiouy][a-z]*(?:ing|ed)")
# Participles of other forms, which leave the creature the subject when they end its phrase: "a horse ridden by a
# knight", "a dog led on a rope" ("a horse drawn cart" is a cart). Not those that say what a likeness is made of or how
# ("made", "cast", "carved", "sewn", "woven", "spun", "blown", "thrown", "beaten", "struck", "hewn").
IRREGULAR_PARTICIPLES = ("ridden", "held", "drawn", "worn", "led", "fed", "kept", "caught", "bound", "hung", "shod",
                         "bitten", "born", "torn", "hidden", "driven", "fallen", "slain", "seen", "shown", "frozen",
                         "stuck", "sat", "stood", "lain")
# A thing of no word above: its largest size.
UNKNOWN_SIZE_M = 0.5


@dataclass
class Subject:
    """What the prompt asks for and which checks apply, each with the word that decided it."""

    prompt: str
    kind: str  # "object", "weapon", "animal" (not made: a later release) or "character" (after the animals)
    noun: str  # the word that decided the kind ("" when none did)
    weapon_kind: str = ""  # blade, curved blade, hafted, spear, bow, shield ("" for an object)
    handled: bool = False  # a long handle (a hafted weapon or a long-handled tool): shaft and grip checks
    stands: bool = False
    symmetric: str = ""  # "mirror" (an object), "across" (across a blade or haft), "along" (a bow), "" none
    size_m: float = UNKNOWN_SIZE_M  # the largest size (an object) or the length (a weapon)
    not_yet: str = ""  # why this kind of thing is not made yet ("" when it is made)
    state: str = ""  # "closed" or "open" for a thing with a lid, cover or doors ("" for others)
    lies: bool = False  # it rests on its broad face (a book, a coin, a plate): laid on its likeliest resting face
    several: str = ""  # the words that ask for more than one thing ("" for one): not made (SEVERAL_THINGS)
    pair: str = ""  # a pair of one thing, made once and placed twice: "mirror" (a left and a right) or "copy"
    qualities: list = field(default_factory=list)  # the qualities the words name ("curved", "round"), judged
    group: str = ""  # an animal's group: four-legged, bird, fish, snake-or-lizard, insect-or-spider ("" for others)
    plan: str = ""  # an animal's body plan: four-legged, bird, fish, snake, lizard, insect or spider
    pose: str = ""  # an animal's neutral pose, said to the picture model
    why: dict = field(default_factory=dict)

    @property
    def is_weapon(self):
        return self.kind == "weapon"

    @property
    def slug(self):
        return slug_of(self.prompt)


# Markup and signs a description does not need are read as spaces, so nothing hides a word from the checks
# ('a "dragon" <b>' asks for a dragon).
MARKUP = re.compile(r"<[^>]*>")
NOT_PROMPT_SIGNS = re.compile(r"[^\w\s',.\-’]")


def cleaned(prompt):
    """The prompt as read: markup and stray signs gone, one line, its spaces single, at most
    `MOST_PROMPT_CHARACTERS`."""
    text = NOT_PROMPT_SIGNS.sub(" ", MARKUP.sub(" ", str(prompt)))
    return " ".join(text.split())[:MOST_PROMPT_CHARACTERS].strip(" .,")


# A slug is at most this many characters (a word of 256 letters made a folder name too long for the file system).
MOST_SLUG_CHARACTERS = 60


def slug_of(prompt):
    """A short name for the prompt's files: its first four words that say most, at most `MOST_SLUG_CHARACTERS`."""
    words = re.sub(r"[^a-z0-9 ]", " ", cleaned(prompt).lower()).split()
    small = {"a", "an", "the", "in", "of", "with", "and", "looking", "old", "small", "big", "large"}
    kept = [w for w in words if w not in small] or words
    return "-".join(kept[:4])[:MOST_SLUG_CHARACTERS].strip("-") or "object"


@functools.lru_cache(maxsize=None)
def _word_pattern(word):
    """`word` as whole words, a plural s allowed (compiled once: the creature words alone outnumber the regex
    cache)."""
    return re.compile(rf"(?<![a-z]){re.escape(word)}s?(?![a-z])")


def _found(text, word):
    """`word` in `text` as whole words (a plural s allowed)."""
    return _word_pattern(word).search(text) is not None


# Words that deny the word after them, a few words on ("a book, never opened", "a chest that cannot be opened").
NEGATIONS = ("not", "never", "cannot", "can't", "cant", "won't", "isn't", "wasn't", "no", "without")
NEGATION_REACH = 3


def _said(text, word):
    """`word` in `text` as whole words (`_found`), at least once not denied by a negation in the
    `NEGATION_REACH` words before it."""
    for match in _word_pattern(word).finditer(text):
        before = re.findall(r"[a-z']+", text[:match.start()].replace("\u2019", "'"))[-NEGATION_REACH:]
        if not any(w in NEGATIONS for w in before):
            return True
    return False


# A known thing's word followed by another noun is not the thing asked for: the last noun of a name is (English puts
# the head noun last: "a coin purse" is a purse, "a lamp post" a post, "a copper bed warmer" a warmer). These words
# may follow the thing's word and leave it the head noun: the words that join or end a phrase, and words that say its
# size or what it is ("a sword about a metre long", "a flail weapon"); a participle may too ("a rug rolled up").
AFTER_THE_HEAD_NOUN = ("in", "with", "of", "on", "under", "holding", "filled", "by", "for", "from", "like", "and", "or",
                       "but", "nor", "to", "at", "as", "than", "that", "which", "whose", "where", "is", "are", "was",
                       "has", "have", "its", "about", "around", "through", "along", "across", "between", "behind",
                       "beside", "upon", "onto", "into", "within", "without", "near", "next", "against", "over",
                       "above", "below", "beneath", "inside", "outside", "long", "tall", "wide", "high", "deep",
                       "thick", "thin", "weapon", "tool", "made", "cast", "sewn", "woven", "hewn", "worn",
                       "held", "hung", "set", "full", "half", "both", "each", "ready", "open", "shut", "closed",
                       # A size, a degree or a way it lies after the thing ("a sword one metre long", "a sword very
                       # old", "a chest slightly open", "a mug upside down": review of 16 Nov 2026).
                       "a", "an", "the", "one", "two", "three", "four", "five", "very", "slightly", "quite", "rather",
                       "fairly", "almost", "nearly", "just", "so", "too", "barely", "partly", "fully", "still",
                       "upside", "standing", "lying", "leaning", "old", "new", "small", "large", "big")
# Known words that name their thing before another word: "a chess knight" is a chess piece. Alone such a word names
# nothing: "a chess" is no thing (the facts trial F0, 18 Nov 2026: it was read as a 10 cm piece; the tables have no
# chess set to map it to, so it is read as an unknown thing).
NAMED_BEFORE_ITS_NOUN = ("chess",)
# Names of two or more words, each word a different thing: the judge is asked the whole name ("a lobster pot" is a
# trap, not a pot; "a chest of drawers" not a chest).
COMPOUND_NAMES = ("lobster pot", "chest of drawers", "jack-in-the-box")

# The words that end a prompt's head phrase (with a comma).
HEAD_PHRASE_WORDS = ("in", "with", "of", "on", "under", "holding", "filled")
HEAD_PHRASE_END = re.compile(rf"\b(?:{'|'.join(HEAD_PHRASE_WORDS)})\b|,")
# A character's head phrase also ends at these: "a sword held by a knight" is a sword, "a lamp shaped like an owl" a
# lamp, "a cat and a chair" asks for a cat.
CHARACTER_PHRASE_WORDS = HEAD_PHRASE_WORDS + ("by", "for", "from", "like", "held", "and", "or")
CHARACTER_PHRASE_END = re.compile(rf"\b(?:{'|'.join(CHARACTER_PHRASE_WORDS)})\b|,")
# The head phrase for counting things also ends at these: "a bench for two people" is one bench.
COUNT_PHRASE_WORDS = HEAD_PHRASE_WORDS + ("for", "by", "from", "like", "held", "to", "as", "at")
COUNT_PHRASE_END = re.compile(rf"\b(?:{'|'.join(COUNT_PHRASE_WORDS)})\b|,")
# Words that join two things: "a sword and a shield".
JOINED = re.compile(r"\s(?:and|&|plus)\s")


def _head_phrase(text):
    """The words before the first "in", "with", "of", "on" or comma: English puts the head noun there ("a candle
    in a brass holder" is a candle, "a wooden barrel with iron hoops" a barrel)."""
    return HEAD_PHRASE_END.split(text, maxsplit=1)[0]


def _named(text, table):
    """The table's word that is the text's head noun: within the head phrase if any is (else anywhere), the one
    ending last (the noun after its adjectives: "a wooden treasure chest"), the longer of two ending together
    ("battle axe" over "axe")."""
    if any(_found(text, name) for name in COMPOUND_NAMES):
        return ""
    for part in (_head_phrase(text), text):
        found = [w for w in table if _found(part, w) and _ends_a_name(part, w)]
        if found:
            return max(found, key=lambda w: (part.rfind(w) + len(w), len(w)))
    return ""


def _ends_a_name(part, word):
    """Whether `word` is found in `part` at least once not followed by another noun (`AFTER_THE_HEAD_NOUN`): "a coin
    purse" names no coin, "a sword about a metre long" a sword."""
    if word in NAMED_BEFORE_ITS_NOUN:
        return re.search(rf"(?<![a-z]){re.escape(word)}\s+[a-z]", part) is not None
    for match in re.finditer(rf"(?<![a-z]){re.escape(word)}(?:e?s)?(?![a-z])", part):
        rest = part[match.end():]
        if rest.startswith(("'", "\u2019", "-")):
            continue
        after = re.match(r"\s*([a-z]+)", rest)
        if after is None:
            return True
        following = after.group(1)
        if following in AFTER_THE_HEAD_NOUN or PARTICIPLE.fullmatch(following) or following in IRREGULAR_PARTICIPLES:
            return True
    return False


def known_things():
    """Every word of a thing release 1 knows: the objects, the things held in the hand, and the judge's kinds."""
    return {*STANDING, *NOT_STANDING, *(w for table in WEAPON_KINDS.values() for w in table),
            *(noun for nouns, _ in SUBJECT_KINDS for noun in nouns)}


def plurals_of(noun):
    """A known thing's plural forms: with s; with es after s, x, z, ch or sh ("boxes", "benches"); with ves for f or
    fe ("shelves", "knives"); and its own irregular ones ("staves")."""
    forms = {noun + "s", *IRREGULAR_PLURALS.get(noun, ())}
    if noun.endswith(("s", "x", "z", "ch", "sh")):
        forms.add(noun + "es")
    if noun.endswith("fe"):
        forms.add(noun[:-2] + "ves")
    elif noun.endswith("f") and not noun.endswith("ff"):
        forms.add(noun[:-1] + "ves")
    return forms


def _last_thing(phrase, things):
    """The known thing named last in `phrase` as (its word as written, the thing, whether it is a plural), or None:
    the one ending last, the longer of two ending together ("battle axes" over "axes")."""
    found = []
    for thing in things:
        for form, plural in ((thing, False), *((p, True) for p in plurals_of(thing))):
            for match in re.finditer(rf"(?<![a-z]){re.escape(form)}(?![a-z])", phrase):
                found.append((match.end(), len(form), form, thing, plural))
    if not found:
        return None
    _, _, form, thing, plural = max(found)
    return form, thing, plural


def _article(words_after):
    return ("an " if words_after[:1] in tuple("aeiou") else "a ") + words_after


def _one_of(text, things):
    """The prompt asking for one of its things: the count, the group and the article dropped, each known plural made
    one, the words after the head phrase kept ("three iron swords with gold hilts": "an iron sword with gold hilts");
    or "" when no known thing is named."""
    head = COUNT_PHRASE_END.split(text, maxsplit=1)[0]
    group = re.match(rf"^(.*?)\b(?:{'|'.join(GROUP_WORDS)})\s+of\s+(.*)$", text)
    if group:
        before, text = group.group(1), group.group(2)
        head = before + COUNT_PHRASE_END.split(text, maxsplit=1)[0]
        rest = text[len(COUNT_PHRASE_END.split(text, maxsplit=1)[0]):]
    else:
        rest = text[len(head):]
    head = JOINED.split(head)[0]
    plural_to_one = {p: thing for thing in things for p in plurals_of(thing)}
    kept = []
    for word in re.findall(r"[a-z0-9'\-]+", head):
        if word in ("a", "an", "the", "some", "both", "of") or word in COUNT_WORDS or word in GROUP_WORDS or \
                word.isdigit():
            continue
        kept.append(plural_to_one.get(word, word))
    if kept and _last_thing(" ".join(kept), things) is None:
        # No known thing: the last word made one by the plain rules, so the user is still shown what to ask; when it
        # is no plural by them ("a set of armour"), nothing is suggested.
        one = one_by_plain_rules(kept[-1])
        if len(kept[-1]) <= 3 or one == kept[-1]:
            return ""
        kept[-1] = one
    if not kept:
        return ""
    one = " ".join(kept)
    rest = rest.strip()
    return _article(one) + ("" if not rest else rest if rest.startswith(",") else " " + rest)


def one_by_plain_rules(word):
    """A plural that is no known thing made one by the plain rules: "horses" a horse (after a single s only the s
    goes), "wolves" a wolf, "thieves" a thief, "heroes" a hero, "boxes" a box, "berries" a berry. 0.3.0's review: the
    rules before ("hors", "wolve", "heroe") hid the creature from its check, and a pair of horses was made."""
    if re.search(r"(?<![s])ses$", word):
        return word[:-1]
    if re.search(r"(?:(?<=[lr])|(?<=ie)|(?<=ea)|(?<=oa))ves$", word):
        return word[:-3] + "f"
    if re.search(r"(?<=[rt])oes$", word):
        return word[:-2]
    return re.sub(r"(?:(?<=[sxz])|(?<=[cs]h))es$|(?<![su])s$", "", re.sub(r"ies$", "y", word))


# Plurals the plain rules cannot be sure of ("knives" a knife, "sleeves" a sleeve, "canoes" a canoe): a pair named by
# one that is no known thing is not made, but answered as more than one thing.
UNSURE_PLURAL = re.compile(r"(?:ves|oes)$")


# Things whose pair is a left and a right: the second of the pair is the first's mirror image (16 Nov 2026: a mirror is
# an exact match, better than a second one made). Others ("a pair of candlesticks") are copied.
LEFT_AND_RIGHT = ("boot", "shoe", "glove", "gauntlet", "sandal", "slipper", "clog", "mitten", "greave", "vambrace",
                  "bracer", "sabaton", "spur", "sneaker", "running shoe")
PAIR = re.compile(r"^(?:an?\s+|the\s+)?(?:[a-z]+\s+)?(?:pair|couple)\s+of\s+(?!(?:[a-z]+\s+)*?(?:pairs|sets)\b)"
                  r"|^(?:two|2)\s+(?!(?:pairs|couples|sets|groups)\b)")
# Words that say how the two stand or differ: such a prompt asks for more than two copies of one thing.
PAIR_ARRANGEMENT = ("crossed", "facing", "each", "other", "one", "left", "right", "matching", "different", "opposite",
                    "side", "together", "apart", "stacked", "leaning", "hanging", "dozen", "hundred", "thousand", "score")


def pair_kind(text, one, prompt=""):
    """For words asking for two of one thing and nothing more ("a pair of boots", "two candlesticks", "a pair of boots
    with brass buckles"): "mirror" when the two are a left and a right (LEFT_AND_RIGHT), else "copy"; "" for anything
    else, answered as before (one object at a time): a set or three, a second thing ("a pair of boots and a hat"), a
    count ("two dozen eggs"), where they stand or how they differ ("two chairs at a table", "two swords crossed",
    "one red and one blue"), lettering (a mirror would turn letters round, and the words for one lose their quotes),
    or a name whose one cannot be said ("a pair of boot racks"). `prompt`: the words as written."""
    match = PAIR.match(text)
    if not one or not match or lettering_asked(prompt or text):
        return ""
    rest = text[match.end():]
    if JOINED.search(rest) or "," in rest or "&" in rest:
        return ""
    words_of_rest = re.findall(r"[a-z0-9'\-]+", rest)
    if any(w in PAIR_ARRANGEMENT or w in COUNT_WORDS or w in GROUP_WORDS or w.isdigit() for w in words_of_rest):
        return ""
    # After the thing, only "with ..." may describe it ("two chairs at a table" says where they stand).
    tail = re.search(rf"\b(?:{'|'.join(COUNT_PHRASE_WORDS)})\b", rest)
    if tail and tail.group(0) != "with":
        return ""
    # The words for one must name the thing in the singular ("a boot racks" is no one thing).
    thing = COUNT_PHRASE_END.split(rest, maxsplit=1)[0].split()
    single = _head_phrase(one).split()
    if not thing or not single or thing[-1] == single[-1]:
        return ""
    named = _last_thing(_head_phrase(one), set(known_things()) | set(LEFT_AND_RIGHT))
    if not named and UNSURE_PLURAL.search(thing[-1]):
        return ""
    # A pair of creatures is answered as two creatures were before pairs ("a pair of horses").
    if character_of(rest) or character_of(one):
        return ""
    return "mirror" if named and named[1] in LEFT_AND_RIGHT else "copy"


def several_of(text):
    """Why the (lowered) text asks for more than one thing ("" when it asks for one), and the prompt for one of them
    ("" when none can be named). See SEVERAL_THINGS."""
    things = known_things()
    head = _head_phrase(text)
    words_of_head = re.findall(r"[a-z0-9'\-]+", head)
    after_head = text[len(head):].lstrip()
    if words_of_head and words_of_head[-1] in GROUP_WORDS and after_head.startswith("of "):
        grouped = COUNT_PHRASE_END.split(after_head[len("of "):], maxsplit=1)[0]
        if not any(_found(grouped, word) for word in ONE_THING_IN_PAIRS):
            return f"'{words_of_head[-1]} of'", _one_of(text, things)
    phrase = COUNT_PHRASE_END.split(text, maxsplit=1)[0]
    for match in re.finditer(r"(?<![a-z0-9\-])([a-z]+|\d+)(?![a-z0-9])(-?)", phrase):
        word, joined = match.group(1), match.group(2)
        counts = word in COUNT_WORDS or (word.isdigit() and int(word) >= 2)
        if not counts or joined:
            continue
        after = re.findall(r"[a-z']+", phrase[match.end():])
        # "a three legged stool": a count before a participle describes; a count before a plural asks for several.
        if after and PARTICIPLE.fullmatch(after[0]):
            continue
        if any(w.endswith("s") and not w.endswith(("ss", "us", "is")) and w not in MEASURES for w in after):
            return f"the count '{word}'", _one_of(text, things)
    last = _last_thing(phrase, things)
    if last and last[2]:
        return f"the plural '{last[0]}'", _one_of(text, things)
    named = [part for part in JOINED.split(phrase) if _last_thing(part, things)]
    if len(named) >= 2:
        first, second = _last_thing(named[0], things)[1], _last_thing(named[1], things)[1]
        return f"'{first}' and '{second}'", _one_of(text, things)
    return "", ""


def qualities_of(text, noun):
    """The qualities (QUALITY_WORDS) the head phrase of the (lowered) text gives the thing, each once and in the order
    said, with the word that said it: [(quality, word)]. Not one denied, joined to the next word, followed by a
    participle, or part of the thing's own word ("a short sword") or kind ("a curved sabre"); one the words also
    contradict ("a round square table") is left out."""
    head = _head_phrase(text)
    found = {}
    for word, quality in QUALITY_WORDS.items():
        for match in re.finditer(rf"(?<![a-z\-]){word}(?![a-z])", head):
            after = head[match.end():]
            following = re.findall(r"[a-z]+", after)
            # A past participle after it describes a part ("a tall backed chair"); a word in -ing does not ("a curved
            # hunting knife", "a round cooking pot").
            if after.startswith("-") or (following and following[0].endswith("ed") and
                                         PARTICIPLE.fullmatch(following[0])):
                continue
            if noun and (word in noun.split() or noun in QUALITY_OF_THE_KIND.get(quality, ())):
                continue
            if noun in QUALITY_NOT_JUDGED.get(quality, ()):
                continue
            if not _said(head, word):
                continue
            found.setdefault(quality, (match.start(), word))
    kept = [(quality, word) for quality, (_, word) in sorted(found.items(), key=lambda item: item[1][0])]
    return [(quality, word) for quality, word in kept
            if not any(_said(head, other) for other in QUALITY_CONTRADICTED_BY[quality])]


def _curved_said(text):
    """Whether the head phrase calls the whole thing curved, as `qualities_of` reads a quality, for a thing whose
    curve is not judged in its picture (QUALITY_NOT_JUDGED)."""
    return any(quality == "curved" for quality, _ in qualities_of(text, ""))


def quality_texts(subject):
    """The picture judge's contrast for each quality the words name: [(quality, wordings of it, wordings of its
    opposite)], paired by place."""
    noun = subject.noun or UNKNOWN_THING
    return [(quality, [asked.format(noun=noun) for asked, _ in QUALITY_JUDGE_TEXTS[quality]],
             [other.format(noun=noun) for _, other in QUALITY_JUDGE_TEXTS[quality]])
            for quality in subject.qualities]


def character_of(text):
    """The person, animal or creature the (lowered) text asks for, or "" when it asks for none: the creature's name
    ending last in the head phrase, not owned ("a king's crown") nor joined to the next word ("a dragon-headed staff"),
    and followed by nothing or by a participle ("a dragon sleeping", "a horse ridden by a knight"), not by another noun
    ("a wolf skull"); and no word that makes it a likeness ("a dragon statue"). When the head phrase names no creature
    and no thing release 1 knows, a creature in a phrase after "on" ("a sheriff on a horse")."""
    phrases = _asking_phrases(text)
    head = phrases[0][1]
    creature = _creature_in(head, CREATURE_WORDS)
    if creature in REMAINS_WORDS and len(phrases) > 1 and phrases[1][0] == "of" and _creature_in(phrases[1][1],
                                                                                                 ANIMAL_WORDS):
        return ""  # "the skeleton of a fish", as "a fish skeleton"
    if creature or _known_or_likeness().search(head):
        return creature
    for cut, phrase in phrases[1:]:
        if cut in CARRIED_ON_WORDS:
            creature = _creature_in(phrase, CREATURE_WORDS)
            if creature:
                return creature
    return ""


@functools.lru_cache(maxsize=1)
def _known_or_likeness():
    """Any word of a thing release 1 knows or of a likeness, as `_found` finds it (one pattern: a word each would
    overflow the regex cache)."""
    alternatives = sorted({*known_things(), *NOT_A_CHARACTER_WORDS}, key=len, reverse=True)
    return re.compile(rf"(?<![a-z])(?:{'|'.join(map(re.escape, alternatives))})s?(?![a-z])")


def _asking_phrases(text):
    """The (lowered) text cut where a character's head phrase ends (`CHARACTER_PHRASE_END`), each phrase with the
    word that cut it before it ("" for the first, "," for a comma); without the phrases that only describe: after
    "for" or "like" ("a horse for a knight"), or after a phrase ending in a likeness word ("a horse and a statue of a
    knight")."""
    phrases, cut, start, previous = [], "", 0, ""
    for match in [*CHARACTER_PHRASE_END.finditer(text), None]:
        phrase = text[start:match.start()] if match else text[start:]
        likeness = re.search(rf"(?<![a-z])(?:{'|'.join(LIKENESS_WORDS)})s?\W*$", previous)
        if not phrases or not (cut in DESCRIBING_WORDS or likeness):
            phrases.append((cut, phrase))
        if match:
            cut, start, previous = match.group(), match.end(), phrase
    return phrases


def _creature_in(phrase, creature_words):
    """The creature of `creature_words` that `phrase` asks for, read as `character_of` reads a head phrase."""
    if any(_found(phrase, word) for word in NOT_A_CHARACTER_WORDS):
        return ""
    last = None
    for word in creature_words:
        for match in _word_pattern(word).finditer(phrase):
            if phrase[match.end():].startswith(("'", "\u2019", "-")):
                continue
            # What is left of an animal is an object: "a fish skeleton".
            if word in REMAINS_WORDS:
                before = re.findall(r"[a-z]+", phrase[:match.start()])
                if before and _is_creature_word(before[-1], ANIMAL_SET):
                    continue
            if _thing_sense(phrase, word, match):
                continue
            if last is None or (match.end(), len(word)) > last[:2]:
                last = (match.end(), len(word), word, match.start())
    if last is None and creature_words in (CREATURE_WORDS, ANIMAL_WORDS):
        last = _animal_by_ending_in(phrase)
    if last is None:
        return ""
    after = re.findall(r"[a-z]+", phrase[last[0]:])
    # A likeness of an animal ("a stone lion", "a rubber duck") and an animal's name saying what a thing is like ("a
    # bee shaped brooch") are objects.
    if is_animal_name(last[2]) and _ANIMAL_LIKENESS.search(phrase[:last[3]]):
        return ""
    if len(after) >= 2 and after[0] in LIKE_PARTICIPLES:
        return ""
    things = {*STANDING, *NOT_STANDING, *(w for table in WEAPON_KINDS.values() for w in table)}
    if not after or after == [after[0]] and after[0] in IRREGULAR_PARTICIPLES:
        return last[2]
    # A participle and then a thing: the creature's name and the participle say what the thing is like ("a wolf
    # headed staff", "a king sized bed", "a giant spiked mace"), and the thing is what is asked for.
    if PARTICIPLE.fullmatch(after[0]) and after[0] not in things and not any(_found(" ".join(after[1:]), thing)
                                                                             for thing in things):
        return last[2]
    return ""


def plan_by_ending(word):
    """The body plan (or the later kinds) of an unknown one-word name by its ending (ANIMAL_NAME_ENDINGS), or ""."""
    if word in ANIMAL_SET or word in ANIMAL_ENDING_EXCEPTIONS or " " in word or word in known_things():
        return ""
    for ending, plan in ANIMAL_NAME_ENDINGS:
        if word.endswith(ending) and len(word) - len(ending) >= LEAST_ENDING_PREFIX:
            return plan
    return ""


def is_animal_name(word):
    """Whether `word` names an animal: a name of the table or the old list, or an unknown name with an animal's
    ending."""
    return word in ANIMAL_SET or bool(plan_by_ending(word))


def _animal_by_ending_in(phrase):
    """The last word of `phrase` that is an animal by its ending (a plural s allowed), as `_creature_in` keeps it
    (its end, length, the singular name, its start), or None."""
    found = None
    for match in re.finditer(r"[a-z]+", phrase):
        word = match.group()
        name = word if plan_by_ending(word) else word[:-1] if word.endswith("s") and plan_by_ending(word[:-1]) else ""
        if name and not phrase[match.end():].startswith(("'", "\u2019", "-")):
            found = (match.end(), len(name), name, match.start())
    return found


def _is_creature_word(word, creature_words):
    """Whether `word` (one word) is one of `creature_words` (a set), a plural s allowed."""
    return word in creature_words or (word.endswith("s") and word[:-1] in creature_words)


def _thing_sense(phrase, word, match):
    """Whether the animal's name found (`match` of `word`) is a thing here (THING_SENSES): "a fishing fly", "a parrot
    perch"."""
    sense = THING_SENSES.get(word)
    if not sense:
        return False
    before = re.findall(r"[a-z]+", phrase[:match.start()])
    after = re.findall(r"[a-z]+", phrase[match.end():])
    if before and before[-1] in sense.get("after", ()):
        return True
    if after and after[0] in sense.get("before", ()):
        return True
    return bool(sense.get("after_a_creature") and before and _is_creature_word(before[-1], CREATURE_SET))


def _masked(phrase, names):
    """`phrase` with each of `names` found in it as whole words written over, so no word in them is read alone ("a
    bearded dragon" holds no dragon, "a jumping spider" no pose)."""
    for name in names:
        phrase = _word_pattern(name).sub(lambda match: "z" * len(match.group()), phrase)
    return phrase


def _unnatural(phrase, animal):
    """The word of `UNNATURAL_WORDS` before `animal` in `phrase` that makes it a fantasy creature ("a zombie dog"),
    not owned nor joined to the next word ("a ghost-white horse"), or ""."""
    for match in re.finditer(rf"(?<![a-z])({'|'.join(UNNATURAL_WORDS)})s?(?![a-z'\u2019-])", phrase):
        if _found(phrase[match.end():], animal):
            return match.group(1)
    return ""


def creature_kind(text, creature):
    """("animal" or "character", the word that decides it) for the creature `character_of` found in the (lowered)
    text. An animal is a character when a person or fantasy creature is named with it, in any phrase of the text that
    asks for something (`_asking_phrases`) and read as the head phrase is: "a horse with a knight", "a knight riding a
    horse", "a horse and rider" ask for a character, the later release, and so do "a zombie dog" and "a skeleton
    horse"; "a giant spider", "a guard dog", "a king's horse", "a horse for a knight" and "a horse and a statue of a
    knight" ask for an animal."""
    if not is_animal_name(creature):
        return "character", creature
    for _, phrase in _asking_phrases(text):
        # An animal's name holding a person's or a fantasy creature's word names neither ("a bearded dragon", "a king
        # cobra", "a vampire bat").
        phrase = _masked(phrase, ANIMAL_NAMES_WITH_A_PERSON)
        person = _unnatural(phrase, creature) or _creature_in(phrase, CHARACTER_WORDS)
        if person:
            return "character", person
    return "animal", creature


# A prompt with nothing left to read is not made (a program in front of the pipeline can refuse it with the same
# words).
EMPTY_PROMPT = "Describe the 3-D object you want made."


def subject_of(prompt):
    """The subject a prompt asks for. An unknown thing is an object that is not assumed to stand or be symmetric."""
    text = cleaned(prompt).lower()
    why = {}
    if not text:
        why["kind"] = "nothing to read: the prompt is empty"
        return Subject(prompt="", kind="object", noun="", why=why, not_yet=EMPTY_PROMPT)
    # What is not made whatever else the prompt says: working weapons, hate symbols, sexual things (content.py).
    from .content import refusal

    refused = refusal(text)
    if refused is not None:
        why["kind"] = f"not made: the words '{refused.word}' ({refused.group})"
        return Subject(prompt=cleaned(prompt), kind="object", noun="", why=why, not_yet=refused.answer)
    # Colours joined by "and" describe one creature ("a black and white cow"): read as one word for finding it.
    creature_text = COLOUR_PAIR.sub(lambda match: f"{match.group(1)}-{match.group(3)}", text)
    creature = character_of(creature_text)
    if creature:
        kind, word = creature_kind(creature_text, creature)
        if kind == "animal" and animals_switched_on():
            return _animal_subject(cleaned(prompt), creature_text, word, why)
        if kind == "animal":
            why["kind"] = f"an animal: the word '{word}'; animals come in a later release"
            return Subject(prompt=cleaned(prompt), kind="animal", noun=word, why=why, not_yet=ANIMALS_LATER)
        with_animal = f", named with the animal '{creature}'" if word != creature else ""
        why["kind"] = f"a character: the word '{word}'{with_animal}; characters come after the animals"
        return Subject(prompt=cleaned(prompt), kind="character", noun=word, why=why, not_yet=CHARACTERS_LATER)
    several, one = several_of(text)
    paired = pair_kind(text, one, prompt) if several else ""
    if paired:
        single = subject_of(one)
        if not single.not_yet and not single.several:
            single.pair = paired
            single.why["pair"] = (f"a pair: made once as '{one}', the second "
                                  + ("its mirror image (a left and a right)" if paired == "mirror" else "an exact copy"))
            return single
    if several:
        creature = character_of(one) if one else ""
        # A plural the creature words do not hold ("two calves"): an animal of the table. Switched on, it is answered
        # as several animals; switched off, as several things, the one named as before the table.
        if creature and creature_kind(one, creature)[0] == "animal":
            if animals_switched_on():
                one_animal = _animal_subject(cleaned(one), one, creature, {})
                if not one_animal.not_yet:
                    why["kind"] = f"more than one animal: {several}; model-maker makes one animal at a time"
                    return Subject(prompt=cleaned(prompt), kind="animal", noun=one_animal.noun,
                                   group=one_animal.group, plan=one_animal.plan, why=why, several=several,
                                   not_yet=SEVERAL_ANIMALS.format(one=_article(one_animal.noun)))
            creature = ""
        if one and (several_of(one)[0] or creature):
            one = ""
        named = _last_thing(one, known_things()) if one else None
        why["kind"] = f"more than one thing: {several}; model-maker makes one object at a time"
        return Subject(prompt=cleaned(prompt), kind="object", noun=named[1] if named else "", why=why, several=several,
                       not_yet=SEVERAL_THINGS.format(one=one) if one else SEVERAL_THINGS_NO_ONE)
    weapon_words = {w: (kind, size) for kind, table in WEAPON_KINDS.items() for w, size in table.items()}
    weapon = _named(text, weapon_words)
    if weapon == "bow" and any(w in text for w in NOT_WEAPON):
        weapon = ""
    things = {**STANDING, **NOT_STANDING}
    thing = _named(text, things)
    if thing == "plate" and any(_found(text, w) for w in NOT_PLATE):
        thing = ""
    # "a chest with a sword carved on it" is a chest; "a sword in a wooden scabbard" is a sword: the head noun wins.
    if weapon and thing:
        head = _head_phrase(text)
        if _found(head, thing) and not _found(head, weapon):
            weapon = ""
    if weapon:
        kind, size = weapon_words[weapon]
        why["kind"] = f"held in the hand: the word '{weapon}' ({kind})"
        qualities = qualities_of(text, weapon)
        if kind == "blade" and (any(quality == "curved" for quality, _ in qualities) or
                                ("curved" in QUALITY_NOT_JUDGED and weapon in QUALITY_NOT_JUDGED["curved"] and
                                 _curved_said(text))):
            # A curved dagger is checked as a sabre is: its curve without a kink, no straight line, no mirror.
            kind = "curved blade"
            why["kind"] = f"held in the hand: the word '{weapon}' (a blade), and 'curved': a curved blade"
        handled = kind in ("hafted", "spear")
        symmetric = ""
        if kind in ("blade", "spear"):
            symmetric = "across"
            why["symmetric"] = f"across the blade: a {kind} is mirror-symmetric across its width"
        elif kind == "hafted" and any(w in text for w in TWO_SIDED_WORDS):
            symmetric = "across"
            why["symmetric"] = "across the haft: the words name a two-sided head"
        elif kind == "bow":
            symmetric = "along"
            why["symmetric"] = "about its grip: a bow's two limbs mirror each other"
        elif kind == "shield" and any(_found(text, w) for w in ("round", "circular", "kite", "heater", "oval")):
            symmetric = "mirror"
            why["symmetric"] = "left to right: the words name a regular shield's outline"
        if kind == "hafted" and weapon in NOT_SYMMETRIC_THINGS and not symmetric:
            why["symmetric"] = f"not asked: a {weapon}'s head is one-sided unless the words say double"
        if any(_said(text, w) for w in NOT_SYMMETRIC_WORDS):
            symmetric = ""
            why["symmetric"] = "not asked: the words say it is broken, bent or in disorder"
        _say_qualities(why, qualities)
        return Subject(prompt=cleaned(prompt), kind="weapon", noun=weapon, weapon_kind=kind, handled=handled,
                       stands=False, symmetric=symmetric, size_m=size, why=why, not_yet=NOT_YET.get(kind, ""),
                       qualities=[quality for quality, _ in qualities])
    stands = thing in STANDING
    size = things.get(thing, UNKNOWN_SIZE_M)
    why["kind"] = f"object: the word '{thing}'" if thing else "object: no word known; nothing is assumed"
    why["stands"] = (f"stands: a {thing} stands on its own base" if stands else
                     f"does not stand: a {thing} leans, hangs or lies loose" if thing else
                     "not asked: no word says it stands")
    symmetric = "mirror" if thing and thing not in NOT_SYMMETRIC_THINGS else ""
    why["symmetric"] = (f"left to right: a {thing} is made to a plan" if symmetric else
                        f"not asked: a {thing} is not mirror-symmetric" if thing else "not asked: no word known")
    if symmetric and any(_said(text, w) for w in NOT_SYMMETRIC_WORDS):
        symmetric = ""
        why["symmetric"] = "not asked: the words say it is broken, open or in disorder"
    handled = thing in HANDLED_TOOLS
    if handled:
        why["handled"] = f"a long handle: a {thing}'s shaft and grip are checked as an axe's or a hammer's haft is"
    state = ""
    if thing in OPENING_PARTS:
        part = OPENING_PARTS[thing]
        opened = next((w for w in OPEN_WORDS if _said(text, w)), "")
        shut = next((w for w in SHUT_WORDS if _said(text, w)), "")
        state = "open" if opened else "closed"
        why["state"] = (f"open: the word '{opened}'" if opened else f"closed: the word '{shut}'" if shut else
                        f"closed: a {thing} is painted with its {part} shut unless the words open it")
    lies = thing in LYING
    if lies:
        upright = next((w for w in UPRIGHT_WORDS if _found(text, w)), "")
        lies = not upright
        why["lies"] = (f"left as made: the words '{upright}'" if upright else
                       f"lies: a {thing} rests on its broad face; laid on the face it most often comes to rest on")
    qualities = qualities_of(text, thing)
    _say_qualities(why, qualities)
    return Subject(prompt=cleaned(prompt), kind="object", noun=thing, handled=handled, stands=stands,
                   symmetric=symmetric, size_m=size, why=why, state=state, lies=lies,
                   qualities=[quality for quality, _ in qualities])


def animals_switched_on():
    """Whether the animal version is switched on: it is, unless the environment variable ANIMALS_SWITCH is set to 0,
    off, no or false. On, animals of the groups made (GROUPS_MADE) are made; off, every animal is answered
    ANIMALS_LATER."""
    return os.environ.get(ANIMALS_SWITCH, "").strip().lower() not in ("0", "off", "no", "false")


# Words that ask for a pose (docs/animals.md: one neutral pose a group; asked poses come later), each found as a whole
# word not denied ("not sleeping"), and phrases that do. A group's own pose word leaves it made (NEUTRAL_POSE_WORDS).
POSE_WORDS = ("sleeping", "asleep", "lying", "laying", "sitting", "seated", "sat", "crouching", "crouched", "curled",
              "coiled", "rearing", "jumping", "leaping", "running", "galloping", "trotting", "walking", "flying",
              "soaring", "gliding", "hovering", "diving", "swimming", "perched", "perching", "pouncing", "prowling",
              "stalking", "howling", "roaring", "barking", "grazing", "eating", "feeding", "drinking", "rolling",
              "stretching", "scratching", "licking", "kneeling", "climbing", "hanging", "hunting", "fighting",
              "charging", "attacking", "striking", "hissing", "yawning", "playing", "dancing", "begging", "bucking",
              "kicking", "preening", "singing", "spread", "outstretched", "raised", "hooded")
POSE_PHRASES = re.compile(r"\bon (?:its|his|her|their) (?:back|side|hind legs|hind feet)\b|\bupside down\b|"
                          r"\bcurled up\b|\blying down\b|\bwings? (?:open|spread|outstretched|raised|up)\b|"
                          r"\bopen wings\b|\bmouth open\b|\bopen mouth")
NEUTRAL_POSE_WORDS = {"fish": ("swimming",), "snake": ("lying",), "lizard": ("lying",)}
# The animals' names that hold a pose word ("a jumping spider", "a praying mantis", "a flying fish").
ANIMAL_NAMES_WITH_A_POSE = tuple(sorted((name for name in ANIMAL_WORDS if any(
    word in POSE_WORDS or PARTICIPLE.fullmatch(word) for word in name.split()) and len(name.split()) > 1),
    key=len, reverse=True))
# A count or a group of animals asks for several (one at a time, as for things).
ANIMAL_GROUP_WORDS = GROUP_WORDS + ("flock", "herd", "pack", "swarm", "school", "family", "litter", "brood")
# Things that are also parts of an animal: "a cow with horns", "a dog with a bone" asks for a thing, but horns are the
# cow's.
ANIMAL_PARTS = ("horn", "bone", "skull", "feather")


def _animal_subject(prompt, text, word, why):
    """The subject for an animal when the animal version is switched on: made when it is of a group made
    (GROUPS_MADE), in its neutral pose and alone; else answered by name: a kind or a group that comes later, an asked
    pose, several animals, an animal with a thing."""
    name = ANIMAL_PLURALS.get(word, word)
    if name in ANIMALS_LATER_BY_NAME:
        kinds = ANIMALS_LATER_BY_NAME[name]
        why["kind"] = f"an animal: the word '{word}'; {kinds[0].lower() + kinds[1:]} come later"
        return Subject(prompt=prompt, kind="animal", noun=name, why=why,
                       not_yet=ANIMAL_KINDS_LATER.format(kinds=kinds))
    animal = ANIMALS.get(name)
    by_ending = plan_by_ending(name) if animal is None else ""
    if by_ending and by_ending not in PLAN_DEFAULT_SIZES_M:
        why["kind"] = f"an animal: the word '{word}', by its ending; {by_ending[0].lower() + by_ending[1:]} come later"
        return Subject(prompt=prompt, kind="animal", noun=name, why=why,
                       not_yet=ANIMAL_KINDS_LATER.format(kinds=by_ending))
    if by_ending:
        group = next(group for group, plans in GROUPS.items() if by_ending in plans)
        animal = {"plan": by_ending, "group": group, "size_m": PLAN_DEFAULT_SIZES_M[by_ending],
                  "pose": ANIMAL_POSES[by_ending]}
        why["by_ending"] = f"'{name}' is not in the table; by its ending {_article(by_ending)}, at the size of its kind"
    if animal is None:
        why["kind"] = f"an animal, not named: the word '{word}'"
        return Subject(prompt=prompt, kind="animal", noun=name, why=why, not_yet=ANIMAL_NOT_NAMED)
    if animal["group"] not in GROUPS_MADE:
        kinds = GROUP_NAMES[animal["group"]]
        why["kind"] = (f"an animal: the word '{name}' ({animal['group']}, body plan {animal['plan']}); "
                       f"{kinds[0].lower() + kinds[1:]} come later")
        return Subject(prompt=prompt, kind="animal", noun=name, group=animal["group"], plan=animal["plan"], why=why,
                       not_yet=ANIMAL_KINDS_LATER.format(kinds=kinds))
    one = _article(name)
    pose = _pose_asked(text, animal["plan"])
    if pose:
        why["kind"] = f"an animal: the word '{name}'; the pose '{pose}' is asked, and poses come later"
        return Subject(prompt=prompt, kind="animal", noun=name, group=animal["group"], plan=animal["plan"], why=why,
                       not_yet=ANIMAL_POSES_LATER.format(one=one))
    several = _several_animals(text, word, name)
    if several:
        why["kind"] = f"more than one animal: {several}; model-maker makes one animal at a time"
        return Subject(prompt=prompt, kind="animal", noun=name, group=animal["group"], plan=animal["plan"], why=why,
                       several=several, not_yet=SEVERAL_ANIMALS.format(one=one))
    thing = _thing_with_animal(text)
    if thing:
        why["kind"] = f"an animal with a thing: '{name}' and '{thing}'; an animal with a thing comes later"
        return Subject(prompt=prompt, kind="animal", noun=name, group=animal["group"], plan=animal["plan"], why=why,
                       not_yet=ANIMAL_WITH_THING.format(one=one))
    why["kind"] = f"an animal: the word '{name}' ({animal['group']}, body plan {animal['plan']})"
    why["size"] = f"{animal['size_m']} m: a {name}'s usual largest size, nose to tail (animal_words.json)"
    why["pose"] = f"its group's neutral pose: {animal['pose']}"
    return Subject(prompt=prompt, kind="animal", noun=name, group=animal["group"], plan=animal["plan"],
                   pose=animal["pose"], size_m=animal["size_m"], why=why)


def _pose_asked(text, plan):
    """The word or phrase in the (lowered) text that asks for a pose other than the body plan's neutral one, or ""."""
    text = _masked(text, ANIMAL_NAMES_WITH_A_POSE)
    for word in POSE_WORDS:
        if word not in NEUTRAL_POSE_WORDS.get(plan, ()) and _said(text, word):
            return word
    phrase = POSE_PHRASES.search(text)
    if phrase and not (phrase.group() == "lying down" and "lying" in NEUTRAL_POSE_WORDS.get(plan, ())):
        return phrase.group()
    return ""


def _several_animals(text, word, name):
    """Why the (lowered) text asks for more than one animal ("" when it asks for one): a plural, a count, a group, or
    a second animal asked for."""
    if word in ANIMAL_PLURALS:
        return f"the plural '{word}'"
    phrases = _asking_phrases(text)
    head = phrases[0][1]
    for form in sorted(plurals_of(name) - {name}, key=len, reverse=True):
        if re.search(rf"(?<![a-z]){re.escape(form)}(?![a-z'\u2019])", head):
            return f"the plural '{form}'"
    words_of_head = re.findall(r"[a-z]+|\d+", head)
    for at, said in enumerate(words_of_head):
        counts = said in COUNT_WORDS or (said.isdigit() and int(said) >= 2) or said in ANIMAL_GROUP_WORDS
        following = words_of_head[at + 1] if at + 1 < len(words_of_head) else ""
        if counts and not PARTICIPLE.fullmatch(following) and not re.search(rf"\b{said}-", head):
            return f"the count '{said}'" if said not in ANIMAL_GROUP_WORDS else f"'{said}'"
    if len(phrases) > 1 and phrases[1][0] == "of" and re.search(
            rf"(?<![a-z])(?:{'|'.join(ANIMAL_GROUP_WORDS)})\W*$", head):
        return f"'{re.findall(r'[a-z]+', head)[-1]}'"
    for _, phrase in phrases[1:]:
        other = _creature_in(_masked(phrase, ANIMAL_NAMES_WITH_A_PERSON), ANIMAL_WORDS)
        if other:
            return f"'{name}' and '{other}'"
    return ""


def _thing_with_animal(text):
    """The known thing the (lowered) text asks for beside the animal ("a dog with a ball", "a cat on a chair"), or
    "": a thing named in a phrase after the head phrase, not a part of an animal (ANIMAL_PARTS)."""
    things = known_things() - set(ANIMAL_PARTS)
    for _, phrase in _asking_phrases(text)[1:]:
        named = _last_thing(phrase, things)
        if named:
            return named[1]
    return ""


def _say_qualities(why, qualities):
    if qualities:
        why["qualities"] = "; ".join(f"{quality}: the word '{word}'; the picture must show it, not "
                                     f"{QUALITY_OPPOSITES[quality]}" for quality, word in qualities)


def state_texts(subject):
    """The picture judge's contrast: (wordings of the state the words ask for, wordings of the other state); both
    empty for a thing with no lid, cover or doors."""
    if not subject.state:
        return [], []
    pairs = [(shut.format(noun=subject.noun), opened.format(noun=subject.noun))
             for shut, opened in STATE_JUDGE_TEXTS[OPENING_PARTS[subject.noun]]]
    shut, opened = [s for s, _ in pairs], [o for _, o in pairs]
    return (shut, opened) if subject.state == "closed" else (opened, shut)


# Words before a name that make it a small copy, not the thing a description shows ("a toy catapult").
COPY_WORDS = ("toy", "model", "miniature")


def names_the_thing(prompt, name):
    """Whether the prompt asks for the thing `name` itself: the name stands in the head phrase, not followed by another
    noun and not after a word that makes it a copy. "a gothic font" asks for a font; "a sign painted in a gothic font",
    "a canvas stretcher frame", "a toy catapult" do not (a description said for them paints the wrong thing)."""
    text = cleaned(prompt).lower()
    head = _head_phrase(text)
    if HEAD_PHRASE_END.search(name):
        # A name with "of", "in", ... in it ("a pair of boots"): it starts in the head phrase, read in the whole text.
        start = re.search(rf"(?<![a-z]){re.escape(name)}(?![a-z])", text)
        if start is None or start.start() > len(head) or not _ends_a_name(text, name):
            return False
        head = text[:start.end()]
    elif not _found(head, name) or not _ends_a_name(head, name):
        return False
    before = re.findall(rf"([a-z-]+)\s+{re.escape(name)}(?![a-z])", head)
    return not any(word in COPY_WORDS for word in before)


# The animal version's view and pose a body plan, in place of the pose and the view (plan-after-030 row A2, wording W3:
# 9 of 10 tuning animals got a usable picture). Used only with the animal switch on. Four-legged: an exact side
# profile, because a head turned even slightly toward the camera is made turned in 3D and breaks the walk; on 8 fresh
# animals it gave a straight, good head in 66 % of tries against 16 % for the earlier words (docs/animals.md "Heads").
ANIMAL_PICTURE_WORDS = {
    "four-legged": ("standing still in a neutral pose in exact side profile, its head in profile too with one eye "
                    "showing, its nose pointing the same way as its chest, its legs straight, the near legs a little "
                    "ahead of the far legs so all four legs are visible and not overlapping, seen from directly beside "
                    "it, the camera level with its back"),
    "bird": ("standing upright on its two legs in a neutral pose, its legs straight and a little apart, its wings "
             "folded, seen from the side and a little in front, the eye a little above its back, both legs and feet "
             "visible"),
    "fish": ("in side profile, its body straight and level, its back fin at the top, its belly fins below, its tail fin "
             "spread, seen from directly beside it at its own height"),
    "snake": ("stretched out on its belly in a gentle wave, not coiled, its head resting low, seen at a slant from above "
              "and in front, halfway between side-on and top-down"),
    "lizard": ("resting still on its four splayed legs, its belly low, its tail straight back, seen at a slant from "
               "above and in front, halfway between side-on and top-down, every leg visible"),
    "insect": ("standing still on its six legs, its body level, its legs spread, seen at a slant from above and in "
               "front, halfway between side-on and top-down, every leg visible and not overlapping"),
    "spider": ("standing still on its eight legs, its body level, its legs spread, seen at a slant from above and in "
               "front, halfway between side-on and top-down, every leg visible and not overlapping"),
}


def picture_prompt(subject, lead=DEFAULT_LEAD):
    """The words the picture model is given: the light first, then the user's words, then the view and style. With the
    animal switch on, an animal of a known body plan is said in its plan's words (ANIMAL_PICTURE_WORDS) instead of its
    pose and the object view."""
    if subject.kind == "animal" and subject.plan in ANIMAL_PICTURE_WORDS and animals_switched_on():
        style = LETTERED_STYLE if lettering_asked(subject.prompt) else STYLE
        return f"{LEADS[lead]} {subject.prompt}, {ANIMAL_PICTURE_WORDS[subject.plan]}, {style}"
    if subject.weapon_kind == "shield":
        view = SHIELD_VIEW
    elif subject.weapon_kind == "bow":
        view = BOW_VIEW
    elif subject.weapon_kind == "hafted":
        view = HAFTED_VIEW
    elif subject.weapon_kind == "curved blade":
        view = CURVED_BLADE_VIEW
    elif subject.is_weapon:
        view = WEAPON_VIEW
    elif subject.handled:
        view = TOOL_VIEW
    else:
        view = OBJECT_VIEW
    state = f", {STATE_PICTURE_WORDS[OPENING_PARTS[subject.noun]][subject.state]}" if subject.state else ""
    head = f", {HEAD_PICTURE_WORDS[HEAD_KINDS[subject.noun]]}" if subject.noun in HEAD_KINDS else ""
    head += "".join(f", {said}" for name, said in THING_PICTURE_WORDS.items() if names_the_thing(subject.prompt, name))
    curve = f", {CURVED_BLADE_WORDS}" if subject.weapon_kind == "curved blade" else ""
    style = LETTERED_STYLE if lettering_asked(subject.prompt) else STYLE
    pose = f", {subject.pose}" if subject.kind == "animal" and subject.pose else ""
    return f"{LEADS[lead]} {subject.prompt}{state}{head}{curve}{pose}, {view}, {style}"


def lettering_asked(prompt):
    """What in the words asks for lettering on the thing, not denied ("a sign with no text"), or "" when nothing does:
    a word of `LETTERING_WORDS` (where `LETTERING_NOT_ASKING` does not rule it out), a word of two or more capitals
    in a prompt that is not all capitals ("a crate marked FRAGILE"), or words in quotes ("a sign 'inn'"). Capitals and
    quotes are read before the prompt is lowered; a prompt as read (`cleaned`) keeps capitals and single quotes, not
    double quotes."""
    text = str(prompt)
    lowered = text.lower()
    for word in LETTERING_WORDS:
        for match in re.finditer(rf"(?<![a-z]){re.escape(word)}s?(?![a-z])", lowered):
            if not _lettering_ruled_out(lowered, word, match) and not _lettering_denied(lowered, match):
                return word
    if any(c.islower() for c in text):
        for match in re.finditer(r"(?<![A-Za-z])[A-Z]{2,}(?![A-Za-z])", text):
            if match.group() not in CAPITALS_NOT_ASKING and not _lettering_denied(lowered, match):
                return match.group()
    for match in QUOTED.finditer(text):
        if not _lettering_denied(lowered, match):
            return match.group(1).strip()
    return ""


def _lettering_ruled_out(lowered, word, match):
    """Whether a lettering word found (`match`) is in a place `LETTERING_NOT_ASKING` rules out, or is denied by
    "-free" or "-less" after it."""
    if re.match(r"-(?:free|less)\b", lowered[match.end():]):
        return True
    for pattern in LETTERING_NOT_ASKING.get(word, ()):
        for found in re.finditer(pattern, lowered):
            if found.start() <= match.start() < found.end() or found.start() < match.end() <= found.end():
                return True
    return False


def _lettering_denied(lowered, match):
    """Whether a denial stands before a lettering word found (`match`): the look-back passes only the words of
    `LETTERING_DENIAL_REACHES`, other lettering words, and a comma after one ("no text, logo or signature")."""
    tokens = re.findall(r"[a-z']+|[,;.:]", lowered[:match.start()].replace("\u2019", "'"))[::-1]
    for at, token in enumerate(tokens):
        after = tokens[at - 1] if at else None
        if token in LETTERING_DENIALS or (token == "free" and after in ("of", "from")):
            return True
        if token in (",", ";", ".", ":"):
            # Only a comma within a list of lettering words lets the look-back on.
            if token != "," or at + 1 == len(tokens) or not _is_lettering_word(tokens[at + 1]):
                return False
        elif not (token in LETTERING_DENIAL_REACHES or token in ("of", "from") or _is_lettering_word(token)):
            return False
    return False


def _is_lettering_word(token):
    return token in LETTERING_WORDS or (token.endswith("s") and token[:-1] in LETTERING_WORDS)


def paint_prompt(subject):
    """The words the view painter is given beside the picture (it sees the shape and the picture too)."""
    return f"{subject.prompt}, high quality, even light"
