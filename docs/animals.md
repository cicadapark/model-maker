# Animals

The animal version of model-maker makes one real four-legged animal from a prompt, in one neutral pose, at its true
size: "a fox", "a zebra", "a tabby cat". It is on from 0.5.0, on Linux with an NVIDIA card (and from 0.5.1 on
Windows 11 too), once `./setup.sh --with-animals` (on Windows `model-maker.exe setup --with-animals`) has fetched its
painter. `MODEL_MAKER_ANIMALS=0` switches it off: then a prompt that asks
for an animal is answered "Animals come in a later release" and nothing is made. The names it was proven on are in
[the proof](#the-proof); other four-legged names are made too, without that promise.

## What the version makes, and what it does not yet

| | In this version | Not yet (answered by name) |
|---|---|---|
| Groups | four-legged animals, painted by the animal painter (its own model and environment: `./setup.sh --with-animals`) and chosen by the question judge: four pictures, the highest "yes" kept if it reaches 0.90, else "The painter does not seem to know this animal well enough; nothing was made." | birds, fish, snakes and lizards, insects and spiders: read in their group and answered by its name ("Birds come later; this version makes four-legged animals."): birds and fish failed their count with the object painter (19 Nov 2026) and wait for their own count with the animal painter; frogs, turtles, bats, whales and dolphins, crabs, snails, worms, octopus and other kinds: "... come later" |
| Pose | one neutral pose for each group, chosen so a skeleton can be fitted to it later (the table below): limbs apart, nothing crossed, wings folded or flat, tail free | a pose the words ask for ("a sleeping cat", "a flying eagle", "a coiled snake"): "poses come later; try 'a cat'" |
| Size | the animal's true size, from a table of names (its body length or its height, the larger); a name not in the table gets its group's size: four-legged 1.0 m, bird 0.3 m, fish 0.4 m, snake 1.0 m, lizard 0.3 m, insect or spider 0.03 m | size words ("a huge dog") beyond what they do for objects |
| The `.glb` | one painted mesh at true size, its lowest point on the ground, its head toward the front; its extras say the group and the body plan found (the number of legs, where the feet touch the ground, the body's long axis), for the walking version | no skeleton, no skinning, no animation in the `.glb`: from 0.6.0 a skeleton is placed beside it as a preview ([the skeleton](#the-skeleton-preview)); the walking version adds them to this same mesh |
| Others | fantasy creatures, riders and people are characters, as now (a later release); "a statue of a horse" and "a toy horse" are objects, as now | several animals; an animal with a thing ("a dog with a ball") |

### Why a second painter, and why the judge chooses

The object painter paints animals badly: on 20 fresh names it made a usable picture of 1, against 7 to 9 for four
other open picture models; no model knew the rarest names. Of those we took ERNIE-Image-Turbo (Apache-2.0). On a
12 GB card with nothing else on it, four animals were made with no out-of-memory, but the card's use reached 11,871
MiB of 12,288, above our 11,776 limit, so 12 GB is not claimed for animals; they are measured to pass on 16 GB. In a
batch with objects and animals, the animals' pictures are painted first, before model-maker itself has used the card,
so a 12 GB card has room for the painter (it needs 11,900 MiB free). On Windows 11 (0.5.1) a dog, a sheep and a pig were made on a 12 GB card and pass every check, with the
same pictures as on Linux. It needs newer libraries than the pipeline's, so it runs as its own process from its own environment, and the
object pipeline is unchanged (an object's pictures, seeds and content credentials are as before; tests say so).

Its pictures are not all right either: the wrong kind of animal (a bee for a wasp, kudu horns on an eland) is kept
as readily as the right one by every later check, because the shape and the paint follow the picture faithfully.
So the question judge chooses at a stricter limit than an object's note: four pictures, the highest "yes" at 0.90 or
more. On 12 fresh four-legged names that kept 8 right, 1 wrong (a cat with two tails: the judge cannot count tails)
and refused 3, one of them wrongly. Rarer species are refused more often, or are wrong.

## Heads

A four-legged animal must be made with its head straight, in line with its body: a head turned even slightly toward
the camera is made turned in 3D, and a turned head breaks walking and every other animation. The picture's words
decide this more than anything after them, so the four-legged words ask for an exact side profile, the head in
profile too, the camera level with the back.

Measured on 22 Nov 2026, two blind judges looking at each made shape from above and head-on, four tries a name. The
judges here and below are AI models, each judging alone and blind to how each shape was made.

| Animals | Exact side view | Earlier words | Show-stance words |
|---|---|---|---|
| 8 tuning animals | 69 % straight and good | | 44 % |
| 8 fresh animals | 66 % | 16 % | 12 % |
| 8 more fresh animals | 44 % | | |

The side view helps most, but some animals keep turning their heads, so a head check after the shape is still
needed; a check by asking a model about a head-on render was tried and was not precise enough (82 % against a bar of
85 %), so it is not used.

## The skeleton (preview)

From 0.6.0 every four-legged animal's report has a skeleton section, and the skeleton is written beside the `.glb` in
`<name>.skeleton.json`. It is a preview: nothing moves yet, and the `.glb` does not carry it.

The skeleton has 19 joints: three along the spine (`spine_1` at the hips is the root, `spine_3` at the shoulders), the
neck, the head, two along the tail, and each leg's thigh, lower leg and foot (`thigh_fl`, `calf_fl`, `foot_fl`: front
left; `br`: back right). They are placed by reading the animal's side outline: where the feet touch the ground, and the
shape of the body, neck and head. A joint the outline does not show (a foot hidden by another, a head held
low) is placed by the body's usual proportions and named in the report and in the file under `not_read`; the tail's
joints and every joint's depth always come from proportions. The skeleton expects the animal's length along x, as
model-maker sets it down.

Which end is the head is measured on the shape (`skeleton_fitter.py`). Beyond the front feet stand the head and the neck,
beyond the hind feet the rump and the tail. At each end we add up **y² dV** over the filled volume beyond the feet, with
**y** the height above the ground (the second moment of the volume about the ground). The end with the larger sum is the
head's: a head stands high, a rump and a hanging tail do not. Up to 0.8.1 the plain volume decided. On 2,717 animals
made earlier it was wrong on 16, eleven of them cats; the sum with the height was wrong on none. The rule was chosen on
half of the first 1,586, and the other half and 1,131 more were kept for the test. On 342 further shapes from older
trials the plain volume was wrong on 26 and the sum with the height on 4 (shapes that do not lie along x, and 13 whose
feet could not be told apart, are left out). All four were beavers: a low animal with a heavy rump can still be taken
the wrong way round. So could one with a thick tail held straight up.

![The whiskers of a cat, a cougar and a fox made from one picture: 0.8.1 took their tail for the head](images/0.8.2/head-and-tail.webp)

An animal made with `--two-pictures` asks its side picture first. With **x** the place of the picture's eye along the
body and **x₁**, **x₂** the middles of the feet at both ends, **u = (x − (x₁ + x₂)/2) / ((x₂ − x₁)/2)** is 0 in the
middle and ±1 at the feet. When |**u**| is above 1, the eye's side is the head's. It was 1.64 to 2.41 on 74 animals. The
job record has it under `shape.head_end`.

The fit says how well the bones sit inside the body, in %, for the whole skeleton and for each bone. The report shows:

- the x-ray: the animal faded, from the side, an end and above, with the bones drawn in red, the joints in blue and the
  feet in green;
- the fit, and the joints the outline did not show;
- the head seen from above: a blue line along the body's middle between the hips and the shoulders, a red line along
  the head's. Two lines far out of line mean the head is turned. model-maker does not straighten it.

From 0.7.1 the head is also checked, with the other checks ("head straight"): the head's surface (ahead of the neck
joint) is mirrored across the body's middle, the upright plane through the hips and the shoulders, and the mirrored
surface must lie within 0.142 of the head's length of the real one on average. Ears and horns come in pairs, so they
mirror; a head turned to one side does not. Two AI judges saw only plain pictures of 29 animals from above, not the
measure; the check agreed with them on 27 and called no straight head turned. An animal whose head is turned fails
this check; make it again from new seeds with `--attempt 1`. With no skeleton (it was refused), the head is not
checked.

![A cow from above and from behind: its head sits a little to one side of the spine, so it fails "head straight" (0.169 against 0.142)](images/0.7.1/cow-head-turned.webp)

![A fox's x-ray from its 0.6.0 report: the skeleton over the faded fox from the side, an end and above](images/0.6.0/fox-skeleton.webp)

![The same fox from above: the blue body line and the red head line run in line, so the head is straight](images/0.6.0/fox-head-above.webp)

When the feet cannot be read at all, no skeleton is placed and the report says why ("its front and hind feet cannot be
told apart"). A step that fails for any other reason is said the same way; the animal, its `.glb` and the rest of its
report are made as before. Then `<name>.skeleton.json` holds only the reason:
`{"refused": "its front and hind feet cannot be told apart"}`.

The file is plain JSON:

```json
{"joints": [{"name": "spine_1", "parent": null, "position": [0.284484, 0.398125, -0.00263]}, ...],
 "not_read": [], "fit_percent": 64.3, "fit_parts": {...}, "note": "Preview: ..."}
```

## Whiskers

A cat, cheetah, cougar, jaguar, fox or dog gets whiskers. The picture shows them (a dog's shows only dots on the
pads), but they are one or two pixels wide,
so the cut-out and the shape model lose them. model-maker's own code adds them after the checks, as a second mesh named
`whiskers` in the `.glb`, in one plain colour: white for the cats, black for the fox and the dog. A small table gives
each kind its count a side (12 for a cat, in 4 rows), and its longest whisker against the head's width. A dog gets 4
short, fine ones a side (8 long ones up to 0.8.0). The nose tip and
the two whisker pads are found on the mesh with the fitted skeleton. Each whisker is a thin tapered tube, rooted a
little under the skin; one that would run into the cheek is turned outward or shortened. The whiskers step does not
touch the body's own mesh and texture. The job record and the sidecar name the part (the kind, the count a side, the
triangles), and the report shows the muzzle from four sides. With `--triangles N` the whiskers count in N: the body
gets N less the kind's most whisker triangles (2,016 for a cat), also when fewer are placed; an N too small to share
(the body would keep under 1,000) leaves them out. `make --no-whiskers` (or `batch --no-whiskers`) leaves them
out; the job keeps that choice, and a batch run again with it changed finishes the job again.

Two limits. Only these six names get whiskers. A breed or kind that model-maker reads as its own name (a persian
cat, a siamese cat, an arctic fox, a bulldog), a kitten, a puppy, a puma, a lion, a tiger, a leopard or a wolf gets
none. An animal whose skeleton cannot be fitted (the report's skeleton section says why) gets none.

## Two pictures (`--two-pictures`)

A side view shows one eye and little of the face, so the painter has to guess the front of the head and the chest.
`model-maker make "a fox" --two-pictures` (or `batch --two-pictures`) also paints the same animal from the front and
uses both pictures. It is off by default, and without it an animal is made from its side picture alone. Set it up once with
`./setup.sh --with-two-pictures` ([setup](setup.md#two-pictures-of-an-animal-optional-off-by-default)).

What happens, after the side picture is chosen as always:

1. The picture editor, FLUX.2 [klein] 4B, paints the animal in the side picture again, seen from the front.
2. The nose and the eyes are found in both pictures, by likeness to four example heads that model-maker made. This uses
   DINOv2, the picture encoder the shape model already has.
3. For a cat, cheetah, cougar, jaguar, fox or dog, the editor also paints each head several times without whiskers.
   Thin lines on and beside the muzzle that fade in those pictures are taken for whiskers. Their places, lengths and
   curves are kept, and each line is filled with the fur beside it. Then the same places are looked at again for what
   is left. On a dog, a line shorter than half of the longest one is left out (the longest three stay), and the
   whiskers are grown finer and lie further back than the other kinds'.
4. The shape is made from the clean side picture. Stumps on the snout are taken off and an eye flap is laid flat.
   An animal without whiskers in our table gets its nostrils closed in the shape; the front picture's paint shows them.
   A pig, a boar and the like keep their snout as it is.
5. The body is painted as always. Then the chest is painted from the front picture, and the head twice, close up. The
   views are joined so that each place of the head takes its paint from one view. Which view keeps the eyes is
   measured on each animal ([which view keeps the eyes](#which-view-keeps-the-eyes)). When it is the side view, the
   clean eye of the side picture is laid on, on each side of the head. A coat of black and white patches, such as a
   cow's, keeps its own paint. Black drops beside the eye are filled on a plain coat. Where the painted head does not
   show that eye clearly, the paint stays as it is.
6. The whiskers kept in step 3 are grown on the finished mesh, as the part `whiskers` of the `.glb`. If too few were
   found on a side, the table above gives their number and places. `--triangles` and `--no-whiskers` work as always.

### Which view keeps the eyes

The front view and the side view each paint an eye, a little apart. Kept both, the animal has four. No list of animals
decides which one stays; it is measured in four steps (`eye_match.py`):

1. **Find.** The eye of each picture is looked for in the view painted from it, by normalised correlation. Both places
   are points on the skin.
2. **Be sure.** Two places are the same eye when they are less than 0.2 head widths apart. On 52 animals 47 had at least
   one such eye, at most 0.18 apart; a boar measured later had 0.195. On a cat the two views had painted the same eye
   0.24 apart. Wrong finds lay farther away: 0.31 on a rabbit, 0.34 and more where a horse's ear or mane was taken for
   an eye.
3. **Choose.** A view that looks along the direction **d** sees skin with the normal **n** at the share **n · d** of its
   size. The front view keeps both eyes when **n · front − n · side**, averaged over the sure eyes, is above 0; if not,
   the side view does. At 0 both see them equally well.
4. **Move.** When the front view keeps them, the side view's paint round the eye is moved by the step **s** between the
   two places: the colour at a point **q** is taken from **q** − g **s**, with g = exp(−|**q** − eye|² / 2w²). This is a
   landmark warp (F. L. Bookstein, "Principal warps", IEEE PAMI 11, 1989). With w at least 1.8 |**s**| nothing folds.
   If an eye is found on one side only, its mirrored place stands for the other, and the side view's eye there is
   painted over. So is a side view's eye that lies more than 0.2 from the front view's one, beside a sure eye on the
   other side.

When no eye is sure, the front view keeps them only if its two places are a pair: each lies within 0.13 head widths of
the other's mirrored place about the plane through the nose. This decided five of the 52: three cats were 0.01 to 0.04
apart, a horse and a rabbit 0.22 and 0.25. No pair means the side view keeps them. If it does not show an eye there
either, the painted one stays as it is, and it can come out smeared. The job record has the numbers under
`paint.joined`.

![Three animals from the same pictures by both versions, chosen because they show the change most clearly: a wolf that lost the black smears at its eyes and got dark pieces under them, a lion whose nose got no paint, a cat with four eyes because its tail was taken for its head](images/0.8.2/eyes.webp)

The step's pictures are in the job's folder, under `two-pictures/`; the side picture as it was painted stays in
`pictures/`. An animal made with `--two-pictures` has its own job folder, so one made without it is not replaced.

If the picture editor cannot run (it is not set up, one of its files is damaged, the card is too full), the animal is
not made and the run says what to do. The same command then tries again. Any other failure costs only the front
picture: when no head is found in the pictures, for example, the animal is made from its side picture alone, and when a
later step cannot find the head on the shape, that step is left out. The run and the job record say why, and the rest of
a batch goes on. Objects, and animals without four legs, are made as always and keep the job folder they have without
the option.

**Time.** The editor needs about 16 s a picture on the 16 GB card: one picture for a cow, 9 for a cat
and 11 for a fox or a dog. Finding and removing the whiskers takes about 4 minutes on the processor. The
chest and the head are three more paintings on the card.

**What still goes wrong.**

- Lumps at the mouth, on 3 of the 7 animals we looked at for them.
- A fox can keep a few painted whiskers beside the grown ones.
- A patch of another colour can show where two views meet.
- On an animal without whiskers a soft edge or a change of colour can show round the eye, where the picture's eye meets
  the paint. Small grey flakes above the eye can stay. A black and white cow's stripes can have ragged or doubled edges.
- Ears can look ragged inside; one of two zebras came out with torn ears.
- The steps were tried on cats, big cats, foxes, dogs, cows, goats, sheep, pigs and zebras. Other four-legged names
  run too, without that promise.

**Measured** on 27 Dec 2026, on eight animals never seen before, made once each at their first seed: three cats, a
cheetah, a jaguar, a dog, a cow and a goat. Each was also made the usual way.

| | Two pictures | The usual way |
|---|---|---|
| The better model, to a blind AI judge | 6 of 8 | 2 of 8 (the dog and the cheetah) |
| With a serious fault | 3 of 8, each a second eye on one side | 5 of 8 |

Seven of the eight were made in the run. The goat stopped on a leftover cache file in our own test container; it was
made when run again, and it is counted above. On all 6 animals with whiskers they sit on the skin, with at most 0.005
head widths between a root and the skin. The dog also had three long ones a side that its picture does not show. The
bar, set before the run, was all 8 made, whiskers right on all 6, and at least 7 of 8 on every other point. Only the
whiskers and the tool's own checks met it.

Four things changed after that test: the side view's second eye is painted over, a fox's upper whiskers are found, the
tips of a dog's neck ruff no longer count as whiskers, and the top of the muzzle takes its paint from closer up. All
four were tried on animals we had already seen, not measured on new ones.
A fifth change came after 0.8.0: one dog got 8 thick whiskers a side, five of them from short lines. On the five
dogs we looked at it now gets 3 to 5 fine ones; 3 of the 19 lines used still have no clear whisker in the picture.
A pig also keeps its snout since then. Which view keeps the eyes is no longer decided by the whiskers' table
([which view keeps the eyes](#which-view-keeps-the-eyes)).

The clean eyes were measured on 28 Dec 2026, on 14 animals never seen before: four pigs, three cows, two goats, two
sheep, two horses and a donkey. Each was finished twice from the same paint, with and without this step, and an AI
judge that did not know which was which compared the eyes, in two rounds. The step gave the better eyes on all 11
animals that are not cows. Of the three black and white cows one was better with it, one was equal and one was worse,
and two of them had a disturbing patch edge. So such a coat now keeps its paint. No eye was lost, doubled or
misplaced. One pig also had a disturbing edge. We made the edge softer after that, and it looks better to us, but that
last change has not been measured on new animals. The step now runs on every animal whose
side view keeps the eyes.

Which view keeps the eyes was measured on 29 Dec 2026, on 12 animals never seen before: two each of wolf, tiger, lion
and bear, a dog, a cat, a horse and a rabbit. Each was finished twice from the same paint, the 0.8.1 way and by the
measure. An AI judge that did not know which was which compared 11 of them. The AI that wrote the code then looked at
all 12 enlarged, and the worse opinion counts. All 12 have one eye on each side. Against 0.8.1 six are better, five
equal and one worse (a wolf, by a small margin). The bar, set before the run, also wanted clean eyes on 10 of 12. Only 8
are clean, so that part was missed: the rest have dark pieces, a patch of another colour or a cloudy eye.

The head's end came after that test. On 3 of 74 animals made with two pictures, a cat and two rabbits, the tail had been
taken for the head; one of them is the rabbit among the 12. Made again, all three have one eye on each side. The cat is
clearly better. The rabbits' cheeks are less even than in 0.8.1, with a pale patch. Two new cats and two new rabbits
were made on 30 Dec: the head was found on all four, and none has a second eye. Two rules came after these tests: the
mirrored place for an eye found on one side only, and painting over a side view's eye that lies too far away. No animal
above needed them. A lion and a dog from a dropped lighting trial did: joined again with these rules, each has one eye a side.

## The capability set

These 20 prompts are how the version is judged. **They were fixed before any work on the animal version began**:
the set was written down and committed first, and every change made for animals came after it. None of them is
among the 20 prompts of the first look at animals, which are the set the work is tuned on.

The set is development data: it is made at most three times (once on the code as it was before the work, once in
the middle, once at the end), and every result is counted.

| Group | Prompts | Neutral pose | "Works" also needs |
|---|---|---|---|
| Four-legged | a tabby cat; a labrador dog; a black and white cow; a red deer stag | standing square, head forward | 4 whole legs, each reaching the ground, the body clear of it; one head, one tail, 2 ears; the stag 2 antlers |
| Birds | a hen; a pigeon; a budgerigar; a grey heron | standing, wings folded | 2 legs with their feet on the ground, the body clear of it; 2 wings as shapes on the body, one beak, a tail |
| Fish | a salmon; a clownfish; a perch; a blue shark | upright as it swims, straight | upright (back fin up), no ground under it, no legs; the tail fin, the back fin and the paired side fins there, thin but not paper; a mouth and 2 eyes |
| Snakes and lizards | a corn snake; an adder; a bearded dragon; a green iguana | a snake on its belly in an open S, head low; a lizard with its belly low, 4 feet down, tail on the ground | a snake: one unbroken body, no legs, no coil, no hood; a lizard: 4 legs with their feet on the ground, the right way up |
| Insects and spiders | a ladybird; a grasshopper; a tarantula; a dragonfly | on its legs, the right way up; wing cases shut; clear wings out flat | 6 legs (a spider 8), each joined to the body and reaching the ground; 2 antennae for an insect; a dragonfly 4 wings |

Some prompts are in the set because they are hard: "a bearded dragon" must be read as a lizard, not as a fantasy
creature; "a dragonfly" as an insect; the heron's and the stag's thin parts, and the tarantula's 8 legs.

### The rules every animal must meet

Each animal is judged on pictures of it from 8 sides, from above and from below, and turned round in the studio at
true size ("turned" here: turned round to be seen from every side; nothing is animated). All of these must hold:

- it is that animal, to both judges;
- it is the right way up, resting as its pose says;
- the counts in the table are right, counted from every side and from below;
- no part floats, and no part that should reach the body or the ground ends in the air;
- no second head, no extra limbs, no limbs fused together (two legs fused into one slab is a miss);
- its left and right sides are alike;
- no slab, shadow or piece of ground is part of it;
- the paint follows the body: the eyes where the eyes are, both sides painted, the belly painted;
- its size is within a factor of 1.5 of the size in the table.

### How each prompt is counted

- **Works**: it was made, and every rule above holds.
- **Passes while wrong**: it was made, and any rule above does not hold.
- **Refused**: model-maker would not make it. That is not working, but it is not wrong either.

### The bar

On each card (the 16 GB card and the 12 GB card): **at least 10 of the 20 work, at most 2 pass while wrong**, and
nothing that worked for objects before breaks: the regression set whole, the same 10 fixed prompts as the last
objects version, every object whose name holds an animal's name ("a dog bowl", "a bird cage", "a statue of a horse")
still made as an object.

If the final count is under the bar on either card, the version is not released, and the set is not made again.

This bar was the first plan. The release was judged instead by the list rule below, fixed on 27 Nov 2026 before
any proof picture was made: a list of names, each made three times and judged blind, then the listed names made once
more on a seed never run, on the 16 GB card.

## The proof

![Twelve four-legged animals model-maker made in the proof run, one side view each: a bear, a bison, a cat, a cheetah, a cougar, a cow, a dog, a fox, a goat, a pig, a sheep and a zebra](images/0.5.0/animals.webp)

![The fox from the proof run, turned round in eight steps](images/0.5.0/fox-turntable.webp)

**The list.** 21 names were made three times each (three draws) and judged by two blind judges, with 24 known-bad
makes mixed in (all 24 judged broken). A name is listed when it worked on at least 2 of its 3 makes. 16 names are
listed: 13 species, three of them also asked by another word (kitty, puppy, hog). The pug worked 3 of 3 and is not
listed: breeds are not promised.

**The proof run.** The 16 listed names, made once on a seed never run, judged by two fresh blind AI judges with the
known-bad makes mixed in again. The bar, set before the run: works on at least 12 of the 16, and at most 2 made but
not working. Result: **works on 15 of 16, none made but not working**; the jaguar was refused by the lettering check
(nothing made); all 24 known-bad makes judged broken.

| Name | The draws: works (of 3) | The proof run |
|---|---|---|
| a bear | 3 | works |
| a bison | 3 | works |
| a cat (also "a kitty": 2 of 3) | 3 | works (kitty: works) |
| a cheetah | 2 | works |
| a cougar | 3 | works |
| a cow | 3 | works |
| a dog (also "a puppy": 2 of 3) | 3 | works (puppy: works) |
| a fox | 3 | works |
| a goat | 3 | works |
| a jaguar | 3 | refused (lettering check) |
| a pig (also "a hog": 3 of 3) | 3 | works (hog: works) |
| a sheep | 3 | works |
| a zebra | 3 | works |

Not listed: a bunny 0 of 3, a leopard 0 of 3, a rabbit 0 of 3, a wolf 1 of 3 (made, but wrong or refused); a pug 3 of
3 (a breed). **Heads** are not promised: in the draws both judges saw a straight head on 34 of 48 working makes of the
17 names that passed (the 16 and the pug; the cow on 0 of 3), and they agreed on heads only moderately (kappa 0.53).

On a 12 GB card the same 17 names (the 16 and the pug), commit and seed were all made, with the card's use at most
11,911 MiB of 12,288; they were not judged, so 12 GB is not claimed.
