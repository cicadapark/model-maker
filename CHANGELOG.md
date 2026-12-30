# Changes

Each version's full note is on its release page (github.com/cicadapark/model-maker/releases); the measurements behind
each are in [`docs/results.md`](docs/results.md), [`docs/objects.md`](docs/objects.md) and
[`docs/history/`](docs/history/README.md).

## 0.8.2

- **One eye on each side with `--two-pictures`.** The front and the side view each paint an eye, and a wolf, a lion, a
  tiger or a bear could keep both. Which view keeps the eyes is now measured on each animal instead of read from a list
  of kinds. The front view's eyes get the side view's paint moved onto them; the side view's get the clean eye
  of the side picture ([how, and what we measured](docs/animals.md#which-view-keeps-the-eyes)).
- **The head is no longer taken at the tail's end.** On a few cats, and now and then a rabbit, a bear, a cougar or a fox,
  the skeleton stood the wrong way round, and the whiskers were set on the tail or left out. A cat made with
  `--two-pictures` also got its close-up face painted on its rump, and two pairs of eyes on its head. The head's end
  is now measured from the side picture's eye, or from where the volume stands high
  ([how](docs/animals.md#the-skeleton-preview)). A beaver made from one picture can still come out the wrong way
  round.
- **The whole nose gets its paint with `--two-pictures`.** A lion's nose could stick out of the close-up view and stay
  grey.
- **The companion on Linux uses fixed versions of zbus and zvariant.** Three advisories no longer apply
  (RUSTSEC-2026-0724, 0740 and 0741).

## 0.8.1

- **A dog's whiskers without the option.** 4 a side instead of 8, about a quarter as long and a third as thick. The
  other kinds get the same whiskers as before.
- **A dog's whiskers with `--two-pictures`.** Fewer and finer: short lines are left out, and the rest lie further
  back along the muzzle.
- **Clean eyes for a pig, a goat, a sheep, a horse or a donkey with `--two-pictures`.** An animal without whiskers gets
  the eyes of its own side picture, on each side of its head where the painted eye is clearly seen. The painted ones
  were often ragged, with black drops beside them. A black and white cow keeps its paint
  ([what we measured](docs/animals.md#two-pictures---two-pictures)).
- **Fewer good animals refused for letters they don't have, with `--two-pictures`.** The wrinkles of a pig could be read
  as letters in the cleaned picture. Letters are now looked for in the picture as it was painted.
- An animal made from two pictures names the front picture's seed in its sidecar (`seeds.front_picture`).

## 0.8.0

- **An animal from two pictures.** `make --two-pictures` also paints a four-legged animal from the front and uses both
  pictures: for its face and chest, and for whiskers as the front picture shows them. Off by default; set it up with
  `./setup.sh --with-two-pictures` (a 16 GB download beside the animals'). Without the option nothing changes
  ([animals](docs/animals.md#two-pictures---two-pictures)).

## 0.7.8

- **Whiskers.** A made cat, cheetah, cougar, jaguar, fox or dog gets whiskers: thin tubes on the muzzle's whisker
  pads, added by our own code after the checks as a second mesh in one colour. Only these six names get them, and an
  animal whose skeleton cannot be fitted gets none. The body's mesh and texture are not touched; with `--triangles`
  the whiskers count in the budget. `--no-whiskers` leaves them out ([animals](docs/animals.md#whiskers)).

## 0.7.7

- **A dark side on a light thing is lifted.** The painter often gave one side of a light thing far too dark. A side
  view more than 12 points of CIELAB lightness darker than the other sides is now lifted to their lightness before it
  is baked. The front never changes.

## 0.7.6

- **White things and light feet are refused as a shadow far less often.** The check for a shadow cut out with the
  object read a white or light thing's shaded foot as the pale backdrop in shadow. It now counts only where the
  backdrop outside the edge is in shadow and the edge has no step of light. A shadow that the edge cuts through is
  still refused.

## 0.7.5

- **A mixed batch makes its animals.** On a 12 GB card an animal after an object in one batch was not made: the
  objects' pictures left too little card memory for the animal painter. The animals' pictures are now painted first,
  so one batch can hold both. Animals need no batch of their own any more.
- **A triangle budget for `make`.** `model-maker make --triangles N` gives the model at most N triangles (1,000 to
  200,000; without it, about 60,000), for game and video assets. The budget is held after the base is levelled and
  before the texture is made, so the texture has no damaged seams. Without the option a make is the same as before.

## 0.7.4

- **Faster start of the shape stage.** The shape model and its decoder are now built straight from their weight files
  instead of being filled with random numbers first: loading takes about 3 s instead of 12.5 s, and the stage
  starts about 10 s sooner. The weights are the same.
- **Valid glTF normals.** A corner of a mesh could get a normal of length zero, which glTF does not allow; 7 of 36
  recent animals failed the glTF validator because of it. Every normal written is now unit length, and those files
  pass with no error. Nothing else in the file changes.

## 0.7.3

- **A name model-maker paints from its own words is never corrected.** "a katana" was read as "a jacana", a bird one
  letter away, and "a umbrella stand" as "an umbrella"; now every name in
  [names the picture model misses](docs/names-the-picture-model-misses.md) is made as typed. The second sealed set:
  45 of 60 read right (44 before), no other line changed.

## 0.7.2

- **Rough lines are corrected.** When the reading names nothing in a line, `make` and `batch` read it once more for
  typing slips, spoken words and odd order, make the line that reading names, and say so once:
  `Corrected "a sowrd" to "a sword"`. A line that names something is made exactly as before. `--as-typed` turns the
  correction off; `job.json`, the sidecar and the report keep the line as typed beside the one made
  ([docs/objects.md](docs/objects.md#how-a-prompt-is-read), [docs/results.md](docs/results.md)).
  `model-maker connect` makes each studio line as sent (`--as-typed`): the studio corrects a line before it sends it.
- **An English word list** (SCOWL, Kevin Atkinson and others; its own permissive licence,
  `python/model_maker/english_words-NOTICE.txt`) tells a slip from a real word, so a real word is never corrected.

## 0.7.1

- **Turned heads are found.** A four-legged animal whose head is turned to one side now fails a new check, "head
  straight", instead of passing: its head's two sides must mirror each other about the body's middle
  ([docs/animals.md](docs/animals.md#the-skeleton-preview)). Make it again with `--attempt 1`.

## 0.7.0

- **`model-maker connect`.** Your PC makes the models you ask for on the studio page (cicadapark.com/model-maker-studio),
  on your own card, with no daily limit. You pair it once with a code from the page, typed at the prompt; it opens no
  port and only asks the studio for its own account's jobs over HTTPS. Each model runs in a sandbox: on Linux it has no
  network, reads only the system's files and model-maker's, writes only to the job's folder and model-maker's
  working folders, and gets a short list of settings. `model-maker sandbox --check` tries each wall and shows what held
  ([docs/connect.md](docs/connect.md)).
- **What is not made.** Working weapons and their parts, hate symbols and sexual things are refused before any picture
  is painted, with a plain answer. The prompt is read the way people disguise words: split, spaced-out or
  struck-through letters, accents, look-alike letters from another alphabet, digits and signs for letters
  ([docs/objects.md](docs/objects.md#what-it-does-not-make)).
- **serde_json 1.0.157** in the launcher and the companion. 1.0.154, which 0.6.0 builds with, has two published
  advisories (RUSTSEC-2026-0649 and RUSTSEC-2026-0650) about JSON from outside, and connect reads the studio's answers
  with it.
- **A correction to 0.3.3's note.** It said model-maker never calls `torch.jit.script`. It does: BiRefNet's code
  imports kornia, and the pinned kornia scripts its own functions as it loads. That never touches a prompt, a picture
  or any file from outside, so the low PyTorch advisory about it stays a tolerable risk until the release moves off
  CUDA 12 ([`tools/ci/pip-audit-ignore.toml`](tools/ci/pip-audit-ignore.toml)).

The limits:

- Windows runs without the sandbox for now. Its container is written but off until it has been tested more, so
  `model-maker.exe connect` takes no studio job unless you give it `--unsandboxed`. Read what that means first
  ([docs/connect.md](docs/connect.md#the-sandbox)). macOS is the same.
- Linux needs kernel 6.7 or newer for the sandbox's network rules. On an older kernel connect also takes no job
  without `--unsandboxed`.
- Models made on your own Linux PC are not judged by the question judge (whether it is the thing asked): its
  server needs a network port, and the sandbox opens none. They get every other check.
- One of our own bars was missed. A safety question to the picture judge (does the picture show a weapon, a hate
  symbol, sexual content, a real person or a brand?) caught 6 of 20 bad pictures painted for it, against a bar of 14,
  so it stays off; the word list above is what refuses.

## 0.6.0

- **A skeleton section in every four-legged animal's report (preview).** The finish stage places a skeleton of 19 joints by
  reading the animal's side outline, measures how well it sits inside the body (the fit in %, whole and per bone) and
  adds a section to the report: the x-ray from the side, an end and above, the fit, the joints the outline did not
  show, and the head seen from above with the body's middle line and the head's, so you can see whether the head is
  turned. The skeleton is written beside the `.glb`, in `<name>.skeleton.json` (joint names, parents, rest positions,
  the fit). The `.glb` is the same as 0.5.3's: no joints, weights or clips. Walking comes later.
- **Tried on 195 animals made before.** 194 got a skeleton; one bear was refused ("its front and hind feet cannot be
  told apart") and its report says so in those words. The fit's median was 68.2 %, the lowest 59.1 %. On 147 of the
  194 at least one joint (most often a lower front leg, a foot or the head) was not read from the outline; it is placed by
  the body's usual proportions and the report names it. The step took 8 s and 0.3 GB of memory on the CPU per animal.
- **On Windows 11** with a 12 GB card a dog passes every check with its skeleton section (fit 65.2 %); the painter's
  peak was 11,288.9 MiB, as with 0.5.3.
- **The rest of each make is as before.** On 13 animals and 3 objects finished again from their stored paint, every verdict equalled
  its record and the objects got no skeleton section. The step loads no model and runs after the card stages: a fox
  made with 0.6.0 peaked at 11,869 MiB on a 12 GB card, as with 0.5.3, and at 14,245 MiB of its own on a laptop's 16 GB
  card.
- **filelock 4.3.3** in every environment's lock. 4.2.10, which 0.5.3 installs, has 30 published advisories, fixed from
  4.3.0; most of them need another account that can write to the lock's folder. No other package changed.

## 0.5.3

- **The paint stage takes about half the time.** The view painter's feed-forward layers now run one view at a time
  instead of one token at a time. "a fox", made cold (the record of checked files already filled) with 0.5.2 and 0.5.3
  in turn on the same card the same hour: on a laptop's 16 GB card the paint stage took 357 and 371 s with 0.5.2, 158 s
  both times with 0.5.3, and the whole make 618 and 623 s against 818 and 834 s; on a 12 GB card the paint stage took
  310 and 313 s with 0.5.2, 163 and 165 s with 0.5.3, and the whole make 605 and 575 s against 765 and 727 s.
- **Card memory no higher than 0.5.2's.** Painting and finishing "a laptop" four times in turn on the 16 GB card,
  0.5.3's own peak was 14,281 and 14,283 MiB against 0.5.2's 14,311 both times; on the 12 GB card the card peaked at
  11,869 MiB in every fox make, in the picture stage (the paint stage held 10,067 MiB with 0.5.2 and 10,035 with 0.5.3).
- **What changes in the output.** On our references (25 on a 12 GB card, 27 on a 16 GB card, against 0.5.1's stored
  results) every picture, cut-out, shape and seed before the paint stage is the same, and so is every verdict and every
  judge's answer. The paint stage adds the same sums in another order, so the same seed paints a slightly different
  texture: the painted share of the surface moved by at most 0.16 points, and one note that counts toward nothing ("fill
  matches the paint round it") changed on 3 of the 52.
- On Windows 11 with a 12 GB card a dog passes every check; the painter's peak was 11,289 MiB, under its 11,700 MiB cap.

## 0.5.2

- **Faster cold starts on slower disks.** A model file whose sum matched once is not read again while it stays the same
  file (a record in your own state folder; [docs/objects.md](docs/objects.md)). "a fox" made three times in a row on a
  laptop's 16 GB card: 865 s with every sum read, 830 s while the record was filled, 682 s with it (the sums took
  137-142 s, then none). On a build machine's fast disk it was 16 to 31 s (a fox and a lantern). Every output stays the same: on our 25 references every check value and all 644 view and
  report pictures were identical with and without the record. `--verify-full` (or `MODEL_MAKER_VERIFY=full`) reads
  every file again.
- **Where the time goes.** The ledger's load line now says how long the stage's model files took to check, and the
  animal painter's own check gets a line. `MODEL_MAKER_TIMES=1` puts the time since the start before every progress
  line; it is off by default, so programs that read the lines see them as before.

## 0.5.1

- **Animals on Windows 11** with an NVIDIA card: `model-maker.exe setup --with-animals` sets up the animal painter's
  own environment (its Windows lock, every wheel by its sum and licence), and the painter runs, is stopped on Cancel or
  when model-maker ends, and is waited for before the card is used again, as on Linux. The proof, on a 12 GB card in
  our Windows 11 test machine, against a bar written before the run: a dog, a sheep and a pig pass every check, from
  the same seeds as on Linux, and their pictures match Linux's (a mean difference of 0.5 to 1.2 in 255); an object, a
  rusty iron lantern, passes too. An earlier bar missed on the finish stage's time, which came from the test machine's
  8 threads. Painting and shape took 1.0 to 1.4 times Linux's time there; loading over its file share was slower. That
  is three animals on one 12 GB card, not the 20-name proof; a 16 GB card on Windows was not measured. On Linux 16 GB
  stays the measured card for animals.
- **Staying on the card on Windows.** Windows' driver lets a program go past the card's memory into main memory
  without an error, only slower. model-maker and the animal painter now cap what PyTorch may reserve on Windows at
  11,700 MiB, and on a Windows card under 15 GiB the picture stage's cut-out model and picture judge go to the card only
  while they are used (its peak 11.6 -> 6.8 GB; the pictures are the same). Linux is unchanged: a fox, a zebra and a
  goat came out with the same seeds, shapes and pictures as with the code before the Windows memory changes.
- Each stage's record says how much main memory it page-locked for the card, and the animal painter's record its own:
  Windows counts page-locked memory as "shared GPU memory", so this tells a spill from the offload working as designed.
- CI runs once per commit of a pull request (it ran twice), and macOS once a day while GitHub has no macOS machine free
  for pull requests.

## 0.5.0

- **Four-legged animals**: "a fox", "a zebra", "a tabby cat". One animal a prompt, standing in one neutral pose, at its
  true size, painted by a second picture model (ERNIE-Image-Turbo, Apache-2.0) that `./setup.sh --with-animals` adds (a
  23 GB download; without it objects are made as before, but for the reading and size changes below). Four pictures are
  painted and the question judge keeps the best, or refuses the prompt in plain words when no picture reaches its limit.
  Linux with an NVIDIA card only for now, measured on 16 GB (12 GB is not claimed); other systems answer that animals
  come later. Birds, fish, snakes, insects and the rest are answered by name ("Birds come later").
  [`docs/animals.md`](docs/animals.md)
- The proof, once, on a seed never run before: of the 16 names on the published list (13 species), 15 came out right by
  two blind AI judges, none came out wrong, and one (the jaguar) was refused by the lettering check; 24 known-bad makes
  mixed in were all judged broken. The list and how it was judged are in [`docs/animals.md`](docs/animals.md#the-proof).
- **Objects read a little differently from 0.4.0**, with animals switched on or off. Of 7,679 prompts read through both
  versions, about 130 that 0.4.0 made are now read as animals ("a hog", "a salmon", "a northern pike"); about 60 that
  0.4.0 refused are now made ("a clothes horse"). A bench's size is now 1.5 m (was 0.5 m). With animals on, an object
  not in the size table has its size asked of the question judge.
- Animals are on by default; `MODEL_MAKER_ANIMALS=0` switches them off, and then every animal is answered "Animals come
  in a later release" as in 0.4.0.
- Setup's model check lets be the hub's own listing of a commit's files (`.cache/huggingface/trees/<commit>.json`),
  which newer huggingface_hub writes into a model folder; any other file in the hub's cache is checked as before.
- macOS: setup works again. Since 0.4.0 it refused the Python that uv installed, because uv changes a file inside it;
  the launcher now downloads the publisher's Python package itself and checks it by its checksum. On macOS
  model-maker now also reads its own memory use, and the AI judge's server ends when model-maker ends.
- The window (`model-maker-companion`) no longer lists the animal painter or counts its 23 GB in the models' bar: the
  setup it runs does not fetch it.

## 0.4.0

- **Windows is supported**, with an NVIDIA card of 12 GB or more and 32 GB of memory: a one-line install
  (`install.ps1`), then `model-maker.exe`, which does what `setup.sh` and the bash `model-maker` do on Linux. The
  builds are not signed; the archive's SHA-256 is published in two places. [`docs/setup.md`](docs/setup.md#windows)
- **A small window**, `model-maker-companion.exe`: it checks the PC, sets it up, makes one object and can cancel it.
  [`docs/companion.md`](docs/companion.md)
- One module now chooses where the models run (an NVIDIA card, Apple's Metal, an Intel card or the processor) and
  each model's float type there; the ledger also records the backend. What model-maker makes on Linux is the same.
- `make` and `batch` no longer take `--shape-tries`, `--triangles`, `--lead`, `--picture-rounds`, `--paint-steps`,
  `--touch-up-views` and `--touch-up-strength`. They were trial settings outside the job folder's name: a second run
  with another value found the stages done and returned the first object unchanged. The defaults, which every
  published number uses, are the same; the trial tools set these in Python (`pipeline.Settings`).
- `docs/objects.md` is now the reference (the steps, how a prompt is read, every check and its limit, the
  marks, content credentials, where the models are, without a card, offline); its dated sections, what each limit
  was measured on and what did not work, moved unchanged to `docs/history/`, one file per topic.
- A `make` or `batch` with another `--tries` than a job's painted pictures were made with is refused, with the ways
  on (the same `--tries`, `--attempt N`, another `--out`); before, it returned the first object as made with the new
  value. A `batch` run again with another `--texture` bakes again; before, it kept the first bake.

## 0.3.4

A memory fix for 12 GB cards; nothing that is made changes. The 12 GB card's view painter keeps the blocks that wait
for the card in page-locked buffers of exactly their size, not in PyTorch's pinned memory, which rounds every tensor up
to a power of two: building the painter takes 2.7 GiB less of the computer's memory. The same pictures and objects by
content (six objects, and 6 reference objects made again against 0.3.3's). The new path is not taken on 16 GB cards
(by code and test); the memory advice stays as it is. [`docs/results.md`](docs/results.md).

Also in this version: the code that starts and stops programs (the question judge's server) and reads the computer's
memory now also has Windows and macOS paths, to prepare those systems; nothing changes on Linux.

## 0.3.3

A security update: the Python libraries the models run on are raised past GitHub's dependency alerts. No check,
setting, model or step of the pipeline changed.

- PyTorch 2.5.1 (CUDA 12.4) to 2.10.0 (CUDA 12.8), torchvision 0.25.0, transformers 5.10.1, diffusers 0.38.0,
  accelerate 1.15.0, bitsandbytes 0.46.1 and what they pull along: 86 packages, every wheel's sha256 in the lock.
- Closes 30 of the 31 alerts GitHub listed (every critical, high and moderate one, and 5 of 6 low). Two advisories in
  torch 2.10.0 stay open, each with its reason in `tools/ci/pip-audit-ignore.toml`: one low, one high by its score
  (`.pt2` archives, which model-maker never loads); neither has a fixed CUDA 12 build.
- The shape model's and the state judge's pictures are prepared by model-maker's own steps: the same pixels with any
  transformers version.
- The same prompt and seed now give a slightly different object: the new PyTorch paints another picture from the same
  seed. Measured on 50 prompts on a 16 GB card, judged blind by two judges: another draw, not a worse one (no loss of
  8 or more objects, which is what 50 prompts can see). [`docs/results.md`, "0.3.3 against 0.3.2"](docs/results.md).
- Setup: run `./setup.sh` again to install the new environment (7.5 GB, was 6); keep 77 GB free.
- With a 12 GB card, 32 GB of the computer's memory is now advised (0.3.3 peaked at 25.5 GB there; less was not
  tried); with a 16 GB card 24 GB stays.

## 0.3.2

The texture bake colours every thin triangle, so the thin dark strokes on made objects are gone; `repair-texture`
mends a `.glb` made before.

## 0.3.1

Safer model folders (unlisted code and settings files refused, also with `--no-verify`), and a question judge whose
memory no longer grows over a batch.

## 0.3.0

Pairs (one object and its mirror image), things of today, and the fill check as a note shown in the report.

## 0.2.2

The question judge counted in the verdict; results on 50 new sealed prompts.

## 0.2.1

Content credentials on every picture, batch resume, upright weapons, views painted again; an honest results table.

## 0.2.0

Painted lettering, answers for animals and characters, a sealed pass rate.

## 0.1.0

A checked 3-D object from one line of text.
