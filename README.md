# model-maker

**No NVIDIA card?** Try it in your browser: type a sentence at [Model Maker
Studio](https://cicadapark.com/model-maker-studio/) (free, with a Google sign-in), or look through [models it
made](https://cicadapark.com/models/).

Make a 3-D object from a written description. A picture model paints it, a shape model builds it, a view model
paints it from six sides to fit its shape, and our own tools check it (an optional question judge asks whether it is
the thing named), bake its texture and write a standard `.glb` file you can open in any 3-D tool. It makes
furniture, containers, tools, decor, things of today, and things held in the hand such as swords, axes, spears and
shields; "a pair of boots" is made as one boot and its mirror image. From 0.5.0 it also makes four-legged animals
("a fox", "a zebra"), standing at their true size, on Linux or Windows 11 with an NVIDIA card once their painter is
added (`./setup.sh --with-animals`; on Windows `model-maker.exe setup --with-animals`) ([`docs/animals.md`](docs/animals.md): the 13 listed species and the proof). Every object comes
with a report of every check and a sidecar naming every model used and its licence. From 0.7.0, `model-maker connect` lets
your PC make the models you ask for on the studio page, in a sandbox ([`docs/connect.md`](docs/connect.md)). From
0.7.2 a line with a slip ("a sowrd") is corrected before the make, which says so; `--as-typed` makes it as typed
([`docs/objects.md`](docs/objects.md#how-a-prompt-is-read)).

See them in 3-D, turned round in your browser: **[Model Maker Studio](https://cicadapark.com/model-maker-studio/)** (cicadapark.com).

![Eight 3-D objects made by model-maker, each from the line of text under it: a chair, a barrel, a lantern, a clay jug, a shield, a sword, an axe and a spear](docs/images/examples.webp)

Four-legged animals come out painted and at their true size, standing in one neutral pose
([`docs/animals.md`](docs/animals.md)):

![Twelve 3-D animals made by model-maker, each from two words, seen from the side: a bear, a bison, a cat, a cheetah, a cougar, a cow, a dog, a fox, a goat, a pig, a sheep and a zebra](docs/images/0.5.0/animals.webp)

Every side is painted to fit the shape, not only the side the first picture shows. "A clay jug", turned round:

![A clay jug made by model-maker, seen from eight sides as it turns: its handle comes round, and the back is painted like the front](docs/images/clay-jug-turning.webp)

"A pair of boots" is one boot and its mirror image, so you get a left and a right. A material before an animal's
name makes a statue: "a stone lion".

<img src="docs/images/readme/pair-of-boots.webp" height="170" alt="A pair of black leather boots with brown laces made by model-maker: one boot was made, the other is its mirror image">
<img src="docs/images/readme/stone-lion.webp" height="170" alt="A grey stone lion statue made by model-maker, sitting, seen from the front, the front left, the left side and the back left">

From 0.6.0 each four-legged animal also gets a skeleton fitted to it, shown in its report (a preview: nothing moves
yet). Here it is over a fox, from the side, from behind and from above:

![A fox made by model-maker, faded grey, seen from the side, from behind and from above, with its fitted skeleton drawn over it: red bones and blue joints along the spine, neck, head and the four legs](docs/images/0.6.0/fox-skeleton.webp)

**On 50 new sealed prompts, 27 of 50 pass every check and are right** on each card (0.2.2: 19 on a 12 GB card, 20 on
a 16 GB card), and **8 wrong objects pass** on each (0.2.2: 6 and 5), since the fill check is now a note shown in the
report ([every number, the bar we set ourselves and missed, and the known limits](docs/results.md)).

## Start

```
git clone https://github.com/cicadapark/model-maker && cd model-maker
./setup.sh --check-only
./setup.sh --hf-token-file FILE
./model-maker make "an old looking chair"
./model-maker make "an old iron sword" --size 0.9
```

One model, FLUX.1 [schnell], is gated: setup needs a Hugging Face access token in a file
([`docs/setup.md`](docs/setup.md#a-gated-model)).

Rather not type commands? The release archives also hold a small window, `model-maker-companion`, that checks and
sets up the PC and makes one object ([`docs/companion.md`](docs/companion.md)).

## What's needed

| | |
|---|---|
| System | Linux or Windows 11 on x86_64 ([Windows](docs/setup.md#windows): its own install) |
| Graphics card | NVIDIA, 12 GB or more, a driver with CUDA 12 or newer |
| Computer's memory | 24 GB or more with a 16 GB card, 32 GB with a 12 GB card (16 GB to try) |
| Disk | keep 77 GB free |
| One object | about 7.5 to 10 minutes on a 16 GB card |

The rest, with the setup's times and the recommended tesseract: [`docs/setup.md`](docs/setup.md#what-a-pc-needs).

## What comes next

Animals that walk are next: a skeleton fitted to the made animal. Two things come later, with no date yet: things
that open and shut (a chest's lid, a door, a book's cover), and fixing a model after it is made. The plan for a fix,
not built yet: you mark the part that is wrong, such as a bent chair leg, say what to change, and model-maker remakes
that part on your own graphics card. A version number is given when a version ships.

## More

* [How it works](docs/how-it-works.md): the whole process in one diagram.
* [The documentation](docs/README.md): what you get, results and limits, setup, how it works.
* [What each version changed](CHANGELOG.md).
* [How to report a problem](docs/problems.md).
* [Licences and content credentials](docs/licences.md): Apache-2.0 ([`LICENSE`](LICENSE)); the models' terms
  ([`NOTICE`](NOTICE)) apply to what you make. The code was written with AI (Claude); the commits name each model that
  helped.
