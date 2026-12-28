# Setting up a PC

One command sets up everything model-maker needs, inside its own folder:

```
git clone https://github.com/cicadapark/model-maker && cd model-maker
./setup.sh --check-only                       # what this PC has and lacks (changes nothing)
./setup.sh --hf-token-file ~/hf-token         # everything; asks before each model's licence
./model-maker make "an old looking chair"
./model-maker make "an old iron sword" --size 0.9
```

## What a PC needs

| | |
|---|---|
| System | Linux on x86_64; Windows 11 on x86_64 ([Windows](#windows): its own install, no `setup.sh`) |
| Graphics card | NVIDIA, 12 GB or more (tried on 12 GB and 16 GB), a driver with CUDA 12 or newer (0.3.3 tried with drivers 580 and 595) |
| Computer's memory | 24 GB or more with a 16 GB card; 32 GB with a 12 GB card: 0.3.3 peaked at 25.5 GB there, and less was not tried (16 GB to try) |
| Disk | about 69 GB used (models 61 GB with the question judge's 7 GB, environment 7.5 GB); keep 84 GB free |
| Setup | about 20 to 35 minutes (57 GB downloaded, 64 GB with the question judge; clean PCs took 19 to 33 minutes without it) |
| One object | about 7.5 to 10 minutes on a 16 GB card; 8 to 13 minutes on a 12 GB card ("The chair and the sword on 12 GB", below) |
| Also needed | git, curl, tar, a C and C++ compiler; `setup.sh` brings its own Python and, if needed, its own Rust |
| Recommended | tesseract 5 or newer with its English data (`sudo apt install tesseract-ocr tesseract-ocr-eng` on Debian 12 or Ubuntu 24.04; Ubuntu 22.04's is version 4: below), to refuse picture tries with letters painted on the object |

`setup.sh` brings everything into this folder: its own Python, the pinned packages, Rust if there is none, the view
painter's code and the models, each after its licence is shown and accepted, every file checked against its sha256.
One model, FLUX.1 [schnell], is gated ("A gated model", below).

Linux on x86_64 with an NVIDIA card of 12 GB or more (tried on 16 GB and 12 GB, below), a driver with CUDA 12 or
newer, 24 GB or more of the computer's memory with a 16 GB card and 32 GB with a 12 GB card (16 GB to try), git, curl, tar and a C/C++ compiler (`build-essential`
on Debian and Ubuntu, for meshoptimizer). Nothing else: setup brings its own Python and, when the PC has none, its own
Rust. It uses about 69 GB (models 61 GB, environment 7.5 GB); keep 84 GB free.

Optional, installed by default: the question judge, which asks each finished object, shown from eight sides, whether
it is the thing the prompt names (the check "it is the thing asked for", docs/history/question-judge.md). Setup puts llama.cpp's own CPU release archive of tag b11600 (MIT, 17 MB, its sha256 checked) in
`.tools/llama-b11600/` and downloads Qwen 3.5 9B with its vision part (Apache-2.0, 7.1 GB) after its licence question.
It runs on the computer's processor, never on the card: about 20 to 40 s an object on a 16-thread laptop processor
(a median of 22 s in the 0.2.2 sealed run), with about 10 GB of memory while it runs (its model's files 5.6 GB of
it), no more over a long batch (docs/history/question-judge.md, its memory).
`./setup.sh --without-question-judge` leaves both out; then the check says "not judged" and counts as nothing
(`--require-question-judge` counts such a job as failing it, as the measured run does).

Optional, recommended: tesseract (Apache-2.0), version 5 or newer with its English data, which reads each picture try
for letters painted on the object (the check "no painted lettering", docs/history/lettering.md). Setup
installs no system package; install it yourself:

* Debian 12 (5.3.0) and Ubuntu 24.04 (5.3.4): `sudo apt install tesseract-ocr tesseract-ocr-eng`.
* Ubuntu 22.04 packages version 4.1.1, which is too old (it has no Sauvola threshold, and the check does not use it).
  Tesseract's own installation page names a PPA with version 5 for Ubuntu
  (https://tesseract-ocr.github.io/tessdoc/Installation.html): `sudo add-apt-repository ppa:alex-p/tesseract-ocr5`,
  `sudo apt update`, then `sudo apt install tesseract-ocr tesseract-ocr-eng` (5.4.1 for 22.04; its page calls it
  unsupported, so it is your choice). Or build tesseract 5 from its source, as that page says.

`./setup.sh --check-only` shows the version found and whether it can be used. Without a usable tesseract a make still
runs, each try says "not judged" and why, and the job says it was not read for painted lettering (it is never counted
as a pass by the trial tools; `--require-lettering` makes such a job "not made").

`--check-only` checks the PC, not the models: once they are downloaded, `.venv/bin/python -I setup/fetch_models.py
--verify` checks every model file against its sum. Nor does it see what else is using the card: on a 12 GB card,
stop anything else that uses the card before a make (the release check's peak on a 12 GB card was 11.85 GB).

Setup asks eight licence questions (seven without the question judge), one for each model, each just before that model downloads, so they come over
about 20 minutes. To answer them all at once, read the licences first (`registry/models.toml` names each, with its
terms; `NOTICE`) and run `./setup.sh --yes`: each licence is still shown, and the answer is recorded as `--yes`.

What a make writes goes in `made/<name>-<id>/` (the id: a hash of the prompt and its options); `--out DIR` chooses
another folder.

## What it does

| Step | What | Where | Checked by |
|---|---|---|---|
| 1 | the checks of `--check-only`; it stops before changing anything if one fails | | |
| 2 | uv 0.13.5 (MIT or Apache-2.0), the Python package installer | `.tools/uv` | the release's sha256, named in `setup.sh` |
| 3 | CPython 3.11.14 (python-build-standalone, by uv) and the environment | `.tools/python`, `.venv` | uv's own sums of its Pythons |
| 4 | the Python packages, exactly `python/requirements.lock` (`uv pip sync --require-hashes`) | `.venv` | every wheel's sha256 in the lock; then `uv pip check` and `check_licences.py` (no GPL, AGPL, LGPL or non-commercial package; every shared library a wheel bundles on the allow-list, see "What the wheels bundle") |
| 5 | Rust, only when the PC has neither `rustup` nor a `cargo` as new as `Cargo.toml`'s `rust-version` (a distribution's older `cargo` is not used): rustup 1.28.2, then the toolchain `rust-toolchain.toml` names | `.tools/rust` | rustup-init's sha256, named in `setup.sh` |
| 6 | `model-maker-simplify` and the launcher that `model-maker connect` and `model-maker sandbox` run (`cargo build --release --locked`) | `target/release` | `Cargo.lock` |
| 7 | each model: its licence shown (where it carries use restrictions, SDXL's RAIL++-M, its whole text saved to `models/licences/` to read first), then asked; its code checked out at its commit (MV-Adapter only); its files downloaded at its hub revision | `models/`, `sources/` | every file's sha256 in `registry/models.toml`; a checkout's commit by `git rev-parse`, and again, with nothing changed or added, each time the code is imported |
| 8 | the self-test (about 2 to 11 minutes): the Python tests (`tools/ci/run_tests.py`, four test modules at once, each one's verdict shown as it ends, every minute the ones still running; one still running after 30 minutes is stopped and named as FAILED), every model file present and checked (by its stamp when it passed), every stage's code importing as the pipeline imports it (`setup/smoke.py`, no weights), PyTorch sees the card | | the tests' own output, made-up jobs whose failures they expect, goes to `.tools/self-test.log` |

Everything setup installs lands in the repository's folder (`.tools`, `.venv`, `target`, `models`, `sources`; git
ignores them): delete the folder and it is gone. The system and the shell's setup are left alone (uv's cache is
`.tools/uv-cache`; a Rust setup.sh installed lives in `.tools/rust`). What it touches outside the folder: a PC that
has its own rustup keeps using it, and rustup then installs the pinned toolchain the usual way, under `~/.rustup`,
and that cargo keeps the Rust crates it downloads under `~/.cargo`; and the model fetcher reads the Hugging Face token
from `~/.cache/huggingface/token` when no other is given (below). Setup writes nothing else in the home folder.

A second run checks what is there and carries on: a download stopped half-way goes on from where it stopped (each file
is written to `<name>.part` and renamed once its sum matches); a file already checked is not read again unless its
size or time changed (`models/.verified`, by each file's path inside `models/`; without it when the folder is
read-only); an accepted licence is not asked again (`models/.accepted` keeps which
licence and version, the day and how: asked or `--yes`).

Options:

| Option | What |
|---|---|
| `--yes`, `--accept-licences` | accept every model's licence without asking (each is still shown) and install Rust into `.tools/rust` without asking; for unattended runs by someone who has read them |
| `--hf-token-file FILE` | a Hugging Face access token, for the gated model (below); the file must hold the token alone, on one line; also `HF_TOKEN_FILE`, the hub's own `~/.cache/huggingface/token`, or `HF_TOKEN` |
| `--skip-models` | all but the models: enough for `./model-maker inspect` and `finish` |
| `--skip-tests` | no self-test |

`setup/fetch_models.py` is the models' part on its own (`--only ID ...`, `--verify` to check the files there).

### A gated model

FLUX.1 [schnell] (Apache-2.0) is gated on its hub: the hub hands its files only to a signed-in account that has
accepted its terms on <https://huggingface.co/black-forest-labs/FLUX.1-schnell> (once; approved at once). Accepting
shares the account's user name and e-mail address with Black Forest Labs, as the page says. So:

1. sign in to huggingface.co, open the model's page and accept;
2. make an access token (Settings, Access Tokens; "read" is enough) and put it in a file only you can read
   (`chmod 600`), the token alone, on one line;
3. `./setup.sh --hf-token-file THAT-FILE`.

The token is read from the file and sent only to huggingface.co (not on to the file store the hub redirects to). It is
never printed or written anywhere. The token is for downloading only: a models folder that already holds every file
of the model with the registry's sum (a copy, a shared folder) needs none. Without it, setup says which files it
could not fetch and why. The other models need no account.

### The models it downloads

Only the files the pipeline loads: 57 GB in all. FLUX.1 [schnell] in the diffusers layout (33.7 GB: its transformer
and its second text encoder at full precision; the pipeline quantises them to 4 bits as it loads them), BiRefNet
0.4 GB, TripoSG 7.6 GB, MV-Adapter's image-and-geometry weights 3.4 GB with the SDXL fp16 autoencoder 0.3 GB, SDXL
base 1.0 in fp16 7.0 GB, SigLIP 2 4.4 GB (the sizes setup prints).

The registry lists every file the pipeline reads, the small ones too (configs, tokenizers and index files), so
`verify_folder` checks each.

### The models' code

MV-Adapter's repository (Apache-2.0) at `4277e001` into `sources/mv-adapter`, fetched at its commit alone (`git fetch
--depth 1 origin <commit>`). That is the only model code setup checks out from a repository. BiRefNet's own model
code (`birefnet.py`, `BiRefNet_config.py`) comes with its weights from the hub, at the pinned revision, each file
checked against its sha256 in the registry.

No code of TripoSG's repository is fetched, imported or run: only its weights (MIT, the hub's model card) and their
configuration files are downloaded, at the revision the registry pins, and model-maker runs them with its own code.
The denoiser is `python/model_maker/shape_net.py`; the decoder from the latent to the field the surface is found in,
the attention processor and the query points' embedding are `python/model_maker/shape_vae.py`, written from
diffusers' Apache-2.0 parts (`AttnProcessor2_0`, `Attention`, `FeedForward`, `FP32LayerNorm`; NOTICE), the TripoSG
paper and the weights' tensor names, shapes and configuration. Their behaviour was confirmed by comparing their
outputs with the upstream code's on the same inputs, before that code was removed from setup: they give the same
field (docs/history/shape-decoder.md). They load every tensor of the weights by name (the VAE's
encoder alone is not built: model-maker only decodes). Why: the repository's own `LICENSE` is MIT, but its `NOTICE`
names code derived from HunyuanDiT and FlashVDM under Tencent Hunyuan community licences, and the folder its code sits
in, `triposg/`, holds the text of the Tencent Hunyuan FlashVDM Community License Agreement, which does not apply in
the European Union, the United Kingdom and South Korea. Setup removes a `sources/triposg` folder if it finds one. The
FlashVDM decoder is neither written again nor used.

### Python

The pipeline is tried on Python 3.11 with PyTorch 2.10.0 (its CUDA 12.8 build), diffusers 0.38.0 and transformers
5.10.1 (since 0.3.3; before it PyTorch 2.5.1 with CUDA 12.4, diffusers 0.31.0 and transformers 4.46.3: `results.md`,
"0.3.3 against 0.3.2"). The lock pins wheels for that Python, not for the one a new distribution ships (Ubuntu 26.04
has only 3.14), so setup does not use the PC's Python: uv installs CPython 3.11.14 from the python-build-standalone builds into `.tools/python`. Those
builds link libedit rather than GNU readline and leave gdbm out, so no GPL code comes with them.

`python/requirements.txt` lists the packages the pipeline names, each with its licence; `python/requirements.lock`
pins all 86 that are installed, with the sha256 of each wheel, made with `uv pip compile --generate-hashes` and held
to the versions the pipeline was tried on. torch 2.10.0 from PyPI is the CUDA 12.8 build on Linux x86_64, the last
CUDA 12 build (from 2.11 PyPI's is the CUDA 13 one). The CUDA 12.8 build was tried with NVIDIA drivers 580 and 595
only, not with an older driver of the CUDA 12 line. Left out of
the environment the pipeline was tried in, as it runs nothing of theirs: the TRELLIS and spconv packages (cumm,
spconv, pccm, ccimport, xformers, ...), omegaconf.

### Animals (optional, off by default)

`./setup.sh --with-animals` adds what animals need, and nothing of it comes with a setup for objects:

- the animal painter, ERNIE-Image-Turbo (Baidu, Apache-2.0; its text encoder Ministral 3 3B and its image decoder,
  FLUX.2 [klein] 4B's, both Apache-2.0), 23 GB, at the revision the registry pins, every file checked; its prompt
  enhancer is not downloaded;
- its own Python environment, `.venv-animals` (8 GB), from `python/animal-painter.lock`: it needs newer libraries
  than the pipeline's (PyTorch 2.10, CUDA 12.8 build; diffusers 0.42.1; transformers 5.22.2), so it is a second
  environment and the pipeline's own stays exactly as objects were measured with it. Its wheels' sums and its
  packages' licences are checked as the first environment's are.

The animal painter runs as its own process (`python/model_maker/animal_painter_child.py`), started by the pipeline
with a fixed argument list and a clean environment, and it ends before the cut-out, so the card holds one picture
model at a time. Animals also need the question judge: it chooses each animal's picture (docs/animals.md).
Animals need a graphics card with 16 GB; 12 GB is not claimed (the measurement is in docs/animals.md).

### Two pictures of an animal (optional, off by default)

`./setup.sh --with-two-pictures` (on Windows `model-maker.exe setup --with-two-pictures`) adds what
`make --two-pictures` needs ([animals](animals.md#two-pictures---two-pictures)):

- the picture editor, FLUX.2 [klein] 4B (Black Forest Labs, Apache-2.0), 16 GB, at the revision the registry pins,
  every file checked;
- all that `--with-animals` adds, as the editor runs in the animal painter's environment.

The editor runs as its own process (`python/model_maker/picture_editor_child.py`), as the animal painter does. The faces
are found with DINOv2 (Meta, Apache-2.0), which is part of TripoSG's download: nothing more is fetched for it.

## On a 12 GB card

Two changes let a 12 GB card make objects; neither changes what is made.

* **The picture model's two quantised parts** (FLUX.1 [schnell]'s transformer and its T5 text encoder, 4 bits each)
  are quantised on the card as they load. Loading the second beside the first ran out of memory on 12 GB (11.8 GB
  used). Each now goes to the computer's memory as soon as it is loaded; the pipeline's model offload brings it back
  while it works, as before (`painter.py`). The picture stage then needs 7.5 GB at most.
* **The view painter's UNet** (SDXL in fp16 with MV-Adapter's layers) was on the card whole; with the reference
  picture's hidden states for twelve images (six views, with and without guidance) it reached 11.6 GB before the
  first step and ran out. On a card under 15 GB its down, middle and up blocks now come onto the card one at a time
  from pinned memory and leave after (`paint.BlockOffload`, block-level offloading as later diffusers releases do it
  with their group offloading; diffusers 0.31 has none). The paint stage then needs 10.1 GB at most. Each block's
  tensors wait in one page-locked buffer of exactly their size: PyTorch 2.10's own pinning rounds every tensor up to a
  power of two, which held 8.2 GiB for the 6.3 GiB of blocks. On six objects building the painter took 2.7 GiB
  less of the computer's memory, with the same pictures (`results.md`).
  `MODEL_MAKER_VIEW_OFFLOAD=1` or `0` overrides the choice. It is exact: SDXL's UNet run on the same inputs whole and
  offloaded gave the same output bit for bit (a batch of four at 768 pixels: 0.77 s and 5.25 GB whole, 0.96 s and
  2.59 GB offloaded); `python/tests/test_block_offload.py` checks the same on a small model when there is a card.

Nothing was given up: the same models at the same precision, the same steps, the same sizes.

What else was found on the clean PC:

* **setuptools** was missing: triton (which bitsandbytes imports when FLUX.1 [schnell] is quantised) imports it, and
  a venv made by uv has none (one made by `python3 -m venv` has). It is in the lock now, and `setup/smoke.py` imports
  every stage's code so such a gap shows in setup, not in the first make.
* The Python the PC has does not matter: Ubuntu 26.04 has only 3.14, which PyTorch 2.5.1 does not support.
* Another program holding part of a 12 GB card (on the PC tried, another program held 6 GB) must be stopped for a
  make: 6 + 10 GB does not fit.

## Which device the models run on

`python/model_maker/device.py` is the one place that names a device. It takes an NVIDIA card (CUDA) when PyTorch
has one, else Apple's Metal, else an Intel card (XPU), else the processor; `MODEL_MAKER_DEVICE=cuda`, `mps`, `xpu`
or `cpu` names one instead. On an NVIDIA card everything is as measured: fp16 for the cut-out, the shape model and
both SDXL painters, bf16 for FLUX.1's compute, float32 for the state judge, the view painter's blocks offloaded on a
card under 15 GB. On the processor every model runs in float32 (fp16 and bf16 were many times slower there), and
the card stages run only when `MODEL_MAKER_DEVICE=cpu` is set, as they are very slow: about half an hour a shape try
on 16 threads. The picture stage needs FLUX.1 in 4 bits, which the pinned bitsandbytes and diffusers do only on
CUDA; elsewhere it stops before loading and says what is missing. The ledger records the device's
backend with every line, and `"tier": "measured"` on Linux with an NVIDIA card, where every published number was made.

### Platforms

Only Linux x86_64 with an NVIDIA card of 12 GB or more is measured: setup.sh installs `python/requirements.lock`, every
published number comes from it, and it is never changed for another platform. For the others `python/locks/` holds a
lock each, made from `python/requirements.txt` with the measured lock's versions by `tools/ci/locks.py make` (uv
compiles each for its platform from Linux), every wheel's sha256 in it:

| Lock | For | Not the measured versions | State |
|---|---|---|---|
| `windows-x86_64-cuda128.lock` | Windows with an NVIDIA card | PyTorch's CUDA 12.8 build for Windows (PyPI's is the processor's); c2pa-python 0.39.0 (0.38.1 has no Windows wheel) | CI: installed, tested, the tiny-model smoke test; on a 12 GB card an object was made with it and passes every check ([Windows](#windows)) |
| `macos-arm64.lock` | macOS 14+ on Apple Silicon | bitsandbytes 0.50.2 (0.46.1 has no macOS wheel) | CI: installed, tested, the tiny-model smoke test; never run on Metal |
| `linux-x86_64-cpu.lock` | Linux without a card | PyTorch's processor build | CI only (the smoke test's Linux leg) |
| `linux-x86_64-rocm71.lock` | Linux with an AMD card (ROCm 7.1) | PyTorch's ROCm build, triton-rocm 3.6.0; bitsandbytes 0.50.2 | **refused by the licence check**: PyTorch's ROCm build bundles LGPL libraries (libnuma, libelf) and about 45 AMD libraries and kernel files not yet read; never installed |

CI (`.github/workflows/ci.yml`) checks every lock on each pull request and on main: compiled again it must come out the same, with a
wheel for its platform for every package (`locks.py check`); every shared library its wheels bundle is judged by
`check_licences.py`'s tables, read from the wheels themselves (`locks.py licences`); and pip-audit reads it. On
GitHub's free Linux, Windows and macOS (Apple Silicon) machines it then installs the lock, runs the licence check,
the unit tests and the tiny-model smoke test, all on the processor: those machines have no usable card. Since
30 November 2026 the macOS machine runs once a day and by hand only, not on each pull request: GitHub had no macOS
machine free for hours, and the waiting jobs held every pull request.

`setup/tiny_smoke.py` makes one object through every stage on the processor with models built from the real ones'
configurations shrunk to a few channels and layers, random weights, at 64 pixels (a minute or two, about 2 GB of
memory; it fetches only BiRefNet's and MV-Adapter's code, checked by the registry). It proves the device and float type
chosen, each model's operations in the installed wheels and every stage's own steps; it never proves an object good.
FLUX.1 refuses the processor (4 bits on CUDA only), so the test checks that refusal and paints the stage's pictures
with a stand-in that draws one object. Run it with `.venv/bin/python -I setup/tiny_smoke.py`.

### Windows

On Windows the program `model-maker.exe` does what setup.sh and the bash `model-maker` do on Linux: `model-maker.exe
check` shows what the PC has and lacks, `model-maker.exe setup` installs uv, Python, `windows-x86_64-cuda128.lock`,
the tools and the models into its own folder, and every other command goes to the Python side. Windows 11 with an
NVIDIA card is supported: objects were made on it with a 12 GB card and pass every check, and from 0.5.1 animals too
(`model-maker.exe setup --with-animals`; a dog, a sheep and a pig from the same seeds as on Linux, with the same
pictures). The published numbers (pass counts, times) were measured on Linux. While a model is painted, Windows' Task
Manager shows about 6.4 GB of "shared GPU memory" for model-maker on a 12 GB card: that is the painter's blocks waiting in main memory
(page-locked for the card), as designed, not the card running out.

`model-maker.exe connect` ([connect.md](connect.md)) runs on Windows, but without the sandbox for now: it takes
no job from the studio page unless you give it `--unsandboxed`, and you should read what that means first.

The archive also holds `model-maker-companion.exe`, a small window that runs the same setup and makes without a
terminal ([companion.md](companion.md)).

**The builds are not signed yet.** Each release publishes the archive's SHA-256 in two places on two hosts: the
release's `SHA256SUMS` and https://cicadapark.com/model-maker/0.8.1/SHA256SUMS (for this version); check it before
you run anything. Never switch a protection of Windows off for model-maker.

Three ways to install it, the first one recommended:

1. **The one-line install.** In PowerShell (no administrator rights needed):

   ```
   powershell -ExecutionPolicy Bypass -c "irm https://github.com/cicadapark/model-maker/releases/download/v0.8.1/install.ps1 | iex"
   ```

   `-ExecutionPolicy Bypass` lasts for that one PowerShell only. `install.ps1` is short: read it first. It downloads
   the release's zip, checks its SHA-256 against the sum written in the script **and** the copy on cicadapark.com
   (https://cicadapark.com/model-maker/0.8.1/SHA256SUMS), refuses if either differs, and unpacks it into `%LOCALAPPDATA%\model-maker\model-maker-<version>` (or under the folder
   `MODEL_MAKER_HOME` names). It never replaces an existing install (that folder may hold your models), asks for no
   administrator rights and changes no setting. It prints the next command, `model-maker.exe setup`.
2. **The plain download.** Download the zip from the release page and check its sum with
   `Get-FileHash -Algorithm SHA256 <the zip>` against both published sums: the release's `SHA256SUMS` and
   https://cicadapark.com/model-maker/0.8.1/SHA256SUMS. A browser marks the downloaded file as
   from the internet, and Explorer's "Extract all" carries that mark to the program, so Windows shows "Windows
   protected your PC" when it starts: that is the missing signature, said honestly. Choose "More info", check the
   name, and run it only if the sums matched.
3. **Build from source** (for developers): Rust through rustup and Microsoft's C++ build tools (or Visual Studio;
   about 3.2 GB of downloads together, and the build tools need administrator rights), then
   `cargo build --release -p model-maker-launcher -p model-maker-simplify` and the two programs copied to the
   repository's top folder.

**Updating from an earlier version.** The install never replaces an existing one: the new version goes into its own
folder (`%LOCALAPPDATA%\model-maker\model-maker-<version>`). Before you run its `model-maker.exe setup`, move the
`models` folder from the old version's folder into the new one: setup checks every model file against its sum and
downloads only what is missing or changed. Then run `model-maker.exe setup` (with `--with-animals` if you make
animals), and delete the old folder once the new one works. On Linux: `git pull` in your checkout, then
`./setup.sh` again (with the options you used before); the models stay where they are.

**A PC without internet.** `model-maker setup --wheels <folder or http address>` takes the lock's wheels from there
only, never from the package index; each is still checked against the lock's sums. Without the option, the
variable `MODEL_MAKER_WHEELS` is used when set (for a caller that passes no options, such as the desktop window). On a PC with internet,
`python3 tools/ci/locks.py wheels windows-x86_64-cuda128 <folder>` fills such a folder (with `SHA256SUMS`), PyTorch's
build too; setup pins that one by its version for uv, so it comes from the folder as well.

What `setup` needs on Windows besides what the table above says:

- **32 GB of the computer's memory with a 12 GB card**, as on Linux: a make there peaks at about 26 GB. On Windows
  in a 28 GB test PC the make's Python ran Windows out of memory (36.5 GB committed, the page file included) and
  stopped in its paint stage; with 32 GB it made the object (the Windows card test, 28 Nov 2026).
- **Microsoft's Visual C++ runtime** (torch and the question judge's server need it; a fresh Windows lacks it).
  `setup` offers to fetch Microsoft's Visual C++ Redistributable (x64) from Microsoft's own address, checks that
  Windows calls its signature valid and Microsoft's, and starts it only after you say yes (one administrator prompt).
  Without a yes it stops and says how to install it yourself.
- **Short paths.** Some installed files are 168 characters below the folder: `check` warns when the folder's own path
  is over 75 characters and Windows' long paths are off.
- **Room while installing:** about 10 GB free beyond the models (the environment about 5 GB, uv's cache about 5 GB).
- **Antivirus** reads every model file the first time (57 GB): the first run is slower. No setting is changed for it.
- **The self-test** at the end of `setup` takes about 20 minutes on Windows (1253 s on the test PC, four modules
  at once; the touch-up module alone most of it). `--skip-tests` leaves it out.
- **Models shared from another computer.** A models folder another computer downloaded (`--models` or
  `MODEL_MAKER_MODELS`) may be read-only: setup then keeps no `.verified` and reads every file in full on each run.
  Let setup check out the models' code (`sources/`) on Windows itself. A checkout made on Linux and read from a share
  works (its files' executable bits are not compared on Windows, their contents are), but git may call a share's
  folder of "dubious ownership" and refuse to read it; setup does not switch that check off.

## Tried on a clean PC


A PC with an RTX 3060 (12 GB), 24 threads, 45 GB of memory, Ubuntu 26.04 (Python 3.14 only, no Rust on the path,
driver CUDA 13.2), on a connection that downloaded from the hub at about 60 MB/s. A fresh `git clone`, then
`./setup.sh` from nothing, twice: first answering each question (piped in), then once more from a new clone with
`--yes`.

### setup.sh

| Step | First run (asked) | Second run (`--yes`) |
|---|---|---|
| the checks, uv and CPython 3.11.14 | a few seconds | a few seconds |
| the Python packages (5.7 GB installed, 60 packages) | 61 s | 107 s |
| rustup and the 1.99.0 toolchain into `.tools/rust` | under a minute | under a minute |
| `model-maker-simplify` (release build) | 20 s | 16 s |
| the models: 57 GB, 66 files, every sum checked | 998 s | 1002 s |
| self-test (the Python tests, the sums, every stage's imports, the card) | 76 s | 98 s (on another clean install, 648 s: about 2 to 11 minutes) |
| in all | 19 min 17 s | 20 min 29 s |

The first run lacked setuptools in the lock and the smoke import (both found by its first make, below, and added
since); the second ran with both, from a new clone, unattended.

A second `./setup.sh` in the same folder takes about as long as its self-test (everything else is found done), asks nothing
again and downloads nothing.

On disk afterwards: `models` 54 GB, `.venv` 5.7 GB, `.tools` 0.8 GB (uv, CPython, Rust, uv's cache; 0.16 GB on a PC
with its own Rust), `sources` 49 MB (MV-Adapter's code), `target` 31 MB.

### The chair and the sword on 12 GB

`./model-maker make "an old looking chair"` and `./model-maker make "an old iron sword" --size 0.9` in the second
run's clone, nothing else on the card; its memory sampled every 250 ms. Run again on the same card, each made the
same picture and the same paint bit for bit.

| Stage | Chair | Sword | Card at most | On a 16 GB card (chair, sword) |
|---|---|---|---|---|
| models checked against their sums and loaded | about 35 s | about 35 s | 6.4 GB | |
| pictures (four tries, about 21 s each) | 88 s | 88 s | 7.5 GB | 71 s, 67 s |
| shape (one seed for the chair; two for the sword, its first failed two checks) | 110 s | 179 s | 3.4 GB | 92 s, 57 s |
| paint (six views, 20 steps, the UNet's blocks taking turns) | 231 s | 221 s | 10.1 GB | 196 s, 192 s |
| finish (on the CPU) | 32 s | 10 s | 0.3 GB | 36 s, 16 s |
| the whole command | 9 min 8 s | 9 min 50 s | 10.1 GB | |

The computer's memory peaked at 32 GB resident while the picture model loaded (much of it the weights' files mapped
into memory).

Checks:

* **The sword passes every check**: outline 0.10 % of the height apart on average (limit 1.9 %), blade straight
  (0.4 mm), no kink (0.5°), grip found (18 cm long, 3.8 cm across), symmetric across the blade (0.4 % of its width),
  one piece, no holes, paint covers 100 % (likeness: mean colour difference 7.8). Its first shape seed failed two
  checks, so a second was made (as the pipeline does), which passed all seven.
* **The chair passes every check but one**: "paint covers the surface", 89.99 % against its limit of 90 %. Its
  picture, shape and base all pass (outline 0.64 % apart, base level 0.4°, centre 86 % inside its base, symmetric
  0.47 %). On the 16 GB card the same prompt passed it at 90.7 %: the picture model's sums come out a little
  different on another card, so the same seed paints a slightly different chair (the two `picture.png` differ),
  and this chair sits on the limit either way. It is not the offloading: the view painter's offloading is exact
  (above), and the chair's picture and shape were made before any view was painted.

### Open

* The chair on the limit: a 12 GB card is not why it fails, but a card is part of what a prompt makes. Whether the
  coverage limit, the views or the chair's picture should change is the pipeline's question, not setup's.
* Only Linux on x86_64 was tried. WSL2 should work the same (not tried). aarch64 has pinned uv and rustup sums, but
  the lock pins Linux x86_64 wheels only, so the check stops there.
* The lock pins wheels for CPython 3.11 on Linux x86_64 only; a newer stack (PyTorch for Python 3.13 and later) would
  need the whole pipeline tried again.

## Your own signing certificate

Every picture is signed with content credentials (`docs/objects.md`, "Content credentials"). Without a key of your
own, setup makes a test certificate for you in model-maker's folder of your own data (`%LOCALAPPDATA%\model-maker\c2pa-test`
on Windows, `~/.local/share/model-maker/c2pa-test` on Linux, `~/Library/Application Support/model-maker/c2pa-test` on
macOS; an install's `.tools/c2pa-test` from before is still used while you can read it; `./model-maker credentials
--make-test` makes it again);
checkers call what it signs untrusted. A certificate checkers trust comes from a certificate authority on the
**C2PA trust list**, issued under the C2PA certificate policy to a **conforming generator product**:

1. The product is evaluated in the C2PA conformance program (assurance level 1, or level 2 with hardware-backed keys)
   and listed on its conforming products list. Since 1 January 2026 the interim trust list is frozen: no new
   certificates come from it.
2. You make a key pair (ES256, an EC P-256 key, is the usual kind; ES384, ES512, PS256 and Ed25519 also sign), keep
   the private key where no one else can read it, and send the CA a certificate signing request with your
   organisation's name (`O`), which checkers show. The CA vets you and signs; fees are the CA's own.
3. You give the key and the chain the CA returns (your certificate first, then its issuers) to model-maker:

       export MODEL_MAKER_SIGNING_KEY=/path/to/signer.key MODEL_MAKER_SIGNING_CERT=/path/to/chain.pem
       ./model-maker credentials        # signs a trial picture and reads it back

   and, so signatures outlive the certificate, a time-stamping authority from the C2PA TSA trust list
   (`MODEL_MAKER_TIMESTAMP_URL`).

The trust list's CAs, the conformance program and the certificate policy:
<https://opensource.contentauthenticity.org/docs/signing/get-cert> and
<https://opensource.contentauthenticity.org/docs/conformance/trust-lists>. Never commit a private key: `.tools/` is
outside git, and a key of your own belongs outside this folder.

## Warnings you can ignore

A make prints some warnings from the libraries it uses. These four are expected and change nothing:

* diffusers warning that fp16 does not run on the CPU, printed while the view painter's UNet blocks move off the card
  (on a card under 15 GB; nothing is computed on the CPU in fp16);
* accelerate's "You shouldn't move a model that is dispatched", printed when a model the pipeline offloads is moved;
* a note about `low_cpu_mem_usage` while a model loads;
* CLIP's note that the prompt was cut to 77 tokens: the picture model's T5 text encoder still reads the whole prompt.
  What is cut off is the end of the picture words ("no text, no signature"); letters the picture model paints anyway
  are caught by the check "no painted lettering" (with tesseract 5 or newer).

## What the wheels bundle

A package's own licence line is not enough: a wheel can bundle shared libraries under other licences (opencv's bundled
FFmpeg under the LGPL). `python/model_maker/check_licences.py` lists every shared library a package of the environment
bundles (its `<package>.libs/` folder, `torch/lib/`, ...; a package's own Python extension modules are its own code) and
compares each with an allow-list that names its licence; a library not on the list fails the check until its licence
is read and it is added (`--list` prints them all). On the locked environment it finds 115 (94 before 0.3.3):

| Bundled by | Libraries | Licence |
|---|---|---|
| numpy, scipy | OpenBLAS | BSD-3-Clause |
| numpy, scipy | libgfortran | GPL-3.0 with the GCC Runtime Library Exception (shipping it with any program is what the exception allows) |
| numpy, scipy | **libquadmath** | **LGPL-2.1-or-later: the recorded exception** |
| torch, torchvision, triton, bitsandbytes | their own libraries | BSD-3-Clause, MIT |
| torch | libgomp | GPL-3.0 with the GCC Runtime Library Exception |
| nvidia-*-cu12, torch, torchvision | CUDA, cuBLAS, cuDNN, cuFFT, cuRAND, cuSOLVER, cuSPARSE(Lt), NVRTC, nvJitLink, NVTX, CUPTI, nvJPEG, cuFile, NVSHMEM | NVIDIA's own licences: free to use and to ship with an application, not open source (cuda-bindings, the Python package under torch 2.10, is under the NVIDIA Software License: NOTICE) |
| nvidia-nccl-cu12 | NCCL | BSD-3-Clause |
| c2pa-python | libc2pa_c (c2pa-rs's C interface, its Rust crates linked in; no OpenSSL) | MIT OR Apache-2.0; its crates MIT, Apache-2.0, BSD, ISC, Zlib, Unicode-3.0 and the like, the root certificates' list CDLA-Permissive-2.0 |
| pillow, torchvision | libjpeg-turbo, libpng, zlib, libwebp, libtiff, OpenJPEG, libavif, Little CMS, FreeType, HarfBuzz, Brotli, zstd, xz, libxcb, libXau | IJG/BSD-3, libpng, Zlib, BSD-3, libtiff, BSD-2, BSD-2, MIT, FTL, MIT, MIT, BSD-3, 0BSD, MIT, MIT |

**libquadmath** (GCC's quad-precision maths) comes inside numpy's and scipy's own PyPI wheels, linked dynamically and
replaceable. The rule says no LGPL; this is its one recorded exception (CONTRIBUTING.md, rule 1): an LGPL library
inside a standard package's own wheel, loaded only at run time. NOTICE names it, and the check allows it by name. A
check of the packages' own licence lines alone would report 0 problems here.

CI's licence job installs exactly the lock (the CUDA build of torch and NVIDIA's libraries with it), as setup does, so
it checks the wheels users get.

