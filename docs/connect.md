# Connect your PC to the studio page

`model-maker connect` lets this PC make the models you ask for on the studio page
(cicadapark.com/model-maker-studio). You ask on the page; your own graphics card makes the model; the page shows it and
your PC keeps its own copy in `out/studio/`. There is no daily limit on your own PC.

## Connecting

1. Set model-maker up as usual (`./setup.sh` on Linux, `model-maker.exe setup` on Windows). On Linux setup also
   builds the program `connect` uses (`target/release/model-maker`; Rust is already part of setup).
2. On the studio page, sign in, open "Make models on your own PC" and press "Get a code". The code works once, for
   10 minutes.
3. Run `./model-maker connect` (Windows: `model-maker.exe connect`) and type the code when it asks.
4. On the page, tick "Make the models I ask for on this page on my PC". The models you ask for from then on wait
   for your PC; it takes each in turn while `connect` runs.

![The studio page's box for connecting a PC: the code to type, the PC listed as connected with its card, and the choice to make the models there](images/0.7.0/connect-box.webp)

`connect` keeps running and waits for work. Ctrl+C stops it; a model it was making goes back to wait for it.

* `model-maker connect --status` says whether this PC is connected.
* `model-maker connect --forget` ends this PC's connection, here and on the page. "Disconnect" on the page does
  the same from there.
* `model-maker connect --out FOLDER` keeps the models somewhere else.

## What it does, and what it does not

* **It opens no port.** Nothing can reach your PC through it: it asks the studio for work over HTTPS, every few
  seconds while idle, and sends the results back. It follows no redirect and talks to cicadapark.com only.
* **It takes only your own models.** The studio gives a connected PC only the models its own account asked to be
  made on it.
* **The studio sends no code.** A job is a prompt and a few settings (size, standing, symmetry). Each
  field is checked before anything runs, and a job with any other field is refused. The prompt goes to
  `model-maker make` after `--`, so it cannot be read as an option.
* **The code is never on the command line.** You type it at the prompt, so it is in no shell history or process
  list. The studio answers with this PC's own key, kept in your own settings, outside model-maker's folder
  (Linux: `~/.config/model-maker/connect-token`, readable by you alone; Windows:
  `%APPDATA%\model-maker\connect-token`), where the sandbox cannot read it. The studio keeps only its SHA-256.
* **What it sends back:** the model, its picture and cut-out and its provenance file, with each file's size and
  SHA-256. When it pairs it also sends this PC's name (its host name), so the page can list it, and while it
  waits for jobs the graphics card's name and the model-maker version. Nothing else from your PC.

## The sandbox

Each model `connect` makes runs inside a sandbox. On Linux it uses Landlock and seccomp, which need no root and
change nothing on your system:

* the run reads only the system's programs, libraries and settings (`/usr`, `/lib*`, `/bin`, `/sbin`, `/etc`,
  `/opt`, `/proc`, `/sys`, `/dev`), this folder, the models and sources kept elsewhere (`MODEL_MAKER_MODELS`,
  `MODEL_MAKER_SOURCES`), the Python it runs, and the folders it writes. Nothing else in your home folder, so not
  `connect`'s key or your SSH keys;
* it writes only to the job's own folder, `.tools/tmp` and `.tools/cache` (its temporary and cache files, and its
  own record of checked model files, apart from yours in `~/.local/state/model-maker`), and the pictures' test
  certificate in `.tools/c2pa-test`. Not model-maker's code, its Python or the program itself. Of the devices, only
  the graphics card's, shared memory and the null and random devices;
* it is given only the settings it needs (the system's own, such as `PATH`, `HOME` and the language, and
  model-maker's, CUDA's and the thread libraries'), not every setting of your shell, which may hold keys;
* it opens no TCP connection and listens on no port; a socket other than TCP (UDP, a local stream or datagram
  socket, netlink, raw, MPTCP, SCTP) is refused, as are io_uring, typing into your terminal and the x32 calls. So it
  cannot look up names or reach any other computer, nor the programs that listen on local stream sockets (D-Bus,
  X11, an ssh agent, docker);

`model-maker sandbox --check` tries each wall from inside the sandbox and says which held. Its first line, which
`connect` also prints when it starts, says what holds on this PC:

> Models run with network access turned off, can write only to their job's folder and model-maker's own working
> folders, and read nothing else in your home folder.

Where that does not all hold, `connect` takes no model: on a Linux kernel before 6.7 (no Landlock network rules),
and for now on Windows and macOS. There `model-maker connect --unsandboxed` makes them all the same, with only
model-maker's offline settings (`HF_HUB_OFFLINE` and the like) between a model and your PC; its first line says so.

Limits, plainly:

* `/proc`: CUDA names its threads by writing `/proc/self/task/<id>/comm`, and will not start if it cannot.
  `/proc/self` is a different folder in each process, so Landlock cannot name it alone. The run may therefore write
  to (and truncate) files that already exist anywhere in `/proc`, but make, remove or rename nothing there. What the
  kernel then still allows is what it allows any program of the same user without debugging rights over another:
  its own threads' names, and on other processes of the same user a few settings such as raising their out-of-memory
  score or their core-dump filter. Another process's memory stays out of reach: Landlock refuses the debugging
  rights that needs (`sandbox --check` tries the launcher's own memory and is refused).
* The question judge (the check that a model is the thing asked) is not run in the Linux sandbox. Its server needs a
  TCP port, and Landlock limits TCP by port, not by address: an open port would let a model reach any computer that
  listens on it. A model made through `connect` on Linux therefore says "not judged" for that check.
* Shared memory (`/dev/shm`) is open to the run, as CUDA and PyTorch use it: a run can read and write the files
  other programs of yours keep there (few programs keep anything there that matters).
* Local packet sockets (`AF_UNIX`, `SOCK_SEQPACKET`) are allowed: CUDA opens one as it starts, and will not start
  without it. A program on this PC that listens on such a socket could be reached; the common ones listen on stream
  sockets.
* Signals and abstract local sockets outside the run are refused only from Linux 6.12 (Landlock 6).
* `model-maker make` run by hand is not in the sandbox; only the runs `connect` starts are.

## The protocol

For anyone who wants to read or check it: all under `https://cicadapark.com/studio/v1/work/`.

| Request | Body | Answer |
|---|---|---|
| `POST pair` | `{"format": 1, "code": "...", "name": "<this PC's name>"}` | `{"token": "mmpc-..."}` once |
| `POST take` (the token) | `{"format": 1, "card", "version"}` | 200 a job, 204 nothing |
| `POST <job>/beat` (and the job's lease) | none | 200, 409 when cancelled on the page |
| `PUT <job>/files/<name>` | the file | 200 |
| `POST <job>/done` | the report: outcome, status, each file's size and SHA-256 | 200 |
| `POST forget` (the token) | none | 200 |
