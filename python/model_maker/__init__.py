"""model-maker: make a checked 3-D object from a text prompt (docs/objects.md)."""

import os

# Every model is read from its checked folder, never fetched: set when the package is first imported, before any of
# the hub's libraries is (they read it then), so it holds for every way in: the command, setup's smoke test, the
# trial tools and a program that imports the pipeline. Set, not defaulted: a value of 0 left in the environment would
# let a model's configuration fetch code from the hub (docs/objects.md, "Offline").
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

# In the Windows sandbox (an AppContainer, docs/connect.md) a folder Python makes private (mode 0o700: tempfile's,
# for one) gets an access list for the user alone, which shuts out the very run that made it (found in the Windows
# test, 8 Dec 2026). Such a folder is then made with the rights it inherits instead: the run's temporary folder is
# .tools/tmp inside the checkout, as private as the checkout. The launcher sets the variable for sandboxed runs only.
if os.name == "nt" and os.environ.get("MODEL_MAKER_SANDBOX") == "appcontainer":
    _plain_mkdir = os.mkdir

    def _mkdir_the_run_can_use(path, mode=0o777, *, dir_fd=None):
        return _plain_mkdir(path, 0o777 if mode == 0o700 else mode, dir_fd=dir_fd)

    os.mkdir = _mkdir_the_run_can_use
