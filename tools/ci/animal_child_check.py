#!/usr/bin/env python3
"""The animal painter's environment, started as model-maker starts it (CI, no card): its Python found where this
system puts it, then two real starts through the parent's own clean environment (animal_painter.child_environment):
its libraries import there, and its child exits 2 on a bad request (so it starts and reads its request).

    python -I tools/ci/animal_child_check.py REPOSITORY

Run with the main environment's Python, after `model-maker setup --with-animals`."""
import json
import os
import shutil
import subprocess
import sys
import tempfile

REPOSITORY = os.path.abspath(sys.argv[1])
sys.path.insert(0, os.path.join(REPOSITORY, "python"))
from model_maker import animal_painter  # noqa: E402

TIMEOUT = 600


def main():
    python = animal_painter.python_of(REPOSITORY)
    work = tempfile.mkdtemp(prefix="animal-child-check-")
    try:
        environment = animal_painter.child_environment(work)
        imported = subprocess.run(
            [python, "-I", "-B", "-c", "import torch, diffusers, transformers; print(torch.__version__, "
             "diffusers.__version__, transformers.__version__); "
             # The painter's own pipeline (its module imports more than diffusers does: 30 Nov, it failed on Windows).
             "from diffusers.pipelines.ernie_image import pipeline_ernie_image; print('ERNIE pipeline imported'); "
             "import torch._dynamo; print('torch._dynamo imported')"],
            env=environment, cwd=work, capture_output=True, text=True, timeout=TIMEOUT)
        print("imports:", imported.stdout.strip())
        if imported.returncode != 0:
            print(imported.stderr.strip()[-4000:])
        if imported.returncode != 0:
            return f"the animal painter's libraries did not import in its clean environment (exit {imported.returncode})"
        request = os.path.join(work, "request.json")
        with open(request, "w") as file:
            json.dump({"format": 99}, file)
        child = subprocess.run([python, "-I", "-B", animal_painter.CHILD_FILE, "--request", request, "--out", work],
                               env=environment, cwd=work, capture_output=True, text=True, timeout=TIMEOUT)
        print("the child on a bad request: exit", child.returncode, (child.stdout + child.stderr).strip()[-300:])
        if child.returncode != animal_painter.BAD_REQUEST:
            return f"the child exited {child.returncode} on a bad request, not {animal_painter.BAD_REQUEST}"
    finally:
        shutil.rmtree(work, ignore_errors=True)
    print("the animal painter's environment starts as model-maker starts it")
    return None


if __name__ == "__main__":
    problem = main()
    if problem:
        print(problem)
    sys.exit(1 if problem else 0)
