"""The animal painter's environment: every package of its lock pinned with wheel sums, the versions its pictures were
measured with, and the object pipeline's own lock untouched by it."""
import hashlib
import os
import re
import unittest

PYTHON = os.path.normpath(os.path.join(os.path.dirname(__file__), ".."))
# python/requirements.lock as the objects are measured with it: 0.4.0's (it moved past 0.3.1's with the security
# updates of 0.3.3 and 0.3.4, each its own release), with filelock raised to 4.3.3 in 0.6.0 for 30 advisories (its own
# commit; no other pin moved). The animal painter brings its own environment; a change to this lock is its own
# decision, never a side effect of the animals.
OBJECT_LOCK_SHA256 = "99779f9acfb572086ed53a1ceb5d07e91d01b1ba81d59ca3368f13f4eade9182"


def pins(path):
    found = {}
    with open(path) as file:
        lines = file.read().splitlines()
    for line in lines:
        match = re.match(r"^([A-Za-z0-9_.-]+)==([^ \\]+)", line)
        if match:
            found[match.group(1).lower().replace("_", "-")] = match.group(2)
    return found


class TheLock(unittest.TestCase):
    lock = os.path.join(PYTHON, "animal-painter.lock")

    def test_every_package_has_wheel_sums(self):
        with open(self.lock) as file:
            blocks = re.split(r"\n(?=[A-Za-z0-9_.-]+==)", file.read())
        packages = [b for b in blocks if re.match(r"[A-Za-z0-9_.-]+==", b)]
        self.assertGreater(len(packages), 10)
        for block in packages:
            self.assertRegex(block, r"--hash=sha256:[0-9a-f]{64}", block.split()[0])

    def test_the_named_packages_are_locked_at_the_measured_versions(self):
        named, locked = pins(os.path.join(PYTHON, "animal-painter.txt")), pins(self.lock)
        self.assertEqual({"torch": "2.10.0", "diffusers": "0.42.1", "transformers": "5.22.2"},
                         {k: named[k] for k in ("torch", "diffusers", "transformers")})
        for package, version in named.items():
            self.assertEqual(locked.get(package), version, package)

    def test_windows_lock_keeps_the_measured_versions(self):
        """Windows' lock (tools/ci/locks.py make animal-painter-windows-x86_64-cuda128): every package it shares with
        the measured lock at the same version, torch as PyTorch's CUDA 12.8 build of the same release, every wheel
        summed, and none of Linux's CUDA packages."""
        windows = os.path.join(PYTHON, "locks", "animal-painter-windows-x86_64-cuda128.lock")
        measured, locked = pins(self.lock), pins(windows)
        self.assertGreater(len(locked), 10)
        # Needed on Windows only (tqdm's terminal colours there), so not in Linux's measured lock.
        self.assertEqual(set(locked) - set(measured), {"colorama"})
        for package, version in locked.items():
            if package in measured:
                self.assertEqual(measured[package], version, package)
        with open(windows) as file:
            text = file.read()
        self.assertRegex(text, r"(?m)^torch @ https://download\.pytorch\.org/whl/cu128/torch-2\.10\.0%2Bcu128-cp311-"
                               r"cp311-win_amd64\.whl#sha256=[0-9a-f]{64}")
        self.assertFalse([p for p in locked if p.startswith(("nvidia-", "triton"))])
        for block in re.split(r"\n(?=[A-Za-z0-9_.-]+==)", text):
            if re.match(r"[A-Za-z0-9_.-]+==", block):
                self.assertRegex(block, r"--hash=sha256:[0-9a-f]{64}", block.split()[0])

    def test_the_object_lock_is_untouched(self):
        with open(os.path.join(PYTHON, "requirements.lock"), "rb") as file:
            self.assertEqual(hashlib.sha256(file.read()).hexdigest(), OBJECT_LOCK_SHA256)


if __name__ == "__main__":
    unittest.main()
