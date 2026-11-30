"""The animal painter's environment: every package of its lock pinned with wheel sums, the versions its pictures were
measured with, and the object pipeline's own lock untouched by it."""
import hashlib
import os
import re
import unittest

PYTHON = os.path.normpath(os.path.join(os.path.dirname(__file__), ".."))
# python/requirements.lock as the objects are measured with it: 0.4.0's (it moved past 0.3.1's with the security
# updates of 0.3.3 and 0.3.4, each its own release). The animal painter brings its own environment; a change to this
# lock is its own decision, never a side effect of the animals.
OBJECT_LOCK_SHA256 = "1a04bde5515f8eb6f5e7f1ccbd376238fc296577a81939d27c0b4c30735ecd6c"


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

    def test_the_object_lock_is_untouched(self):
        with open(os.path.join(PYTHON, "requirements.lock"), "rb") as file:
            self.assertEqual(hashlib.sha256(file.read()).hexdigest(), OBJECT_LOCK_SHA256)


if __name__ == "__main__":
    unittest.main()
