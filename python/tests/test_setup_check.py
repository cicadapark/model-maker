"""`./setup.sh --check-only` on the computer's memory: "ok" from MEMORY_GOOD_GIB, "try it" from MEMORY_LEAST_GIB, and
below that a missing thing (it is counted, so the check exits 1)."""

import os
import re
import subprocess
import tempfile
import unittest

REPOSITORY = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", ".."))
SETUP = os.path.join(REPOSITORY, "setup.sh")
GIB_IN_KB = 1024 * 1024
# setup.sh is the Linux and macOS setup (Windows has the launcher's own check); these tests run it under bash with
# stand-in programs put first on a ":"-joined PATH, which Windows cannot do.
runs_setup_sh = unittest.skipIf(os.name == "nt", "runs setup.sh under bash with POSIX stand-ins; not on Windows")


def figure(name):
    with open(SETUP) as file:
        return int(re.search(rf"^readonly {name}=(\d+)\b", file.read(), re.M).group(1))


def memory_row(total_kb, card_mib=16384):
    """The check's row about memory, and its whole output, on a computer with `total_kb` of memory and a card of
    `card_mib` (16 GB unless said)."""
    with tempfile.TemporaryDirectory() as folder:
        meminfo = os.path.join(folder, "meminfo")
        with open(meminfo, "w") as file:
            file.write(f"MemTotal:       {total_kb} kB\nMemFree:         1024 kB\n")
        done = subprocess.run(["bash", SETUP, "--check-only"], capture_output=True, text=True, timeout=120,
                              env={**os.environ, "SETUP_MEMINFO": meminfo, "SETUP_CARD_MIB": str(card_mib)})
    rows = {line[:22].strip(): line[68:].strip() for line in done.stdout.splitlines() if line.startswith("Memory")}
    return rows, done.stdout


class Memory(unittest.TestCase):
    def test_the_figures_are_what_the_pipeline_runs_with(self):
        # docs/setup.md: 24 GB or more of the computer's memory with a 16 GB card, 32 GB with a 12 GB card (16 GB
        # to try).
        self.assertEqual(figure("MEMORY_GOOD_GIB"), 24)
        self.assertEqual(figure("MEMORY_GOOD_GIB_SMALL_CARD"), 32)
        self.assertEqual(figure("MEMORY_LEAST_GIB"), 16)

    @runs_setup_sh
    def test_enough_memory_is_ok(self):
        rows, output = memory_row(figure("MEMORY_GOOD_GIB") * GIB_IN_KB)
        self.assertEqual(rows["Memory"], "ok", output)
        self.assertEqual(list(rows), ["Memory"], "one row about memory")

    @runs_setup_sh
    def test_between_the_two_says_try_it(self):
        rows, _ = memory_row(figure("MEMORY_GOOD_GIB") * GIB_IN_KB - 1)
        self.assertTrue(rows["Memory"].startswith("try it"), rows)

    @runs_setup_sh
    def test_a_12_gb_card_asks_for_more(self):
        rows, _ = memory_row(figure("MEMORY_GOOD_GIB") * GIB_IN_KB, card_mib=12288)
        self.assertTrue(rows["Memory"].startswith("try it (32 GB"), rows)
        rows, output = memory_row(figure("MEMORY_GOOD_GIB_SMALL_CARD") * GIB_IN_KB, card_mib=12288)
        self.assertEqual(rows["Memory"], "ok", output)

    @runs_setup_sh
    def test_too_little_is_missing(self):
        rows, _ = memory_row(figure("MEMORY_LEAST_GIB") * GIB_IN_KB - 1)
        self.assertIn("MISSING", rows["Memory"])
        self.assertIn(f"at least {figure('MEMORY_LEAST_GIB')} GB", rows["Memory"])


STUB_TESSERACT = """#!/bin/bash
case "$1" in
    --version) printf '%b' "$STUB_VERSION_OUT"; printf '%b' "$STUB_VERSION_ERR" >&2; exit "${STUB_VERSION_CODE:-0}" ;;
    --list-langs) printf 'List of available languages in "/stub/" (2):\\n%b' "$STUB_LANGUAGES" ;;
esac
"""


def tesseract_row(version_out="", version_err="", version_code=0, languages="eng\\nosd\\n"):
    """The check's row about tesseract (what it found, its result) with a stand-in tesseract first on the PATH, and the
    whole output."""
    with tempfile.TemporaryDirectory() as folder:
        stub = os.path.join(folder, "tesseract")
        with open(stub, "w") as file:
            file.write(STUB_TESSERACT)
        os.chmod(stub, 0o755)
        done = subprocess.run(["bash", SETUP, "--check-only"], capture_output=True, text=True, timeout=120,
                              env={**os.environ, "PATH": f"{folder}:{os.environ['PATH']}",
                                   "STUB_VERSION_OUT": version_out, "STUB_VERSION_ERR": version_err,
                                   "STUB_VERSION_CODE": str(version_code), "STUB_LANGUAGES": languages})
    rows = [(line[23:67].strip(), line[68:].strip()) for line in done.stdout.splitlines()
            if line[:22].strip() == "tesseract"]
    return rows, done.stdout + done.stderr


@runs_setup_sh
class Tesseract(unittest.TestCase):
    """The optional tesseract row never ends the check (set -e, pipefail), and says whether it can be used: version 5 or
    newer with its English data (the 0.2.0 review, defect 4 and missing test 9)."""

    def assert_row(self, rows, output, found, result):
        self.assertEqual(len(rows), 1, output)
        self.assertEqual(rows[0][0], found, output)
        self.assertTrue(rows[0][1].startswith(result), rows)
        # The check went on to its table's end and its verdict.
        self.assertIn("git", output)

    def test_a_version_that_prints_nothing_is_unknown(self):
        self.assert_row(*tesseract_row(), "tesseract (version unknown)", "optional, not used (no version found)")

    def test_a_version_that_fails_is_unknown(self):
        self.assert_row(*tesseract_row(version_code=1), "tesseract (version unknown)",
                        "optional, not used (no version found)")

    def test_version_4_is_too_old(self):
        self.assert_row(*tesseract_row(version_err="tesseract 4.1.1\\n leptonica-1.82.0\\n"), "tesseract 4.1.1",
                        "optional, not used (too old)")

    def test_version_5_without_english_data_is_not_used(self):
        self.assert_row(*tesseract_row(version_out="tesseract 5.3.0\\n", languages="osd\\n"),
                        "tesseract 5.3.0, no English data", "optional, not used")

    def test_version_5_with_english_data_is_ok(self):
        rows, output = tesseract_row(version_out="tesseract 5.5.0\\n leptonica-1.86.0\\n")
        self.assert_row(rows, output, "tesseract 5.5.0", "ok")
        self.assertEqual(rows[0][1], "ok")


STUB_NVIDIA_SMI = """#!/bin/bash
case "$1" in
    --query-gpu=*) echo "NVIDIA GeForce RTX 3080 Laptop GPU, 16384" ;;
    *) printf '%s\\n' "$STUB_HEADER" ;;
esac
"""


def cuda_row(header):
    """The check's CUDA row (what it found, its result) with a stand-in nvidia-smi that prints `header`."""
    with tempfile.TemporaryDirectory() as folder:
        stub = os.path.join(folder, "nvidia-smi")
        with open(stub, "w") as file:
            file.write(STUB_NVIDIA_SMI)
        os.chmod(stub, 0o755)
        done = subprocess.run(["bash", SETUP, "--check-only"], capture_output=True, text=True, timeout=120,
                              env={**os.environ, "PATH": f"{folder}:{os.environ['PATH']}", "STUB_HEADER": header})
    rows = [(line[23:67].strip(), line[68:].strip()) for line in done.stdout.splitlines()
            if line[:22].strip() == "CUDA"]
    return rows, done.stdout + done.stderr


@runs_setup_sh
class Cuda(unittest.TestCase):
    """The driver's CUDA version from nvidia-smi's header, in both of the forms drivers print."""

    def test_the_cuda_version_line(self):
        rows, output = cuda_row("| NVIDIA-SMI 580.95.05    Driver Version: 580.95.05    CUDA Version: 13.0     |")
        self.assertEqual(rows, [("13.0 (driver)", "ok")], output)

    def test_the_cuda_umd_version_line(self):
        # NVIDIA's Windows driver 621.40 in the Windows test of 26 November 2026: no "CUDA Version:" there.
        rows, output = cuda_row("NVIDIA-SMI 621.40 KMD Version: 621.40  CUDA UMD Version: 13.5")
        self.assertEqual(rows, [("13.5 (driver)", "ok")], output)

    def test_no_version_is_missing(self):
        rows, output = cuda_row("NVIDIA-SMI has failed")
        self.assertEqual(len(rows), 1, output)
        self.assertEqual(rows[0][0], "not reported")
        self.assertIn("MISSING", rows[0][1])


if __name__ == "__main__":
    unittest.main()


@runs_setup_sh
class Animals(unittest.TestCase):
    """Animals are set up only when asked for: the check says so, and nothing animal is made or fetched by default."""

    def test_the_check_has_an_animals_row_that_counts_nothing_missing(self):
        done = subprocess.run(["bash", SETUP, "--check-only"], capture_output=True, text=True, timeout=120)
        rows = [line for line in done.stdout.splitlines() if line.startswith("animals")]
        self.assertEqual(len(rows), 1, done.stdout)
        self.assertNotIn("MISSING", rows[0])

    def test_a_default_setup_makes_no_second_environment_and_fetches_no_animal_file(self):
        with open(SETUP) as file:
            script = file.read()
        self.assertIn("\nanimals=0\n", script)
        # The second environment and the animal painter's download each only behind the option.
        self.assertRegex(script, r'if \[ "\$animals" -eq 1 \]; then\n\s+step "The animal painter\'s environment')
        self.assertRegex(script, r'\[ "\$animals" -eq 1 \] && args\+=\(--with animals\)')
        self.assertEqual(script.count("install_animal_environment"), 2)  # its definition and its one call

    def test_animals_without_the_question_judge_is_refused(self):
        done = subprocess.run(["bash", SETUP, "--with-animals", "--without-question-judge", "--check-only"],
                              capture_output=True, text=True, timeout=60)
        self.assertEqual(done.returncode, 2)
        self.assertIn("--with-animals needs the question judge", done.stderr)

    def test_the_second_picture_s_model_only_behind_its_own_option(self):
        with open(SETUP) as file:
            script = file.read()
        self.assertIn("\ntwo_pictures=0\n", script)
        self.assertIn("--with-two-pictures) animals=1; two_pictures=1 ;;", script)
        self.assertRegex(script, r'\[ "\$two_pictures" -eq 1 \] && args\+=\(two-pictures\)')
        done = subprocess.run(["bash", SETUP, "--with-two-pictures", "--without-question-judge", "--check-only"],
                              capture_output=True, text=True, timeout=60)
        self.assertEqual(done.returncode, 2)
