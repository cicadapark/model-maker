"""The animal painter's own process, without a card: what it accepts, what it writes and how it ends."""
import json
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

import model_maker

from model_maker import animal_painter_child as child

SETTINGS = json.load(open(os.path.join(os.path.dirname(model_maker.__file__), "animal_painter.json")))


def request(**changes):
    asked = {"format": 1, "weights": os.path.abspath("/models/animal-painter"), "settings": dict(SETTINGS),
             "pictures": [{"words": "a cat", "seed": 488600, "file": "488600.png"}]}
    asked.update(changes)
    return asked


class TheRequest(unittest.TestCase):
    def test_a_good_request_passes(self):
        self.assertEqual(child.checked_request(request())["pictures"][0]["seed"], 488600)

    def test_bad_requests_are_refused(self):
        bad = [
            request(format=2),
            {k: v for k, v in request().items() if k != "pictures"},
            request(weights="relative/folder"),
            request(settings=dict(SETTINGS, extra=1)),
            request(settings=dict(SETTINGS, use_prompt_enhancer=True)),
            request(settings=dict(SETTINGS, pipeline="SomeOtherPipeline")),
            request(pictures=[]),
            request(pictures=[{"words": "a cat", "seed": 1, "file": "../x.png"}]),
            request(pictures=[{"words": "a cat", "seed": 1, "file": "sub/x.png"}]),
            request(pictures=[{"words": "a cat", "seed": 1, "file": ".hidden.png"}]),
            request(pictures=[{"words": "a cat", "seed": 1, "file": "x.py"}]),
            request(pictures=[{"words": "a cat", "seed": "1", "file": "x.png"}]),
            request(pictures=[{"words": "a cat", "seed": True, "file": "x.png"}]),
            request(pictures=[{"words": " ", "seed": 1, "file": "x.png"}]),
            request(pictures=[{"words": "a cat", "seed": 1, "file": "x.png", "extra": 1}]),
            request(pictures=[{"words": "a cat", "seed": 1, "file": "x.png"},
                              {"words": "a dog", "seed": 2, "file": "x.png"}]),
        ]
        for asked in bad:
            with self.assertRaises(child.BadRequest, msg=json.dumps(asked)[:200]):
                child.checked_request(asked)


class TheEnding(unittest.TestCase):
    def setUp(self):
        self.work = tempfile.mkdtemp()
        self.out = os.path.join(self.work, "out")
        self.weights = os.path.join(self.work, "weights")
        os.makedirs(self.out)
        os.makedirs(self.weights)
        self.request = os.path.join(self.work, "request.json")
        with open(self.request, "w") as file:
            json.dump(request(weights=self.weights), file)

    def tearDown(self):
        shutil.rmtree(self.work)

    def run_child(self, painted):
        with mock.patch.object(child, "painted", painted):
            return child.main(["--request", self.request, "--out", self.out])

    def test_done_writes_the_result_last_and_leaves_no_part_file(self):
        def painted(asked, out):
            self.assertFalse(os.path.exists(os.path.join(out, "result.json")))
            child.written_whole(os.path.join(out, "488600.png"), lambda part: open(part, "wb").close())
            return {"format": 1, "pictures": []}
        self.assertEqual(self.run_child(painted), 0)
        self.assertEqual(sorted(os.listdir(self.out)), ["488600.png", child.PID_FILE, "result.json"])
        with open(os.path.join(self.out, child.PID_FILE)) as file:
            self.assertEqual(int(file.read()), os.getpid())

    def test_out_of_memory_and_other_failures_have_their_own_codes_and_no_result(self):
        class OutOfMemoryError(RuntimeError):
            pass

        def out_of_memory(asked, out):
            raise OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB")

        def broken(asked, out):
            raise ValueError("no such file")
        self.assertEqual(self.run_child(out_of_memory), child.OUT_OF_MEMORY)
        self.assertEqual(self.run_child(broken), child.FAILED)
        self.assertNotIn("result.json", os.listdir(self.out))

    def test_a_bad_request_paints_nothing(self):
        with open(self.request, "w") as file:
            json.dump(request(weights=self.weights, pictures=[{"words": "a", "seed": 1, "file": "../a.png"}]), file)
        self.assertEqual(self.run_child(lambda asked, out: self.fail("painted")), child.BAD_REQUEST)
        os.rmdir(self.weights)
        with open(self.request, "w") as file:
            json.dump(request(weights=self.weights), file)
        self.assertEqual(self.run_child(lambda asked, out: self.fail("painted")), child.BAD_REQUEST)


class ItsMemoryPeak(unittest.TestCase):
    def test_its_peak_is_read_on_this_system(self):
        peak = child.resident_peak_mb()
        self.assertIsInstance(peak, int)
        self.assertGreater(peak, 0)


class WhatThePainterPinned(unittest.TestCase):
    def test_the_host_allocators_peak_in_mib_or_none(self):
        torch = mock.Mock()
        torch.cuda.host_memory_stats.return_value = {"reserved_bytes.peak": 5 * 2 ** 20}
        self.assertEqual(child.pinned_peak_mb(torch), 5)
        torch.cuda.host_memory_stats.side_effect = AttributeError
        self.assertIsNone(child.pinned_peak_mb(torch))


class TheWindowsReserveCap(unittest.TestCase):
    """F-290: on Windows the child caps what PyTorch may reserve on the card; never on Linux."""

    def fake_torch(self, total_mib):
        calls = []
        cuda = mock.Mock(is_available=lambda: True,
                         get_device_properties=lambda index: mock.Mock(total_memory=total_mib * 2 ** 20),
                         set_per_process_memory_fraction=lambda fraction, index: calls.append((fraction, index)))
        return mock.Mock(cuda=cuda), calls

    def test_a_12_gb_card_on_windows_is_capped_at_the_reserve(self):
        torch, calls = self.fake_torch(12_288)
        fraction = child.capped_on_windows(torch, windows=True)
        self.assertAlmostEqual(fraction, round(child.WINDOWS_RESERVE_MIB / 12_288, 4))
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][1], 0)

    def test_never_on_linux_and_never_above_the_whole_card(self):
        torch, calls = self.fake_torch(12_288)
        self.assertIsNone(child.capped_on_windows(torch, windows=False))
        self.assertEqual(calls, [])
        small, _ = self.fake_torch(8_192)
        self.assertEqual(child.capped_on_windows(small, windows=True), 1.0)


class ItsImports(unittest.TestCase):
    def test_it_never_imports_model_maker(self):
        source = open(child.__file__).read()
        self.assertNotRegex(source, r"(?m)^\s*(from|import)\s+(model_maker|\.)")


if __name__ == "__main__":
    unittest.main()
