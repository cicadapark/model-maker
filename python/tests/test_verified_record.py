import hashlib
import json
import os
import tempfile
import time
import unittest
from unittest import mock

from model_maker import registry, verified_record


class TheVerifiedRecord(unittest.TestCase):
    """Files summed before and unchanged since are not read again."""

    def setUp(self):
        self.work = tempfile.mkdtemp()
        self.addCleanup(lambda: __import__("shutil").rmtree(self.work, ignore_errors=True))
        self.file = os.path.join(self.work, "weights.bin")
        with open(self.file, "wb") as file:
            file.write(b"weights" * 1000)
        old = time.time() - 60
        os.utime(self.file, (old, old))
        self.sum = hashlib.sha256(b"weights" * 1000).hexdigest()
        self.path = os.path.join(self.work, "state", "model-maker", "verified.json")

    # Summed a little after the file was last changed (a model file sits untouched): the record refuses a file changed
    # in the last RACY_S seconds, by its change time or its status-change time, and utime cannot set the second.
    later = staticmethod(lambda: time.time() + 10)

    def summed_and_kept(self):
        record = verified_record.Record(self.path, now=self.later)
        record.remember(self.file, self.sum, verified_record.file_key(self.file))
        record.save()
        return verified_record.Record(self.path, now=self.later)

    def test_a_file_summed_before_and_unchanged_is_taken_from_the_record(self):
        again = self.summed_and_kept()
        again.now = self.later
        self.assertTrue(again.holds(self.file, self.sum))
        self.assertEqual(again.hits, 1)
        if os.name != "nt":  # Windows reports its own permission bits
            self.assertEqual(os.stat(self.path).st_mode & 0o777, 0o600)

    def test_another_sum_new_bytes_or_age_mean_summing_again(self):
        again = self.summed_and_kept()
        self.assertFalse(again.holds(self.file, "0" * 64))
        with open(self.file, "ab") as file:
            file.write(b"!")
        self.assertFalse(again.holds(self.file, self.sum))
        later = verified_record.Record(self.path, now=lambda: time.time() + verified_record.MOST_AGE_S + 1)
        self.assertFalse(later.holds(self.file, self.sum))

    @unittest.skipIf(os.name == "nt", "the status-change time is Linux's and macOS's")
    def test_bytes_changed_with_the_old_times_put_back_are_caught(self):
        again = self.summed_and_kept()
        stat = os.stat(self.file)
        with open(self.file, "r+b") as file:
            file.write(b"X")
        os.utime(self.file, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        self.assertEqual(os.stat(self.file).st_size, stat.st_size)
        self.assertFalse(again.holds(self.file, self.sum))

    def test_a_file_changed_just_now_or_while_read_is_not_recorded(self):
        record = verified_record.Record(self.path)
        key = verified_record.file_key(self.file)
        os.utime(self.file)  # changed now
        record.remember(self.file, self.sum, verified_record.file_key(self.file))
        record.remember(self.file, self.sum, key)
        self.assertFalse(record.changed)

    def test_a_record_dated_in_the_future_is_not_trusted(self):
        record = verified_record.Record(self.path)
        record.remember(self.file, self.sum, verified_record.file_key(self.file))
        record.save()
        earlier = verified_record.Record(self.path, now=lambda: time.time() - 3600)  # an hour before the record
        self.assertFalse(earlier.holds(self.file, self.sum))

    def test_a_damaged_linked_or_foreign_record_is_ignored(self):
        os.makedirs(os.path.dirname(self.path))
        with open(self.path, "w") as file:
            file.write("{not json")
        self.assertEqual(verified_record.Record(self.path).files, {})
        os.remove(self.path)
        real = os.path.join(self.work, "elsewhere.json")
        with open(real, "w") as file:
            json.dump({"format": 1, "files": {os.path.realpath(self.file): {"sha256": self.sum}}}, file)
        os.symlink(real, self.path)
        self.assertEqual(verified_record.Record(self.path).files, {})

    def test_a_file_id_of_zero_is_never_recorded(self):
        with mock.patch.object(verified_record.os, "stat", return_value=mock.Mock(st_ino=0, st_dev=5, st_size=1,
                                                                                  st_mtime_ns=1, st_ctime_ns=1)):
            self.assertIsNone(verified_record.file_key(self.file))

    def test_verify_folder_reads_a_recorded_file_only_once(self):
        listed = {"weights.bin": self.sum}
        reads = []
        real_sum = registry.sha256_of

        def counted(path):
            reads.append(path)
            return real_sum(path)

        with mock.patch.object(registry, "listed_sums", return_value=listed), \
                mock.patch.object(registry, "listed_files", return_value=[(self.file, self.sum)]), \
                mock.patch.object(registry, "sha256_of", side_effect=counted):
            record = verified_record.Record(self.path, now=self.later)
            registry.verify_folder("m", self.work, record=record)
            record.save()
            registry.verify_folder("m", self.work, record=verified_record.Record(self.path, now=self.later))
        self.assertEqual(len(reads), 1)

    def test_where_the_record_lives_and_the_full_setting(self):
        self.assertEqual(verified_record.record_path({"XDG_STATE_HOME": "/s"}, windows=False),
                         os.path.join("/s", "model-maker", "verified.json"))
        self.assertEqual(verified_record.record_path({"LOCALAPPDATA": "C:/L"}, windows=True),
                         os.path.join("C:/L", "model-maker", "verified.json"))
        self.assertTrue(verified_record.full_wanted({"MODEL_MAKER_VERIFY": "full"}))
        self.assertFalse(verified_record.full_wanted({}))


if __name__ == "__main__":
    unittest.main()
