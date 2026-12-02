"""A kept record of the model files whose sha256 was checked against the registry, so a later run need not read them
all again. A cold fox spent 46 s to 142 s reading its models' files for their sums, by the disk.

A file is taken from the record only when its listed sum, size, change time, device, file id and (Linux, macOS)
status-change time are all as recorded, and the record is under 30 days old; otherwise it is read and summed as before.
Nothing is recorded before a full sum that matched the registry. A later change that keeps a file's size and change
time is caught on Linux and macOS by its status-change time; on Windows (no such time) only after 30 days or with
`--verify-full` (or MODEL_MAKER_VERIFY=full), which sums every file again (the record is filled again by the next run
without it). The record lives in the person's own state
folder, never in the models' folder, and a record that is a link, not the person's, or unreadable is ignored."""
import json
import os
import sys
import tempfile
import time

RECORD_NAME = "verified.json"
FORMAT = 1
MOST_AGE_S = 30 * 24 * 3600
# A file changed this recently may still be changing under the same times (git's "racy" rule): not recorded.
RACY_S = 2.0
FUTURE_S = 60
FULL_SETTING = "MODEL_MAKER_VERIFY"


def record_path(environ=None, windows=sys.platform == "win32"):
    """Where the record is kept: %LOCALAPPDATA%\\model-maker on Windows, else $XDG_STATE_HOME (or ~/.local/state)."""
    environ = os.environ if environ is None else environ
    if windows:
        base = environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), "AppData", "Local")
    else:
        base = environ.get("XDG_STATE_HOME") or os.path.join(os.path.expanduser("~"), ".local", "state")
    return os.path.join(base, "model-maker", RECORD_NAME)


def full_wanted(environ=None):
    """MODEL_MAKER_VERIFY=full: every file summed again, the record refreshed."""
    return (os.environ if environ is None else environ).get(FULL_SETTING, "").lower() == "full"


def file_key(path, windows=sys.platform == "win32"):
    """The facts a recorded file must still have, or None where they cannot be trusted (a file id or device of 0, as
    some network shares give)."""
    stat = os.stat(path)
    if not stat.st_ino or not stat.st_dev:
        return None
    key = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "dev": stat.st_dev, "ino": stat.st_ino}
    if not windows:  # on Windows st_ctime is the creation time, which a rewrite keeps
        key["ctime_ns"] = stat.st_ctime_ns
    return key


class Record:
    """The record, read once; `holds` and `remember` per file; `save` writes it back when something changed."""

    def __init__(self, path=None, now=time.time, windows=sys.platform == "win32"):
        self.path = path or record_path(windows=windows)
        self.now, self.windows = now, windows
        self.files, self.changed, self.hits = {}, False, 0
        self.files = self._read()

    def _read(self):
        try:
            if os.path.islink(self.path) or not os.path.isfile(self.path):
                return {}
            if hasattr(os, "getuid") and os.stat(self.path).st_uid != os.getuid():
                return {}
            with open(self.path, encoding="utf-8") as file:
                data = json.load(file)
        except (OSError, ValueError):
            return {}
        if not isinstance(data, dict) or data.get("format") != FORMAT or not isinstance(data.get("files"), dict):
            return {}
        return data["files"]

    def holds(self, path, listed):
        """Whether `path` was summed to `listed` before and is, by every fact kept, the same file since."""
        entry = self.files.get(os.path.realpath(path))
        if not isinstance(entry, dict) or entry.get("sha256") != listed:
            return False
        checked_at = entry.get("checked_at")
        # Not older than MOST_AGE_S, and not dated in the future beyond the second it is rounded to and a little clock
        # difference (FUTURE_S).
        if not isinstance(checked_at, (int, float)) or not -FUTURE_S <= self.now() - checked_at <= MOST_AGE_S:
            return False
        try:
            key = file_key(path, self.windows)
        except OSError:
            return False
        if key is None or {name: entry.get(name) for name in key} != key:
            return False
        self.hits += 1
        return True

    def remember(self, path, listed, key_before):
        """`path` was just summed to `listed` (its registry sum): recorded when its facts did not change while it was
        read and it was not changed in the last RACY_S seconds."""
        try:
            key = file_key(path, self.windows)
        except OSError:
            return
        changed_ns = max(key["mtime_ns"], key.get("ctime_ns", 0)) if key else 0
        if key is None or key != key_before or self.now() - changed_ns / 1e9 < RACY_S:
            return
        self.files[os.path.realpath(path)] = {"sha256": listed, "checked_at": round(self.now()), **key}
        self.changed = True

    def save(self):
        """Written whole (a temporary file, then replaced), the folder and the file for the person alone. A record that
        cannot be written is left as it was: the next run sums the files again."""
        if not self.changed:
            return
        folder = os.path.dirname(self.path)
        try:
            os.makedirs(folder, mode=0o700, exist_ok=True)
            handle, temporary = tempfile.mkstemp(prefix=".verified-", dir=folder)
            with os.fdopen(handle, "w", encoding="utf-8") as file:
                json.dump({"format": FORMAT, "files": self.files}, file)
            os.chmod(temporary, 0o600)
            os.replace(temporary, self.path)
            self.changed = False
        except OSError:
            pass
