"""Durable, write-once results. JSON files are the only source of truth; every CSV is derived from them."""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import time

from experiments.r2_r5_r8.common import ProtocolError, digest, dumps, loads, require, sha

SCHEMA = 1
TERMINAL = ("PREPROCESS_PROVEN", "PROVEN", "TIME_LIMIT_PREPROCESS", "TIME_LIMIT_FINAL", "RESOURCE_LIMIT", "ERROR")
PREPROCESS_TERMINAL = ("PREPROCESS_PROVEN", "TIME_LIMIT_PREPROCESS", "RESOURCE_LIMIT", "ERROR", "ROUTE_ELIGIBLE")


class Corrupt(ProtocolError):
    """A committed record does not match its hashes. Stop with the evidence; never overwrite it."""


def replace(source, target):
    """Atomic rename. Windows gets write-through and a short retry against scanners that hold the file."""
    for attempt in range(40):
        try:
            if os.name == "nt":
                import ctypes
                move = ctypes.WinDLL("kernel32", use_last_error=True).MoveFileExW
                if not move(str(source), str(target), 0x1 | 0x8):
                    raise ctypes.WinError(ctypes.get_last_error())
            else:
                os.replace(source, target)
                folder = os.open(Path(target).parent, os.O_RDONLY)
                try:
                    os.fsync(folder)
                finally:
                    os.close(folder)
            return
        except PermissionError:
            if attempt == 39:
                raise
            time.sleep(.05)


def write(path, content):
    path = Path(path)
    data = content if isinstance(content, bytes) else dumps(content)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def write_once(path, content):
    require(not Path(path).exists(), f"Refusing to overwrite a committed file: {path}", Corrupt)
    write(path, content)


def append(path, event, **data):
    """The campaign event log. It explains history; results never depend on it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    row = dict(event=event, utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), pid=os.getpid(), **data)
    torn = path.exists() and path.stat().st_size and path.read_bytes()[-1:] != b"\n"
    with path.open("ab") as stream:
        stream.write((b"\n" if torn else b"") + json.dumps(row, sort_keys=True).encode() + b"\n")
        stream.flush()
        os.fsync(stream.fileno())


def seal(result):
    require("payload_sha256" not in result, "Result is already sealed")
    return dict(result, payload_sha256=digest(result))


def check_result(folder, key):
    """Return a fully valid stored attempt, or raise Corrupt."""
    folder = Path(folder)
    try:
        result = loads((folder / "result.json").read_bytes())
        body = {k: v for k, v in result.items() if k != "payload_sha256"}
        require(result.get("payload_sha256") == digest(body), "payload hash")
        require(result["schema_version"] == SCHEMA and result["key"] == key, "run key or schema")
        for name, value in result["raw_sha256"].items():
            require(sha(folder / name) == value, f"raw file {name}")
        return result
    except (OSError, KeyError, TypeError, ProtocolError) as error:
        raise Corrupt(f"Damaged record in {folder}: {error}") from error


class Slot:
    """All attempts of one run key and its single committed pointer."""

    def __init__(self, folder, key):
        self.folder, self.key = Path(folder), key
        self.pointer = self.folder / "complete.json"

    def attempts(self):
        root = self.folder / "attempts"
        return sorted(p for p in root.iterdir() if p.is_dir()) if root.is_dir() else []

    def new_attempt(self):
        number = max((int(p.name.split("-")[1]) for p in self.attempts()), default=0) + 1
        folder = self.folder / "attempts" / f"attempt-{number:03d}"
        folder.mkdir(parents=True)
        return folder

    def store(self, folder, result):
        write_once(Path(folder) / "result.json", seal(dict(result, schema_version=SCHEMA, key=self.key, attempt=folder.name)))
        return check_result(folder, self.key)

    def commit(self, folder, extra=None):
        """Pointer last, and only to a terminal result that was just read back and checked."""
        result = check_result(folder, self.key)
        require(result["terminal"] is True, "Only a terminal result can be committed", Corrupt)
        write_once(self.pointer, dict(schema_version=SCHEMA, key=self.key, attempt=folder.name,
                                      result_sha256=sha(folder / "result.json"), status=result["status"], **(extra or {})))
        return self.load()

    def load(self):
        """The committed result, or None when nothing is committed yet."""
        if not self.pointer.exists():
            return None
        try:
            pointer = loads(self.pointer.read_bytes())
            require(pointer["schema_version"] == SCHEMA and pointer["key"] == self.key, "pointer key")
            folder = self.folder / "attempts" / pointer["attempt"]
            require(sha(folder / "result.json") == pointer["result_sha256"], "result hash")
            require(all(sha(self.folder / name) == value for name, value in pointer.get("files", {}).items()), "linked file hash")
        except (OSError, KeyError, TypeError, ProtocolError) as error:
            raise Corrupt(f"Damaged pointer {self.pointer}: {error}") from error
        result = check_result(folder, self.key)
        require(result["terminal"] is True and result["status"] == pointer["status"], f"Pointer status differs: {self.pointer}", Corrupt)
        return result

    def recover(self, extra=None):
        """After a crash: finish a commit whose result is complete, and mark every other open attempt interrupted.

        Returns (committed result or None, number of earlier transient failures)."""
        done, failures = self.load(), 0
        for folder in self.attempts():
            stored = folder / "result.json"
            if stored.exists():
                try:
                    result = check_result(folder, self.key)
                except Corrupt as error:
                    if done and done["attempt"] == folder.name:
                        raise
                    self.interrupt(folder, f"Unusable partial result: {error}")
                    continue
                if result["terminal"] and done is None:
                    done = self.commit(folder, extra(result) if extra else None)
                failures += not result["terminal"]
            elif not (folder / "interrupted.json").exists():
                self.interrupt(folder, "The session ended before this attempt finished")
        return done, failures

    @staticmethod
    def interrupt(folder, reason, **facts):
        path = Path(folder) / "interrupted.json"
        if not path.exists():
            write(path, dict(status="INTERRUPTED", reason=reason, **facts))
