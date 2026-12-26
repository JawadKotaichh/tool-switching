"""Append-only campaign journal with a hash chain, plus the timing locks."""
from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import tempfile

from .common import ProtocolError, digest, loads, require, sha_bytes

GENESIS = "0" * 64
HOST_LOCK = Path(tempfile.gettempdir()) / "ssp-r2-r5-r8-timing.lock"


@contextmanager
def exclusive(path):
    """Hold a lock that the system releases even if this process dies."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        try:
            if os.name == "nt":
                import msvcrt
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise ProtocolError(f"Another timed run holds the lock: {path}") from error
        try:
            yield
        finally:
            if os.name == "nt":
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)


class Journal:
    """Each line commits to every earlier line. A torn last line was never committed."""

    def __init__(self, path):
        self.path = Path(path)
        self.entries, self.head = [], GENESIS
        data = self.path.read_bytes() if self.path.exists() else b""
        committed, newline, tail = data.rpartition(b"\n")
        for number, line in enumerate(committed.split(b"\n") if newline else ()):
            entry = loads(line)
            body = {key: value for key, value in entry.items() if key != "sha256"}
            require(set(entry) == {"seq", "previous", "kind", "data", "sha256"} and entry["seq"] == number
                    and entry["previous"] == self.head and entry["sha256"] == digest(body),
                    f"Journal is damaged at line {number + 1}")
            self.entries.append(entry)
            self.head = entry["sha256"]
        self.tail = tail

    def repair(self):
        """Keep a torn tail for inspection, then continue from the last commit."""
        if self.tail:
            keep = self.path.with_name(f"{self.path.name}.torn-{len(self.entries)}-{sha_bytes(self.tail)[:12]}")
            keep.write_bytes(self.tail)
            with self.path.open("r+b") as stream:
                stream.truncate(self.path.stat().st_size - len(self.tail))
                stream.flush()
                os.fsync(stream.fileno())
            self.tail = b""

    def append(self, kind, data):
        require(not self.tail, "Journal has an unrepaired partial line")
        body = dict(seq=len(self.entries), previous=self.head, kind=kind, data=data)
        entry = dict(body, sha256=digest(body))
        line = json.dumps(entry, sort_keys=True, separators=(",", ":"), allow_nan=False).encode() + b"\n"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("ab") as stream:
            stream.write(line)
            stream.flush()
            os.fsync(stream.fileno())
        entry = loads(line)
        self.entries.append(entry)
        self.head = entry["sha256"]
        return entry

    def of(self, kind):
        return [entry["data"] for entry in self.entries if entry["kind"] == kind]
