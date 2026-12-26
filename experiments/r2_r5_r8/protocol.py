"""The frozen R5/R8 protocol. protocol.json is the only source of these values."""
from __future__ import annotations

from dataclasses import dataclass
import os

from .common import PACKAGE, STUDY, loads, require, router, sha_bytes

PATH = PACKAGE / "protocol.json"
SHA256 = "e9d970ad970bf8982be3acc1b94c70a38520b9b49ff78eed0bb0e7a4f330b38f"
TEST_ONLY = "TEST_ONLY"


@dataclass(frozen=True)
class Protocol:
    values: dict
    sha256: str
    test_only: bool = False

    def __getitem__(self, name):
        return self.values[name]

    @property
    def repetitions(self):
        return range(1, self["repetitions"] + 1)

    @property
    def thresholds(self):
        return tuple(self["threshold_order"])

    @property
    def preprocessing_cap(self):
        return self["preprocessing_cap_seconds"]

    def final_cap(self, jobs):
        require(type(jobs) is int and jobs > 0, "Invalid job count")
        return next(row["seconds"] for row in self["final_caps"]
                    if row["max_jobs"] is None or jobs <= row["max_jobs"])

    def margin(self, cap):
        rule = self["native_margin"]
        return min(rule["max_seconds"], cap * rule["cap_fraction"])

    def native_cap(self, cap):
        return cap - self.margin(cap)


def load():
    data = PATH.read_bytes()
    require(sha_bytes(data) == SHA256, "protocol.json differs from the frozen protocol")
    protocol = Protocol(loads(data), SHA256)
    canonical = router()
    require(protocol["published_threshold"] == canonical.PAPER_DELTA
            and protocol["short_stage_seconds"] == canonical.PAPER_T_MAX
            and protocol["hgs"] == canonical.HGS_DEFAULTS and protocol["memo_entry_limit"] == canonical.MEMO_LIMIT,
            "Canonical router settings no longer match the protocol")
    return protocol


def for_tests(**changes):
    """A reduced protocol for software fixtures. Production entry points refuse it."""
    values = {**loads(PATH.read_bytes()), **changes}
    return Protocol(values, f"{TEST_ONLY}:{sha_bytes(repr(sorted(values.items())).encode())}", True)


def set_threads(protocol):
    os.environ.update(protocol["thread_environment"])


def timing_safety():
    """The historical sleep and watchdog checks, loaded from their archived file."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("ssp_timing_safety", STUDY / "timing_safety.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
