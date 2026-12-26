"""Start one fresh native process, watch it and return what was observed."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import time

from .common import read, require, router, sha

BUILD_FILE = "ssp_r2_r5_r8_build.json"
CONTROLLER_ALLOWANCE = 1024**3
RESERVE = 72.  # keeps the controller deadline outside every approved cap


@dataclass
class Run:
    """Times are parent monotonic seconds. Arrivals match events one to one."""
    began: float
    ended: float
    events: list
    arrivals: list
    reason: str | None = None
    exit_code: int | None = 0
    memory_bytes: int = 0
    well_formed: bool = True
    peak_rss_bytes: int | None = None
    stderr: str = ""
    directory: Path | None = None
    raw: dict = field(default_factory=dict)

    @property
    def wall(self):
        return self.ended - self.began

    def seal(self):
        """Hash the raw files. Called after the timer has stopped."""
        if self.directory is not None:
            self.raw = {name: sha(self.directory / name) for name in ("request.json", "stdout.jsonl", "stderr.txt")}


class Refused(RuntimeError):
    """The host cannot give the full agreed resources, so nothing may start."""


def full_grant_memory(limit):
    from campaign_resources import AdmissionError, CampaignMemory

    class FullGrant(CampaignMemory):
        def acquire(self, worker, requested):
            granted = super().acquire(worker, requested)
            if granted < requested:
                self.release(worker)
                raise AdmissionError("The full worker memory allowance is not available")
            return granted

    return FullGrant(limit + CONTROLLER_ALLOWANCE, workers=1)


class Tail:
    """Stamp each complete output line with the parent clock when it first appears."""

    def __init__(self, path, clock):
        self.path, self.clock, self.offset, self.arrivals = path, clock, 0, []

    def poll(self):
        try:
            with self.path.open("rb") as stream:
                stream.seek(self.offset)
                data = stream.read()
        except FileNotFoundError:
            return
        self.offset += len(data)
        self.arrivals.extend([self.clock()] * data.count(b"\n"))


class NativeWorker:
    def __init__(self, path, protocol):
        self.path = Path(path).resolve()
        require(self.path.is_file(), f"Native worker not found: {self.path}")
        self.command = [str(self.path)]
        self.sha256 = sha(self.path)
        self.build = read(self.path.with_name(BUILD_FILE))
        require(self.build["build_type"] == "Release", "The timed worker must be a Release build")
        self.protocol = protocol
        self.memory = full_grant_memory(protocol["worker_memory_bytes"])

    def preflight(self):
        from campaign_resources import AdmissionError
        token = object()
        try:
            self.memory.acquire(token, self.protocol["worker_memory_bytes"])
        except AdmissionError as error:
            raise Refused(f"Refusing to run with less than the agreed worker memory: {error}") from error
        self.memory.release(token)

    def run(self, request, directory, cap):
        from campaign_resources import AdmissionError
        targeted = router().targeted
        clock = time.monotonic
        budget = targeted.Budget(clock(), cap + RESERVE)
        budget.campaign_memory = self.memory
        directory = Path(directory)
        try:
            process = targeted.Process(self.command, directory, dict(request), cap, "STAGE_TIME_LIMIT", budget,
                                       self.protocol["worker_memory_bytes"])
        except AdmissionError as error:
            raise Refused(f"The agreed worker memory was not available at launch: {error}") from error
        child = process.child
        tail = Tail(process.output, clock)
        try:
            while (outcome := process.poll()) is None:
                tail.poll()
                time.sleep(min(.002, max(0., process.deadline - clock())))
        finally:
            process.stop()
        ended = clock()
        tail.poll()
        output = process.output.read_bytes()
        killed = process.exited_before_watchdog is None
        complete = output.count(b"\n") == len(outcome.events) and (killed or output.endswith(b"\n"))
        reason = outcome.reason
        if reason == "STAGE_TIME_LIMIT" and process.exited_before_watchdog not in (None, 0):
            reason = "PROCESS_ERROR"
        return Run(process.begun, ended, outcome.events, tail.arrivals[:len(outcome.events)], reason,
                   child.returncode if killed else process.exited_before_watchdog, process.memory_bytes, complete,
                   process.peak_tree_rss_bytes,
                   process.error.read_text(encoding="utf-8", errors="replace")[:4096],
                   directory)
