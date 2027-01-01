"""Continue the Phase 4 campaign with the fewest jobs first. See CHANGE.md.

Only the order of the unfinished instances changes. The frozen package, the roster, the order of the six configurations
inside an instance, the limits and the models stay as they were.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from experiments.r2_r5_r8.common import ProtocolError
from experiments.phase4_hard_literature_v1 import adapter, journal, manifest, run


def ordered(root, entries):
    """Finished instances first (they are only checked), then by number of jobs, then in the original order."""
    def key(entry):
        done = (Path(root) / "instances" / entry["instance_id"] / "instance_complete.json").exists()
        return not done, entry["n"] if not done else 0, entry["roster_index"]
    return sorted(entries, key=key)


class BySize(run.Campaign):
    def __init__(self, root, protocol, entries, *rest, **options):
        super().__init__(root, protocol, ordered(root, entries), *rest, **options)

    def run(self):
        waiting = [e for e in self.entries if not (self.root / "instances" / e["instance_id"] / "instance_complete.json").exists()]
        journal.append(self.log, "ORDER", rule="fewest jobs first, then original order", session=self.session,
                       waiting=[e["instance_id"] for e in waiting])
        return super().run()


def resume():
    original, run.Campaign = run.Campaign, BySize
    try:
        return run.launch(True)
    finally:
        run.Campaign = original


def status(root=manifest.RESULTS):
    value = run.progress(root, manifest.load_protocol(), ordered(root, manifest.roster()))
    print(json.dumps(dict(value, running=run.is_running(root)), indent=2))
    return run.COMPLETE


def main(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("resume", "status"))
    try:
        return resume() if parser.parse_args(arguments).command == "resume" else status()
    except (ProtocolError, adapter.Blocker) as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        return run.BLOCKED


if __name__ == "__main__":
    sys.exit(main())
