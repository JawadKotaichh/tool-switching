"""Command line. Only the static commands do anything without a human authorization file."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .common import Blocked, ProtocolError, digest, freeze, require


def show(value):
    print(json.dumps(value, indent=2, sort_keys=True))


def prepare_external(args):
    from . import external
    require(args.archive or args.download, "Give --archive PATH or --download")
    archive = external.cache_archive(args.archive) if args.archive else external.download()
    show(dict(external.prepare(archive), solver_used=False))


def verify_external(_):
    from . import external
    show(dict(external.verify(), status="pass", solver_used=False))


def verify_rosters(args):
    from . import rosters
    require(args.rosters, "No corrected classical roster was supplied. Final and validation runs stay blocked.", Blocked)
    entries = rosters.load_classical(args.rosters)
    rosters.check_contents(entries, rosters.ExternalGuard.frozen(), "a classical roster")
    counts = {}
    for entry in entries:
        counts[entry["role"]] = counts.get(entry["role"], 0) + 1
    show(dict(status="pass", roles=counts))


def plan(args):
    from . import campaign, plans
    from .protocol import load
    protocol = load()
    value = plans.build(args.mode, args.rosters, args.models, protocol)
    freeze(args.output, value)
    show(dict(plan_sha256=value["plan_sha256"], schedule_sha256=value["schedule_sha256"], runs=len(value["items"]),
              sources_sha256=digest(campaign.source_digests()),
              environment_sha256=digest(campaign.environment(protocol)), solver_used=False))


def run_validation(args):
    from .release import run_validation as start
    show(dict(result_index=str(start(args.plan, args.authorization))))


def run_final(args):
    from .release import run_final as start
    show(dict(result_index=str(start(args.plan, args.release))))


def select_thresholds(args):
    from .protocol import load
    from .selection import select
    value = select(args.validation_result_index, load())
    freeze(args.output, value)
    show(dict(selected=value["selected"]))


def summarize(args):
    from .protocol import load
    from .summary import summarize as build
    value = build(args.result_index, load())
    freeze(args.output, value)
    show(dict(complete=value["complete"], contrasts=len(value["contrasts"])))


def parser():
    result = argparse.ArgumentParser(prog="python -m experiments.r2_r5_r8", description=__doc__)
    commands = result.add_subparsers(dest="command", required=True)

    def add(function, help_text, *options):
        command = commands.add_parser(function.__name__.replace("_", "-"), help=help_text, description=help_text)
        for name, settings in options:
            command.add_argument(name, **settings)
        command.set_defaults(function=function)

    needed = dict(type=Path, required=True)
    add(prepare_external, "Convert and audit the public dataset. Runs no solver.",
        ("--archive", dict(type=Path)), ("--download", dict(action="store_true")))
    add(verify_external, "Rebuild and check the frozen dataset. Runs no solver.")
    add(verify_rosters, "Check an approved classical roster.", ("--rosters", dict(type=Path)))
    add(plan, "Write a frozen run schedule. Runs no solver.",
        ("--mode", dict(choices=("validation", "final", "matched"), required=True)),
        ("--rosters", needed), ("--models", needed), ("--output", needed))
    add(run_validation, "Run a validation plan. Needs a human authorization file.",
        ("--plan", needed), ("--authorization", needed))
    add(select_thresholds, "Choose thresholds from complete validation results.",
        ("--validation-result-index", needed), ("--output", needed))
    add(run_final, "Run a final or matched plan. Needs a human release file.", ("--plan", needed), ("--release", needed))
    add(summarize, "Aggregate results and report the fixed contrasts.", ("--result-index", needed), ("--output", needed))
    return result


def main(arguments=None):
    args = parser().parse_args(arguments)
    try:
        args.function(args)
    except Blocked as error:
        show(dict(status="blocked", reason=str(error)))
        return 3
    except (ProtocolError, OSError, KeyError, TypeError) as error:
        print(f"error: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
    return 0
