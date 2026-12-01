"""Command line for the local and PBS entry points."""

import argparse
import json
import logging
from pathlib import Path

import yaml

from . import execution
from .config import load_config


def main(argv=None):
    parser = argparse.ArgumentParser(prog="cascade-postselection", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for action in ("validate", "build", "sample", "decode", "run"):
        command = sub.add_parser(action)
        command.add_argument("config", type=Path)
        command.add_argument("--output", type=Path, help="override output directory relative to the calling directory")
        if action == "decode":
            command.add_argument("--samples", required=True, type=Path)
    command = sub.add_parser("resume")
    command.add_argument("directory", type=Path)
    command.add_argument("--config", type=Path, help="compatible config override, e.g. worker count")
    command = sub.add_parser("analyze")
    command.add_argument("directory", type=Path)
    command.add_argument("--acceptance", type=float, nargs="+")
    command.add_argument("--threshold", type=float, nargs="+")
    command.add_argument("--no-plots", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        if args.command == "analyze":
            from .analysis import analyze
            analyze(args.directory, acceptance=args.acceptance, thresholds=args.threshold, make_plots=not args.no_plots)
            print(args.directory / "analysis.json")
            return 0
        config = load_config(args.config) if args.config else None
        if getattr(args, "output", None):
            config["output"]["directory"] = str(args.output.resolve())
        if args.command == "resume":
            root = execution.resume(args.directory, config)
        elif args.command == "validate":
            print(json.dumps(execution.validate(config).metadata(), indent=2))
            return 0
        elif args.command == "decode":
            root = execution.decode(config, args.samples)
        else:
            root = getattr(execution, args.command)(config)
    except (OSError, ValueError, RuntimeError, TypeError, yaml.YAMLError) as error:
        parser.exit(1, f"cascade-postselection: {error}\n")
    print(root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
