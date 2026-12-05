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
    for action in ("prepare-window", "run-window", "train-window"):
        command = sub.add_parser(action)
        command.add_argument("config", type=Path)
    for action in ("freeze-window", "evaluate-window"):
        command = sub.add_parser(action)
        command.add_argument("directory", type=Path)
        command.add_argument("--policy", type=Path, required=True)
        if action == "evaluate-window":
            command.add_argument("--output", type=Path, required=True)
    command = sub.add_parser("resume")
    command.add_argument("directory", type=Path)
    command.add_argument("--config", type=Path, help="compatible config override, e.g. worker count")
    command = sub.add_parser("analyze")
    command.add_argument("directory", type=Path)
    command.add_argument("--acceptance", type=float, nargs="+")
    command.add_argument("--threshold", type=float, nargs="+")
    command.add_argument("--no-plots", action="store_true")
    command.add_argument("--plot-config", type=Path, help="display-only publication style YAML")
    command = sub.add_parser("plot", help="regenerate publication figures from an existing analysis.json")
    command.add_argument("directory", type=Path)
    command.add_argument("--plot-config", type=Path)
    command = sub.add_parser("plot-sweep", help="plot physical error rates from saved run summaries")
    command.add_argument("sweep", type=Path)
    command = sub.add_parser("check-plotting", help="verify headless TeX and PNG export on a synthetic figure")
    command.add_argument("--output", type=Path, default=Path("runs/plotting_check"))
    command.add_argument("--plot-config", type=Path)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        if args.command in ("prepare-window", "run-window"):
            from .open_window import dispatch
            print(dispatch(args))
            return 0
        if args.command in ("freeze-window", "evaluate-window"):
            from .window_analysis import dispatch
            print(dispatch(args))
            return 0
        if args.command == "train-window":
            from .window_training import train
            print(train(args.config))
            return 0
        if args.command == "analyze":
            from .analysis import analyze
            analyze(args.directory, acceptance=args.acceptance, thresholds=args.threshold, make_plots=not args.no_plots,
                    plot_config=args.plot_config)
            print(args.directory / "analysis.json")
            return 0
        if args.command in ("check-plotting", "plot", "plot-sweep"):
            from .plot_config import load_style, load_sweep
            from .plotting import check_plotting, render_run, render_sweep

            if args.command == "plot-sweep":
                artifacts = render_sweep(load_sweep(args.sweep))
            elif args.command == "check-plotting":
                artifacts = check_plotting(args.output, load_style(args.plot_config))
            else:
                artifacts = render_run(args.directory, style=load_style(args.plot_config))
            for path in artifacts:
                print(path)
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
