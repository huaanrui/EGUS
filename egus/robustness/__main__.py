"""Command-line interface for the unified robustness experiment."""

import argparse
from pathlib import Path

from .constants import DEFAULT_OUTPUT, MODELS, RECORDED


def main():
    parser = argparse.ArgumentParser(prog="python -m egus.robustness")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare", help="Build and verify the frozen robustness data")
    run = sub.add_parser("run", help="Fit and evaluate the four configurations")
    run.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    run.add_argument("--models-root", default="models")
    run.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    run.add_argument("--stage", choices=["all", "fit", "evaluate", "smoke"], default="all")
    report = sub.add_parser("summarize", help="Rebuild metrics from recorded predictions")
    report.add_argument("--source", type=Path, default=RECORDED)
    report.add_argument("--output", type=Path)
    report.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    surface = sub.add_parser("surface", help="Run the context-only feature baseline")
    surface.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    surface.add_argument("--models-root", default="models")
    surface.add_argument("--source", type=Path, default=RECORDED)
    surface.add_argument("--output", type=Path, default=DEFAULT_OUTPUT / "surface")
    args = parser.parse_args()

    if args.command == "prepare":
        from .data import prepare

        prepare()
    elif args.command == "summarize":
        from .summarize import summarize

        summarize(args.source, args.output, args.models)
    elif args.command == "surface":
        from .data import verify_data
        from .surface import run as surface_run

        verify_data()
        for model in args.models:
            surface_run(model, args.source, args.output, args.models_root)
    else:
        from .runner import freeze_run, setup_engine, train_and_select, evaluate, smoke

        group = tuple(dict.fromkeys(args.models))
        out = args.output.resolve()
        freeze_run(out, group)
        stages = ("fit", "evaluate") if args.stage == "all" else (args.stage,)
        for stage in stages:
            for model in group:
                engine, config = setup_engine(model, out, args.models_root)
                try:
                    if stage == "fit":
                        train_and_select(model, engine, config, out)
                    elif stage == "evaluate":
                        evaluate(model, engine, config, out, group)
                    else:
                        smoke(model, engine, out)
                finally:
                    engine.close()


if __name__ == "__main__":
    main()
