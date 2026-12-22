#!/usr/bin/env python3
"""Command-line entry point for the plant naturalisation and invasion analyses."""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
CODE = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE / "src"))


def positive(x):
    value = int(x)
    if value <= 0:
        raise argparse.ArgumentTypeError("Use a positive integer.")
    return value


def nonnegative(x):
    value = int(x)
    if value < 0:
        raise argparse.ArgumentTypeError("Use a non-negative integer.")
    return value


def parse():
    cli = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    cli.add_argument(
        "--data-root",
        type=Path,
        default=CODE.parent / "Data",
        help="Extracted supporting data directory",
    )
    cli.add_argument("--out", type=Path, default=CODE.parent / "output", help="Output directory")
    cli.add_argument(
        "--device", choices=("auto", "cpu", "cuda"), default="cpu", help="PyTorch device"
    )
    groups = cli.add_subparsers(dest="command", required=True)

    def sub(name, helptext):
        return groups.add_parser(name, help=helptext, description=helptext)

    def recipients(p):
        sel = p.add_mutually_exclusive_group(required=True)
        sel.add_argument("--units", nargs="+", help="One or more recipient codes")
        sel.add_argument("--all", action="store_true", help="All supported recipients")

    def family(p):
        p.add_argument("--family", choices=("environment", "full"), default="environment")
        p.add_argument("--tier", type=int, choices=(1, 2, 3), default=1)

    def fold(p):
        p.add_argument("--repeat", type=int, choices=range(3), default=0)
        p.add_argument("--fold", type=int, choices=range(5), default=0)

    p = sub("verify", "Check file hashes using only the Python standard library.")
    p.add_argument("--code-only", action="store_true")
    sub("test", "Run small unit tests on synthetic data.")
    sub(
        "check-data",
        "Check both exports, training membership, geography, labels, splits and weights.",
    )
    sub("demo", "Reconstruct the Victoria example and a matched regional test in Albania.")
    sub("render", "Rebuild all four main figures and ten supplementary figures.")
    sub("tables", "Recalculate summary tables, curves, contrasts and bootstrap intervals.")
    sub("regional", "Reproduce regional performance from saved scores and rank intervals.")
    sub("naturalisation", "Estimate associations for all 8,273,654 eligible pairs.")
    sub("screening", "Evaluate the complete country rankings over three repetitions.")
    p = sub("geometry", "Recalculate focal-excluded scores or alternative vegetation summaries.")
    p.add_argument("scope", choices=("case", "local", "invasion", "global", "alternatives"))
    p.add_argument(
        "--limit",
        type=positive,
        default=0,
        help="First N species for global, invasion or alternatives",
    )
    p.add_argument("--units", nargs="+", help="Restrict the local analysis to country codes")
    p = sub("validate", "Rescore the regional benchmark using saved weights and focal exclusion.")
    family(p)
    recipients(p)
    p.add_argument("--save-scores", action="store_true", help="Also retain each candidate score")
    p = sub("country", "Reconstruct the two country rankers and raw ecological scores.")
    recipients(p)
    p = sub("application", "Recalculate regional reference lists, ranks and source comparisons.")
    recipients(p)
    p = sub("train-embeddings", "Train the masked-set model on the compact corpus.")
    p.add_argument(
        "--spatial", action="store_true", help="Exclude training records inside the reserved cells"
    )
    p.add_argument(
        "--limit", type=positive, default=0, help="Limit to N eligible contexts for a short test"
    )
    p.add_argument("--epochs", type=positive, default=10)
    p.add_argument("--workers", type=nonnegative, default=2)
    p.add_argument("--seed", type=nonnegative, default=0)
    p.add_argument(
        "--corpus-root", type=Path, help="Optional alternative folder with compact training files"
    )
    p = sub("train-regional", "Fit a regional model on the archived training summaries.")
    family(p)
    p.add_argument("--split", choices=("random", "cold_region", "cold_species"), default="random")
    p.add_argument("--mode", choices=("embedding", "climate", "both"), default="embedding")
    p.add_argument("--epochs", type=positive)
    p.add_argument("--sweep", action="store_true", help="Compare depths 2 and 3")
    p = sub("train-model", "Fit one invasion or naturalisation ranker.")
    p.add_argument(
        "target",
        choices=("invasion", "transfer", "application-invasion", "application-naturalisation"),
    )
    fold(p)
    p.add_argument("--epochs", type=positive)
    p.add_argument("--tune", action="store_true", help="Repeat inner tuning for an invasion ranker")
    p = sub("train-controls", "Fit the four ecological controls for one outer fold.")
    fold(p)
    p.add_argument("--budget", choices=("quick", "standard"), default="standard")
    p = sub("prepare", "Optional source preparation from separately obtained provider files.")
    p.add_argument("stage", choices=("gbif-pre", "gbif-clean", "check", "corpus"))
    p.add_argument(
        "--source-root", type=Path, required=True, help="The parent of raw/ with the provider files"
    )
    p.add_argument("--rscript", default="Rscript")
    return cli.parse_args()


def execute(args):
    from runtime import DATA, OUTPUT, RELEASE, choose_device, require_data

    action = args.command
    if action == "verify":
        from integrity import verify

        return verify(args.code_only)
    if any(OUTPUT.is_relative_to(p) or p.is_relative_to(OUTPUT) for p in (DATA, RELEASE)):
        raise ValueError("Use a separate output directory outside Code and Data")
    if action == "render":
        from figures.render import run

        return run()
    if action == "test":
        import unittest

        result = unittest.TextTestRunner(verbosity=2).run(
            unittest.defaultTestLoader.discover(str(CODE / "tests"))
        )
        if not result.wasSuccessful():
            raise SystemExit(1)
        return
    if action == "tables":
        from replay import run

        return run()

    require_data()
    if action == "prepare":
        os.environ["EMBEDDING_RAW_ROOT"] = str(args.source_root.resolve())
        from prepare_data import run

        return run(args.stage, args.rscript)
    if action == "regional":
        from regional import run

        return run()
    if action == "naturalisation":
        from naturalisation import run

        return run()
    if action == "screening":
        from screening import run

        return run()
    if action == "train-controls":
        from training import indicators

        return indicators(args.repeat, args.fold, args.budget)
    device = choose_device(args.device)
    print("Device", device, flush=True)
    if action == "check-data":
        from integrity import run

        return run()
    if action == "demo":
        from geometry import run_case
        from regional import example
        from validation import run_regional

        run_case(device)
        example()
        checks = run_regional("environment", 1, ["ALB"], device)
        if checks[0]["changes"]:
            print(
                "Fresh inference can change the order of nearly tied scores. See validation/environment/tier1/comparison.json."
            )
        return
    if action == "geometry":
        from geometry import run

        if args.limit and args.scope in ("case", "local"):
            raise ValueError("--limit applies to species-wide measurements")
        if args.units and args.scope != "local":
            raise ValueError("--units applies to local country scores")
        return run(args.scope, device, args.limit, args.units)
    if action == "validate":
        from validation import run_regional

        return run_regional(args.family, args.tier, args.units, device, args.save_scores)
    if action == "country":
        from validation import run_country

        return run_country(args.units, device)
    if action == "application":
        from application_predictions import run

        return run(args.units, device)
    if action == "train-embeddings":
        from train_species_embeddings import run

        return run(
            args.spatial, device, args.seed, args.epochs, args.workers, args.limit, args.corpus_root
        )
    if action == "train-regional":
        from training import regional

        return regional(
            args.family, args.tier, args.split, args.mode, device, args.epochs, args.sweep
        )
    if action == "train-model":
        from training import neural

        return neural(args.target, args.repeat, args.fold, device, args.epochs, args.tune)
    raise ValueError(action)


def main():
    args = parse()
    os.environ["PAPER_DATA_ROOT"] = str(args.data_root.resolve())
    os.environ["PAPER_OUTPUT_ROOT"] = str(args.out.resolve())
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[name] = "1"
    if not __debug__:
        raise RuntimeError("Run without -O so alignment checks remain active.")
    start = time.monotonic()
    try:
        execute(args)
    except (FileNotFoundError, FileExistsError, ValueError, ModuleNotFoundError) as exc:
        raise SystemExit(f"{args.command} failed. {exc}") from exc
    print(f"Completed {args.command} in {time.monotonic()-start:.1f} s")
    if args.command not in ("verify", "test"):
        print("Output directory", args.out.resolve())


if __name__ == "__main__":
    main()
