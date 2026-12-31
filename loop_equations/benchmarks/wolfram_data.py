"""Export a saved curve using the directory layout of ``--wolfram-export-dir``."""

from __future__ import annotations

import argparse
from pathlib import Path

from ._export import write_wolfram_curve_json_export


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m loop_equations.benchmarks.wolfram_data",
        description="Write Wolfram data from trusted saved curves. SymPy evaluates expression strings.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    curve_json = subparsers.add_parser(
        "curve-json",
        help="Export a spectral curve from a JSON file.",
    )
    curve_json.add_argument(
        "path",
        type=Path,
        help="Saved benchmark report or JSON object containing spectral_polynomial or polynomial.",
    )
    curve_json.add_argument(
        "--output-dir",
        type=Path,
        default=Path("wolfram/data"),
        help="Root directory for the Wolfram data files.",
    )
    curve_json.add_argument(
        "--name",
        default=None,
        help="File stem and loopEquationExportName to use. Defaults to the JSON file stem.",
    )
    curve_json.add_argument(
        "--model",
        default=None,
        help="Optional model name to record in metadata.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.command == "curve-json":
        written = write_wolfram_curve_json_export(
            args.path,
            args.output_dir,
            name=args.name,
            model=args.model,
        )
        for relative_path in sorted(written):
            print(written[relative_path])


if __name__ == "__main__":
    main()
