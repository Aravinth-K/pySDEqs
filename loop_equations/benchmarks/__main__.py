"""Single benchmark CLI.

Usage::

    python -m loop_equations.benchmarks <name> [options]

The ``<name>`` is any key of :data:`loop_equations.benchmarks.BENCHMARKS`. All
benchmarks share these options; unset levels and symmetry flags fall back to
the benchmark's spec defaults. The specification also determines which parameters
remain symbolic during final elimination.
"""

from __future__ import annotations

import argparse
import json
import sys
from time import perf_counter
from typing import Any

from ..solver.common.errors import _ResultantNoCandidate
from ._export import support_presentation_payload, write_wolfram_data_export, write_wolfram_export
from ._registry import BENCHMARKS
from ._standard import run_loop_equation_benchmark


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m loop_equations.benchmarks",
        description="Run a registered loop-equation benchmark to a spectral curve.",
    )
    parser.add_argument("benchmark", choices=sorted(BENCHMARKS), help="Registered benchmark name.")
    parser.add_argument("--max-level", type=int, default=None)
    parser.add_argument("--resolvent-level", type=int, default=None)
    parser.add_argument("--correlator-level", type=int, default=None)
    parser.add_argument("--solver", action="store_true", help="Run the levelwise solver checkpoint after generation.")
    parser.add_argument(
        "--spectral-curve",
        "--final-eliminate",
        dest="spectral_curve",
        action="store_true",
        help="Run the benchmark's full spectral-curve workflow.",
    )
    parser.add_argument(
        "--symmetry",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Force symmetry reduction on/off (default: the benchmark's spec default).",
    )
    parser.add_argument(
        "--symbolic",
        "--symbolic-parameters",
        dest="symbolic",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Keep potential coefficients symbolic when supported. The default and "
            "the coefficient mode for the final elimination depend on the benchmark."
        ),
    )
    parser.add_argument("--final-linear-pre-eliminate", action="store_true")
    parser.add_argument(
        "--use-substitution-solver",
        action="store_true",
        help=(
            "Use FLINT substitution with a numeric reference and keep the couplings symbolic. "
            "For three_state_potts_nonidentical_cubic this computes the six-coupling curve."
        ),
    )
    parser.add_argument(
        "--output",
        choices=("full", "support"),
        default="full",
        help="Print the full benchmark result or only the compact post-symmetry support payload.",
    )
    parser.add_argument(
        "--wolfram-export",
        default=None,
        help="Write selected post-symmetry support and final spectral inputs to a Wolfram .wl file.",
    )
    parser.add_argument(
        "--wolfram-export-dir",
        default=None,
        help=(
            "Write a categorized Wolfram data export under DIR. "
            "Use wolfram/data to populate the repository Wolfram workspace."
        ),
    )
    parser.add_argument(
        "--wolfram-export-name",
        default=None,
        help="Override the file stem used by --wolfram-export-dir (default: benchmark name).",
    )
    parser.add_argument(
        "--progress",
        action="store_true",
        help="Stream pipeline stage events to stderr while the solver runs.",
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        metavar="PATH",
        help=(
            "Save and resume the standard solver at PATH. Use only trusted pickle files. "
            "Substitution and custom final elimination ignore this option with a warning."
        ),
    )
    parser.add_argument("--indent", type=int, default=2)
    return parser


def _stderr_progress_callback() -> Any:
    start = perf_counter()

    def callback(event: str, data: dict[str, Any]) -> None:
        details = " ".join(f"{key}={value}" for key, value in data.items())
        print(f"[{perf_counter() - start:8.1f}s] {event} {details}", file=sys.stderr, flush=True)

    return callback


def _memoized_str() -> Any:
    """``str`` for ``json.dumps(default=...)`` that prints each shared object once.

    The result dict holds the same SymPy objects in several places (support rows of
    the minimal and reduced supports, the curve, ...); printing an expression is the
    slow part of serializing a large symbolic run, so repeats reuse the first text.
    """
    texts: dict[int, tuple[Any, str]] = {}

    def to_text(value: Any) -> str:
        cached = texts.get(id(value))
        if cached is None:
            cached = texts[id(value)] = (value, str(value))
        return cached[1]

    return to_text


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    overrides: dict[str, Any] = {
        "run_solver": args.solver or args.spectral_curve,
        "final_eliminate": args.spectral_curve,
        "final_linear_pre_eliminate": args.final_linear_pre_eliminate,
        "use_substitution_solver": args.use_substitution_solver,
    }
    # Pass-through knobs only when set; the runner resolves the rest from the spec.
    for key in (
        "max_level",
        "resolvent_level",
        "correlator_level",
    ):
        value = getattr(args, key)
        if value is not None:
            overrides[key] = value
    if args.symmetry is not None:
        overrides["use_symmetry"] = args.symmetry
    if args.symbolic is not None:
        overrides["symbolic_parameters"] = args.symbolic
    if args.progress:
        overrides["progress_callback"] = _stderr_progress_callback()
    if args.checkpoint is not None:
        overrides["checkpoint_path"] = args.checkpoint
    spec = BENCHMARKS[args.benchmark]
    try:
        result = run_loop_equation_benchmark(spec, **overrides)
    except _ResultantNoCandidate as exc:
        res = overrides.get("resolvent_level", spec.default_resolvent_level)
        cor = overrides.get("correlator_level", spec.default_correlator_level)
        message = f"{args.benchmark} has no curve candidate at levels {res}/{cor} ({exc})."
        if args.benchmark in {"two_matrix_quartic_ggm", "two_matrix_quartic_mgg"} and (res, cor) == (3, 2):
            message += " Try --resolvent-level 4 --correlator-level 3."
        parser.error(message)

    if args.wolfram_export:
        write_wolfram_export(result, args.wolfram_export)
    if args.wolfram_export_dir:
        write_wolfram_data_export(result, args.wolfram_export_dir, name=args.wolfram_export_name or args.benchmark)

    output = support_presentation_payload(result) if args.output == "support" else result
    print(json.dumps(output, indent=args.indent, sort_keys=True, default=_memoized_str()))


if __name__ == "__main__":
    main()
