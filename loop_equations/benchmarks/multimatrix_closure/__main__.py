"""CLI for the multi-matrix closure search.

Usage::

    python -m loop_equations.benchmarks.multimatrix_closure <model> [options]
    python -m loop_equations.benchmarks.multimatrix_closure --all

``<model>`` is one of the registered multi-matrix benchmark names
(``two_matrix_quartic_ggg``, ``two_matrix_quartic_gmg``, ``two_matrix_quartic_ggm``,
``two_matrix_quartic_mgg``, ``three_matrix_cubic``). The harness climbs the level
ladder and prints a JSON closure verdict.
"""

from __future__ import annotations

import argparse
import json
import sys
from time import perf_counter
from typing import Any

from ._specs import multimatrix_closure_specs
from .closure_search import ClosureVerdict, search_closure

MODELS = sorted(multimatrix_closure_specs())


def _stderr_progress() -> Any:
    start = perf_counter()

    def callback(event: str, data: dict[str, Any]) -> None:
        details = " ".join(f"{key}={value}" for key, value in data.items())
        print(f"[{perf_counter() - start:8.1f}s] {event} {details}", file=sys.stderr, flush=True)

    return callback


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m loop_equations.benchmarks.multimatrix_closure",
        description="Climb the loop-equation level ladder and decide SD closure for a multi-matrix model.",
    )
    parser.add_argument("model", nargs="?", choices=MODELS, help="A registered multi-matrix benchmark name.")
    parser.add_argument("--all", action="store_true", help="Run every multi-matrix model and print a summary table.")
    parser.add_argument(
        "--symbolic",
        action="store_true",
        help="Keep the coupling g symbolic through the resultant path.",
    )
    parser.add_argument(
        "--max-resolvent-level",
        type=int,
        default=5,
        help="Top resolvent level on the generated default ladder.",
    )
    parser.add_argument("--moment-order", type=int, default=6, help="How many resolvent moments to extract per curve.")
    parser.add_argument("--progress", action="store_true", help="Stream per-rung progress to stderr.")
    parser.add_argument("--indent", type=int, default=2)
    return parser


def _run_one(model: str, args: argparse.Namespace) -> ClosureVerdict:
    return search_closure(
        model,
        max_resolvent_level=args.max_resolvent_level,
        symbolic=args.symbolic,
        moment_order=args.moment_order,
        progress=_stderr_progress() if args.progress else None,
    )


def _summary_row(verdict: ClosureVerdict) -> dict[str, Any]:
    best = max(
        (rung for rung in verdict.rungs if rung.degree_omega is not None),
        key=lambda rung: rung.degree_omega,
        default=None,
    )
    return {
        "model": verdict.model_name,
        "verdict": verdict.verdict,
        "closing_level": list(verdict.closing_level) if verdict.closing_level else None,
        "max_degree_omega_seen": best.degree_omega if best else None,
        "detail": verdict.detail,
    }


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if not args.all and args.model is None:
        raise SystemExit("specify a model name or --all")

    models = MODELS if args.all else [args.model]
    verdicts = [_run_one(model, args) for model in models]

    if args.all:
        payload = {
            "summary": [_summary_row(verdict) for verdict in verdicts],
            "verdicts": [verdict.as_dict() for verdict in verdicts],
        }
    else:
        payload = verdicts[0].as_dict()
    print(json.dumps(payload, indent=args.indent, sort_keys=True, default=str))


if __name__ == "__main__":
    main()
