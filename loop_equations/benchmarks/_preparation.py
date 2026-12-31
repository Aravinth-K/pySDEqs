"""The shared exact-generation and upfront-reduction steps for benchmark solves."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter
from typing import Any

import sympy as sp

from ..generation import (
    generate_correlator_loop_equations,
    generate_resolvent_loop_equations,
    get_all_correlator_variables,
    get_all_resolvent_variables,
    required_exact_max_level,
)
from ..model import LoopModel
from ..results import LoopEquationGenerationResult, PreparedLoopProblem
from ..solver import prepare_loop_problem
from ..variables import loop_symbol


@dataclass(frozen=True)
class ProblemReductionResult:
    """An exact rewrite of the generated problem, with its reporting diagnostics.

    A rewrite that filters, merges or reorders rows supplies their 1-based
    input positions, one group per output equation. A row-wise substitution
    keeps the input order and needs no map.
    """

    resolvent_equations: list[sp.Expr]
    correlator_equations: list[sp.Expr]
    unknown_variables: list[sp.Symbol]
    diagnostics: dict[str, Any]
    resolvent_source_groups: list[list[int]] | None = None
    correlator_source_groups: list[list[int]] | None = None

    def __iter__(self):
        # Existing verification scripts unpack the result as a four-tuple.
        yield self.resolvent_equations
        yield self.correlator_equations
        yield self.unknown_variables
        yield self.diagnostics


ProblemReductionHook = Callable[
    [LoopModel, list[sp.Expr], list[sp.Expr], list[sp.Symbol]], ProblemReductionResult
]


@dataclass(frozen=True)
class BenchmarkProblem:
    """Solver inputs alongside the generation and symmetry provenance they came from.

    ``resolvent_equations``, ``correlator_equations`` and ``unknown_variables``
    are the inputs after the requested reductions. The generation results and
    optional ``symmetry`` retain the source indices needed by support reports.
    A generation-only request skips unknown enumeration and both reductions.
    """

    model: LoopModel
    resolvent_generation: LoopEquationGenerationResult
    correlator_generation: LoopEquationGenerationResult
    generation_seconds: float
    resolvent_equations: list[sp.Expr]
    correlator_equations: list[sp.Expr]
    unknown_variables: list[sp.Symbol]
    symmetry: PreparedLoopProblem | None
    reduction_data: dict[str, Any] | None
    resolvent_source_groups: list[list[int]] | None = None
    correlator_source_groups: list[list[int]] | None = None


def _source_groups(
    groups: list[list[int]] | None, input_count: int, output_count: int,
) -> list[list[int]] | None:
    if groups is None:
        # Legacy hooks with no row map may still solve. Once the row count
        # changes, their generating variations cannot be inferred by position.
        return None if input_count == output_count else [[] for _ in range(output_count)]
    if len(groups) != output_count or any(i < 1 or i > input_count for row in groups for i in row):
        raise ValueError("reduction source groups must map each output row to valid 1-based input positions")
    return groups


def build_exact_model(
    build_model: Callable[[int], tuple[LoopModel, dict[str, sp.Expr]]],
    resolvent_level: int,
    correlator_level: int,
    max_level: int | None = None,
) -> tuple[LoopModel, dict[str, sp.Expr], int]:
    """Build at the global word horizon or at the caller's larger bound.

    All nodes use the same variation levels. Capping a higher-degree node
    separately drops entire variations and can change the eliminant.
    """
    model, params = build_model(1 if max_level is None else max_level)
    required = required_exact_max_level(model, resolvent_level, correlator_level)
    if max_level is None or max_level < required:
        max_level = required
        model, params = build_model(max_level)
    return model, params, max_level


def prepare_benchmark_problem(
    model: LoopModel,
    resolvent_level: int,
    correlator_level: int,
    *,
    for_solver: bool = True,
    use_symmetry: bool = True,
    problem_reduction: ProblemReductionHook | None = None,
) -> BenchmarkProblem:
    """Generate and deduplicate, then apply symmetry and the optional reduction.

    Detect symmetries on the original symbolic action before changing basis
    or substituting couplings. A reduction that changes the order or number
    of equations must provide source groups to preserve provenance.
    """
    start = perf_counter()
    resolvent_generation = generate_resolvent_loop_equations(model, resolvent_level, return_provenance=True)
    correlator_generation = generate_correlator_loop_equations(model, correlator_level, return_provenance=True)
    resolvent = resolvent_generation.unique_equations
    correlator = correlator_generation.unique_equations
    generation_seconds = perf_counter() - start
    unknowns = []
    symmetry = None
    reduction_data = None
    resolvent_groups = correlator_groups = None
    if for_solver:
        unknowns = get_all_resolvent_variables(model, model.max_level) + get_all_correlator_variables(
            model, model.max_level
        )
        if use_symmetry:
            symmetry = prepare_loop_problem(
                model, resolvent, correlator, unknowns, loop_symbol(model.resolvent_symbol),
                resolvent_generation=resolvent_generation,
                correlator_generation=correlator_generation,
            )
            resolvent = symmetry.resolvent_equations
            correlator = symmetry.correlator_equations
            unknowns = symmetry.unknown_variables
        if problem_reduction is not None:
            reduced = problem_reduction(model, resolvent, correlator, unknowns)
            resolvent_groups = _source_groups(
                reduced.resolvent_source_groups, len(resolvent), len(reduced.resolvent_equations)
            )
            correlator_groups = _source_groups(
                reduced.correlator_source_groups, len(correlator), len(reduced.correlator_equations)
            )
            resolvent = reduced.resolvent_equations
            correlator = reduced.correlator_equations
            unknowns = reduced.unknown_variables
            reduction_data = reduced.diagnostics
    return BenchmarkProblem(
        model=model,
        resolvent_generation=resolvent_generation,
        correlator_generation=correlator_generation,
        generation_seconds=generation_seconds,
        resolvent_equations=resolvent,
        correlator_equations=correlator,
        unknown_variables=unknowns,
        symmetry=symmetry,
        reduction_data=reduction_data,
        resolvent_source_groups=resolvent_groups,
        correlator_source_groups=correlator_groups,
    )
