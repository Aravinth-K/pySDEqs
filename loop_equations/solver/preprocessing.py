"""Generic post-symmetry loop-equation preparation.

The :func:`prepare_loop_problem` helper turns a raw, model-generated set of
resolvent and correlator loop equations into a symmetry-reduced
*post-symmetry problem* that any model-backed solve can start from. It carries
generation provenance (one representative variation/matrix per reduced
resolvent equation, plus the equivalent raw sources) so the minimal-support
reporting can be expressed in post-symmetry equation space rather than rebuilt
inside individual benchmarks.
"""

from __future__ import annotations

import sympy as sp

from ..model import LoopModel
from ..results import (
    LoopEquationGenerationResult,
    LoopEquationSource,
    PreparedLoopProblem,
    PreparedResolventEquation,
)
from ..variables import is_expanded_polynomial
from .symmetry import reduce_loop_equations_by_symmetry


def prepare_loop_problem(
    model: LoopModel,
    resolvent_equations: list[sp.Expr],
    correlator_equations: list[sp.Expr],
    unknown_vars: list[sp.Symbol],
    target_variable: sp.Symbol,
    *,
    resolvent_generation: LoopEquationGenerationResult | None = None,
    correlator_generation: LoopEquationGenerationResult | None = None,
) -> PreparedLoopProblem:
    """Reduce raw loop equations to a provenance-tracked post-symmetry problem.

    ``resolvent_equations`` and ``correlator_equations`` are the (typically
    deduplicated) generated equations -- expanded, as the generator emits them.
    ``resolvent_generation`` is the optional typed generation result; when
    supplied, each reduced resolvent equation records the raw generating sources
    that collapse onto it, so a single representative variation/matrix can be
    reported per post-symmetry equation.
    """
    symmetry = reduce_loop_equations_by_symmetry(
        list(resolvent_equations) + list(correlator_equations),
        unknown_vars,
        model,
        preserve_variables=[target_variable],
    )
    resolvent_entries = _prepared_entries_from_symmetry(
        resolvent_equations,
        symmetry.representative_rules,
        generation=resolvent_generation,
    )
    correlator_entries = _prepared_entries_from_symmetry(
        correlator_equations,
        symmetry.representative_rules,
        generation=correlator_generation,
    )
    diagnostics = {
        "applied": bool(symmetry.applied),
        "nontrivial_symmetry_count": symmetry.nontrivial_symmetry_count,
        "input_resolvent_count": len(resolvent_equations),
        "input_correlator_count": len(correlator_equations),
        "resolvent_count": len(resolvent_entries),
        "correlator_count": len(correlator_entries),
        "unknown_variable_count": len(symmetry.unknown_variables),
    }
    return PreparedLoopProblem(
        resolvent_equations=[entry.equation for entry in resolvent_entries],
        correlator_equations=[entry.equation for entry in correlator_entries],
        unknown_variables=symmetry.unknown_variables,
        resolvent_entries=resolvent_entries,
        symmetry=symmetry,
        diagnostics=diagnostics,
        correlator_entries=correlator_entries,
    )


def _prepared_entries_from_symmetry(
    equations: list[sp.Expr],
    rules: dict[sp.Symbol, sp.Expr],
    *,
    generation: LoopEquationGenerationResult | None = None,
) -> list[PreparedResolventEquation]:
    """Apply the symmetry rules and merge equal images, keeping first occurrences.

    The rules map loop symbols to loop symbols, so on an expanded polynomial
    ``xreplace`` alone already rebuilds the canonical expanded image (the
    ``Add``/``Mul`` constructors recombine like terms and powers); any other
    equation or rule form is re-expanded. The image itself is the merge key.
    """
    renames_symbols = all(isinstance(rhs, sp.Symbol) for rhs in rules.values())
    unique_entries = getattr(generation, "unique_entries", None)
    buckets: dict[sp.Expr, tuple[list[int], list[LoopEquationSource]]] = {}
    for index, equation in enumerate(equations, start=1):
        reduced = equation.xreplace(rules)
        if not (renames_symbols and is_expanded_polynomial(equation)):
            reduced = sp.expand(reduced)
        if reduced == 0:
            continue
        pre, sources = buckets.setdefault(reduced, ([], []))
        pre.append(index)
        if unique_entries is not None and 1 <= index <= len(unique_entries):
            sources.extend(unique_entries[index - 1].sources)

    entries: list[PreparedResolventEquation] = []
    for reduced, (pre, sources) in buckets.items():
        deduped_sources: dict[tuple[object, ...], LoopEquationSource] = {}
        for source in sources:
            source_key = (source.raw_index, source.variation_index, source.matrix_index, source.variation)
            deduped_sources.setdefault(source_key, source)
        entries.append(
            PreparedResolventEquation(
                equation=reduced,
                sources=list(deduped_sources.values()),
                pre_symmetry_source_indices=pre,
            )
        )
    return entries
