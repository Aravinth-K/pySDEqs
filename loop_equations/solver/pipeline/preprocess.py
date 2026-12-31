from __future__ import annotations

import sympy as sp

from ...variables import canonical_variable_sort
from ..common import (
    ProgressCallback,
    TrackedEquation,
    _checkpoint_config_matches,
    _emit_progress,
    _PipelineCheckpoint,
    _tracked_expressions,
)
from ..common.normalize import _expanded


def _substituted_equation(equation: sp.Expr | sp.Equality, substitutions: dict[sp.Symbol, sp.Expr]) -> sp.Expr:
    """``lhs - rhs`` (or the expression) with the parameters substituted, expanded ONCE.

    Expanding before the substitution too, or re-expanding the result, is the
    identity: the expanded form of these polynomial expressions is canonical.
    """
    expr = equation.lhs - equation.rhs if isinstance(equation, sp.Equality) else sp.sympify(equation)
    return _expanded(expr.xreplace(substitutions))


def _normalize_raw_equations_with_progress(
    equations: list[sp.Expr],
    substitutions: dict[sp.Symbol, sp.Expr],
    *,
    stage: str,
    progress_callback: ProgressCallback | None,
) -> list[sp.Expr]:
    total = len(equations)
    _emit_progress(progress_callback, f"{stage}_start", equation_count=total)
    every = max(1, total // 20)
    normalized = []
    for index, equation in enumerate(equations, start=1):
        normalized.append(_substituted_equation(equation, substitutions))
        if index == 1 or index == total or index % every == 0:
            _emit_progress(progress_callback, f"{stage}_rows", completed=index, total=total)
    _emit_progress(progress_callback, f"{stage}_done", equation_count=total)
    return normalized


def _normalize_pipeline_input(
    resolvent_equations: list[sp.Expr],
    correlator_equations: list[sp.Expr],
    unknown_vars: list[sp.Symbol],
    resolvent_var: sp.Symbol,
    substitutions: dict[sp.Symbol, sp.Expr],
    *,
    checkpoint: _PipelineCheckpoint,
    progress_callback: ProgressCallback | None,
) -> tuple[list[TrackedEquation], list[sp.Expr], list[sp.Symbol], list[sp.Expr]]:
    """Substitute the parameters and track each nonzero resolvent equation's source.

    Sources are 1-based positions in the INPUT resolvent list (zero rows keep
    their position), which backprojection and support reporting rely on.
    """
    normalized_checkpoint_config = {
        # Structural equality preserves symbol assumptions as well as the input
        # order used for provenance. Pickle shares repeated expression nodes
        # with the normalized payload when it writes the snapshot.
        "ResolventEquations": resolvent_equations,
        "CorrelatorEquations": correlator_equations,
        "UnknownVariables": unknown_vars,
        "ResolventVariable": resolvent_var,
        "ParameterSubstitutions": substitutions,
        "ImplementationVersion": 2,
    }
    cached_normalized_input = checkpoint.load("normalized_input")
    if _checkpoint_config_matches(cached_normalized_input, normalized_checkpoint_config):
        normalized_resolvent_entries = cached_normalized_input["ResolventEntries"]
        normalized_correlator_equations = cached_normalized_input["CorrelatorEquations"]
        working_unknown_vars = cached_normalized_input["UnknownVariables"]
        _emit_progress(
            progress_callback,
            "normalized_input_checkpoint_hit",
            resolvent_count=len(normalized_resolvent_entries),
            correlator_count=len(normalized_correlator_equations),
            unknown_count=len(working_unknown_vars),
        )
    else:
        # All later stages are derived from this input. Their local configs
        # alone can coincide even when the input or its row numbering changes.
        checkpoint.discard_stages()
        normalized_resolvent_equations = _normalize_raw_equations_with_progress(
            resolvent_equations,
            substitutions,
            stage="normalize_resolvent",
            progress_callback=progress_callback,
        )
        normalized_resolvent_entries = [
            TrackedEquation(equation, (source,))
            for source, equation in enumerate(normalized_resolvent_equations, start=1)
            if equation != 0
        ]
        normalized_correlator_equations = _normalize_raw_equations_with_progress(
            correlator_equations,
            substitutions,
            stage="normalize_correlator",
            progress_callback=progress_callback,
        )
        working_unknown_vars = canonical_variable_sort(unknown_vars)
        checkpoint.save(
            "normalized_input",
            {
                "Config": normalized_checkpoint_config,
                "ResolventEntries": normalized_resolvent_entries,
                "CorrelatorEquations": normalized_correlator_equations,
                "UnknownVariables": working_unknown_vars,
            },
        )
    resolvent_input = _tracked_expressions(normalized_resolvent_entries)
    return normalized_resolvent_entries, normalized_correlator_equations, working_unknown_vars, resolvent_input
