from __future__ import annotations

import functools
import gc
from dataclasses import dataclass

import sympy as sp

from ...options import SpectralCurveOptions
from ...results import (
    CorrelatorConstraintResult,
    FinalEliminationResult,
    LinearStageResult,
    ResolventClosureResult,
    SpectralCurveResult,
    SymmetryReductionResult,
)
from ...variables import (
    canonical_variable_sort,
    parse_loop_symbol,
)
from ..common import (
    TrackedEquation,
    _emit_progress,
    _PipelineCheckpoint,
    _resolvent_symbol_from_variable,
    _resolvent_variable_for_symbol,
    _resolvent_variable_level,
    _tracked_expressions,
)
from .final_elimination import (
    _run_final_elimination_stage,
)
from .preprocess import (
    _normalize_pipeline_input,
)
from .stages import (
    _run_correlator_constraint_stage,
    _run_linear_elimination_stage,
    _run_protected_closure_stage,
)

# Levels strictly below this skip the levelwise linear-elimination stage and
# fall through to the protected closure.
_MINIMUM_LINEAR_ELIMINATION_LEVEL = 3


def _with_reduced_gc(func):
    """Disable the cyclic GC for the duration of a solve, collecting once on exit.

    Most SymPy expression trees are acyclic and released by reference
    counting. Repeated scans for cycles dominate some large symbolic runs.
    Collect once on exit if the collector was enabled on entry. This also
    preserves the caller's setting for nested solves.
    """

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        was_enabled = gc.isenabled()
        gc.disable()
        try:
            return func(*args, **kwargs)
        finally:
            if was_enabled:
                gc.collect()
                gc.enable()

    return wrapper


def _closure_protected_resolvent(resolvent_vars: list[sp.Symbol], resolvent_base: str) -> sp.Symbol | None:
    """The first level-1 resolvent (``omega__1``), protected during the closure.

    Protecting it keeps the closure from back-substituting it and stalling the
    final elimination.
    """
    level_one = [
        var for var in canonical_variable_sort(resolvent_vars) if _resolvent_variable_level(var, resolvent_base) == 1
    ]
    return level_one[0] if level_one else None


def _partition_unknown_variables(
    working_unknown_vars: list[sp.Symbol],
    resolvent_var: sp.Symbol,
    *,
    final_elimination_equation_source: str,
) -> tuple[str, list[sp.Symbol], list[sp.Symbol], str, sp.Symbol | None]:
    """Partition the unknowns into resolvent/correlator variables.

    Returns ``(resolvent_base, resolvent_vars, correlator_vars, correlator_base,
    protected_resolvent_variable)``.
    """
    resolvent_base = _resolvent_symbol_from_variable(resolvent_var)
    resolvent_vars = [var for var in working_unknown_vars if _resolvent_variable_for_symbol(var, resolvent_base)]
    resolvent_var_set = set(resolvent_vars)
    correlator_vars = [var for var in working_unknown_vars if var not in resolvent_var_set]
    correlator_base = (
        parse_loop_symbol(correlator_vars[0])[0] if correlator_vars and parse_loop_symbol(correlator_vars[0]) else "p"
    )
    protected_resolvent_variable: sp.Symbol | None = None
    if final_elimination_equation_source == "PostClosureEquations":
        # Defer the first level-1 resolvent to final elimination. Substituting
        # it during closure caused the mixed Potts calculation to time out.
        protected_resolvent_variable = _closure_protected_resolvent(resolvent_vars, resolvent_base)
    return resolvent_base, resolvent_vars, correlator_vars, correlator_base, protected_resolvent_variable


@dataclass(frozen=True)
class _CorrelatorSectorStage:
    """Everything the pipeline knows once the correlator sector is solved."""

    substitutions: dict[sp.Symbol, sp.Expr]
    resolvent_entries: list[TrackedEquation]
    resolvent_input: list[sp.Expr]
    working_unknown_vars: list[sp.Symbol]
    correlator_equation_count: int
    resolvent_base: str
    resolvent_vars: list[sp.Symbol]
    correlator_vars: list[sp.Symbol]
    correlator_base: str
    protected_resolvent_variable: sp.Symbol | None
    correlator_constraints: CorrelatorConstraintResult


def _run_through_correlator_sector(
    resolvent_equations: list[sp.Expr],
    correlator_equations: list[sp.Expr],
    unknown_vars: list[sp.Symbol],
    resolvent_var: sp.Symbol,
    options: SpectralCurveOptions,
    checkpoint: _PipelineCheckpoint,
) -> _CorrelatorSectorStage:
    """Input normalization, variable partition and the correlator stage.

    The correlator rules depend on nothing downstream of this point, which is why
    :func:`solve_correlator_sector` can stop here and still return exactly the
    rules a full :func:`solve_spectral_curve` would derive.
    """
    progress_callback = options.progress_callback
    substitutions = {
        key: sp.Rational(value) if isinstance(value, float) else value
        for key, value in (options.parameter_substitution_rules or {}).items()
    }
    (
        normalized_resolvent_entries,
        normalized_correlator_equations,
        working_unknown_vars,
        resolvent_input,
    ) = _normalize_pipeline_input(
        resolvent_equations,
        correlator_equations,
        unknown_vars,
        resolvent_var,
        substitutions,
        checkpoint=checkpoint,
        progress_callback=progress_callback,
    )
    (
        resolvent_base,
        resolvent_vars,
        correlator_vars,
        correlator_base,
        protected_resolvent_variable,
    ) = _partition_unknown_variables(
        working_unknown_vars,
        resolvent_var,
        final_elimination_equation_source=options.final_elimination.equation_source,
    )
    correlator_constraint_data = _run_correlator_constraint_stage(
        normalized_correlator_equations,
        correlator_vars,
        simplify_intermediate=options.simplify_intermediate,
        checkpoint=checkpoint,
        progress_callback=progress_callback,
    )
    return _CorrelatorSectorStage(
        substitutions=substitutions,
        resolvent_entries=normalized_resolvent_entries,
        resolvent_input=resolvent_input,
        working_unknown_vars=working_unknown_vars,
        correlator_equation_count=len(normalized_correlator_equations),
        resolvent_base=resolvent_base,
        resolvent_vars=resolvent_vars,
        correlator_vars=correlator_vars,
        correlator_base=correlator_base,
        protected_resolvent_variable=protected_resolvent_variable,
        correlator_constraints=correlator_constraint_data,
    )


@_with_reduced_gc
def solve_correlator_sector(
    resolvent_equations: list[sp.Expr],
    correlator_equations: list[sp.Expr],
    unknown_vars: list[sp.Symbol],
    resolvent_var: sp.Symbol,
    *,
    options: SpectralCurveOptions | None = None,
) -> CorrelatorConstraintResult:
    """Run :func:`solve_spectral_curve` only through its correlator-constraint stage.

    Same inputs, same code path, same rules as the full solve -- the levelwise
    linear stage, the closure and the final elimination never feed back into the
    correlator sector, so stopping here is exact. Used to read off correlator
    reduction rules (e.g. the boundary-weight families' ``a``-free rules) without
    paying for the resolvent stages.
    """
    options = options or SpectralCurveOptions()
    checkpoint = _PipelineCheckpoint(options.checkpoint_path, progress_callback=options.progress_callback)
    return _run_through_correlator_sector(
        resolvent_equations, correlator_equations, unknown_vars, resolvent_var, options, checkpoint
    ).correlator_constraints


@_with_reduced_gc
def solve_spectral_curve(
    resolvent_equations: list[sp.Expr],
    correlator_equations: list[sp.Expr],
    unknown_vars: list[sp.Symbol],
    resolvent_var: sp.Symbol,
    *,
    options: SpectralCurveOptions | None = None,
) -> SpectralCurveResult:
    """Run the staged loop-equation pipeline and return typed spectral-curve data."""
    options = options or SpectralCurveOptions()
    final_options = options.final_elimination

    simplify_intermediate = options.simplify_intermediate
    stop_before_final_eliminate = final_options.stop_before_eliminate
    elimination_strategy = final_options.strategy
    final_elimination_equation_source = final_options.equation_source
    progress_callback = options.progress_callback

    _emit_progress(
        progress_callback,
        "pipeline_start",
        resolvent_count=len(resolvent_equations),
        correlator_count=len(correlator_equations),
    )
    checkpoint = _PipelineCheckpoint(options.checkpoint_path, progress_callback=progress_callback)
    sector = _run_through_correlator_sector(
        resolvent_equations, correlator_equations, unknown_vars, resolvent_var, options, checkpoint
    )
    substitutions = sector.substitutions
    resolvent_base = sector.resolvent_base
    resolvent_vars = sector.resolvent_vars
    correlator_vars = sector.correlator_vars
    correlator_base = sector.correlator_base
    protected_resolvent_variable = sector.protected_resolvent_variable
    correlator_constraint_data = sector.correlator_constraints
    correlator_rules = correlator_constraint_data.rules
    correlator_rule_map = dict(correlator_rules)

    # The resolvent entries enter the linear stage unchanged.
    entries_for_linear = sector.resolvent_entries

    linear_data = _run_linear_elimination_stage(
        entries_for_linear,
        resolvent_base,
        resolvent_vars,
        correlator_base,
        correlator_rule_map,
        simplify_intermediate=simplify_intermediate,
        minimum_linear_elimination_level=_MINIMUM_LINEAR_ELIMINATION_LEVEL,
        checkpoint=checkpoint,
        progress_callback=progress_callback,
    )

    closure = _run_protected_closure_stage(
        linear_data,
        resolvent_vars,
        resolvent_base,
        resolvent_var,
        protected_resolvent_variable,
        correlator_rule_map,
        simplify_intermediate=simplify_intermediate,
        extra_protected_variables=[
            var
            for var in resolvent_vars
            if options.closure.protect_resolvent_levels is not None
            and _resolvent_variable_level(var, resolvent_base) in options.closure.protect_resolvent_levels
        ],
        checkpoint=checkpoint,
        progress_callback=progress_callback,
    )

    eliminate_vars = [var for var in resolvent_vars if var != resolvent_var]

    # Full strategy: every post-closure equation is a candidate for the final
    # resultant elimination (no critical-pair / target-focused subset selection).
    equations_for_spectral_entries = closure.entries
    equations_for_spectral = _tracked_expressions(equations_for_spectral_entries)

    final_input_payload, final_diagnostics, spectral_polynomial = _run_final_elimination_stage(
        post_entries=closure.entries,
        equations_for_spectral_entries=equations_for_spectral_entries,
        final_elimination_equation_source=final_elimination_equation_source,
        stop_before_final_eliminate=stop_before_final_eliminate,
        resolvent_var=resolvent_var,
        eliminate_vars=eliminate_vars,
        correlator_vars=correlator_vars,
        protected_eliminate_variables=[protected_resolvent_variable]
        if protected_resolvent_variable is not None
        else None,
        final_linear_pre_eliminate=final_options.linear_pre_eliminate,
        simplify_intermediate=simplify_intermediate,
        simplify_result=final_options.simplify_result,
        progress_callback=progress_callback,
    )

    backprojected_sources = sorted(set().union(*(entry.sources for entry in equations_for_spectral_entries)))

    linear_stage = LinearStageResult(
        levels=linear_data.levels,
        data_by_level=linear_data.data_by_level,
        closure_start_level=linear_data.closure_start_level,
        closure_base_equations=linear_data.equations,
    )
    post_equations = closure.equations
    resolvent_closure_stage = ResolventClosureResult(
        input_equations=post_equations,
        resolvent_linear_closure=closure.to_closure_data(),
        status="SkippedResultantOnlyLinearClosure",
        post_equations=post_equations,
    )
    final_elimination = FinalEliminationResult(
        input=final_input_payload,
        diagnostics=final_diagnostics,
        selected_backprojected_original_indices=final_input_payload["AcceptedCurveBackprojectedOriginalIndices"],
        spectral_polynomial=spectral_polynomial,
    )
    return SpectralCurveResult(
        symmetry=SymmetryReductionResult(applied=False, reason="Disabled"),
        parameter_substitution_rules=substitutions,
        unknown_variables=sector.working_unknown_vars,
        correlator_constraints=correlator_constraint_data,
        correlator_rules=correlator_rules,
        linear=linear_stage,
        resolvent_closure=resolvent_closure_stage,
        final_elimination=final_elimination,
        elimination_strategy=elimination_strategy,
        equations_for_spectral=equations_for_spectral,
        input_resolvent_equations=sector.resolvent_input,
        post_symmetry_resolvent_equation_count=len(sector.resolvent_entries),
        post_symmetry_correlator_equation_count=sector.correlator_equation_count,
        backprojection_data={"BackprojectedOriginalIndices": backprojected_sources},
        backprojected_original_indices_with_intermediate_supports=final_input_payload[
            "AcceptedCurveBackprojectedOriginalIndices"
        ]
        or backprojected_sources,
        stop_before_final_eliminate=stop_before_final_eliminate,
        spectral_polynomial=spectral_polynomial,
    )
