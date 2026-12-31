"""Build the JSON and Wolfram checkpoint fields from solver results and source indices."""

from __future__ import annotations

from typing import Any

from ..results import SpectralCurveResult
from ..variables import loop_symbol
from ._common import (
    _max_degree_in,
    _selected_correlator_source_summary,
    _selected_resolvent_source_summary,
)
from ._preparation import BenchmarkProblem


def _linear_level_summary(data_by_level: dict[Any, dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for level, data in sorted(data_by_level.items(), key=lambda item: int(item[0]), reverse=True):
        independence = data.get("IndependenceData", {})
        rows.append(
            {
                "level": int(level),
                "level_base_entry_count": data.get("LevelBaseEntryCount"),
                "carry_entry_count": data.get("CarryEntryCount"),
                "equation_count": data.get("EquationCount", len(independence.get("Equations", []))),
                "variable_count": data.get("VariableCount", len(independence.get("Variables", []))),
                "independent_count": data.get("IndependentCount", len(independence.get("IndependentIndices", []))),
                "dependent_count": data.get("DependentCount", len(independence.get("DependentIndices", []))),
                "constraint_count": data.get("ConstraintCount", len(data.get("ConstraintEntries", []))),
                "linearity_check_seconds": data.get("LinearityCheckSeconds"),
                "elimination_seconds": data.get("EliminationSeconds"),
                "level_total_seconds": data.get("LevelTotalSeconds"),
            }
        )
    return rows


def solver_checkpoint(
    problem: BenchmarkProblem,
    solver_data: SpectralCurveResult,
    *,
    seconds: float,
    final_linear_pre_eliminate: bool,
    parameter_substitution: Any,
    final_curve_source: str | None = None,
) -> dict[str, Any]:
    """Adapt a completed solve to the public benchmark report, including its sources."""
    model = problem.model
    resolvent_provenance = (
        problem.symmetry.resolvent_entries
        if problem.symmetry is not None
        else problem.resolvent_generation.unique_entries
    )
    correlator_provenance = (
        problem.symmetry.correlator_entries
        if problem.symmetry is not None
        else problem.correlator_generation.unique_entries
    )
    upfront_symmetry_data = problem.symmetry.diagnostics if problem.symmetry is not None else None
    selected_resolvent_sources = solver_data.backprojected_original_indices_with_intermediate_supports
    minimal_resolvent_sources = _selected_resolvent_source_summary(
        model,
        problem.resolvent_equations,
        selected_resolvent_sources,
        generation_data=resolvent_provenance,
        source_groups=problem.resolvent_source_groups,
    )
    reduced_resolvent_sources = _selected_resolvent_source_summary(
        model,
        problem.resolvent_equations,
        list(range(1, len(problem.resolvent_equations) + 1)),
        generation_data=resolvent_provenance,
        source_groups=problem.resolvent_source_groups,
    )
    reduced_correlator_sources = _selected_correlator_source_summary(
        model,
        problem.correlator_equations,
        list(range(1, len(problem.correlator_equations) + 1)),
        generation_data=correlator_provenance,
        source_groups=problem.correlator_source_groups,
    )
    input_space = "post_symmetry" if problem.symmetry is not None else "generated"
    resolvent_space = "reduced" if problem.resolvent_source_groups is not None else input_space
    correlator_space = "reduced" if problem.correlator_source_groups is not None else input_space
    minimal_resolvent_sources["index_space"] = f"{resolvent_space}_resolvent_equations"
    reduced_resolvent_sources["index_space"] = f"{resolvent_space}_resolvent_equations"
    reduced_correlator_sources["index_space"] = f"{correlator_space}_correlator_equations"

    post_equations = solver_data.resolvent_closure.post_equations
    checkpoint: dict[str, Any] = {
        "seconds": seconds,
        "linear_level_summary": _linear_level_summary(solver_data.linear.data_by_level),
        "closure_start_level": solver_data.linear.closure_start_level,
        "minimal_resolvent_sources_for_spectral": minimal_resolvent_sources,
        "post_closure_count": len(post_equations),
        "max_degree_omega_post_closure": _max_degree_in(post_equations, loop_symbol(model.resolvent_symbol)),
        "stop_before_final_eliminate": solver_data.stop_before_final_eliminate,
        "symmetry_applied": bool((upfront_symmetry_data or {}).get("applied")),
        "upfront_symmetry_reduction": upfront_symmetry_data,
        "final_linear_pre_eliminate": final_linear_pre_eliminate,
        "parameter_substitution": parameter_substitution,
        "elimination_strategy": solver_data.elimination_strategy,
        "final_elimination_input": solver_data.final_elimination.input,
        "final_elimination_diagnostics": solver_data.final_elimination.diagnostics,
        "correlator_rules": solver_data.correlator_rules,
        "correlator_rule_count": len(solver_data.correlator_rules),
        "protected_resolvent_closure_variables": [
            str(var)
            for var in solver_data.resolvent_closure.resolvent_linear_closure.get(
                "ProtectedVariables",
                [],
            )
        ],
        "solver_input_resolvent_count": len(problem.resolvent_equations),
        "solver_input_correlator_count": len(problem.correlator_equations),
        "post_symmetry_resolvent_count": len(resolvent_provenance),
        "post_symmetry_correlator_count": len(correlator_provenance),
    }
    if final_curve_source is not None:
        checkpoint["final_curve_source"] = final_curve_source
    checkpoint["reduced_resolvent_sources"] = reduced_resolvent_sources
    checkpoint["reduced_correlator_sources"] = reduced_correlator_sources
    return checkpoint
