from __future__ import annotations

from typing import Any

import sympy as sp

from ...variables import (
    compose_rules,
    expression_symbols,
)
from ..common import (
    NoSpectralEquationsError,
    ProgressCallback,
    _emit_progress,
    _equation_key,
    _has_invalid_values,
    _source_indices_for_local,
    _tracked_expressions,
    loop_variable_depth,
    normalize_equation_list_with_indices,
)
from ..spectral import find_spectral_curve_polynomial_data
from ..spectral.resultant import _count_ops, _degree_in


def _linear_substitution_eliminate(
    equations: list[sp.Expr],
    eliminate_vars: list[sp.Symbol],
    *,
    protected_vars: list[sp.Symbol] | None = None,
) -> dict[str, Any]:
    """Greedily remove linear auxiliary variables before final resultants."""
    protected = set(protected_vars or [])
    remaining = [sp.expand(eq) for eq in equations if eq != 0]
    solve_candidates = [
        var for var in eliminate_vars if var not in protected and any(equation.has(var) for equation in remaining)
    ]
    rules: dict[sp.Symbol, sp.Expr] = {}
    denominators: list[sp.Expr] = []
    order: list[sp.Symbol] = []

    while True:
        choices: list[tuple[int, str, sp.Symbol, int, sp.Expr]] = []
        active_candidates = set(var for var in solve_candidates if var not in rules)
        for idx, equation in enumerate(remaining):
            present_candidates = sorted(
                active_candidates & equation.free_symbols,
                key=lambda item: (loop_variable_depth(item), str(item)),
            )
            for var in present_candidates:
                try:
                    degree = _degree_in(equation, var)
                except Exception:
                    continue
                if degree == 1:
                    choices.append((_count_ops(equation), str(var), var, idx, equation))

        if not choices:
            break

        _, _, var, equation_index, equation = min(choices)
        coeff = sp.expand(equation.coeff(var))
        if coeff == 0:
            break
        rhs = sp.cancel(-(equation - coeff * var) / coeff)
        if _has_invalid_values(rhs):
            break
        _, rhs_denominator = sp.fraction(sp.together(rhs))
        if rhs_denominator not in (0, 1, -1):
            denominators.append(sp.expand(rhs_denominator))
        rules[var] = rhs
        order.append(var)

        next_remaining: list[sp.Expr] = []
        for idx, other_equation in enumerate(remaining):
            if idx == equation_index:
                continue
            numerator, denominator = sp.fraction(sp.together(other_equation.subs(var, rhs)))
            if _has_invalid_values(numerator) or _has_invalid_values(denominator):
                next_remaining.append(other_equation)
                continue
            if denominator not in (0, 1, -1):
                denominators.append(sp.expand(denominator))
            numerator = sp.expand(numerator)
            if numerator != 0:
                next_remaining.append(numerator)

        seen: set[sp.Expr] = set()
        remaining = []
        for equation in next_remaining:
            key = _equation_key(equation)
            if key not in seen:
                seen.add(key)
                remaining.append(equation)

    unsolved = [var for var in eliminate_vars if var not in rules and any(equation.has(var) for equation in remaining)]
    return {
        "Equations": remaining,
        "Rules": rules,
        "Denominators": list(dict.fromkeys(denominators)),
        "SolvedVariables": order,
        "UnsolvedEliminateVariables": unsolved,
    }


def _run_final_elimination_stage(
    *,
    post_entries: list[Any],
    equations_for_spectral_entries: list[Any],
    final_elimination_equation_source: str,
    stop_before_final_eliminate: bool,
    resolvent_var: sp.Symbol,
    eliminate_vars: list[sp.Symbol],
    correlator_vars: list[sp.Symbol],
    protected_eliminate_variables: list[sp.Symbol] | None,
    final_linear_pre_eliminate: bool,
    simplify_intermediate: bool,
    simplify_result: bool,
    progress_callback: ProgressCallback | None,
) -> tuple[dict[str, Any], dict[str, Any], sp.Expr | None]:
    source_map = {
        "EquationsForSpectral": equations_for_spectral_entries,
        "PostClosureEquations": post_entries,
    }
    final_source = final_elimination_equation_source
    final_input_entries = source_map[final_source]
    final_input_equations = _tracked_expressions(final_input_entries)
    final_index_spec = "All"

    if stop_before_final_eliminate:
        final_input_payload = {
            "Source": final_source,
            "EquationIndicesSpec": final_index_spec,
            "InputEquationCount": len(final_input_equations),
            "SelectedEquationCount": 0,
            "SelectedEquationOriginalIndices": [],
            "SelectedEquations": [],
            "BackprojectedOriginalIndices": [],
            "AcceptedCurveEquationOriginalIndices": [],
            "AcceptedCurveBackprojectedOriginalIndices": [],
            "SkippedNormalization": True,
        }
        final_diagnostics = {
            "Source": final_source,
            "SelectedEquationOriginalIndices": [],
            "SelectedEquationCount": 0,
            "Skipped": True,
            "SkippedNormalization": True,
        }
        return final_input_payload, final_diagnostics, None

    final_selected = normalize_equation_list_with_indices(final_input_equations)
    final_input_payload = {
        "Source": final_source,
        "EquationIndicesSpec": final_index_spec,
        "InputEquationCount": len(final_input_equations),
        "SelectedEquationCount": len(final_selected["Equations"]),
        "SelectedEquationOriginalIndices": final_selected["OriginalIndices"],
        "SelectedEquations": final_selected["Equations"],
        "BackprojectedOriginalIndices": _source_indices_for_local(
            final_input_entries,
            final_selected["OriginalIndices"],
        ),
    }
    current_input_equations = final_selected["Equations"]
    applied_derived_rules: list[tuple[sp.Symbol, sp.Expr]] = []
    linear_pre_elimination_data: dict[str, Any] = {}
    spectral_polynomial: sp.Expr | None = None
    final_data_diagnostics: dict[str, Any] = {}
    accepted_curve_equation_indices = final_input_payload["SelectedEquationOriginalIndices"]
    accepted_curve_backprojected_indices = final_input_payload["BackprojectedOriginalIndices"]

    protected_final_set = set(protected_eliminate_variables or [])
    for attempt in range(1, 6):
        final_present_symbols = set(expression_symbols(current_input_equations))
        # Iterated elimination removes variables front to back, so order the
        # non-protected (non-critical) variables first, deepest words leading;
        # the protected critical variable is eliminated last by the resultant
        # machinery that owns the curve selection heuristics.
        eliminate_vars_for_call = sorted(
            (var for var in eliminate_vars if var in final_present_symbols),
            key=lambda var: (var in protected_final_set, -loop_variable_depth(var), str(var)),
        )
        final_equations_for_call = current_input_equations
        denominator_factors: list[sp.Expr] = []
        linear_pre_elimination_data = {
            "Applied": False,
            "SolvedVariables": [],
            "UnsolvedEliminateVariables": eliminate_vars_for_call,
            "Denominators": [],
            "InputEquationCount": len(current_input_equations),
            "OutputEquationCount": len(current_input_equations),
        }
        if final_linear_pre_eliminate and eliminate_vars_for_call:
            protected = list(protected_eliminate_variables or [])
            if not protected and eliminate_vars_for_call:
                protected = [
                    max(
                        eliminate_vars_for_call,
                        key=lambda var: (loop_variable_depth(var), str(var)),
                    )
                ]
            _emit_progress(
                progress_callback,
                "final_linear_pre_eliminate_start",
                equation_count=len(current_input_equations),
                eliminate_variable_count=len(eliminate_vars_for_call),
            )
            linear_pre_elimination_data = _linear_substitution_eliminate(
                current_input_equations,
                eliminate_vars_for_call,
                protected_vars=protected,
            )
            final_equations_for_call = linear_pre_elimination_data["Equations"]
            eliminate_vars_for_call = linear_pre_elimination_data["UnsolvedEliminateVariables"]
            denominator_factors = linear_pre_elimination_data["Denominators"]
            linear_pre_elimination_data = {
                **linear_pre_elimination_data,
                "Applied": True,
                "ProtectedVariables": protected,
                "InputEquationCount": len(current_input_equations),
                "OutputEquationCount": len(final_equations_for_call),
            }
            _emit_progress(
                progress_callback,
                "final_linear_pre_eliminate_done",
                equation_count=len(final_equations_for_call),
                unsolved_eliminate_variable_count=len(eliminate_vars_for_call),
                solved_variable_count=len(linear_pre_elimination_data["SolvedVariables"]),
            )

        _emit_progress(
            progress_callback,
            "final_eliminate_start",
            equation_count=len(final_equations_for_call),
            eliminate_variable_count=len(eliminate_vars_for_call),
            attempt=attempt,
        )
        try:
            # The spectral parameter (`z`) is auto-detected by
            # find_spectral_curve_polynomial_data from the supplied equations.
            final_data = find_spectral_curve_polynomial_data(
                final_equations_for_call,
                resolvent_var,
                eliminate_variables=eliminate_vars_for_call,
                simplify_result=simplify_result,
                correlator_variables=correlator_vars,
                denominator_factors=denominator_factors,
            )
        except NoSpectralEquationsError as exc:
            if spectral_polynomial is not None:
                if progress_callback is not None:
                    _emit_progress(
                        progress_callback,
                        "final_eliminate_done",
                        degree=_degree_in(spectral_polynomial, resolvent_var),
                        attempt=attempt,
                        reason="NoEquationsRemainAfterDerivedRules",
                    )
                break
            final_data_diagnostics = {
                "Applied": False,
                "Reason": "NoEquationsRemainAfterSpectralFiltering",
                "Error": str(exc),
            }
            accepted_curve_equation_indices = []
            accepted_curve_backprojected_indices = []
            _emit_progress(
                progress_callback,
                "final_eliminate_no_equations",
                attempt=attempt,
                reason=final_data_diagnostics["Reason"],
            )
            break
        spectral_polynomial = final_data.polynomial
        final_data_diagnostics = final_data.diagnostics
        if not linear_pre_elimination_data.get("Applied"):
            curve_local_indices = sorted(
                set(final_data_diagnostics.get("DirectTargetOriginalIndices", []))
                | set(final_data_diagnostics.get("ResultantPairOriginalIndices", []))
            )
            mapped_indices = [
                final_selected["OriginalIndices"][idx - 1]
                for idx in curve_local_indices
                if 1 <= idx <= len(final_selected["OriginalIndices"])
            ]
            if mapped_indices:
                accepted_curve_equation_indices = mapped_indices
                accepted_curve_backprojected_indices = _source_indices_for_local(final_input_entries, mapped_indices)
        new_rules = [
            rule
            for rule in final_data_diagnostics.get("DerivedCorrelatorRules", [])
            if rule[0] not in {lhs for lhs, _ in applied_derived_rules}
        ]
        if new_rules:
            applied_derived_rules.extend(new_rules)
            rule_map = compose_rules(dict(new_rules))
            rule_symbols = set(rule_map)
            updated_equations = []
            for eq in current_input_equations:
                if eq.free_symbols & rule_symbols:
                    eq = sp.expand(eq.xreplace(rule_map))
                    if simplify_intermediate:
                        eq = sp.simplify(eq)
                if eq != 0:
                    updated_equations.append(eq)
            current_input_equations = updated_equations
            _emit_progress(
                progress_callback,
                "final_resultant_correlator_rules_applied",
                attempt=attempt,
                rule_count=len(new_rules),
                equation_count=len(current_input_equations),
            )
            continue
        if progress_callback is not None:
            # (The degree of a curve-sized polynomial is not free: only for a listener.)
            _emit_progress(
                progress_callback,
                "final_eliminate_done",
                degree=_degree_in(spectral_polynomial, resolvent_var) if spectral_polynomial is not None else None,
                attempt=attempt,
            )
        break
    else:
        raise ValueError("final resultant-derived correlator closure did not converge")

    final_diagnostics = {
        "Source": final_source,
        "LinearPreElimination": linear_pre_elimination_data,
        "DenominatorSaturationApplied": bool(linear_pre_elimination_data.get("Denominators")),
        **final_data_diagnostics,
        "DerivedCorrelatorRules": applied_derived_rules,
        "AcceptedCurveEquationOriginalIndices": accepted_curve_equation_indices,
        "AcceptedCurveBackprojectedOriginalIndices": accepted_curve_backprojected_indices,
    }
    final_input_payload = {
        **final_input_payload,
        "AcceptedCurveEquationOriginalIndices": accepted_curve_equation_indices,
        "AcceptedCurveBackprojectedOriginalIndices": accepted_curve_backprojected_indices,
    }
    return final_input_payload, final_diagnostics, spectral_polynomial
