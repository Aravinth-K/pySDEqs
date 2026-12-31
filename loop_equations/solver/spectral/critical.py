from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import sympy as sp

from ...variables import canonical_variable_sort
from .curve import _primitive_expr, _safe_degree
from .resultant import _fast_resultant, _nonconstant_factor_list
from .series import polynomial_coefficients_in_symbol


@dataclass
class CriticalLocusAnalysis:
    """Critical-locus projection for a resolvent spectral curve.

    For the branch discriminant ``D = Res_omega(P, dP/domega)``, ``conditions`` contains
    the square-free pairwise resultants of ``D`` with its requested derivatives
    in ``z``. A single projected equation is also stored in ``critical_polynomial``.

    These equations describe candidates. The scalar parameter values require
    a common finite complex root of the specialized nonzero discriminant and
    all requested derivatives. Physical branch selection is a separate step.
    """

    critical_polynomial: sp.Expr | None
    factors: list[sp.Expr]
    parameters: list[sp.Symbol]
    target_parameter: sp.Symbol | None = None
    real_parameter_values: list[sp.Expr] = field(default_factory=list)
    positive_parameter_values: list[sp.Expr] = field(default_factory=list)
    maximal_critical_value: sp.Expr | None = None
    conditions: list[sp.Expr] = field(default_factory=list)
    condition_factors: list[list[sp.Expr]] = field(default_factory=list)
    branch_conditions: list[sp.Expr] = field(default_factory=list)
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass
class PlaneCurveDerivativeCriticalAnalysis:
    """Critical data extracted from explicit mixed-partial vanishing conditions."""

    point_solutions: list[dict[sp.Symbol, sp.Expr]]
    selected_point: dict[sp.Symbol, sp.Expr] | None
    rules: dict[sp.Symbol, sp.Expr]
    sequential_rules: list[dict[sp.Symbol, sp.Expr]]
    residuals: list[sp.Expr]
    diagnostics: dict[str, Any] = field(default_factory=dict)


def critical_locus_from_resolvent_curve(
    curve: sp.Expr,
    z: sp.Symbol,
    omega: sp.Symbol,
    *,
    parameters: Sequence[sp.Symbol] | None = None,
    target_parameter: sp.Symbol | None = None,
    substitutions: Mapping[sp.Symbol, sp.Expr] | None = None,
    branch_derivative_order: int = 1,
    positive: bool = True,
) -> CriticalLocusAnalysis:
    """Project critical curve points to coefficient-parameter space.

    Parameters
    ----------
    curve:
        Spectral polynomial ``P(z, omega)``.
    z, omega:
        The spectral parameter and resolvent variables.
    parameters:
        Coefficient symbols to keep in the projection. Defaults to every free
        symbol of the substituted curve except ``z`` and ``omega``.
    target_parameter:
        Parameter whose scalar critical values should be extracted. If omitted
        and exactly one retained parameter remains, that parameter is used.
    substitutions:
        Optional parameter / modulus values applied before the critical locus is
        computed. This is the intended way to turn a multi-parameter or
        modulus-dependent locus into a univariate critical polynomial.
    branch_derivative_order:
        Highest derivative of the branch discriminant to force to vanish. The
        default ``1`` imposes ``D = D' = 0``. Use ``2`` for ``D = D' = D'' = 0``,
        and so on, when a known critical exponent / multicritical order predicts
        higher branch-point degeneracy.
    positive:
        When selecting ``maximal_critical_value``, require strictly positive real
        candidates. ``real_parameter_values`` is always reported separately.

    Returns
    -------
    CriticalLocusAnalysis
        The projected equations and their factors. For a univariate projection
        the result also lists the real values with a common finite root, in
        increasing order. Any remaining symbols in the discriminant are
        treated as generic coefficients.
    """
    if branch_derivative_order < 1:
        raise ValueError("branch_derivative_order must be >= 1")

    rules = dict(substitutions or {})
    curve_expr = _primitive_expr(sp.sympify(curve).xreplace(rules))
    parameter_list = _parameter_list(curve_expr, z, omega, parameters)
    selected_parameter = target_parameter
    if selected_parameter is None and len(parameter_list) == 1:
        selected_parameter = parameter_list[0]

    if curve_expr == 0:
        return CriticalLocusAnalysis(
            critical_polynomial=None,
            factors=[],
            parameters=parameter_list,
            target_parameter=selected_parameter,
            diagnostics={"status": "zero_curve"},
        )

    d_omega = sp.diff(curve_expr, omega)
    if d_omega == 0:
        return CriticalLocusAnalysis(
            critical_polynomial=None,
            factors=[],
            parameters=parameter_list,
            target_parameter=selected_parameter,
            diagnostics={"status": "missing_curve_derivative"},
        )

    branch_discriminant = _primitive_expr(_fast_resultant(curve_expr, d_omega, omega))
    branch_conditions = [
        _primitive_expr(sp.diff(branch_discriminant, z, order))
        for order in range(branch_derivative_order + 1)
    ]
    derivative_conditions = branch_conditions[1:]
    if branch_discriminant == 0 or any(condition == 0 for condition in derivative_conditions):
        return CriticalLocusAnalysis(
            critical_polynomial=None,
            factors=[],
            parameters=parameter_list,
            target_parameter=selected_parameter,
            branch_conditions=branch_conditions,
            diagnostics={
                "status": "missing_branch_discriminant",
                "method": "branch_discriminant_projection",
                "equations": _branch_equation_labels(branch_derivative_order),
            },
        )

    conditions: list[sp.Expr] = []
    condition_factors: list[list[sp.Expr]] = []
    for derivative_condition in derivative_conditions:
        projected = _primitive_expr(_fast_resultant(branch_discriminant, derivative_condition, z))
        if projected == 0:
            continue
        factors = [_primitive_expr(factor) for factor in _nonconstant_factor_list(projected)]
        if not factors and projected not in (0, 1, -1):
            factors = [projected]
        factors = _dedup_factors(factors)
        condition = _factor_product(factors)
        if condition is not None:
            conditions.append(condition)
            condition_factors.append(factors)

    if not conditions:
        return CriticalLocusAnalysis(
            critical_polynomial=None,
            factors=[],
            parameters=parameter_list,
            target_parameter=selected_parameter,
            branch_conditions=branch_conditions,
            diagnostics={
                "status": "zero_projection",
                "method": "branch_discriminant_projection",
                "equations": _branch_equation_labels(branch_derivative_order),
            },
        )

    factors = condition_factors[0]
    critical_polynomial = conditions[0] if len(conditions) == 1 else None

    real_values: list[sp.Expr] = []
    positive_values: list[sp.Expr] = []
    maximal: sp.Expr | None = None
    univariate_target = (
        selected_parameter is not None
        and all(condition.free_symbols <= {selected_parameter} for condition in conditions)
        and any(condition.has(selected_parameter) for condition in conditions)
    )
    if univariate_target:
        real_values = _finite_collision_values(conditions, branch_conditions, z, selected_parameter)
        positive_values = [value for value in real_values if value > 0]
        values_for_max = positive_values if positive else real_values
        if values_for_max:
            maximal = values_for_max[-1]

    return CriticalLocusAnalysis(
        critical_polynomial=critical_polynomial,
        factors=factors,
        parameters=parameter_list,
        target_parameter=selected_parameter,
        real_parameter_values=real_values,
        positive_parameter_values=positive_values,
        maximal_critical_value=maximal,
        conditions=conditions,
        condition_factors=condition_factors,
        branch_conditions=branch_conditions,
        diagnostics={
            "status": "ok",
            "method": "branch_discriminant_projection",
            "equations": _branch_equation_labels(branch_derivative_order),
            "branch_discriminant_degree_z": _safe_degree(branch_discriminant, z),
            "branch_derivative_order": branch_derivative_order,
            "condition_count": len(conditions),
            "factor_count": len(factors),
            "univariate_target": univariate_target,
        },
    )


def solve_plane_curve_derivative_critical_point(
    curve: sp.Expr,
    x: sp.Symbol,
    y: sp.Symbol,
    *,
    parameter_values: Mapping[sp.Symbol, sp.Expr] | None = None,
    point_derivatives: Sequence[tuple[int, int]],
    point_variables: Sequence[sp.Symbol] | None = None,
    sequential_derivatives: Sequence[tuple[tuple[int, int], sp.Symbol]] = (),
    solution_index: int = 0,
) -> PlaneCurveDerivativeCriticalAnalysis:
    """Solve critical data from prescribed mixed partials of a plane curve.

    This matches the fixed-disc scaling notebook workflow: impose high-order
    partial derivative vanishings to find the critical point, then solve lower
    partials sequentially for the remaining moduli.

    ``point_derivatives`` entries are ``(dx_order, dy_order)``. Each
    ``sequential_derivatives`` entry is ``((dx_order, dy_order), symbol)`` and is
    solved after applying the parameter values, chosen point, and all previous
    sequential rules.
    """
    if not point_derivatives:
        raise ValueError("point_derivatives must not be empty")

    curve_expr = sp.sympify(curve)
    rules: dict[sp.Symbol, sp.Expr] = dict(parameter_values or {})
    variables = list(point_variables or (x, y))
    # Each partial is differentiated once; only the substituted forms are
    # simplified (those decide sp.solve's inputs and hence the solution order).
    partials: dict[tuple[int, int], sp.Expr] = {}

    def partial(derivative: tuple[int, int]) -> sp.Expr:
        if derivative not in partials:
            partials[derivative] = _partial_derivative(curve_expr, x, y, derivative)
        return partials[derivative]

    point_equations = [sp.simplify(partial(derivative).subs(rules)) for derivative in point_derivatives]
    point_solutions = [
        {symbol: sp.simplify(value) for symbol, value in solution.items()}
        for solution in sp.solve([sp.Eq(equation, 0) for equation in point_equations], variables, dict=True)
    ]

    if not point_solutions:
        return PlaneCurveDerivativeCriticalAnalysis(
            point_solutions=[],
            selected_point=None,
            rules=rules,
            sequential_rules=[],
            residuals=point_equations,
            diagnostics={
                "status": "no_point_solution",
                "point_derivatives": list(point_derivatives),
                "point_variables": variables,
            },
        )
    if solution_index < 0 or solution_index >= len(point_solutions):
        raise IndexError("solution_index out of range")

    selected_point = point_solutions[solution_index]
    rules.update(selected_point)
    sequential_rules: list[dict[sp.Symbol, sp.Expr]] = []
    residuals: list[sp.Expr] = []
    for derivative, symbol in sequential_derivatives:
        equation = sp.simplify(partial(derivative).subs(rules))
        solutions = sp.solve([sp.Eq(equation, 0)], [symbol], dict=True)
        if not solutions:
            residuals.append(equation)
            continue
        solved_rule = {key: sp.simplify(value) for key, value in solutions[0].items()}
        rules.update(solved_rule)
        sequential_rules.append(solved_rule)
        residuals.append(sp.simplify(equation.subs(solved_rule)))

    final_residuals = [sp.simplify(partial(derivative).subs(rules)) for derivative in point_derivatives]
    final_residuals.extend(residuals)
    return PlaneCurveDerivativeCriticalAnalysis(
        point_solutions=point_solutions,
        selected_point=selected_point,
        rules=rules,
        sequential_rules=sequential_rules,
        residuals=final_residuals,
        diagnostics={
            "status": "ok" if all(residual == 0 for residual in final_residuals) else "residual_nonzero",
            "point_derivatives": list(point_derivatives),
            "sequential_derivative_count": len(sequential_derivatives),
        },
    )


def _branch_equation_labels(branch_derivative_order: int) -> list[str]:
    labels = ["P", "dP_domega", "D"]
    labels.extend(
        "dD_dz" if order == 1 else f"d{order}D_dz{order}"
        for order in range(1, branch_derivative_order + 1)
    )
    return labels


def _partial_derivative(
    curve: sp.Expr,
    x: sp.Symbol,
    y: sp.Symbol,
    derivative: tuple[int, int],
) -> sp.Expr:
    dx_order, dy_order = derivative
    if dx_order < 0 or dy_order < 0:
        raise ValueError("derivative orders must be nonnegative")
    return sp.diff(curve, x, dx_order, y, dy_order)


def _parameter_list(
    curve: sp.Expr,
    z: sp.Symbol,
    omega: sp.Symbol,
    parameters: Sequence[sp.Symbol] | None,
) -> list[sp.Symbol]:
    if parameters is not None:
        return [parameter for parameter in parameters if parameter in curve.free_symbols]
    return list(canonical_variable_sort(curve.free_symbols - {z, omega}))


def _dedup_factors(factors: Sequence[sp.Expr]) -> list[sp.Expr]:
    deduped: list[sp.Expr] = []
    for factor in factors:
        if factor in (0, 1, -1):
            continue
        if any(sp.expand(factor - existing) == 0 or sp.expand(factor + existing) == 0 for existing in deduped):
            continue
        deduped.append(factor)
    return deduped


def _factor_product(factors: Sequence[sp.Expr]) -> sp.Expr | None:
    if not factors:
        return None
    return sp.Mul(*factors)


def _finite_collision_values(
    conditions: Sequence[sp.Expr],
    branch_conditions: Sequence[sp.Expr],
    z: sp.Symbol,
    parameter: sp.Symbol,
) -> list[sp.Expr]:
    """Check all derivatives at the same finite z, then isolate the real parameter values."""
    # Pairwise resultants can vanish at different z or at infinity when the
    # degree drops. The projected conditions restrict the parameter to a
    # finite set, so its projection is already closed. The last element of
    # the lexicographic basis generates the elimination ideal in the
    # parameter alone (1 for the empty set).
    basis = sp.groebner([*conditions, *branch_conditions], z, parameter, order="lex", extension=True)
    projected = basis.polys[-1].ltrim(parameter).sqf_part()

    # If D specializes to the zero polynomial, every z satisfies the system
    # and no isolated branch collision can be inferred from D.
    coefficients = polynomial_coefficients_in_symbol(branch_conditions[0], z)
    degenerate = sp.gcd_list(
        [projected.as_expr(), *coefficients.values()], parameter, domain=projected.domain, polys=True
    )
    return projected.exquo(degenerate).real_roots()


__all__ = [
    "CriticalLocusAnalysis",
    "PlaneCurveDerivativeCriticalAnalysis",
    "critical_locus_from_resolvent_curve",
    "solve_plane_curve_derivative_critical_point",
]
