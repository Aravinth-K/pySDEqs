from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import sympy as sp

from .curve import _primitive_expr, _safe_degree

#: Bound of the memo of each recursive single-symbol splitter (entries are
#: subexpressions; a module-level unbounded cache would keep every one alive).
_SPLIT_CACHE_SIZE = 1 << 14


@dataclass
class FormalSeriesAnalysis:
    """Order-by-order formal solution of algebraic series constraints."""

    epsilon: sp.Symbol
    order: int
    series: dict[sp.Symbol, sp.Expr]
    coefficient_rules: dict[sp.Symbol, sp.Expr]
    order_rules: list[dict[sp.Symbol, sp.Expr]]
    equations_by_order: list[list[sp.Expr]]
    residuals: list[sp.Expr]
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass
class RationalParametrizationConditions:
    """Coefficient equations produced by substituting a rational parametrization."""

    parameter: sp.Symbol
    numerator: sp.Expr
    conditions: list[sp.Expr]
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass
class ParametrizedCurveSeriesConditions:
    """Coefficient equations for a parametrized curve, grouped by epsilon order."""

    parameter: sp.Symbol
    epsilon: sp.Symbol
    order: int
    conditions_by_order: list[list[sp.Expr]]
    numerators_by_order: list[sp.Expr]
    diagnostics: dict[str, Any] = field(default_factory=dict)

    @property
    def conditions(self) -> list[sp.Expr]:
        return [condition for conditions in self.conditions_by_order for condition in conditions]


@dataclass
class SingularityLineParametrization:
    """Rational parametrization from a degree-``d-1`` singular point."""

    parameter: sp.Symbol
    local_parameter: sp.Symbol
    x_parameterization: sp.Expr | None
    y_parameterization: sp.Expr | None
    multiplicity: int
    residual: sp.Expr
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class QuadraticRadicalBasis:
    """Reducer for ``QQ(sqrt(a), sqrt(b))`` expressions.

    The returned tuple is ordered as coefficients of ``1, r, s, r*s``. Reduction
    is recursive and cached, so it avoids expanding every non-radical coefficient
    while still enforcing ``r**2 = r_square`` and ``s**2 = s_square``.
    """

    r: sp.Symbol
    s: sp.Symbol
    r_square: sp.Expr
    s_square: sp.Expr

    def split(self, expr: sp.Expr) -> tuple[sp.Expr, sp.Expr, sp.Expr, sp.Expr]:
        return _quadratic_basis_split(sp.sympify(expr), self.r, self.s, self.r_square, self.s_square)


def solve_formal_series(
    conditions: Sequence[sp.Expr],
    epsilon: sp.Symbol,
    variables: Sequence[sp.Symbol],
    *,
    order: int,
    base_values: Mapping[sp.Symbol, sp.Expr] | None = None,
    substitutions: Mapping[sp.Symbol, sp.Expr] | None = None,
    coefficient_prefix: str = "_series",
    solution_index: int = 0,
) -> FormalSeriesAnalysis:
    """Solve algebraic constraints as formal power series in ``epsilon``.

    Each variable is replaced by

    ``base + c_1*epsilon + ... + c_order*epsilon**order``

    when a base value is supplied, and by

    ``c_0 + c_1*epsilon + ... + c_order*epsilon**order``

    otherwise. The coefficient equations are then solved order by order. This is
    intentionally agnostic about the source of the equations: they can be local
    derivative constraints, rational-parametrization coefficient relations, or a
    mixture of both.
    """
    if order < 0:
        raise ValueError("order must be nonnegative")
    if solution_index < 0:
        raise ValueError("solution_index must be nonnegative")

    variable_list = list(variables)
    base_rules = dict(base_values or {})
    fixed_rules = dict(substitutions or {})
    coefficients_by_order: dict[int, list[sp.Symbol]] = {power: [] for power in range(order + 1)}
    series_map: dict[sp.Symbol, sp.Expr] = {}

    for variable in variable_list:
        start_power = 1 if variable in base_rules else 0
        expr = sp.sympify(base_rules[variable]) if variable in base_rules else sp.Integer(0)
        for power in range(start_power, order + 1):
            coefficient = _coefficient_symbol(variable, power, coefficient_prefix)
            coefficients_by_order[power].append(coefficient)
            expr += coefficient * epsilon**power
        series_map[variable] = sp.expand(expr)

    expanded_conditions = [
        _series_truncate(sp.sympify(condition).xreplace(fixed_rules).xreplace(series_map), epsilon, order)
        for condition in conditions
    ]

    coefficient_rules: dict[sp.Symbol, sp.Expr] = {}
    order_rules: list[dict[sp.Symbol, sp.Expr]] = []
    equations_by_order: list[list[sp.Expr]] = []
    all_coefficients: list[sp.Symbol] = []
    status = "ok"

    for power in range(order + 1):
        all_coefficients.extend(coefficients_by_order[power])
        equations = [
            sp.simplify(sp.expand(condition.coeff(epsilon, power)).xreplace(coefficient_rules))
            for condition in expanded_conditions
        ]
        equations = [equation for equation in equations if equation != 0]
        equations_by_order.append(equations)

        active_unknowns = [
            coefficient
            for coefficient in all_coefficients
            if coefficient not in coefficient_rules and any(equation.has(coefficient) for equation in equations)
        ]
        if not equations or not active_unknowns:
            if equations and status == "ok":
                status = "residual_nonzero"
            order_rules.append({})
            continue

        solutions = _solve_equations(equations, active_unknowns)
        if not solutions:
            status = "no_solution"
            order_rules.append({})
            continue
        if solution_index >= len(solutions):
            raise IndexError("solution_index out of range for formal-series coefficient solve")

        selected = solutions[solution_index]
        solved_rule = {
            symbol: sp.simplify(value.xreplace(coefficient_rules))
            for symbol, value in selected.items()
        }
        coefficient_rules.update(solved_rule)
        order_rules.append(solved_rule)

    solved_series = {
        variable: sp.expand(expr.xreplace(coefficient_rules))
        for variable, expr in series_map.items()
    }
    residuals = [
        sp.simplify(sp.expand(condition.xreplace(coefficient_rules)))
        for condition in expanded_conditions
    ]
    residuals = [residual for residual in residuals if residual != 0]
    unresolved = [
        coefficient
        for coefficients in coefficients_by_order.values()
        for coefficient in coefficients
        if coefficient not in coefficient_rules
    ]
    if residuals and status == "ok":
        status = "residual_nonzero"
    elif unresolved and status == "ok":
        status = "underdetermined"

    return FormalSeriesAnalysis(
        epsilon=epsilon,
        order=order,
        series=solved_series,
        coefficient_rules=coefficient_rules,
        order_rules=order_rules,
        equations_by_order=equations_by_order,
        residuals=residuals,
        diagnostics={
            "status": status,
            "condition_count": len(conditions),
            "variable_count": len(variable_list),
            "solved_coefficient_count": len(coefficient_rules),
            "unresolved_coefficient_count": len(unresolved),
            "unresolved_coefficients": unresolved,
        },
    )


def rational_parametrization_conditions(
    curve: sp.Expr,
    x: sp.Symbol,
    y: sp.Symbol,
    parameter: sp.Symbol,
    x_parameterization: sp.Expr,
    y_parameterization: sp.Expr,
    *,
    substitutions: Mapping[sp.Symbol, sp.Expr] | None = None,
) -> RationalParametrizationConditions:
    """Return coefficient relations for ``F(x(s), y(s)) == 0``.

    The parametrizations may be rational functions of ``parameter``. Denominators
    are cleared, and every coefficient of the resulting numerator is returned as
    one algebraic condition.
    """
    if parameter in {x, y}:
        raise ValueError("parameter must be distinct from x and y")

    rules: dict[sp.Symbol, sp.Expr] = dict(substitutions or {})
    rules[x] = x_parameterization
    rules[y] = y_parameterization
    numerator, _ = sp.fraction(sp.together(sp.sympify(curve).xreplace(rules)))
    return _coefficient_conditions(_primitive_expr(numerator), parameter, primitive=True)


def parametrized_curve_series_conditions(
    curve: sp.Expr,
    x: sp.Symbol,
    y: sp.Symbol,
    parameter: sp.Symbol,
    x_parameterization: sp.Expr,
    y_parameterization: sp.Expr,
    epsilon: sp.Symbol,
    *,
    order: int,
    substitutions: Mapping[sp.Symbol, sp.Expr] | None = None,
    primitive: bool = False,
) -> ParametrizedCurveSeriesConditions:
    """Return ``F(x(s,e), y(s,e))`` coefficient relations by epsilon order.

    This is the efficient path for formal deformations of a rational
    parametrization. It substitutes the already-expanded epsilon ansatz first,
    truncates the resulting rational expression to the requested order, and only
    then collects coefficients in the curve parameter. That avoids materializing
    the full symbolic rational identity for all coefficient variables at once.
    """
    if order < 0:
        raise ValueError("order must be nonnegative")
    if parameter in {x, y}:
        raise ValueError("parameter must be distinct from x and y")

    rules: dict[sp.Symbol, sp.Expr] = dict(substitutions or {})
    rules[x] = x_parameterization
    rules[y] = y_parameterization
    truncated = _series_truncate(sp.sympify(curve).xreplace(rules), epsilon, order)

    conditions_by_order: list[list[sp.Expr]] = []
    numerators_by_order: list[sp.Expr] = []
    degrees: list[int | None] = []
    for power in range(order + 1):
        coefficient = sp.expand(truncated.coeff(epsilon, power))
        numerator, _ = sp.fraction(sp.together(coefficient))
        if primitive:
            numerator = _primitive_expr(numerator)
        else:
            numerator = sp.expand(numerator)
        numerators_by_order.append(numerator)
        try:
            poly = sp.Poly(numerator, parameter, domain="EX")
        except Exception as exc:  # pragma: no cover - defensive diagnostics path
            conditions_by_order.append([numerator] if numerator != 0 else [])
            degrees.append(None)
            diagnostics = {
                "status": "not_polynomial_in_parameter",
                "error": str(exc),
                "failed_order": power,
            }
            return ParametrizedCurveSeriesConditions(
                parameter=parameter,
                epsilon=epsilon,
                order=order,
                conditions_by_order=conditions_by_order,
                numerators_by_order=numerators_by_order,
                diagnostics=diagnostics,
            )
        degrees.append(_poly_degree(poly))
        conditions_by_order.append(_nonzero_coefficients(poly, primitive=primitive))

    return ParametrizedCurveSeriesConditions(
        parameter=parameter,
        epsilon=epsilon,
        order=order,
        conditions_by_order=conditions_by_order,
        numerators_by_order=numerators_by_order,
        diagnostics={
            "status": "ok",
            "order": order,
            "degrees": degrees,
            "condition_counts": [len(conditions) for conditions in conditions_by_order],
        },
    )


def parametrized_curve_first_variation_conditions(
    curve: sp.Expr,
    x: sp.Symbol,
    y: sp.Symbol,
    parameter: sp.Symbol,
    x_parameterization: sp.Expr,
    y_parameterization: sp.Expr,
    variations: Mapping[sp.Symbol, sp.Expr],
    *,
    substitutions: Mapping[sp.Symbol, sp.Expr] | None = None,
    primitive: bool = False,
) -> RationalParametrizationConditions:
    """Return coefficient equations for a first-order parametrized deformation.

    For a curve ``F`` and base parametrization ``x(s), y(s)``, this forms

    ``sum_v diff(F, v) * delta_v``

    at the base point. The ``variations`` mapping supplies ``delta_v`` for any
    curve symbol, including ``x`` and ``y``. This is the efficient first-order
    specialization of :func:`parametrized_curve_series_conditions`.
    """
    rules: dict[sp.Symbol, sp.Expr] = dict(substitutions or {})
    rules[x] = x_parameterization
    rules[y] = y_parameterization
    variation = sp.Integer(0)
    for symbol, direction in variations.items():
        variation += sp.diff(curve, symbol).xreplace(rules) * direction

    numerator, _ = sp.fraction(sp.together(variation))
    numerator = _primitive_expr(numerator) if primitive else sp.expand(numerator)
    return _coefficient_conditions(numerator, parameter, primitive=primitive)


def rational_parametrization_from_singularity(
    curve: sp.Expr,
    x: sp.Symbol,
    y: sp.Symbol,
    point: Mapping[sp.Symbol, sp.Expr],
    parameter: sp.Symbol,
    *,
    substitutions: Mapping[sp.Symbol, sp.Expr] | None = None,
    local_parameter: sp.Symbol | None = None,
    solution_index: int = 0,
) -> SingularityLineParametrization:
    """Parametrize a plane curve by lines through a high-multiplicity point.

    Substitutes ``x = x0 + T`` and ``y = y0 + parameter*T``. If the curve has a
    degree-``d-1`` singularity at ``(x0, y0)``, the resulting polynomial has a
    ``T**(d-1)`` factor and a linear residual; solving that residual gives a
    rational parametrization.
    """
    if x not in point or y not in point:
        raise ValueError("point must include x and y")
    if solution_index < 0:
        raise ValueError("solution_index must be nonnegative")

    local = local_parameter or sp.Symbol(f"_{parameter.name}_line")
    rules: dict[sp.Symbol, sp.Expr] = dict(substitutions or {})
    rules[x] = sp.sympify(point[x]) + local
    rules[y] = sp.sympify(point[y]) + parameter * local
    numerator, _ = sp.fraction(sp.together(sp.sympify(curve).xreplace(rules)))
    numerator = _primitive_expr(numerator)
    try:
        poly = sp.Poly(numerator, local, domain="EX")
    except Exception as exc:  # pragma: no cover - defensive diagnostics path
        return SingularityLineParametrization(
            parameter=parameter,
            local_parameter=local,
            x_parameterization=None,
            y_parameterization=None,
            multiplicity=0,
            residual=numerator,
            diagnostics={
                "status": "not_polynomial_in_local_parameter",
                "error": str(exc),
            },
        )

    multiplicity = 0
    for power in range(poly.degree() + 1):
        if poly.coeff_monomial(local**power) != 0:
            multiplicity = power
            break
    residual = sp.factor(numerator / local**multiplicity) if multiplicity else numerator
    roots = sp.solve(sp.Eq(residual, 0), local, dict=False)
    if not roots:
        return SingularityLineParametrization(
            parameter=parameter,
            local_parameter=local,
            x_parameterization=None,
            y_parameterization=None,
            multiplicity=multiplicity,
            residual=residual,
            diagnostics={"status": "no_residual_root", "degree": _poly_degree(poly)},
        )
    if solution_index >= len(roots):
        raise IndexError("solution_index out of range for residual root solve")

    local_solution = sp.factor(roots[solution_index])
    return SingularityLineParametrization(
        parameter=parameter,
        local_parameter=local,
        x_parameterization=sp.factor(sp.sympify(point[x]) + local_solution),
        y_parameterization=sp.factor(sp.sympify(point[y]) + parameter * local_solution),
        multiplicity=multiplicity,
        residual=residual,
        diagnostics={
            "status": "ok",
            "degree": _poly_degree(poly),
            "residual_degree": _safe_degree(residual, local),
            "root_count": len(roots),
        },
    )


def _coefficient_conditions(
    numerator: sp.Expr,
    parameter: sp.Symbol,
    *,
    primitive: bool,
) -> RationalParametrizationConditions:
    """One condition per nonzero coefficient of ``numerator`` in ``parameter``."""
    try:
        poly = sp.Poly(numerator, parameter, domain="EX")
    except Exception as exc:  # pragma: no cover - defensive diagnostics path
        return RationalParametrizationConditions(
            parameter=parameter,
            numerator=numerator,
            conditions=[numerator] if numerator != 0 else [],
            diagnostics={
                "status": "not_polynomial_in_parameter",
                "error": str(exc),
            },
        )
    conditions = _nonzero_coefficients(poly, primitive=primitive)
    return RationalParametrizationConditions(
        parameter=parameter,
        numerator=numerator,
        conditions=conditions,
        diagnostics={
            "status": "ok",
            "degree": _poly_degree(poly),
            "condition_count": len(conditions),
        },
    )


def _nonzero_coefficients(poly: sp.Poly, *, primitive: bool) -> list[sp.Expr]:
    """The nonzero coefficients of ``poly``, top degree first, made primitive or expanded."""
    normalize = _primitive_expr if primitive else sp.expand
    return [normalize(coefficient) for coefficient in poly.all_coeffs() if coefficient != 0]


def _poly_degree(poly: sp.Poly) -> int | None:
    degree = poly.degree()
    return int(degree) if degree != -sp.oo else None


def _solve_equations(equations: Sequence[sp.Expr], unknowns: Sequence[sp.Symbol]) -> list[dict[sp.Symbol, sp.Expr]]:
    try:
        matrix, rhs = sp.linear_eq_to_matrix(equations, unknowns)
        solution_set = sp.linsolve((matrix, rhs), unknowns)
        if solution_set is sp.EmptySet:
            return []
        return [
            {
                symbol: value
                for symbol, value in zip(unknowns, solution, strict=True)
                if value != symbol
            }
            for solution in solution_set
        ]
    except Exception:
        pass
    return sp.solve(
        [sp.Eq(equation, 0) for equation in equations],
        unknowns,
        dict=True,
        simplify=False,
        rational=False,
    )


def _series_truncate(expr: sp.Expr, epsilon: sp.Symbol, order: int) -> sp.Expr:
    numerator, denominator = sp.fraction(sp.together(expr))
    numerator_coeffs = _polynomial_coefficients(numerator, epsilon, order)
    denominator_coeffs = _polynomial_coefficients(denominator, epsilon, order)
    denominator_constant = denominator_coeffs[0]
    if denominator_constant == 0:
        series = sp.series(sp.together(expr), epsilon, 0, order + 1).removeO()
        return sp.expand(series)

    inverse_denominator = [sp.Integer(0)] * (order + 1)
    inverse_denominator[0] = 1 / denominator_constant
    for power in range(1, order + 1):
        inverse_denominator[power] = -sum(
            denominator_coeffs[k] * inverse_denominator[power - k]
            for k in range(1, power + 1)
        ) / denominator_constant

    result = sp.Integer(0)
    for power in range(order + 1):
        coefficient = sum(
            numerator_coeffs[k] * inverse_denominator[power - k]
            for k in range(power + 1)
        )
        result += coefficient * epsilon**power
    return sp.expand(result)


def _polynomial_coefficients(expr: sp.Expr, epsilon: sp.Symbol, order: int) -> list[sp.Expr]:
    expanded = sp.expand(expr)
    try:
        poly = sp.Poly(expanded, epsilon, domain="EX")
    except Exception:
        fallback = sp.expand(sp.series(expanded, epsilon, 0, order + 1).removeO())
        return [fallback.coeff(epsilon, power) for power in range(order + 1)]
    return [sp.expand(poly.coeff_monomial(epsilon**power)) for power in range(order + 1)]


def polynomial_coefficients_in_symbol(expr: sp.Expr, symbol: sp.Symbol) -> dict[int, sp.Expr]:
    """Collect ``expr`` as a polynomial in one symbol without full coefficient expansion."""
    return dict(_polynomial_coefficients_in_symbol_cached(sp.sympify(expr), symbol))


@lru_cache(maxsize=_SPLIT_CACHE_SIZE)
def _polynomial_coefficients_in_symbol_cached(expr: sp.Expr, symbol: sp.Symbol) -> tuple[tuple[int, sp.Expr], ...]:
    expr = sp.sympify(expr)
    if expr == 0:
        return ()
    if expr == symbol:
        return ((1, sp.Integer(1)),)
    if not expr.has(symbol):
        return ((0, expr),)
    if isinstance(expr, sp.Add):
        out: dict[int, sp.Expr] = {}
        for arg in expr.args:
            for power, coefficient in _polynomial_coefficients_in_symbol_cached(arg, symbol):
                out[power] = out.get(power, 0) + coefficient
        return tuple((power, coefficient) for power, coefficient in out.items() if coefficient != 0)
    if isinstance(expr, sp.Mul):
        out: dict[int, sp.Expr] = {0: sp.Integer(1)}
        for arg in expr.args:
            factors = dict(_polynomial_coefficients_in_symbol_cached(arg, symbol))
            new: dict[int, sp.Expr] = {}
            for left_power, left_coefficient in out.items():
                for right_power, right_coefficient in factors.items():
                    power = left_power + right_power
                    new[power] = new.get(power, 0) + left_coefficient * right_coefficient
            out = new
        return tuple((power, coefficient) for power, coefficient in out.items() if coefficient != 0)
    if isinstance(expr, sp.Pow) and expr.exp.is_Integer and expr.exp >= 0:
        base = dict(_polynomial_coefficients_in_symbol_cached(expr.base, symbol))
        out: dict[int, sp.Expr] = {0: sp.Integer(1)}
        for _ in range(int(expr.exp)):
            new: dict[int, sp.Expr] = {}
            for left_power, left_coefficient in out.items():
                for right_power, right_coefficient in base.items():
                    power = left_power + right_power
                    new[power] = new.get(power, 0) + left_coefficient * right_coefficient
            out = new
        return tuple((power, coefficient) for power, coefficient in out.items() if coefficient != 0)
    return _polynomial_coefficients_in_symbol_cached(sp.expand(expr), symbol)


def _coefficient_symbol(variable: sp.Symbol, power: int, prefix: str) -> sp.Symbol:
    return sp.Symbol(f"{prefix}_{variable.name}_{power}")


def _quadratic_basis_split(
    expr: sp.Expr,
    r: sp.Symbol,
    s: sp.Symbol,
    r_square: sp.Expr,
    s_square: sp.Expr,
) -> tuple[sp.Expr, sp.Expr, sp.Expr, sp.Expr]:
    return _quadratic_basis_split_cached(sp.sympify(expr), r, s, sp.sympify(r_square), sp.sympify(s_square))


@lru_cache(maxsize=_SPLIT_CACHE_SIZE)
def _quadratic_basis_split_cached(
    expr: sp.Expr,
    r: sp.Symbol,
    s: sp.Symbol,
    r_square: sp.Expr,
    s_square: sp.Expr,
) -> tuple[sp.Expr, sp.Expr, sp.Expr, sp.Expr]:
    zero = sp.Integer(0)
    if expr == 0:
        return (zero, zero, zero, zero)
    if expr == 1:
        return (sp.Integer(1), zero, zero, zero)
    if expr == r:
        return (zero, sp.Integer(1), zero, zero)
    if expr == s:
        return (zero, zero, sp.Integer(1), zero)
    if not expr.has(r, s):
        return (expr, zero, zero, zero)
    if isinstance(expr, sp.Add):
        out = (zero, zero, zero, zero)
        for arg in expr.args:
            out = _basis_add(out, _quadratic_basis_split_cached(arg, r, s, r_square, s_square))
        return out
    if isinstance(expr, sp.Mul):
        out = (sp.Integer(1), zero, zero, zero)
        for arg in expr.args:
            out = _basis_mul(out, _quadratic_basis_split_cached(arg, r, s, r_square, s_square), r_square, s_square)
        return out
    if isinstance(expr, sp.Pow) and expr.exp.is_Integer:
        base = _quadratic_basis_split_cached(expr.base, r, s, r_square, s_square)
        out = (sp.Integer(1), zero, zero, zero)
        if expr.exp < 0:
            base = _basis_inverse(base, r_square, s_square)
        for _ in range(abs(int(expr.exp))):
            out = _basis_mul(out, base, r_square, s_square)
        return out
    return _quadratic_basis_split_cached(sp.expand(expr), r, s, r_square, s_square)


def _basis_add(
    left: tuple[sp.Expr, sp.Expr, sp.Expr, sp.Expr],
    right: tuple[sp.Expr, sp.Expr, sp.Expr, sp.Expr],
) -> tuple[sp.Expr, sp.Expr, sp.Expr, sp.Expr]:
    return tuple(left[index] + right[index] for index in range(4))  # type: ignore[return-value]


def _basis_mul(
    left: tuple[sp.Expr, sp.Expr, sp.Expr, sp.Expr],
    right: tuple[sp.Expr, sp.Expr, sp.Expr, sp.Expr],
    r_square: sp.Expr,
    s_square: sp.Expr,
) -> tuple[sp.Expr, sp.Expr, sp.Expr, sp.Expr]:
    left_0, left_r, left_s, left_rs = left
    right_0, right_r, right_s, right_rs = right
    rs_square = r_square * s_square
    return (
        left_0 * right_0 + r_square * left_r * right_r + s_square * left_s * right_s + rs_square * left_rs * right_rs,
        left_0 * right_r + left_r * right_0 + s_square * (left_s * right_rs + left_rs * right_s),
        left_0 * right_s + left_s * right_0 + r_square * (left_r * right_rs + left_rs * right_r),
        left_0 * right_rs + left_r * right_s + left_s * right_r + left_rs * right_0,
    )


def _basis_inverse(
    value: tuple[sp.Expr, sp.Expr, sp.Expr, sp.Expr],
    r_square: sp.Expr,
    s_square: sp.Expr,
) -> tuple[sp.Expr, sp.Expr, sp.Expr, sp.Expr]:
    value_0, value_r, value_s, value_rs = value
    multiplication_matrix = sp.Matrix(
        [
            [value_0, r_square * value_r, s_square * value_s, r_square * s_square * value_rs],
            [value_r, value_0, s_square * value_rs, s_square * value_s],
            [value_s, r_square * value_rs, value_0, r_square * value_r],
            [value_rs, value_s, value_r, value_0],
        ]
    )
    inverse = multiplication_matrix.LUsolve(sp.Matrix([1, 0, 0, 0]))
    return tuple(sp.cancel(entry) for entry in inverse)  # type: ignore[return-value]


__all__ = [
    "FormalSeriesAnalysis",
    "ParametrizedCurveSeriesConditions",
    "QuadraticRadicalBasis",
    "RationalParametrizationConditions",
    "SingularityLineParametrization",
    "parametrized_curve_series_conditions",
    "parametrized_curve_first_variation_conditions",
    "polynomial_coefficients_in_symbol",
    "rational_parametrization_conditions",
    "rational_parametrization_from_singularity",
    "solve_formal_series",
]
