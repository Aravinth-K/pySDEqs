from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import sympy as sp
from sympy.polys.polyerrors import PolynomialError

from ..common import (
    ProgressCallback,
    TrackedEquation,
    _canonical_tracked_entries,
    _emit_progress,
    _source_indices_for_local,
    _tracked_expressions,
)
from .dependency import _domain_dependency_coefficients
from .independence import _exact_independent_row_data, _independent_row_data


@dataclass(frozen=True)
class LevelConstraints:
    """The constraints one linear level carries down, plus its row counts."""

    constraint_entries: list[TrackedEquation]
    independent_count: int
    dependent_count: int
    linearity_seconds: float = 0.0


def _domain_constraint_combinations(
    residuals: list[sp.Expr],
    dependent: list[int],
    dependencies: dict[int, dict[int, sp.Expr]],
) -> dict[int, sp.Expr] | None:
    """Combine ``sum(c_i*residual_i) - residual_dep`` over a SymPy domain.

    Returns expanded constraint expressions keyed by dependent index, or
    ``None`` when the values do not fit a usable domain (callers fall back to
    Expr arithmetic).
    """
    from sympy.polys.constructor import construct_domain
    from sympy.polys.domains import EX, EXRAW

    try:
        coeff_values: list[sp.Expr] = []
        for dep in dependent:
            coeff_values.extend(dependencies.get(dep, {}).values())
        needed_residuals = sorted({idx for dep in dependent for idx in dependencies.get(dep, {})} | set(dependent))
        values = coeff_values + [residuals[idx - 1] for idx in needed_residuals]
        if not values:
            return {}
        domain, converted = construct_domain(values, field=True, extension=True)
        if domain in (EX, EXRAW):
            return None
        iterator = iter(converted)
        coeff_dom = {dep: {idx: next(iterator) for idx in dependencies.get(dep, {})} for dep in dependent}
        residual_dom = {idx: value for idx, value in zip(needed_residuals, iterator, strict=True)}

        combinations: dict[int, sp.Expr] = {}
        for dep in dependent:
            total = -residual_dom[dep]
            for idx, coeff in coeff_dom[dep].items():
                total += coeff * residual_dom[idx]
            combinations[dep] = sp.expand(domain.to_sympy(total))
        return combinations
    except Exception:
        return None


def _quick_linear_status_in_variables(expr: sp.Expr, var_set: set[sp.Symbol]) -> bool | None:
    """Return None when the expression shape needs the slower polynomial check."""
    for term in sp.Add.make_args(expr):
        degree = 0
        for factor in sp.Mul.make_args(term):
            if factor in var_set:
                degree += 1
            elif factor.free_symbols & var_set:
                # A target can occur both as a direct factor and inside its
                # apparent coefficient, as in x/(1+x) or x*a**x.
                base, exponent = factor.as_base_exp()
                if base not in var_set or not exponent.is_Integer or exponent < 0:
                    return None
                degree += int(exponent)
            if degree > 1:
                return False
    return True


def equations_linear_in_variables(equations: list[sp.Expr], vars_: list[sp.Symbol]) -> bool:
    if not vars_:
        return True
    var_set = set(vars_)
    for eq in equations:
        present_set = eq.free_symbols & var_set
        if not present_set:
            continue
        quick_status = _quick_linear_status_in_variables(eq, var_set)
        if quick_status is False:
            return False
        if quick_status is True:
            continue
        present_vars = tuple(sorted(present_set, key=str))
        try:
            poly = sp.Poly(eq, *present_vars, domain="EX")
        except (PolynomialError, RecursionError):
            return False
        if poly.total_degree() > 1:
            return False
    return True


def _linear_coefficient_rows(equations: list[sp.Expr], vars_: list[sp.Symbol]) -> list[dict[int, sp.Expr]]:
    """Sparse coefficient rows ``{column: sp.expand(eq.coeff(var))}`` (nonzero, ascending columns)."""
    var_set = set(vars_)
    rows: list[dict[int, sp.Expr]] = []
    for eq in equations:
        present = eq.free_symbols & var_set
        row: dict[int, sp.Expr] = {}
        for column, var in enumerate(vars_):
            if var in present:
                coefficient = sp.expand(eq.coeff(var))
                if coefficient != 0:
                    row[column] = coefficient
        rows.append(row)
    return rows


def _linear_constraint_data(
    working: Sequence[TrackedEquation],
    level_vars: list[sp.Symbol],
    simplify: bool,
    *,
    progress_callback: ProgressCallback | None = None,
    progress_prefix: dict[str, Any] | None = None,
) -> LevelConstraints:
    """General (fraction-field) path for one linear level: constraints ``sum(c_i*r_i) - r_dep``.

    ``working`` is the level's canonical working set. The dependency
    coefficients are verified on every column, so the level resolvents cancel
    exactly and the combination only needs each equation's residual (the
    equation with the level variables zeroed).
    """
    equations = _tracked_expressions(working)
    prefix = progress_prefix or {}
    sparse_rows = _linear_coefficient_rows(equations, level_vars)
    independence = _independent_row_data(
        sparse_rows,
        len(level_vars),
        verify_dependencies_separately=True,
        progress_callback=progress_callback,
        progress_prefix=prefix,
    )
    independent = independence.independent_rows
    dependent = sorted(set(range(1, len(equations) + 1)) - set(independent))
    dependencies = _domain_dependency_coefficients(
        sparse_rows, dependent, independent, independent, len(level_vars), independence.pivot_columns
    )
    if dependencies is None and independence.pivot_columns is not None:
        # A row the modular probe called dependent is not (an unlucky probe
        # point): redo the selection exactly and solve again.
        _emit_progress(progress_callback, "linear_dependency_exact_recompute", **prefix)
        independence = _exact_independent_row_data(sparse_rows, len(level_vars))
        independent = independence.independent_rows
        dependent = sorted(set(range(1, len(equations) + 1)) - set(independent))
        dependencies = _domain_dependency_coefficients(
            sparse_rows, dependent, independent, independent, len(level_vars), None
        )
    if dependencies is None:
        raise ValueError(
            "levelwise linear elimination: the level's coefficient matrix has no exact commutative "
            "coefficient field (noncommutative or non-algebraic entries), so its dependent rows "
            "cannot be solved exactly"
        )
    zero_map = {var: sp.Integer(0) for var in level_vars}
    residuals = [eq.xreplace(zero_map) for eq in equations]
    domain_combinations = _domain_constraint_combinations(residuals, dependent, dependencies)
    if domain_combinations is None:
        _emit_progress(progress_callback, "linear_constraints_expr_fallback", **prefix, dependent_count=len(dependent))

    constraint_entries: list[TrackedEquation] = []
    for dep in dependent:
        coeffs = dependencies.get(dep, {})
        if domain_combinations is not None:
            constraint = domain_combinations[dep]
        else:
            constraint = sp.expand(
                sum(coeff * residuals[idx - 1] for idx, coeff in coeffs.items()) - residuals[dep - 1]
            )
        if simplify:
            constraint = sp.simplify(constraint)
        sources = sorted(
            set(_source_indices_for_local(working, [dep]) + _source_indices_for_local(working, list(coeffs)))
        )
        constraint_entries.append(TrackedEquation(constraint, tuple(sources)))
    return LevelConstraints(
        constraint_entries=_canonical_tracked_entries(constraint_entries, assume_normalized=not simplify),
        independent_count=len(independent),
        dependent_count=len(dependent),
    )
