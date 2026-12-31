from __future__ import annotations

from typing import Any

import sympy as sp
from sympy.polys.constructor import construct_domain
from sympy.polys.domains import EX, EXRAW
from sympy.polys.matrices import DomainMatrix

from ..common import (
    _linear_coeff_is_zero,
    _maybe_simplify_linear_coeff,
)


def _dependency_coefficients(
    row: list[sp.Expr],
    basis_rows: list[list[sp.Expr]],
    basis_indices: list[int],
    *,
    simplify: bool = True,
) -> dict[int, sp.Expr]:
    if not basis_rows:
        return {}

    a_matrix = sp.Matrix(basis_rows).T
    b_matrix = sp.Matrix(row)
    coefficient_symbols = sp.symbols(f"__dependency_coeff_0:{len(basis_rows)}")
    try:
        solution_set = sp.linsolve((a_matrix, b_matrix), coefficient_symbols)
    except Exception:
        return {}
    if not solution_set:
        return {}

    solution = next(iter(solution_set))
    substitutions = {
        symbol: 0 for symbol in coefficient_symbols if any(symbol in expr.free_symbols for expr in solution)
    }
    coeffs = [_maybe_simplify_linear_coeff(expr.subs(substitutions), simplify) for expr in solution]
    if any(expr.has(sp.zoo, sp.oo, -sp.oo, sp.nan) for expr in coeffs):
        return {}
    return {
        basis_index: coeff
        for basis_index, coeff in zip(basis_indices, coeffs, strict=True)
        if not _linear_coeff_is_zero(coeff, simplify)
    }


def _exact_field(values: list[sp.Expr]) -> tuple[Any, list[Any]] | None:
    """An exact field holding every value, with the values converted into it, or ``None``.

    ``construct_domain`` picks ``EX`` whenever an algebraic number sits next to
    a free symbol (``[sqrt(2), t]``), although ``K(gens)`` -- ``K`` the
    algebraic field of the numeric coefficients, e.g. ``QQ<sqrt(105)>(z, t2)``
    -- is exact; build that field explicitly. ``None`` when no exact field
    fits (a non-algebraic constant); noncommutative entries raise
    ``PolynomialError``.
    """
    domain, converted = construct_domain(values, field=True, extension=True)
    if domain not in (EX, EXRAW):
        return domain, converted
    gens = sorted(set().union(*(value.free_symbols for value in values)), key=sp.default_sort_key)
    if not gens:
        return None
    numeric = [
        coefficient
        for value in values
        for part in sp.fraction(sp.together(value))
        for coefficient in sp.Poly(part, *gens).coeffs()
    ]
    algebraic, _ = construct_domain(numeric, field=True, extension=True)
    if algebraic in (EX, EXRAW):
        return None
    domain = algebraic.frac_field(*gens)
    return domain, [domain.from_sympy(value) for value in values]


def _domain_dependency_coefficients(
    sparse_rows: list[dict[int, sp.Expr]],
    dependent_indices: list[int],
    basis_local_indices: list[int],
    basis_labels: list[int],
    column_count: int,
    pivot_columns_hint: list[int] | None,
) -> dict[int, dict[int, sp.Expr]] | None:
    """Batch-solve dependent rows as exact combinations of basis rows.

    All arithmetic happens over an exact fraction field holding the matrix
    entries (typically ``QQ(z, ...)``, ``K(z, ...)`` for algebraic couplings;
    see :func:`_exact_field`), which avoids the
    per-coefficient ``cancel``/``simplify`` churn of Expr arithmetic. The
    solve is exact on the pivot columns, and every reconstruction is verified
    against the remaining columns, so a non-``None`` result is exact. Returns
    ``None`` when the entries do not fit a usable domain, the pivot system is
    singular, or a row deemed dependent is not (an unlucky modular rank).
    """
    if not dependent_indices:
        return {}
    try:
        positions: list[tuple[int, int]] = []
        values: list[sp.Expr] = []
        for local in [*basis_local_indices, *dependent_indices]:
            for col, value in sparse_rows[local - 1].items():
                positions.append((local, col))
                values.append(sp.sympify(value))
        if not values:
            return {dep: {} for dep in dependent_indices}
        field = _exact_field(values)
        if field is None:
            return None
        domain, converted = field
        if not basis_local_indices:
            # A probe may annihilate nonzero coefficients at its sample point.
            # Verify empty-basis dependencies in the exact field: a nonempty
            # Expr row may itself vanish after rational-function cancellation.
            if any(value != domain.zero for value in converted):
                return None
            return {dep: {} for dep in dependent_indices}
        element = dict(zip(positions, converted, strict=True))

        rank = len(basis_local_indices)
        if pivot_columns_hint is not None and len(pivot_columns_hint) >= rank:
            pivot_columns = [int(col) for col in pivot_columns_hint[:rank]]
        else:
            basis_dod = {
                row: {col: element[(local, col)] for col in sparse_rows[local - 1]}
                for row, local in enumerate(basis_local_indices)
            }
            _, pivots = DomainMatrix(basis_dod, (rank, column_count), domain).rref()
            if len(pivots) < rank:
                return None
            pivot_columns = [int(col) for col in pivots[:rank]]

        pivot_position = {col: position for position, col in enumerate(pivot_columns)}
        solver_dod: dict[int, dict[int, Any]] = {}
        for row, local in enumerate(basis_local_indices):
            for col in sparse_rows[local - 1]:
                if col in pivot_position:
                    solver_dod.setdefault(pivot_position[col], {})[row] = element[(local, col)]
        solver_dm = DomainMatrix(solver_dod, (rank, rank), domain)

        rhs_dod: dict[int, dict[int, Any]] = {}
        for j, dep in enumerate(dependent_indices):
            for col in sparse_rows[dep - 1]:
                if col in pivot_position:
                    rhs_dod.setdefault(pivot_position[col], {})[j] = element[(dep, col)]
        rhs_dm = DomainMatrix(rhs_dod, (rank, len(dependent_indices)), domain)

        solution = solver_dm.lu_solve(rhs_dm)

        # The exact solve satisfies the pivot columns by construction; verify
        # the reconstruction on every OTHER column: a mistaken dependent row
        # (e.g. an unlucky modular rank) must not be silently treated as dependent.
        other_columns = [col for col in range(column_count) if col not in pivot_position]
        if other_columns:
            other_position = {col: position for position, col in enumerate(other_columns)}
            basis_t_dod: dict[int, dict[int, Any]] = {}
            for row, local in enumerate(basis_local_indices):
                for col in sparse_rows[local - 1]:
                    if col in other_position:
                        basis_t_dod.setdefault(other_position[col], {})[row] = element[(local, col)]
            other_rhs_dod: dict[int, dict[int, Any]] = {}
            for j, dep in enumerate(dependent_indices):
                for col in sparse_rows[dep - 1]:
                    if col in other_position:
                        other_rhs_dod.setdefault(other_position[col], {})[j] = element[(dep, col)]
            shape = (len(other_columns), len(dependent_indices))
            leftover = DomainMatrix(basis_t_dod, (len(other_columns), rank), domain) * solution - DomainMatrix(
                other_rhs_dod, shape, domain
            )
            if leftover.to_dok():
                return None

        dependencies: dict[int, dict[int, sp.Expr]] = {dep: {} for dep in dependent_indices}
        for (row, j), value in solution.to_dok().items():
            if value:
                dependencies[dependent_indices[int(j)]][basis_labels[int(row)]] = domain.to_sympy(value)
        return dependencies
    except Exception:
        return None
