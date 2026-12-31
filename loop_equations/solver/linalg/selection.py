from __future__ import annotations

from typing import Any

import sympy as sp

from ...results import IndependenceResult
from ..common import (
    ProgressCallback,
    normalize_equation_list_with_indices,
)
from .dependency import _dependency_coefficients, _domain_dependency_coefficients
from .independence import _independent_row_data, polynomial_row_data


def select_independent_loop_equations(
    equations: list[sp.Expr],
    vars_: list[sp.Symbol],
    *,
    track_dependencies: bool = True,
    progress_callback: ProgressCallback | None = None,
    progress_prefix: dict[str, Any] | None = None,
) -> IndependenceResult:
    """Select an independent polynomial subset and optional dependency data."""
    prefix = progress_prefix or {}
    normalized = normalize_equation_list_with_indices(equations)
    eqs = normalized["Equations"]
    original_indices = normalized["OriginalIndices"]

    if not eqs:
        return IndependenceResult(
            equations=[],
            original_indices=[],
            independent_indices=[],
            dependent_indices=[],
            independent_original_indices=[],
            dependent_original_indices=[],
            independent_equations=[],
            dependent_equations=[],
            dependencies={},
            variables=list(vars_),
            monomial_exponents=[],
        )

    row_data = polynomial_row_data(eqs, list(vars_))
    if row_data is None:
        raise ValueError("at least one equation is not polynomial in the requested variables")

    sparse_rows = row_data.sparse_rows
    column_count = len(row_data.monomial_exponents)
    independence = _independent_row_data(
        sparse_rows,
        column_count,
        progress_callback=progress_callback,
        progress_prefix=prefix,
    )
    independent_local = independence.independent_rows
    independent_set = set(independent_local)
    dependent_local = [idx for idx in range(1, len(eqs) + 1) if idx not in independent_set]

    independent_original = [original_indices[idx - 1] for idx in independent_local]
    dependent_original = [original_indices[idx - 1] for idx in dependent_local]

    dependencies: dict[int, dict[int, sp.Expr]] = {}
    if track_dependencies and independent_local and dependent_local:
        domain_result = _domain_dependency_coefficients(
            sparse_rows,
            dependent_local,
            independent_local,
            independent_original,
            column_count,
            independence.pivot_columns,
        )
        if domain_result is not None:
            dependencies = {
                dep_original: domain_result.get(dep_local, {})
                for dep_local, dep_original in zip(dependent_local, dependent_original, strict=True)
            }
        else:
            matrix = row_data.matrix
            basis_rows = [matrix[idx - 1] for idx in independent_local]
            basis_indices = independent_original
            for dep_local, dep_original in zip(dependent_local, dependent_original, strict=True):
                dependencies[dep_original] = _dependency_coefficients(matrix[dep_local - 1], basis_rows, basis_indices)

    return IndependenceResult(
        equations=eqs,
        original_indices=original_indices,
        independent_indices=independent_local,
        dependent_indices=dependent_local,
        independent_original_indices=independent_original,
        dependent_original_indices=dependent_original,
        independent_equations=[eqs[idx - 1] for idx in independent_local],
        dependent_equations=[eqs[idx - 1] for idx in dependent_local],
        dependencies=dependencies,
        variables=list(vars_),
        monomial_exponents=row_data.monomial_exponents,
    )


def find_loop_equation_dependencies(equations: list[sp.Expr], vars_: list[sp.Symbol]) -> dict[int, dict[int, sp.Expr]]:
    """Return dependency reconstructions for dependent equation rows."""
    return select_independent_loop_equations(equations, vars_).dependencies
