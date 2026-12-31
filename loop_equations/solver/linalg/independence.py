from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import sympy as sp
from sympy.polys.polyerrors import PolynomialError

from ..common import (
    ProgressCallback,
    _emit_progress,
    _numeric_probe_value,
)

#: A coefficient matrix row: ``{column index: nonzero entry}`` in ascending column order.
SparseRow = dict[int, Any]
#: Exact value of one matrix entry at the probe point, as a reduced ``(numerator,
#: denominator > 0)`` pair, or ``None`` when the entry does not evaluate to a rational.
#: The second argument is the shared probe point ``{symbol key: value}``; the
#: evaluator assigns values to the entry's symbols it has not met yet.
ProbeEvaluator = Callable[[Any, dict[Any, Any]], "tuple[int, int] | None"]

_PROBE_PRIMES = (1000003, 1000033, 1000037)


@dataclass(frozen=True)
class PolynomialRowData:
    """Coefficient matrix of equations over their monomial basis in ``vars_``."""

    sparse_rows: list[SparseRow]
    monomial_exponents: list[tuple[int, ...]]

    @property
    def matrix(self) -> list[list[sp.Expr]]:
        """Dense rows for the generic expression dependency solve."""
        return [
            [row.get(col, sp.S.Zero) for col in range(len(self.monomial_exponents))]
            for row in self.sparse_rows
        ]


@dataclass(frozen=True)
class IndependentRowData:
    """Independent-row selection from a coefficient matrix (modular or exact RREF).

    ``independent_rows`` are 1-based row indices. ``pivot_columns`` are the
    columns the modular elimination pivoted on (``None`` after exact RREF).
    """

    independent_rows: list[int]
    pivot_columns: list[int] | None


def polynomial_row_data(equations: list[sp.Expr], vars_: list[sp.Symbol]) -> PolynomialRowData | None:
    if not vars_:
        return PolynomialRowData(
            sparse_rows=[{0: value} if value != 0 else {} for value in map(sp.expand, equations)],
            monomial_exponents=[()],
        )

    rules_by_equation: list[dict[tuple[int, ...], sp.Expr]] = []
    monomials: set[tuple[int, ...]] = set()
    for eq in equations:
        try:
            poly = sp.Poly(eq, *vars_, domain="EX")
        except PolynomialError:
            return None
        rules = {tuple(monom): sp.expand(coeff) for monom, coeff in poly.terms()}
        rules_by_equation.append(rules)
        monomials.update(rules)

    monomial_exponents = sorted(monomials)
    columns = {monomial: col for col, monomial in enumerate(monomial_exponents)}
    # Walk present monomials in ascending column order, preserving the
    # deterministic parameter assignment of the row-major modular probe.
    sparse_rows = [
        {columns[m]: coefficient for m, coefficient in sorted(rules.items()) if coefficient != 0}
        for rules in rules_by_equation
    ]
    return PolynomialRowData(sparse_rows=sparse_rows, monomial_exponents=monomial_exponents)


def _expr_probe_value(expr: sp.Expr, substitutions: dict[sp.Symbol, sp.Rational]) -> tuple[int, int] | None:
    """Exact value of an Expr entry at the probe point (symbols assigned in ``str`` order)."""
    if expr.free_symbols:
        for symbol in sorted(expr.free_symbols, key=str):
            substitutions.setdefault(symbol, _numeric_probe_value(len(substitutions) + 1, 17))
        expr = expr.xreplace(substitutions)
    if expr.free_symbols:
        return None
    try:
        value = sp.Rational(expr)
    except Exception:
        try:
            value = sp.Rational(sp.cancel(expr))
        except Exception:
            return None
    return int(value.p), int(value.q)


def _modular_independent_rows(
    sparse_rows: list[SparseRow],
    column_count: int,
    probe_value: ProbeEvaluator,
    *,
    progress_callback: ProgressCallback | None = None,
    progress_prefix: dict[str, Any] | None = None,
) -> IndependentRowData | None:
    """Select independent rows by modular Gaussian elimination at a rational probe point.

    Rows are scanned in order and the first rows that raise the rank are kept
    (pivot = lowest remaining column); the scan stops early at full row or
    column rank. Every symbol is given a probe value the first time the
    row-major scan meets it, so the probe point -- and therefore the exact
    value of every entry -- is the same for all three primes: each entry is
    evaluated exactly once and only reduced per prime. Returns a lower bound
    when two or more successful probes agree below full rank, or ``None`` when
    no full or consistent sampled rank is available.
    """
    row_count = len(sparse_rows)
    if not sparse_rows or column_count == 0:
        return IndependentRowData(independent_rows=[], pivot_columns=[])

    prefix = progress_prefix or {}
    substitutions: dict[Any, Any] = {}
    exact: dict[tuple[int, int], tuple[int, int] | None] = {}
    successful: list[IndependentRowData] = []
    for prime in _PROBE_PRIMES:
        basis_by_pivot: dict[int, dict[int, int]] = {}
        independent: list[int] = []
        conversion_failed = False
        for row_index, row in enumerate(sparse_rows, start=1):
            vec: dict[int, int] = {}
            for column_index, value in row.items():
                key = (row_index, column_index)
                if key not in exact:
                    exact[key] = probe_value(value, substitutions)
                fraction = exact[key]
                if fraction is None or fraction[1] % prime == 0:
                    conversion_failed = True
                    break
                modular_value = fraction[0] * pow(fraction[1], -1, prime) % prime
                if modular_value:
                    vec[column_index] = modular_value
            if conversion_failed:
                break

            while vec:
                pivot = min(vec)
                basis_row = basis_by_pivot.get(pivot)
                if basis_row is None:
                    inverse = pow(vec[pivot], -1, prime)
                    normalized = {
                        column: (entry * inverse) % prime for column, entry in vec.items() if (entry * inverse) % prime
                    }
                    basis_by_pivot[pivot] = normalized
                    independent.append(row_index)
                    break
                factor = vec[pivot]
                for column, entry in basis_row.items():
                    updated = (vec.get(column, 0) - factor * entry) % prime
                    if updated:
                        vec[column] = updated
                    else:
                        vec.pop(column, None)

            if len(independent) in (row_count, column_count):
                return IndependentRowData(independent, sorted(basis_by_pivot))

        if conversion_failed:
            _emit_progress(progress_callback, "modular_independence_conversion_failed", **prefix, prime=prime)
            continue
        successful.append(IndependentRowData(independent, sorted(basis_by_pivot)))
    if len(successful) >= 2 and len({len(item.independent_rows) for item in successful}) == 1:
        return successful[0]
    return None


def _independent_row_data(
    sparse_rows: list[SparseRow],
    column_count: int,
    *,
    probe_value: ProbeEvaluator = _expr_probe_value,
    verify_dependencies_separately: bool = False,
    progress_callback: ProgressCallback | None = None,
    progress_prefix: dict[str, Any] | None = None,
) -> IndependentRowData:
    """Select a spanning independent subset, using exact RREF for an inconclusive probe.

    A nonzero modular minor proves independence. A rank below both matrix
    dimensions is only a lower bound, even if all primes agree, since every
    prime samples the same parameter values. A caller that subsequently
    verifies every dependency exactly can request that tentative basis.
    """
    if not sparse_rows:
        return IndependentRowData(independent_rows=[], pivot_columns=[])
    modular = _modular_independent_rows(
        sparse_rows,
        column_count,
        probe_value,
        progress_callback=progress_callback,
        progress_prefix=progress_prefix,
    )
    if modular is not None and (
        verify_dependencies_separately or len(modular.independent_rows) == min(len(sparse_rows), column_count)
    ):
        return modular
    return _exact_independent_row_data(sparse_rows, column_count, progress_callback, progress_prefix)


def _exact_independent_row_data(
    sparse_rows: list[SparseRow],
    column_count: int,
    progress_callback: ProgressCallback | None = None,
    progress_prefix: dict[str, Any] | None = None,
) -> IndependentRowData:
    """Exact independent rows (pivots of the transposed matrix's RREF)."""
    _emit_progress(progress_callback, "exact_independence_start", **(progress_prefix or {}), row_count=len(sparse_rows))
    if not sparse_rows or column_count == 0:
        return IndependentRowData(independent_rows=[], pivot_columns=None)
    entries = {(column, row): value for row, sparse in enumerate(sparse_rows) for column, value in sparse.items()}
    transposed = sp.MutableSparseMatrix(column_count, len(sparse_rows), entries)
    # Over a rational-function field such as QQ(a), DomainMatrix avoids
    # repeated expression-level cancellation at each pivot.
    try:
        _, pivots = transposed.to_DM().rref()
    except PolynomialError:  # noncommutative entries fit no domain
        _emit_progress(progress_callback, "exact_independence_expr_fallback", **(progress_prefix or {}))
        _, pivots = transposed.rref(simplify=False)
    independent = [int(pivot) + 1 for pivot in pivots]
    return IndependentRowData(independent_rows=independent, pivot_columns=None)
