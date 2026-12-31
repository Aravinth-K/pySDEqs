"""Levelwise linear elimination in FLINT over the Laurent ring QQ[x, x^-1].

At one level write each equation as ``sum_v C_v * v + r = 0`` in the
resolvents ``v`` of that level. A modular probe proposes independent rows
of the coefficient matrix. For each dependent row, solve exactly for
``C_dep = sum_i c_i C_i`` and verify the remaining columns. Subtraction
eliminates the level variables and leaves the constraint
``sum_i c_i r_i - r_dep = 0`` for the next level.

A Laurent polynomial is represented by an ``fmpq_mpoly`` divided by a
monomial. Pivots consisting of a single term are units in this ring,
so elimination can introduce powers such as ``t3**-2`` without requiring
general rational functions. Carried constraints stay in FLINT across
levels. Deduplication uses the reduced Laurent representation before
conversion to canonical expanded SymPy expressions.

The caller uses the fraction-field solver if the input lies outside
the ring, a unit pivot is unavailable or the probe fails verification.
A nonlinear level is reported separately for resolvent closure.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from time import perf_counter
from typing import Any

import sympy as sp
from flint import fmpq

from ..common import (
    ProgressCallback,
    TrackedEquation,
    _emit_progress,
    _merge_exact_duplicates,
    _numeric_probe_value,
)
from ..poly_bridge import PolynomialSpace
from .constraints import LevelConstraints
from .independence import _modular_independent_rows

#: Sparse monomial ``((position, exponent), ...)`` with positive exponents, or ``None`` for 1.
Shift = tuple[tuple[int, int], ...] | None
#: ``(poly, shift)`` stands for ``poly / x**shift``.
Laurent = tuple[Any, Shift]

#: A nonlinear level marks the start of resolvent closure.
NONLINEAR = "Nonlinear"


@dataclass(frozen=True, eq=False)
class LaurentEquation:
    """A FLINT row ``poly / x**shift`` and its provenance.

    Input rows retain the canonical SymPy expression in ``expr``.
    """

    poly: Any
    shift: Shift
    sources: tuple[int, ...]
    carry_constraint: bool = False
    expr: sp.Expr | None = None


class LaurentLevelElimination:
    """Share one generator space across all levels in a solve."""

    def __init__(self, equations: Sequence[sp.Expr]):
        symbols = set().union(*(equation.free_symbols for equation in equations)) if equations else set()
        # Only commutative Symbols qualify. Other atoms such as Indexed
        # couplings require the general solver. Sort by printed name to
        # match the modular probe's assignment of values to symbols.
        generators = [symbol for symbol in symbols if isinstance(symbol, sp.Symbol) and symbol.is_commutative]
        self.space = PolynomialSpace(sorted(generators, key=lambda symbol: (str(symbol), sp.default_sort_key(symbol))))
        self._ring = _LaurentRing(self.space)
        self._converted: dict[sp.Expr, Laurent | None] = {}

    def working_set(
        self,
        level_base: Sequence[TrackedEquation],
        carried: Sequence[TrackedEquation | LaurentEquation],
    ) -> list[LaurentEquation] | None:
        """Build the canonical working set, or return ``None`` for non-Laurent input.

        Visit base rows before carried rows, setting the carry flag only
        for the latter. Drop zeros and merge the sources of each repeated
        equation into its first occurrence.
        """
        entries: list[LaurentEquation] = []
        for entry, carry in [(entry, False) for entry in level_base] + [(entry, True) for entry in carried]:
            if isinstance(entry, LaurentEquation):
                entries.append(replace(entry, carry_constraint=carry))
                continue
            pair = self._laurent(entry.equation)
            if pair is None:
                return None
            entries.append(LaurentEquation(pair[0], pair[1], entry.sources, carry, entry.equation))
        return _canonical_laurent_entries(entries)

    def tracked(self, entries: Sequence[TrackedEquation | LaurentEquation]) -> list[TrackedEquation]:
        """The entries as :class:`TrackedEquation` (canonical Exprs)."""
        return [
            entry
            if isinstance(entry, TrackedEquation)
            else TrackedEquation(
                entry.expr if entry.expr is not None else self._ring.to_expr((entry.poly, entry.shift)),
                entry.sources,
                entry.carry_constraint,
            )
            for entry in entries
        ]

    def _laurent(self, equation: sp.Expr) -> Laurent | None:
        if equation in self._converted:
            return self._converted[equation]
        pair = None
        # Convert over the equation's own symbols, then embed (see ``_LaurentRing.to_expr``).
        positions = [self.space.index.get(symbol) for symbol in equation.free_symbols]
        converted = None
        if None not in positions:
            positions.sort()
            local = PolynomialSpace([self.space.gens[position] for position in positions])
            converted = local.to_laurent_fmpq_mpoly(equation)
        if converted is not None:
            poly, shift = converted
            pair = (
                poly.project_to_context(self.space.fmpq_context, mapping=dict(enumerate(positions))),
                tuple((positions[i], e) for i, e in enumerate(shift) if e) or None,
            )
        self._converted[equation] = pair
        return pair

    def eliminate(
        self,
        working: Sequence[LaurentEquation],
        level_vars: Sequence[sp.Symbol],
        *,
        progress_callback: ProgressCallback | None = None,
        progress_prefix: dict[str, Any] | None = None,
    ) -> LevelConstraints | str | None:
        """Return the level constraints, :data:`NONLINEAR`, or ``None`` for the general solver."""
        prefix = progress_prefix or {}
        ring = self._ring
        split_start = perf_counter()
        split = _split_by_level_variables(working, [self.space.index.get(var) for var in level_vars])
        linearity_seconds = perf_counter() - split_start
        if split is None:
            return NONLINEAR
        rows, residuals = split

        probe_point = [fmpq(1)] * self.space.nvars
        independence = _modular_independent_rows(
            rows,
            len(level_vars),
            lambda value, substitutions: ring.probe_value(value, substitutions, probe_point),
            progress_callback=progress_callback,
            progress_prefix=prefix,
        )
        if independence is None:
            _emit_progress(progress_callback, "linear_level_general_path", **prefix, reason="UnstableModularRank")
            return None
        independent = independence.independent_rows
        independent_set = set(independent)
        dependent = [index for index in range(1, len(working) + 1) if index not in independent_set]
        coefficients = _unit_pivot_dependencies(ring, rows, independent, dependent, independence.pivot_columns)
        if coefficients is None:
            _emit_progress(progress_callback, "linear_level_general_path", **prefix, reason="NoUnitPivotSolve")
            return None

        constraints: list[LaurentEquation] = []
        for dep in dependent:
            basis = coefficients[dep]
            total = ring.negated(residuals[dep - 1])
            for basis_index, coefficient in basis.items():
                total = ring.add(total, ring.mul(coefficient, residuals[basis_index - 1]))
            sources = set(working[dep - 1].sources)
            for basis_index in basis:
                sources.update(working[basis_index - 1].sources)
            poly, shift = ring.reduced(total)
            constraints.append(LaurentEquation(poly, shift, tuple(sorted(sources))))
        return LevelConstraints(
            constraint_entries=_canonical_laurent_entries(constraints),
            independent_count=len(independent),
            dependent_count=len(dependent),
            linearity_seconds=linearity_seconds,
        )


def _canonical_laurent_entries(entries: Sequence[LaurentEquation]) -> list[LaurentEquation]:
    """Merge duplicate Laurent rows using the same rules as ``_canonical_tracked_entries``."""
    return _merge_exact_duplicates(
        entries,
        lambda entry: entry.poly,
        lambda entry: (entry.shift, len(entry.poly), entry.poly.leading_coefficient()),
        lambda entry, sources: replace(entry, sources=sources),
    )


def _split_by_level_variables(
    working: Sequence[LaurentEquation], level_positions: Sequence[int | None]
) -> tuple[list[dict[int, Laurent]], list[Laurent]] | None:
    """Split linear equations into coefficient rows ``{column: C_v}`` and residuals ``r``.

    Return ``None`` if the total degree in level resolvents exceeds one
    or a denominator contains a level resolvent.
    """
    columns = [(column, position) for column, position in enumerate(level_positions) if position is not None]
    level_set = {position for _, position in columns}
    rows: list[dict[int, Laurent]] = []
    residuals: list[Laurent] = []
    for entry in working:
        poly, shift = entry.poly, entry.shift
        if shift is not None and any(position in level_set for position, _ in shift):
            return None
        degrees = poly.degrees()
        present = [(column, position) for column, position in columns if degrees[position]]
        if not present:
            rows.append({})
            residuals.append((poly, shift))
            continue
        if any(degrees[position] > 1 for _, position in present):
            return None
        row: dict[int, Laurent] = {}
        for column, position in present:
            coefficient = poly.derivative(position)
            coefficient_degrees = coefficient.degrees()
            if any(coefficient_degrees[other] for _, other in present):
                return None
            row[column] = (coefficient, shift)
        rows.append(row)
        residuals.append((poly.subs({position: 0 for _, position in present}), shift))
    return rows, residuals


def _unit_pivot_dependencies(
    ring: _LaurentRing,
    rows: list[dict[int, Laurent]],
    independent: list[int],
    dependent: list[int],
    pivot_columns: list[int] | None,
) -> dict[int, dict[int, Laurent]] | None:
    """Express dependent rows as linear combinations of basis rows.

    Solve the square system on the pivot columns by sparse elimination
    with unit pivots, preferring constants. Verify the other columns
    exactly. Return ``None`` if a unit pivot is unavailable or verification
    fails.
    """
    if not dependent:
        return {}
    if not independent:
        # Zero sampled rank does not prove the coefficient rows vanish.
        # Decline the fast path unless the empty basis reconstructs them.
        if any(rows[dep - 1] for dep in dependent):
            return None
        return {dep: {} for dep in dependent}
    rank = len(independent)
    if pivot_columns is None or len(pivot_columns) < rank:
        return None
    pivot_position = {column: position for position, column in enumerate(pivot_columns[:rank])}

    # At pivot column p, matrix[p][r] holds basis row r and rhs[p][j] dependent row j.
    matrix: list[dict[int, Laurent]] = [{} for _ in range(rank)]
    rhs: list[dict[int, Laurent]] = [{} for _ in range(rank)]
    for r, local in enumerate(independent):
        for column, value in rows[local - 1].items():
            if column in pivot_position:
                matrix[pivot_position[column]][r] = value
    for j, local in enumerate(dependent):
        for column, value in rows[local - 1].items():
            if column in pivot_position:
                rhs[pivot_position[column]][j] = value

    open_rows = set(range(rank))
    open_unknowns = list(range(rank))
    eliminated: list[tuple[int, int, Laurent]] = []
    while open_unknowns:
        choice = None
        for r in open_unknowns:
            candidates = [p for p in open_rows if r in matrix[p] and len(matrix[p][r][0]) == 1]
            if candidates:
                p = min(candidates, key=lambda q: (not matrix[q][r][0].is_constant(), len(matrix[q]), q))
                choice = (p, r)
                break
        if choice is None:
            return None
        p, r = choice
        open_rows.remove(p)
        open_unknowns.remove(r)
        inverse = ring.unit_inverse(matrix[p][r])
        for q in open_rows:
            entry = matrix[q].pop(r, None)
            if entry is None:
                continue
            factor = ring.mul(entry, inverse)
            for unknown, value in matrix[p].items():
                if unknown != r:
                    ring.subtract_into(matrix[q], unknown, ring.mul(factor, value))
            for j, value in rhs[p].items():
                ring.subtract_into(rhs[q], j, ring.mul(factor, value))
        eliminated.append((p, r, inverse))

    solution: dict[int, dict[int, Laurent]] = {}
    for p, r, inverse in reversed(eliminated):
        accumulated = dict(rhs[p])
        for unknown, value in matrix[p].items():
            if unknown == r:
                continue
            for j, known in solution[unknown].items():
                ring.subtract_into(accumulated, j, ring.mul(value, known))
        solution[r] = {j: ring.mul(value, inverse) for j, value in accumulated.items()}

    # Verify the non-pivot columns exactly (the pivot columns hold by construction).
    reconstructed: dict[int, dict[int, Laurent]] = {}
    for j, local in enumerate(dependent):
        for column, value in rows[local - 1].items():
            if column not in pivot_position:
                reconstructed.setdefault(column, {})[j] = value
    for r, local in enumerate(independent):
        for column, value in rows[local - 1].items():
            if column not in pivot_position:
                residual = reconstructed.setdefault(column, {})
                for j, coefficient in solution[r].items():
                    ring.subtract_into(residual, j, ring.mul(value, coefficient))
    if any(reconstructed.values()):
        return None

    coefficients: dict[int, dict[int, Laurent]] = {dep: {} for dep in dependent}
    for r, local in enumerate(independent):
        for j, value in solution[r].items():
            coefficients[dependent[j]][local] = value
    return coefficients


class _LaurentRing:
    """Arithmetic on ``(poly, shift)`` pairs in one FLINT context."""

    def __init__(self, space: PolynomialSpace):
        self.space = space
        self.context = space.fmpq_context
        self._gens = self.context.gens()
        self._powers: dict[tuple[int, int], Any] = {}

    def monomial(self, shift: Shift) -> Any:
        result = self.context.constant(1)
        for position, exponent in shift or ():
            power = self._powers.get((position, exponent))
            if power is None:
                power = self._powers[(position, exponent)] = self._gens[position] ** exponent
            result = result * power
        return result

    def mul(self, a: Laurent, b: Laurent) -> Laurent:
        poly = a[0] * b[0]
        if a[1] is None:
            return poly, b[1]
        if b[1] is None:
            return poly, a[1]
        exponents = dict(a[1])
        for position, exponent in b[1]:
            exponents[position] = exponents.get(position, 0) + exponent
        return poly, tuple(sorted(exponents.items()))

    @staticmethod
    def negated(a: Laurent) -> Laurent:
        return -a[0], a[1]

    def add(self, a: Laurent, b: Laurent) -> Laurent:
        if a[1] == b[1]:
            return a[0] + b[0], a[1]
        shift_a, shift_b = dict(a[1] or ()), dict(b[1] or ())
        common = tuple(
            sorted(
                (position, max(shift_a.get(position, 0), shift_b.get(position, 0)))
                for position in shift_a.keys() | shift_b.keys()
            )
        )
        return self._padded(a[0], shift_a, common) + self._padded(b[0], shift_b, common), common

    def _padded(self, poly: Any, own: dict[int, int], common: tuple[tuple[int, int], ...]) -> Any:
        """``poly`` brought from denominator ``x**own`` to ``x**common``."""
        pad = tuple((position, e - own.get(position, 0)) for position, e in common if e != own.get(position, 0))
        return poly * self.monomial(pad) if pad else poly

    def subtract_into(self, target: dict[int, Laurent], key: int, value: Laurent) -> None:
        """``target[key] -= value``, dropping the entry when it cancels."""
        current = target.get(key)
        updated = self.negated(value) if current is None else self.add(current, self.negated(value))
        if updated[0].is_zero():
            target.pop(key, None)
        else:
            target[key] = updated

    def unit_inverse(self, unit: Laurent) -> Laurent:
        """Inverse of a single term ``c * x**m / x**s``: ``(1/c) * x**s / x**m``."""
        poly, shift = unit
        (monomial,), (coefficient,) = poly.monoms(), poly.coeffs()
        return self.monomial(shift) / fmpq(coefficient), (
            tuple((position, int(e)) for position, e in enumerate(monomial) if e) or None
        )

    def reduced(self, a: Laurent) -> Laurent:
        """The same Laurent polynomial over its smallest monomial (``None`` shift if polynomial)."""
        poly, shift = a
        if shift is None or poly.is_zero():
            return poly, None if poly.is_zero() else shift
        lowest = poly.term_content().degrees()
        common = tuple((position, min(int(lowest[position]), e)) for position, e in shift)
        common = tuple((position, e) for position, e in common if e)
        if common:
            poly = poly / self.monomial(common)
            divided = dict(common)
            shift = tuple((position, e - divided.get(position, 0)) for position, e in shift)
            shift = tuple((position, e) for position, e in shift if e)
        return poly, shift or None

    def probe_value(self, value: Laurent, substitutions: dict[int, Any], probe_point: list[Any]) -> tuple[int, int]:
        """Evaluate an entry exactly at the probe point (see ``independence._expr_probe_value``).

        Assign values in generator order to the symbols with a nonzero
        exponent in at least one term.
        """
        poly, shift = value
        highest = poly.degrees()
        symbols = {position for position, degree in enumerate(highest) if degree}
        if shift is not None:
            lowest = poly.term_content().degrees()
            for position, offset in shift:
                if highest[position] == lowest[position] == offset:
                    symbols.discard(position)
                else:
                    symbols.add(position)
        for position in sorted(symbols):
            if position not in substitutions:
                probe = _numeric_probe_value(len(substitutions) + 1, 17)
                substitutions[position] = probe
                probe_point[position] = fmpq(int(probe.p), int(probe.q))
        result = poly(*probe_point)
        for position, offset in shift or ():
            result /= probe_point[position] ** offset
        return int(result.p), int(result.q)

    def to_expr(self, a: Laurent) -> sp.Expr:
        """Build the canonical expanded expression for ``poly / x**shift``.

        FLINT exports dense exponent tuples. A quartic-node row may use
        a few dozen of a thousand generators, so project to the generators
        present in this row before reading its terms.
        """
        poly, shift = a
        positions = {position for position, degree in enumerate(poly.degrees()) if degree}
        positions = sorted(positions.union(position for position, _ in shift or ()))
        local = PolynomialSpace([self.space.gens[position] for position in positions])
        local_index = {position: i for i, position in enumerate(positions)}
        local_poly = poly.project_to_context(local.fmpq_context, mapping=local_index)
        if shift is None:
            return local.to_expr(local_poly)
        denominator = [0] * len(positions)
        for position, exponent in shift:
            denominator[local_index[position]] = exponent
        return local.to_expr(local_poly, monomial_denominator=tuple(denominator))
