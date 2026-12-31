"""Eliminate unprotected auxiliary resolvents after the levelwise linear solve.

Each sweep visits the remaining levels in descending order, solving
linear pivots and clearing denominators on substitution. Sweeps stop
when no more variables can be solved or the iteration limit is reached.
The correlator rules are then applied to the surviving equations.

Polynomial rows over QQ share one FLINT :class:`PolynomialSpace`. SymPy
normalizes the selected pivots and solves sparse blocks. Unsupported
coefficients, non-polynomial rules or ``simplify_intermediate`` use SymPy
rows and emit ``resolvent_closure_expr_fallback``. The result records the
row representation.

The following choices affect the equations passed to final elimination.

* Direct pivots contain one remaining level variable and are linear in it.
  For each variable prefer the row with fewest free symbols, breaking
  ties by row index. Apply the batch in order of symbol count and variable
  name. For the last remaining variable take the first qualifying row.
* The single-pivot fallback minimizes (symbol count, variable name, row
  index) among linear pivots whose coefficient is independent of the
  other remaining level variables.
* Preserve the scale of SymPy's numerator and denominator. Clear each row
  to its own degree in the substituted variable, omitting unit denominators.
* Direct and single pivots skip the pivot rows. Block substitution acts
  on all rows. Drop zeros and merge exact duplicates into their first
  occurrence, taking the union of their sources.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from typing import Any

import sympy as sp

from ..variables import compose_rules
from .common import (
    ProgressCallback,
    TrackedEquation,
    _emit_progress,
    _has_invalid_values,
    _merge_exact_duplicates,
    _resolvent_variable_level,
    _source_indices_for_local,
    loop_variable_depth,
    normalize_equation,
)
from .correlators import _sparse_linear_block_rule_data
from .poly_bridge import PolynomialSpace, coefficients_by_power

# Limit repeated sweeps over the unprotected levels.
_DRIVER_MAX_ITERATIONS = 20

# Bound the size of the system passed to the sparse block solver.
_BLOCK_SOLVE_MAX_EQUATION_COUNT = 500

# var -> (numerator, denominator) of its solution, in the row representation.
RuleFractions = dict[sp.Symbol, tuple[Any, Any]]


class _NotPolynomialOverQQ(Exception):
    """A row requires coefficients outside QQ or a non-polynomial expression."""


class _Row:
    """A closure equation in the active representation, with its provenance."""

    __slots__ = ("poly", "symbols", "sources", "carry_constraint", "expr")

    def __init__(self, poly, symbols, sources, carry_constraint, expr=None):
        self.poly = poly
        self.symbols = symbols
        self.sources = sources
        self.carry_constraint = carry_constraint
        self.expr = expr  # the canonical Expr, once known


def _substitute_fractions_clearing_denominators(
    equation: sp.Expr,
    rule_fractions: dict[sp.Symbol, tuple[sp.Expr, sp.Expr]],
) -> sp.Expr | None:
    """Substitute ``var -> num/den`` and clear denominators in an expanded expression.

    With ``m_v`` the maximal exponent of ``var`` in the equation, replace
    ``var**k`` by ``num**k * den**(m_v - k)`` in each term. Return ``None``
    to request generic substitution for non-polynomial input.
    """
    present = [var for var in rule_fractions if var in equation.free_symbols]
    if not present:
        return equation
    present_set = set(present)

    term_data: list[tuple[list[sp.Expr], dict[sp.Symbol, int]]] = []
    max_degree = dict.fromkeys(present, 0)
    for term in sp.Add.make_args(equation):
        if not (term.free_symbols & present_set):
            term_data.append(([term], {}))
            continue
        powers: dict[sp.Symbol, int] = {}
        rest_factors: list[sp.Expr] = []
        for factor in sp.Mul.make_args(term):
            base, exponent = factor.as_base_exp()
            if base in present_set:
                if not (exponent.is_Integer and exponent > 0):
                    return None
                powers[base] = powers.get(base, 0) + int(exponent)
            elif factor.free_symbols & present_set:
                # substituted variable hidden inside a composite factor
                return None
            else:
                rest_factors.append(factor)
        for var, exponent_int in powers.items():
            if exponent_int > max_degree[var]:
                max_degree[var] = exponent_int
        term_data.append((rest_factors, powers))

    power_cache: dict[tuple[sp.Symbol, int, bool], sp.Expr] = {}

    def cached_power(var: sp.Symbol, exponent: int, use_numerator: bool) -> sp.Expr:
        key = (var, exponent, use_numerator)
        if key not in power_cache:
            base = rule_fractions[var][0] if use_numerator else rule_fractions[var][1]
            power_cache[key] = base**exponent
        return power_cache[key]

    new_terms: list[sp.Expr] = []
    for rest_factors, powers in term_data:
        factors = list(rest_factors)
        for var in present:
            exponent_int = powers.get(var, 0)
            if exponent_int:
                factors.append(cached_power(var, exponent_int, True))
            remaining = max_degree[var] - exponent_int
            if remaining and rule_fractions[var][1] not in (1, -1):
                factors.append(cached_power(var, remaining, False))
        new_terms.append(sp.Mul(*factors))
    numerator = sp.expand(sp.Add(*new_terms))
    if numerator.free_symbols & present_set:
        return None
    return numerator


class _ExprRows:
    """Run closure on expanded SymPy expressions with general coefficients.

    With ``simplify_intermediate``, simplify and re-expand each new row.
    If rational substitution yields an invalid value, retain the original row.
    """

    name = "Expr"

    def __init__(self, simplify: bool, progress_callback: ProgressCallback | None = None):
        self.simplify = simplify
        self.progress_callback = progress_callback

    def row(self, expr: sp.Expr, sources: tuple[int, ...], carry_constraint: bool) -> _Row:
        return _Row(expr, expr.free_symbols, sources, carry_constraint, expr)

    def to_expr(self, value: sp.Expr) -> sp.Expr:
        return value

    def symbols(self, value: sp.Expr) -> set[sp.Symbol]:
        return value.free_symbols

    def dedup_key(self, poly: sp.Expr) -> sp.Expr:
        return poly

    def linear_split(self, poly: sp.Expr, var: sp.Symbol) -> tuple[sp.Expr, sp.Expr] | None:
        """``(coefficient of var, rest)`` when ``poly`` is linear in ``var`` and solvable for it."""
        coeff = sp.expand(poly.coeff(var))
        if coeff == 0:
            return None
        rest = sp.expand(poly - coeff * var)
        if rest.has(var):
            return None
        # For example, the coefficient in var/(var + 1) depends on var.
        # Reject the pivot if the proposed solution still contains var.
        if coeff.has(var) and sp.cancel(-rest / coeff).has(var):
            return None
        return coeff, rest

    def fraction(self, numerator: sp.Expr, denominator: sp.Expr) -> tuple[sp.Expr, sp.Expr]:
        return numerator, denominator

    def substitution(self, fractions: RuleFractions) -> Callable[[sp.Expr], sp.Expr | None]:
        """``poly -> cleared poly`` for one batch of solved fractions (``None``: invalid values)."""
        rational_rule_map: dict[sp.Symbol, sp.Expr] = {
            var: numerator / denominator if denominator not in (1, -1) else numerator
            for var, (numerator, denominator) in fractions.items()
        }

        def substitute(poly: sp.Expr) -> sp.Expr | None:
            updated = _substitute_fractions_clearing_denominators(poly, fractions)
            if updated is not None:
                invalid = _has_invalid_values(updated)
            else:
                numerator, denominator = sp.fraction(sp.together(sp.expand(poly.xreplace(rational_rule_map))))
                invalid = _has_invalid_values(numerator) or _has_invalid_values(denominator)
                updated = sp.expand(numerator)
            if invalid:
                return None
            return normalize_equation(sp.simplify(updated)) if self.simplify else updated

        return substitute

    def substitute_rules(self, polys: list[sp.Expr], composed: Mapping[sp.Symbol, sp.Expr]) -> list[sp.Expr]:
        """``expand(poly.xreplace(composed))`` for every poly, Laurent-polynomial ones in FLINT."""
        if not self.simplify:
            laurent = _substitute_rules_over_laurent(polys, composed)
            if laurent is not None:
                return laurent
            _emit_progress(self.progress_callback, "resolvent_closure_expr_rule_substitution", row_count=len(polys))
        updated = [sp.expand(poly.xreplace(composed)) for poly in polys]
        return [normalize_equation(sp.simplify(poly)) for poly in updated] if self.simplify else updated

    def simplified(self, poly: sp.Expr) -> sp.Expr:
        return normalize_equation(sp.simplify(sp.expand(poly)))


class _FlintRows:
    """Run closure on rational polynomials in a shared FLINT generator space."""

    name = "FLINT"

    def __init__(self, space: PolynomialSpace):
        self.space = space
        self.gens = space.gens
        self.index = space.index

    @classmethod
    def build(
        cls, expr_rows: Sequence[_Row], composed: Mapping[sp.Expr, sp.Expr]
    ) -> tuple[_FlintRows | None, list[_Row] | None, str]:
        """``expr_rows`` on a space that also holds the rules, or ``None`` and why not."""
        if any(not isinstance(var, sp.Symbol) for var in composed):
            return None, None, "a correlator rule is not keyed by a symbol"
        symbols: set[sp.Symbol] = set(composed).union(*(row.symbols for row in expr_rows))
        for value in composed.values():
            symbols |= sp.sympify(value).free_symbols
        try:
            algebra = cls(PolynomialSpace(sorted(symbols, key=sp.default_sort_key)))
        except TypeError:  # a noncommutative symbol or a non-Symbol atom such as Indexed
            return None, None, "a symbol is not a commutative Symbol"
        rows = []
        for row in expr_rows:
            terms = algebra.space.terms(row.expr)
            if terms is None:
                return None, None, "a closure equation is not an expanded polynomial over QQ"
            rows.append(_Row(algebra.space.from_terms(terms), row.symbols, row.sources, row.carry_constraint, row.expr))
        return algebra, rows, ""

    def row(self, poly: Any, sources: tuple[int, ...], carry_constraint: bool) -> _Row:
        return _Row(poly, self.symbols(poly), sources, carry_constraint)

    def to_expr(self, poly: Any) -> sp.Expr:
        return self.space.to_expr(poly)

    def symbols(self, poly: Any) -> frozenset[sp.Symbol]:
        gens = self.gens
        return frozenset(gens[i] for i, degree in enumerate(poly.degrees()) if degree > 0)

    def dedup_key(self, poly: Any) -> tuple:
        return len(poly), poly.degrees()

    def linear_split(self, poly: Any, var: sp.Symbol) -> tuple[Any, Any] | None:
        position = self.index[var]
        if poly.degrees()[position] != 1:
            return None
        return poly.derivative(position), poly.subs({position: 0})

    def fraction(self, numerator: sp.Expr, denominator: sp.Expr) -> tuple[Any, Any]:
        num = self.space.to_fmpq_mpoly(numerator)
        den = None if denominator in (1, -1) else self.space.to_fmpq_mpoly(denominator)
        if num is None or (den is None and denominator not in (1, -1)):
            raise _NotPolynomialOverQQ("a solved pivot is not a ratio of QQ polynomials")
        return num, den

    def substitution(self, fractions: RuleFractions) -> Callable[[Any], Any]:
        """Form ``sum_k C_k num**k den**(m - k)`` for each solved variable.

        A batch has no dependencies between its solved variables. Using
        the original row degrees ``m`` for successive substitutions therefore
        gives the same clearing as simultaneous substitution.
        """
        positions = {var: self.index[var] for var in fractions}
        powers: dict[tuple[sp.Symbol, int, int], Any] = {}

        def power(var: sp.Symbol, which: int, exponent: int) -> Any:
            key = (var, which, exponent)
            value = powers.get(key)
            if value is None:
                value = powers[key] = fractions[var][which] ** exponent
            return value

        def substitute(poly: Any) -> Any:
            degrees = poly.degrees()
            for var, (_, den) in fractions.items():
                degree = degrees[positions[var]]
                if degree <= 0:
                    continue
                cleared = poly.context().from_dict({})
                for k, coefficient in enumerate(coefficients_by_power(poly, positions[var])):
                    if coefficient.is_zero():
                        continue
                    if k:
                        coefficient = coefficient * power(var, 0, k)
                    if den is not None and degree - k:
                        coefficient = coefficient * power(var, 1, degree - k)
                    cleared += coefficient
                poly = cleared
            remaining = poly.degrees()
            if any(remaining[position] > 0 for position in positions.values()):
                raise _NotPolynomialOverQQ("a substituted variable survived its own substitution")
            return poly

        return substitute

    def substitute_rules(self, polys: list[Any], composed: Mapping[sp.Symbol, sp.Expr]) -> list[Any]:
        """One simultaneous substitution, like ``expand(xreplace(composed))``: a ring homomorphism."""
        images = list(self.space.fmpq_context.gens())
        for var, value in composed.items():
            image = self.space.to_fmpq_mpoly(sp.sympify(value))
            if image is None:
                raise _NotPolynomialOverQQ(f"correlator rule for {var} is not a polynomial over QQ")
            images[self.index[var]] = image
        return [poly.compose(*images) for poly in polys]


def _substitute_rules_over_laurent(
    equations: list[sp.Expr], composed: Mapping[sp.Symbol, sp.Expr]
) -> list[sp.Expr] | None:
    """Evaluate ``expand(eq.xreplace(composed))`` in FLINT on Laurent input over QQ.

    Give each inverted symbol an extra generator to handle terms such as
    ``q/t3``. Compose once per row and cancel pairs of opposite powers in
    the term dictionary. Return ``None`` if the substitution is unsupported.
    """
    if any(not isinstance(var, sp.Symbol) for var in composed):
        return None
    values = {var: sp.sympify(value) for var, value in composed.items()}
    symbols = set(composed).union(*(eq.free_symbols for eq in equations), *(v.free_symbols for v in values.values()))
    try:
        space = PolynomialSpace(sorted(symbols, key=sp.default_sort_key))
    except TypeError:  # a noncommutative symbol or a non-Symbol atom such as Indexed
        return None
    row_terms = [space.terms(eq, laurent=True) for eq in equations]
    rule_terms = {var: space.terms(value, laurent=True) for var, value in values.items()}
    if any(terms is None for terms in (*row_terms, *rule_terms.values())):
        return None
    inverted = sorted(
        {
            i
            for terms in (*row_terms, *rule_terms.values())
            for monomial in terms
            for i, e in enumerate(monomial)
            if e < 0
        }
    )
    if any(space.gens[i] in values for i in inverted):
        return None  # a substituted symbol in a denominator: not a homomorphism image
    lifted = PolynomialSpace([*space.gens, *(sp.Dummy() for _ in inverted)])

    def lift(terms: dict) -> Any:
        if not inverted:
            return lifted.from_terms(terms)
        out = {}
        for monomial, coefficient in terms.items():
            exponents = [*monomial, *(0 for _ in inverted)]
            for k, i in enumerate(inverted):
                if monomial[i] < 0:
                    exponents[i], exponents[space.nvars + k] = 0, -monomial[i]
            out[tuple(exponents)] = coefficient
        return lifted.from_terms(out)

    images = list(lifted.fmpq_context.gens())
    for var, terms in rule_terms.items():
        images[lifted.index[var]] = lift(terms)
    results = []
    for terms in row_terms:
        poly = lift(terms).compose(*images)
        reduced: dict[tuple[int, ...], Any] = {}
        for monomial, coefficient in zip(poly.monoms(), poly.coeffs(), strict=True):
            exponents = [int(e) for e in monomial[: space.nvars]]
            for k, i in enumerate(inverted):
                exponents[i] -= int(monomial[space.nvars + k])
            key = tuple(exponents)
            reduced[key] = reduced[key] + coefficient if key in reduced else coefficient
        results.append(space.to_expr(reduced))
    return results


def _canonical_rows(rows: Sequence[_Row], algebra: Any) -> list[_Row]:
    """Drop zero rows and merge exact duplicates into the first occurrence (sources unioned)."""
    return _merge_exact_duplicates(
        rows,
        lambda row: row.poly,
        lambda row: algebra.dedup_key(row.poly),
        lambda row, sources: _Row(row.poly, row.symbols, sources, row.carry_constraint, row.expr),
    )


def _substitute_solved(
    rows: Sequence[_Row],
    algebra: Any,
    fractions: RuleFractions,
    support_by_var: dict[sp.Symbol, set[int]],
    skip: Collection[int] = (),
) -> list[_Row]:
    """Clear the solved fractions from every row (except ``skip``), then canonicalize."""
    substitute = algebra.substitution(fractions)
    transformed: list[_Row] = []
    for idx, row in enumerate(rows):
        if idx in skip:
            continue
        used = row.symbols & fractions.keys()
        if not used:
            transformed.append(row)
            continue
        updated = substitute(row.poly)
        if updated is None:  # invalid values: keep the original row
            transformed.append(
                _Row(row.poly, row.symbols, tuple(sorted(set(row.sources))), row.carry_constraint, row.expr)
            )
            continue
        sources = tuple(sorted(set(row.sources).union(*(support_by_var[var] for var in used))))
        transformed.append(algebra.row(updated, sources, row.carry_constraint))
    return _canonical_rows(transformed, algebra)


def _normalized_fraction(rhs: sp.Expr) -> tuple[sp.Expr, sp.Expr, sp.Expr]:
    """``(num, den, rhs)``: the expanded ``fraction(together(rhs))`` and the rule value rebuilt from it."""
    numerator, denominator = sp.fraction(sp.together(rhs))
    numerator = sp.expand(numerator)
    denominator = sp.expand(denominator)
    if denominator in (0, 1, -1):
        return numerator, denominator, numerator
    return numerator, denominator, sp.expand(numerator / denominator)


class _LevelSweep:
    """State of one top-down sweep over the unprotected resolvent levels."""

    def __init__(self, rows: list[_Row], algebra: Any, simplify: bool, progress_callback: ProgressCallback | None):
        self.rows = rows
        self.algebra = algebra
        self.simplify = simplify
        self.progress_callback = progress_callback
        self.solved: list[sp.Symbol] = []
        # Rebuild solved values only if an invalid substitution leaves a
        # solved variable in an expression row. Record whether each rule
        # updates earlier solutions (block rules do not).
        self._rule_batches: list[tuple[dict[sp.Symbol, sp.Expr], bool]] = []

    def rules(self) -> dict[sp.Symbol, sp.Expr]:
        rules: dict[sp.Symbol, sp.Expr] = {}
        for batch, back_substitute in self._rule_batches:
            if back_substitute:
                keys = set(batch)
                rules = {
                    key: sp.expand(value.xreplace(batch)) if value.free_symbols & keys else value
                    for key, value in rules.items()
                }
            rules.update(batch)
        return rules

    def _record(self, level: int, mode: str, batch: dict[sp.Symbol, sp.Expr], back_substitute: bool) -> None:
        self._rule_batches.append((batch, back_substitute))
        self.solved.extend(batch)
        _emit_progress(
            self.progress_callback,
            "resolvent_linear_closure_solved",
            level=level,
            mode=mode,
            variables=[str(var) for var in batch],
            equation_count=len(self.rows),
        )

    def _pivot_rhs(self, split: tuple[Any, Any]) -> sp.Expr:
        coeff, rest = (self.algebra.to_expr(part) for part in split)
        return sp.cancel(-rest / coeff)

    def solve_level(self, level: int, level_vars: list[sp.Symbol]) -> None:
        _emit_progress(
            self.progress_callback,
            "resolvent_linear_closure_level_start",
            level=level,
            equation_count=len(self.rows),
            candidate_variable_count=len(level_vars),
        )
        solved_before = len(self.solved)
        self._solve_direct_batches(level, level_vars)
        self._solve_block(level, level_vars)
        self._solve_single_pivots(level, level_vars)
        _emit_progress(
            self.progress_callback,
            "resolvent_linear_closure_level_done",
            level=level,
            solved_count=len(self.solved) - solved_before,
            equation_count=len(self.rows),
        )

    def _solve_direct_batches(self, level: int, level_vars: list[sp.Symbol]) -> None:
        """Choose one pivot per variable from rows linear in a single level variable."""
        algebra = self.algebra
        while True:
            remaining = [var for var in level_vars if var not in self.solved]
            if not remaining:
                return
            remaining_set = set(remaining)
            best: dict[sp.Symbol, tuple[tuple[int, str, int], tuple[Any, Any]]] = {}
            for idx, row in enumerate(self.rows):
                present = remaining_set & row.symbols
                if len(present) != 1:
                    continue
                (var,) = present
                split = algebra.linear_split(row.poly, var)
                if split is None:
                    continue
                key = (len(row.symbols), str(var), idx)
                if var not in best or key < best[var][0]:
                    best[var] = (key, split)
                if len(remaining) == 1:
                    break  # Preserve the first qualifying pivot for the last variable.
            if not best:
                return

            batch: dict[sp.Symbol, sp.Expr] = {}
            fractions: RuleFractions = {}
            support: dict[sp.Symbol, set[int]] = {}
            pivot_rows: set[int] = set()
            for var, ((_, _, idx), split) in sorted(best.items(), key=lambda item: item[1][0]):
                rhs = self._pivot_rhs(split)
                if rhs.free_symbols & (set(self.solved) | batch.keys()):
                    rhs = sp.expand(rhs.xreplace({**self.rules(), **batch}))
                if self.simplify:
                    rhs = sp.simplify(rhs)
                numerator, denominator, rhs = _normalized_fraction(rhs)
                if rhs.free_symbols & (batch.keys() | (remaining_set - {var})):
                    continue
                batch[var] = rhs
                fractions[var] = algebra.fraction(numerator, denominator)
                support[var] = set(self.rows[idx].sources)
                pivot_rows.add(idx)
            if not batch:
                return
            self.rows = _substitute_solved(self.rows, algebra, fractions, support, pivot_rows)
            self._record(level, "direct", batch, back_substitute=True)

    def _solve_block(self, level: int, level_vars: list[sp.Symbol]) -> None:
        """Sparse linear block solve of every remaining level variable at once."""
        remaining = [var for var in level_vars if var not in self.solved]
        if not remaining or len(self.rows) > _BLOCK_SOLVE_MAX_EQUATION_COUNT:
            return
        present = set().union(*(row.symbols for row in self.rows))
        if not set(remaining) <= present:
            # A variable no row mentions cannot get a block rule, and the block
            # is applied only when it solves every remaining variable.
            return
        algebra = self.algebra
        equations = []
        for row in self.rows:
            if row.expr is None:
                row.expr = algebra.to_expr(row.poly)
            equations.append(row.expr)
        block_data = _sparse_linear_block_rule_data(
            equations,
            remaining,
            simplify_equations=self.simplify,
            progress_callback=self.progress_callback,
            progress_prefix={"level": level, "stage": "low_level_resolvent_block"},
        )
        block_rule_items = list(block_data.get("Rules", []))
        block_rule_map = dict(block_rule_items)
        remaining_set = set(remaining)
        if not (
            block_rule_map
            and all(var in block_rule_map for var in remaining)
            and not any(rhs.free_symbols & remaining_set for rhs in block_rule_map.values())
        ):
            return
        rule_equation_indices = list(block_data.get("RuleEquationIndices", []))
        if len(rule_equation_indices) == len(block_rule_items):
            support = {
                var: set(_source_indices_for_local(self.rows, [equation_index]))
                for (var, _), equation_index in zip(block_rule_items, rule_equation_indices, strict=True)
            }
        else:
            block_support = set(_source_indices_for_local(self.rows, block_data.get("UsedEquationIndices", [])))
            support = dict.fromkeys(block_rule_map, block_support)
        fractions: RuleFractions = {}
        for var, rhs in list(block_rule_map.items()):
            numerator, denominator, block_rule_map[var] = _normalized_fraction(rhs)
            if self.simplify:
                block_rule_map[var] = sp.simplify(block_rule_map[var])
                numerator, denominator, _ = _normalized_fraction(block_rule_map[var])
            fractions[var] = algebra.fraction(numerator, denominator)
        # Block rules never mention each other, so one pass is a fixpoint.
        self.rows = _substitute_solved(self.rows, algebra, fractions, support)
        self._record(level, "block", {var: block_rule_map[var] for var in remaining}, back_substitute=False)

    def _solve_single_pivots(self, level: int, level_vars: list[sp.Symbol]) -> None:
        """Allow pivots whose constant terms involve other remaining variables."""
        algebra = self.algebra
        while True:
            remaining = [var for var in level_vars if var not in self.solved]
            if not remaining:
                return
            best = None
            for idx, row in enumerate(self.rows):
                for var in remaining:
                    if var not in row.symbols:
                        continue
                    split = algebra.linear_split(row.poly, var)
                    if split is None:
                        continue
                    if any(other in algebra.symbols(split[0]) for other in remaining if other != var):
                        continue
                    key = (len(row.symbols), str(var), idx)
                    if best is None or key < best[0]:
                        best = (key, var, split)
            if best is None:
                return
            (_, _, idx), var, split = best
            rhs = self._pivot_rhs(split)
            if rhs.free_symbols & set(self.solved):
                rhs = rhs.xreplace(self.rules())
            rhs = sp.expand(rhs)
            if self.simplify:
                rhs = sp.simplify(rhs)
            numerator, denominator, rhs = _normalized_fraction(rhs)
            sources = set(self.rows[idx].sources)
            self.rows = _substitute_solved(
                self.rows, algebra, {var: algebra.fraction(numerator, denominator)}, {var: sources}, {idx}
            )
            self._record(level, "single_pivot", {var: rhs}, back_substitute=True)


def _close_rows(
    rows: list[_Row],
    algebra: Any,
    resolvent_vars: list[sp.Symbol],
    resolvent_base: str,
    protected: set[sp.Symbol],
    simplify: bool,
    progress_callback: ProgressCallback | None,
) -> tuple[list[_Row], list[sp.Symbol]]:
    """Repeat descending sweeps until no new solutions appear or the iteration limit is reached."""
    solved: list[sp.Symbol] = []
    for _ in range(_DRIVER_MAX_ITERATIONS):
        excluded = protected | set(solved)
        present = set().union(*(row.symbols for row in rows))
        levels = sorted(
            {
                loop_variable_depth(var)
                for var in resolvent_vars
                if var not in excluded and var in present and loop_variable_depth(var) > 0
            },
            reverse=True,
        )
        if not levels:
            break
        sweep = _LevelSweep(rows, algebra, simplify, progress_callback)
        for level in levels:
            level_vars = [
                var
                for var in resolvent_vars
                if var not in excluded and _resolvent_variable_level(var, resolvent_base) == level
            ]
            if level_vars:
                sweep.solve_level(level, level_vars)
        if not sweep.solved:
            break
        solved.extend(sweep.solved)
        rows = sweep.rows
    return rows, solved


def _protected_resolvent_closure(
    entries: Sequence[TrackedEquation],
    resolvent_vars: list[sp.Symbol],
    resolvent_base: str,
    protected_vars: Sequence[sp.Symbol],
    correlator_rule_map: Mapping[sp.Symbol, sp.Expr] | None = None,
    *,
    simplify_intermediate: bool = False,
    progress_callback: ProgressCallback | None = None,
) -> tuple[dict[str, Any], list[TrackedEquation]]:
    """Eliminate linear unprotected resolvents and apply the correlator rules.

    Return ``(closure_data, post_entries)``. The metadata records
    ``SolvedVariables`` in solve order, ``ProtectedVariables`` and the row
    ``Representation`` (``"FLINT"`` or ``"Expr"``).
    """
    composed = compose_rules(dict(correlator_rule_map)) if correlator_rule_map else {}
    protected = set(protected_vars)

    def run(algebra: Any, rows: list[_Row]) -> tuple[dict[str, Any], list[TrackedEquation]]:
        rows, solved = _close_rows(
            rows, algebra, resolvent_vars, resolvent_base, protected, simplify_intermediate, progress_callback
        )
        if composed:
            touched = [idx for idx, row in enumerate(rows) if row.symbols & composed.keys()]
            updated = algebra.substitute_rules([rows[idx].poly for idx in touched], composed)
            rows = list(rows)
            for idx, poly in zip(touched, updated, strict=True):
                rows[idx] = algebra.row(poly, rows[idx].sources, rows[idx].carry_constraint)
            rows = _canonical_rows(rows, algebra)
        elif simplify_intermediate:
            rows = [algebra.row(algebra.simplified(row.poly), row.sources, row.carry_constraint) for row in rows]
            rows = _canonical_rows(rows, algebra)
        post_entries = [
            TrackedEquation(
                row.expr if row.expr is not None else algebra.to_expr(row.poly), row.sources, row.carry_constraint
            )
            for row in rows
        ]
        closure_data = {
            "SolvedVariables": solved,
            "ProtectedVariables": sorted(protected, key=str),
            "Representation": algebra.name,
        }
        return closure_data, post_entries

    expr_algebra = _ExprRows(simplify_intermediate, progress_callback)
    expr_rows = [expr_algebra.row(entry.equation, entry.sources, entry.carry_constraint) for entry in entries]
    if simplify_intermediate:
        reason = "simplify_intermediate"
    else:
        flint_algebra, flint_rows, reason = _FlintRows.build(expr_rows, composed)
        if flint_algebra is not None:
            try:
                return run(flint_algebra, flint_rows)
            except _NotPolynomialOverQQ as exc:
                reason = str(exc)
    _emit_progress(progress_callback, "resolvent_closure_expr_fallback", reason=reason)
    return run(expr_algebra, expr_rows)
