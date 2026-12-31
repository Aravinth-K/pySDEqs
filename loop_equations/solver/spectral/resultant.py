from __future__ import annotations

from collections.abc import Iterable, Iterator
from functools import lru_cache
from itertools import combinations, groupby
from typing import Any

import sympy as sp
from flint import fmpq

from ...variables import (
    canonical_variable_sort,
    expression_symbols,
    is_expanded_polynomial,
)
from .._flint_backend import flint_factor_list, flint_resultant, note_sympy_fallback
from ..common import (
    _numeric_probe_value,
    _structured_loop_symbols,
)
from ..common.normalize import _expanded
from ..poly_bridge import PolynomialSpace, Terms, clear_denominators, primitive


def _polynomial_space(symbols: Iterable[sp.Symbol], ordering: str = "lex") -> PolynomialSpace | None:
    try:
        return PolynomialSpace(canonical_variable_sort(symbols), ordering)
    except (TypeError, ValueError):  # a non-commutative or non-Symbol generator
        return None


def _primitive_part_expr(space: PolynomialSpace, poly: Any) -> sp.Expr:
    """Remove positive content from a FLINT polynomial and preserve the sign on expansion."""
    return space.to_expr(primitive(dict(zip(poly.monoms(), poly.coeffs(), strict=True)))[1])


def _sign_canonical_primitive_expr(space: PolynomialSpace, poly: Any) -> sp.Expr:
    """Return the primitive part with the sign chosen by ``_canonical_sign``.

    Negate coefficients before rebuilding the sum to avoid flattening a
    large SymPy ``Add`` twice.
    """
    terms = primitive(dict(zip(poly.monoms(), poly.coeffs(), strict=True)))[1]
    expr = space.to_expr(terms)
    if not sp.Add.make_args(expr)[0].as_coeff_Mul()[0].is_negative:  # (the test of _canonical_sign)
        return expr
    return space.to_expr({monomial: -c for monomial, c in terms.items()})


def _expanded_degree(expr: sp.Expr, variable: sp.Symbol) -> int | None:
    """Read the degree in ``variable`` from expanded monomials when possible.

    Terms may include negative powers of other symbols, such as ``1/t3``.
    Return ``None`` for unsupported forms or repeated leading monomials
    that could cancel.
    """
    if not (expr.is_commutative and variable.is_commutative):
        return None
    degree = 0
    seen_monomials: set[frozenset[tuple[sp.Symbol, int]]] = set()
    for term in sp.Add.make_args(expr):
        factors = sp.Mul.make_args(term)
        term_degree = 0
        for factor in factors:
            if factor.is_Symbol:
                if factor == variable:
                    term_degree += 1
            elif factor.is_Pow:
                base, exponent = factor.args
                if not (base.is_Symbol and exponent.is_Integer):
                    return None
                if base == variable:
                    if exponent < 0:
                        return None
                    term_degree += int(exponent)
            elif not factor.is_Rational:
                return None
            elif factor == 0:
                return None
        if term_degree >= degree:
            if term_degree > degree:
                degree = term_degree
                seen_monomials.clear()
            # Only cancellation at the current maximum degree can lower
            # the answer. Track those monomials and sum repeated powers
            # so x*x and x**2 can cancel in an unevaluated Add.
            powers: dict[sp.Symbol, int] = {}
            for factor in factors:
                if factor.is_Symbol:
                    powers[factor] = powers.get(factor, 0) + 1
                elif factor.is_Pow:
                    base, exponent = factor.args
                    powers[base] = powers.get(base, 0) + int(exponent)
            monomial = frozenset((base, exponent) for base, exponent in powers.items() if exponent)
            if monomial in seen_monomials:
                return None
            seen_monomials.add(monomial)
    return degree


def _factor_ops(coefficient_present: bool, exponents: list[int]) -> int:
    """Count operations in a product of positive powers with an optional integer coefficient.

    Each factor after the first costs a multiplication. Each exponent
    greater than one costs a power.
    """
    return max(coefficient_present + len(exponents) - 1, 0) + sum(1 for e in exponents if e >= 2)


def _term_ops(term: sp.Expr) -> tuple[bool, int]:
    """Return the sign flag and the operation count of the unsigned monomial.

    A fraction costs one division plus the counts for its numerator
    and denominator. A lone negative power costs one division for
    exponent -1, otherwise a power and a negation of the exponent.
    """
    if term.is_Rational:
        return term.p < 0, int(term.q != 1)
    if term.is_Symbol:
        return False, 0
    if term.is_Pow:
        exponent = int(term.args[1])
        return False, 1 if exponent == -1 else 2 if exponent < 0 else 1
    coefficient = term.args[0] if term.args[0].is_Rational else sp.S.One
    exponents = [
        1 if factor.is_Symbol else int(factor.args[1]) for factor in term.args[int(coefficient is not sp.S.One) :]
    ]
    numerator = [e for e in exponents if e > 0]
    denominator = [-e for e in exponents if e < 0]
    p, q = abs(int(coefficient.p)), int(coefficient.q)
    if not numerator:
        ops = 1 + _factor_ops(q != 1, denominator)
    elif q == 1 and not denominator:
        ops = _factor_ops(p != 1, numerator)
    else:
        ops = 1 + _factor_ops(p != 1, numerator) + (_factor_ops(q != 1, denominator) if denominator else 0)
    return int(coefficient.p) < 0, ops


def _count_ops(expr: sp.Expr) -> int:
    """Reproduce ``sp.count_ops`` on expanded Laurent polynomials.

    The result orders pivots, pairs and candidates. A sum of n terms
    contributes n-1 additions or subtractions and a negation if all
    terms are negative. Count each unsigned monomial with :func:`_term_ops`.
    Delegate other expressions to SymPy.
    """
    if not is_expanded_polynomial(expr, laurent=True):
        return sp.count_ops(expr)
    terms = [_term_ops(term) for term in sp.Add.make_args(expr)]
    if len(terms) == 1:
        negative, ops = terms[0]
        return int(negative) + ops
    return len(terms) - 1 + int(all(negative for negative, _ in terms)) + sum(ops for _, ops in terms)


def _degree_in(expr: sp.Expr, variable: sp.Symbol) -> Any:
    """Find the degree without building a large single-generator coefficient domain.

    Read expanded monomials directly, then try evaluating polynomial
    expressions over QQ in FLINT. For algebraic coefficients, construct
    a multivariate ``Poly`` over all symbols. Use ``sp.degree`` for other
    inputs and preserve its degree of negative infinity for zero.
    """
    if not isinstance(expr, sp.Expr) or expr == 0:
        return sp.degree(expr, variable)
    degree = _expanded_degree(expr, variable)
    if degree is not None:
        return degree
    symbols = expr.free_symbols | {variable}  # An unexpanded expression may still vanish.
    space = _polynomial_space(symbols)
    poly = space.to_fmpq_mpoly(expr) if space is not None else None
    if poly is not None:
        return sp.S.NegativeInfinity if poly.is_zero() else int(poly.degrees()[space.index[variable]])
    try:
        degree = sp.Poly(expr, *canonical_variable_sort(symbols)).degree(variable)
    except Exception:
        return sp.degree(expr, variable)
    return sp.Integer(degree) if isinstance(degree, int) else sp.S.NegativeInfinity  # (as sp.degree returns it)


def _fast_resultant(f: sp.Expr, g: sp.Expr, eliminate_var: sp.Symbol) -> sp.Expr:
    """Compute the resultant of the cleared numerators in ``eliminate_var``.

    Use FLINT over the shared generators when possible. Unsupported
    inputs go through SymPy's multivariate ``Poly`` or ``sp.resultant``.
    """
    other_gens = canonical_variable_sort((f.free_symbols | g.free_symbols) - {eliminate_var})
    gens = (eliminate_var, *other_gens)
    # A denominator such as 1/t4 in the quartic closure prevents direct
    # polynomial conversion over all generators. Clearing denominators
    # that depend only on couplings can introduce coupling factors in
    # the resultant. The spectral factor is unchanged away from their
    # zeros. Denominators involving the variables require separate checks.
    f_poly = f if f.is_polynomial(*gens) else sp.fraction(sp.together(f))[0]
    g_poly = g if g.is_polynomial(*gens) else sp.fraction(sp.together(g))[0]
    via_flint = flint_resultant(f_poly, g_poly, gens)
    if via_flint is not None:
        return via_flint
    try:
        nontrivial = _degree_in(f_poly, eliminate_var) >= 1 and _degree_in(g_poly, eliminate_var) >= 1
    except Exception:
        nontrivial = True
    if nontrivial:  # A degree-zero input reduces the resultant to a power.
        note_sympy_fallback("_fast_resultant", "the FLINT resultant does not apply")
    try:
        result = sp.Poly(f_poly, *gens).resultant(sp.Poly(g_poly, *gens))
    except Exception:
        return sp.resultant(f_poly, g_poly, eliminate_var)
    return result.as_expr() if hasattr(result, "as_expr") else sp.sympify(result)


def _nonconstant_factor_list(expr: sp.Expr) -> list[sp.Expr]:
    # Candidate selection and correlator-rule extraction share this factorization.
    return list(_nonconstant_factor_list_cached(_expanded(expr)))


@lru_cache(maxsize=256)
def _nonconstant_factor_list_cached(expanded: sp.Expr) -> tuple[sp.Expr, ...]:
    # FLINT gives factors positive leading coefficients in degrevlex
    # order. Keep the generator order stable for reproducible signs.
    symbols = expanded.free_symbols
    space = _polynomial_space(symbols, "degrevlex") if symbols else None
    converted = space.to_fmpz_mpoly(expanded) if space is not None else None
    if converted is not None:
        try:
            _, factors = converted[1].factor()
        except Exception:  # (python-flint raises RuntimeError when FLINT reports a failure)
            note_sympy_fallback("_nonconstant_factor_list", "FLINT's factorization failed")
        else:
            return tuple(space.to_expr(factor) for factor, _ in factors if not factor.is_constant())
    else:
        gens = tuple(canonical_variable_sort(symbols))
        via_flint = flint_factor_list(expanded, gens) if gens else None
        if via_flint is not None:
            return tuple(sp.expand(factor) for factor, _ in via_flint if factor not in (0, 1, -1))
        if gens:
            note_sympy_fallback("_nonconstant_factor_list", "the input is not a polynomial over QQ")
    try:
        _, factors = sp.factor_list(expanded)
    except Exception:
        return (expanded,) if expanded not in (0, 1, -1) else ()
    return tuple(sp.expand(factor) for factor, _ in factors if factor not in (0, 1, -1))


def _remove_divisible_factors(expr: sp.Expr, factors: list[sp.Expr], variable: sp.Symbol) -> sp.Expr:
    """Remove every occurrence of excluded factors involving the target."""
    factors = [factor for factor in factors if factor.has(variable)]
    if not factors or expr == 0:
        return _expanded(expr)
    symbols = expr.free_symbols.union(*(factor.free_symbols for factor in factors))
    space = _polynomial_space(symbols)
    if space is not None:
        poly = space.to_fmpq_mpoly(expr)
        divisors = [space.to_fmpq_mpoly(factor) for factor in factors]
        if poly is not None and all(d is not None and d.degrees()[space.index[variable]] > 0 for d in divisors):
            for divisor in divisors:
                while not poly.is_zero():
                    quotient, remainder = divmod(poly, divisor)
                    if not remainder.is_zero():
                        break
                    poly = quotient
            return space.to_expr(poly)

    note_sympy_fallback("_remove_divisible_factors", "division is outside the rational polynomial ring")
    reduced = _expanded(expr)
    for factor in factors:
        if reduced == 0:
            break
        try:
            divisor = sp.Poly(factor, variable, domain="EX")
            if divisor.degree() <= 0:
                continue
        except Exception:
            continue
        while True:
            if reduced == 0:
                break
            try:
                quotient, remainder = sp.div(sp.Poly(reduced, variable, domain="EX"), divisor)
            except Exception:
                break
            if remainder.as_expr() != 0:
                break
            reduced = sp.expand(quotient.as_expr())
    return reduced


def _primitive_polynomial_expr(expr: sp.Expr, variable: sp.Symbol) -> sp.Expr:
    """Expand the numerator of ``together(expr)`` and remove positive content.

    The bridge clears monomial denominators of expanded Laurent input
    over QQ directly. Use SymPy's EX domain for algebraic coefficients
    and general rational functions. Keep a constant numerator such as
    the 3 in ``3/t3`` unchanged.
    """
    symbols = expr.free_symbols
    if symbols:
        space = _polynomial_space(symbols)
        cleared = space.cleared_numerator(expr) if space is not None else None
        if cleared is not None:
            if not any(any(monomial) for monomial in cleared):
                return space.to_expr(cleared)
            return space.to_expr(primitive(cleared)[1])
        note_sympy_fallback("_primitive_polynomial_expr", "the input is not a (Laurent) polynomial over QQ")
    numerator, _ = sp.fraction(sp.together(expr))
    try:
        poly = sp.Poly(numerator, variable, domain="EX")
        _, cleared = poly.clear_denoms()
        primitive_part = sp.primitive(cleared.as_expr())[1]
        return sp.expand(primitive_part)
    except Exception:
        return sp.expand(numerator)


def _resultant_probe_rules(
    equations: list[sp.Expr],
    eliminate_var: sp.Symbol,
    resolvent_var: sp.Symbol,
) -> dict[sp.Symbol, sp.Expr]:
    coefficient_symbols = [
        symbol
        for symbol in canonical_variable_sort(expression_symbols(equations))
        if symbol not in {eliminate_var, resolvent_var}
    ]
    return {symbol: _numeric_probe_value(index, 1) for index, symbol in enumerate(coefficient_symbols, start=1)}


# Probe the cheapest pairs by combined equation size. Limiting the probe
# count bounds the cost of ranking large post-closure systems.
_MAX_PROBED_PAIRS = 1500


class _ProbeResultant:
    """Store the probe degree and build its expression only on demand."""

    __slots__ = ("degree", "_build", "_ops")

    def __init__(self, degree: int, build: Any):
        self.degree = degree
        self._build = build
        self._ops: int | None = None

    def count_ops(self) -> int:
        # Scaling affects count_ops. Reconstruct result / scale only to break ties.
        if self._ops is None:
            self._ops = _count_ops(self._build())
        return self._ops


class _PairProbes:
    """Rank equation pairs by resultants at a fixed rational sample.

    Keep the eliminated variable and the resolvent symbolic. These
    bivariate resultants determine the order of attempts. The candidate
    curve still comes from the unspecialized equations.

    Convert each sampled equation to an integer polynomial once. If
    specialization removes the eliminated variable or conversion fails,
    use :func:`_fast_resultant` on that pair.
    """

    def __init__(self, equations: list[sp.Expr], eliminate_var: sp.Symbol, resolvent_var: sp.Symbol):
        self.equations = equations
        self.eliminate_var = eliminate_var
        self.resolvent_var = resolvent_var
        self.rules = _resultant_probe_rules(equations, eliminate_var, resolvent_var)
        try:
            self.space = PolynomialSpace((eliminate_var, resolvent_var), "lex")
            self.result_space = PolynomialSpace((resolvent_var,), "lex")
        except (TypeError, ValueError):  # a noncommutative variable: every pair takes the generic route
            self.space = self.result_space = None
        self._probed: dict[int, Any] = {}
        self._probed_exprs: dict[int, sp.Expr | None] = {}
        self._specialization: Any = None

    def _specialize(self, index: int) -> Any:
        """The probed equation as a bivariate ``fmpq_mpoly``, specialized in FLINT, or ``None``.

        The equation is converted once over all the symbols (a Laurent
        polynomial over QQ) and composed with the probe point -- the same
        polynomial as ``sp.expand(equation.xreplace(rules))``.
        """
        if self._specialization is None:
            self._specialization = False
            symbols = set().union(*(equation.free_symbols for equation in self.equations))
            space = _polynomial_space(symbols | {self.eliminate_var, self.resolvent_var})
            if space is not None and all(
                gen in self.rules or gen in (self.eliminate_var, self.resolvent_var) for gen in space.gens
            ):
                context = self.space.fmpq_context
                eliminate_gen, resolvent_gen = context.gens()
                images = [
                    eliminate_gen
                    if gen == self.eliminate_var
                    else resolvent_gen
                    if gen == self.resolvent_var
                    else context.from_dict({(0, 0): fmpq(int(self.rules[gen].p), int(self.rules[gen].q))})
                    for gen in space.gens
                ]
                self._specialization = (space, images)
        if self._specialization is False:
            return None
        space, images = self._specialization
        pair = space.to_laurent_fmpq_mpoly(self.equations[index])
        if pair is None:
            return None
        poly, shift = pair
        if shift[space.index[self.eliminate_var]] or shift[space.index[self.resolvent_var]]:
            return None  # (Laurent in a probe variable: the Expr route decides)
        value = poly.compose(*images, ctx=self.space.fmpq_context)
        for gen, power in zip(space.gens, shift, strict=True):
            if power:
                value = value / fmpq(int(self.rules[gen].p), int(self.rules[gen].q)) ** int(power)
        return value

    def _probe_expr(self, index: int) -> sp.Expr | None:
        """``sp.expand(equation.xreplace(rules))``, or ``None`` when that raises."""
        if index not in self._probed_exprs:
            try:
                self._probed_exprs[index] = sp.expand(self.equations[index].xreplace(self.rules))
            except Exception:
                self._probed_exprs[index] = None
        return self._probed_exprs[index]

    def _probe(self, index: int) -> Any:
        """``(denominator, fmpz_mpoly, degree)`` of the probed equation, or ``None``."""
        if self.space is None:
            return None
        if index not in self._probed:
            value = self._specialize(index)
            if value is not None:
                denominator, integer_terms = clear_denominators(dict(zip(value.monoms(), value.coeffs(), strict=True)))
                converted = (denominator, self.space.from_terms(integer_terms, integer=True))
            else:
                probed = self._probe_expr(index)
                converted = self.space.to_fmpz_mpoly(probed) if probed is not None else None
            if converted is not None:
                denominator, poly = converted
                converted = (denominator, poly, int(poly.degrees()[0]))
            self._probed[index] = converted
        return self._probed[index]

    def score(self, left: int, right: int) -> _ProbeResultant | None:
        """The pair's probe resultant if it is nonzero and involves the resolvent, else ``None``."""
        left_poly = self._probe(left)
        right_poly = self._probe(right)
        resultant = None
        if left_poly is not None and right_poly is not None and left_poly[2] >= 1 and right_poly[2] >= 1:
            try:
                resultant = left_poly[1].resultant(right_poly[1], 0)
            except Exception:  # (python-flint raises RuntimeError when FLINT reports a failure)
                note_sympy_fallback("_PairProbes.score", "FLINT's resultant failed", "the generic resultant route")
        if resultant is None:
            left_probe, right_probe = self._probe_expr(left), self._probe_expr(right)
            if left_probe is None or right_probe is None:
                return None
            return self._score_generic(left_probe, right_probe)
        left_denominator, _, left_degree = left_poly
        right_denominator, _, right_degree = right_poly
        if resultant.is_zero():
            return None
        degree = int(resultant.degrees()[1])
        if degree < 1:
            return None
        # Res(a f, b g) = a**deg(g) b**deg(f) Res(f, g) for the cleared inputs.
        scale = left_denominator**right_degree * right_denominator**left_degree

        def build() -> sp.Expr:
            terms = resultant.terms()
            return self.result_space.to_expr({(int(m[1]),): sp.Rational(int(c), scale) for m, c in terms})

        return _ProbeResultant(degree, build)

    def _score_generic(self, left_probe: sp.Expr, right_probe: sp.Expr) -> _ProbeResultant | None:
        try:
            probe_resultant = _fast_resultant(left_probe, right_probe, self.eliminate_var)
            if probe_resultant != 0 and probe_resultant.has(self.resolvent_var):
                degree = sp.degree(probe_resultant, self.resolvent_var)
                if degree is not None and degree > 0:
                    return _ProbeResultant(int(degree), lambda: probe_resultant)
        except Exception:
            pass
        return None


def _resultant_pair_order(
    equations: list[sp.Expr],
    eliminate_var: sp.Symbol,
    resolvent_var: sp.Symbol,
    *,
    prefer_probe_degree: bool = False,
) -> Iterator[tuple[int, int]]:
    """Yield equation pairs in probe order, delaying work until it affects the ranking.

    Group by the number of structured variables and then by combined
    equation operation count. Probe each group when reached. Break ties
    by probe operation count, decreasing probe degree and index sum.
    With ``prefer_probe_degree``, rank by decreasing degree first, which
    requires probing all eligible pairs before yielding. In either mode,
    compute probe operation counts only to resolve ties.

    Pairs without a usable score follow in order of equation cost and
    index sum. Pairs beyond ``_MAX_PROBED_PAIRS`` come last, unprobed.
    Preserve enumeration order on ties.
    """
    pair_indices = [
        (left, right)
        for left, right in combinations(range(len(equations)), 2)
        if equations[left].has(eliminate_var)
        and equations[right].has(eliminate_var)
        and (equations[left].has(resolvent_var) or equations[right].has(resolvent_var))
    ]
    if not pair_indices:
        return

    probes = _PairProbes(equations, eliminate_var, resolvent_var)
    # Hoist per-equation work out of the O(n^2) pair loop.
    ops_by_index = [_count_ops(eq) for eq in equations]
    structured_by_index = [set(_structured_loop_symbols([eq])) for eq in equations]
    deferred_pairs: list[tuple[int, int]] = []
    if len(pair_indices) > _MAX_PROBED_PAIRS:
        pair_indices.sort(key=lambda pair: ops_by_index[pair[0]] + ops_by_index[pair[1]])
        deferred_pairs = pair_indices[_MAX_PROBED_PAIRS:]
        pair_indices = pair_indices[:_MAX_PROBED_PAIRS]

    def pair_ops(pair: tuple[int, int]) -> int:
        return ops_by_index[pair[0]] + ops_by_index[pair[1]]

    def structured_count(pair: tuple[int, int]) -> int:
        return len(structured_by_index[pair[0]] | structured_by_index[pair[1]])

    # Unscored pairs, keyed (pair ops, left + right, enumeration position).
    unscored: list[tuple[tuple[int, int, int], tuple[int, int]]] = []
    if prefer_probe_degree:
        scored: list[tuple[tuple[int, int, int], int, tuple[int, int], _ProbeResultant]] = []
        for position, pair in enumerate(pair_indices):
            probe = probes.score(*pair)
            if probe is None:
                unscored.append(((pair_ops(pair), sum(pair), position), pair))
            else:
                scored.append(((-probe.degree, structured_count(pair), pair_ops(pair)), sum(pair), pair, probe))
        scored.sort(key=lambda item: item[0])
        for _, group in groupby(scored, key=lambda item: item[0]):
            members = list(group)
            if len(members) > 1:
                members.sort(key=lambda item: (item[3].count_ops(), item[1]))
            for item in members:
                yield item[2]
    else:

        def cheap_key(position: int) -> tuple[int, int]:
            return structured_count(pair_indices[position]), pair_ops(pair_indices[position])

        for _, group in groupby(sorted(range(len(pair_indices)), key=cheap_key), key=cheap_key):
            scored_in_group: list[tuple[_ProbeResultant, int, tuple[int, int]]] = []
            for position in group:
                pair = pair_indices[position]
                probe = probes.score(*pair)
                if probe is None:
                    unscored.append(((pair_ops(pair), sum(pair), position), pair))
                else:
                    scored_in_group.append((probe, sum(pair), pair))
            if len(scored_in_group) > 1:
                scored_in_group.sort(key=lambda item: (item[0].count_ops(), -item[0].degree, item[1]))
            for item in scored_in_group:
                yield item[2]
    unscored.sort(key=lambda item: item[0])
    for _, pair in unscored:
        yield pair
    yield from deferred_pairs


# Bound the number of partners for each pivot. Skipping the largest
# equations can lose constraints. The diagnostics report the count.
_MAX_RESULTANT_PARTNERS = 64


def _canonical_sign(expr: sp.Expr) -> sp.Expr:
    """Normalize the overall sign so that ``expr`` and ``-expr`` dedup together."""
    for term in sp.Add.make_args(expr):
        coefficient = term.as_coeff_Mul()[0]
        if coefficient.is_negative:
            return -expr
        return expr
    return expr


def _primitive_integer_part(expr: sp.Expr) -> sp.Expr | None:
    """Expand a nonconstant polynomial over QQ and remove its positive content.

    Evaluate unexpanded expressions in FLINT and preserve the sign of
    ``expr``. Return ``None`` for constants or unsupported coefficients.
    """
    symbols = expr.free_symbols
    if not symbols:
        return None
    space = _polynomial_space(symbols)
    poly = space.to_fmpq_mpoly(expr) if space is not None else None
    if poly is None:
        return None
    if poly.is_zero():
        return sp.S.Zero
    if poly.is_constant():
        return None
    return _primitive_part_expr(space, poly)


def _substituted_cleared_numerators(
    substitution: dict[sp.Symbol, sp.Expr],
    equations: Iterable[sp.Expr],
) -> Any:
    """Substitute into each equation and take its primitive numerator with canonical sign.

    Convert polynomial replacements over QQ once for FLINT composition.
    For rational functions and unsupported inputs, the numerator can
    depend on the syntax of the substituted expression. Clear it after
    substitution, caching conversions of repeated sums.
    """
    equations = list(equations)
    symbols = set(substitution).union(*(value.free_symbols for value in substitution.values()))
    symbols = symbols.union(*(equation.free_symbols for equation in equations))
    space = _polynomial_space(symbols)
    images = None
    add_cache: dict[sp.Expr, Any] = {}
    if space is not None:
        values = {space.index[var]: space.to_fmpq_mpoly(value) for var, value in substitution.items()}
        if all(value is not None for value in values.values()):
            generators = space.fmpq_context.gens()
            images = [values.get(position, generators[position]) for position in range(space.nvars)]

    def cleared(equation: sp.Expr) -> sp.Expr:
        poly = space.to_fmpq_mpoly(equation) if images is not None else None
        if poly is not None:
            value = poly.compose(*images)
            if value.is_zero():
                return sp.S.Zero
            if not value.is_constant():
                return _sign_canonical_primitive_expr(space, value)
        return _cleared_primitive_numerator(equation.xreplace(substitution), space, add_cache)

    return cleared


def _together_add_factor(add: sp.Expr, space: PolynomialSpace, cache: dict[sp.Expr, Any]) -> Any:
    """Split an expanded Laurent sum as ``add == content * x**shift * base``.

    Match ``gcd_terms`` by extracting positive rational content and the
    minimum exponent of each generator, including negative exponents.
    The remaining ``base`` is a signed primitive integer polynomial.
    Return ``(content, shift, key, base, poly)`` with its hashable term
    key and FLINT representation. Cache the split per sum and return
    ``None`` for unsupported input.
    """
    if add in cache:
        return cache[add]
    terms = space.terms(add, laurent=True)
    split = None
    if terms is not None and len(terms) > 1:
        shift = [min(monomial[position] for monomial in terms) for position in range(space.nvars)]
        reduced = {tuple(e - s for e, s in zip(monomial, shift, strict=True)): c for monomial, c in terms.items()}
        content, base = primitive(reduced)
        split = (fmpq(int(content.p), int(content.q)), shift, frozenset(base.items()), base, space.from_terms(base))
    cache[add] = split
    return split


class _TogetherTerms:
    """Represent terms for :func:`_together_numerator`.

    Each term is ``coefficient * x**exponents * prod(B_k**adds[k])``
    with symbol and sum bases. For each base, ``D`` uses the largest
    denominator exponent among all terms.
    """

    def __init__(self, space: PolynomialSpace, parsed: list[Any], base_terms: dict[Any, Terms], polys: dict[Any, Any]):
        self.space = space
        self.parsed = parsed
        self.base_terms = base_terms
        self.polys = polys
        self.keys = list(base_terms)

        def exponent_bookkeeping(nets: list[int]) -> tuple[int, int, int]:
            """``(content, lcm part, D)`` exponents of one base across the terms (``gcd_terms``)."""
            lowest, highest = min(nets), max(nets)
            content = lowest if lowest > 0 else highest if highest < 0 else 0
            return content, max(0, content - lowest), max(0, -lowest)

        self.symbol_books = [
            exponent_bookkeeping([exponents[p] for _, exponents, _ in parsed]) for p in range(space.nvars)
        ]
        self.add_books = {key: exponent_bookkeeping([adds.get(key, 0) for _, _, adds in parsed]) for key in self.keys}

    @classmethod
    def parse(cls, expr: sp.Expr, space: PolynomialSpace, add_cache: dict[sp.Expr, Any] | None) -> Any:
        """The terms of ``expr``, or ``None`` for a shape outside the model."""
        if add_cache is None:
            add_cache = {}
        nvars = space.nvars
        index = space.index
        base_terms: dict[Any, Terms] = {}
        polys: dict[Any, Any] = {}
        parsed: list[tuple[Any, list[int], dict[Any, int]]] = []
        for term in sp.Add.make_args(expr):
            factors = term.args if term.is_Mul else (term,)
            # A Rational times an Add kept as a two-factor Mul (how cancel/together
            # write ``(x + y)/72``) goes back through Mul's two-argument rule, which
            # keeps it a Mul -- no distribution -- when the Add has a content.
            two_factor_product = (
                len(factors) == 2 and any(f.is_Rational for f in factors) and any(f.is_Add for f in factors)
            )
            add_content = None
            coefficient = fmpq(1)
            exponents = [0] * nvars
            adds: dict[Any, int] = {}
            for factor in factors:
                if factor.is_Rational:
                    coefficient *= fmpq(int(factor.p), int(factor.q))
                    continue
                base, power = factor.args if factor.is_Pow else (factor, sp.S.One)
                if not power.is_Integer:
                    return None
                power = int(power)
                if base.is_Symbol:
                    position = index.get(base)
                    if position is None:
                        return None
                    exponents[position] += power
                elif base.is_Add:
                    split = _together_add_factor(base, space, add_cache)
                    if split is None:
                        return None
                    content, shift, key, base_terms[key], polys[key] = split  # (key is bound first)
                    add_content = content
                    coefficient *= content**power
                    for position, exponent in enumerate(shift):
                        exponents[position] += power * exponent
                    adds[key] = adds.get(key, 0) + power
                    if not adds[key]:
                        del adds[key]
                else:
                    return None
            distributed = not any(exponents) and list(adds.values()) == [1]
            if two_factor_product and add_content != 1:
                distributed = False
            if distributed and coefficient < 0:
                ((key, _),) = adds.items()
                negated = {monomial: -c for monomial, c in base_terms[key].items()}
                negated_key = frozenset(negated.items())
                base_terms[negated_key], polys[negated_key] = negated, -polys[key]
                adds = {negated_key: 1}
                coefficient = -coefficient
            parsed.append((coefficient, exponents, adds))

        return cls(space, parsed, base_terms, polys)

    def numerator(self) -> Any:
        """``expr * D`` (exact, in FLINT)."""
        space, keys, polys = self.space, self.keys, self.polys
        symbol_books, add_books = self.symbol_books, self.add_books
        groups: dict[tuple[tuple[int, int], ...], dict[tuple[int, ...], Any]] = {}
        for coefficient, exponents, adds in self.parsed:
            monomial = tuple(e + book[2] for e, book in zip(exponents, symbol_books, strict=True))
            powers = tuple(
                (position, adds.get(key, 0) + add_books[key][2])
                for position, key in enumerate(keys)
                if adds.get(key, 0) + add_books[key][2]
            )
            group = groups.setdefault(powers, {})
            group[monomial] = group.get(monomial, 0) + coefficient
        numerator = space.fmpq_context.from_dict({})
        for powers, group in groups.items():
            part = space.from_terms({monomial: c for monomial, c in group.items() if c})
            for position, power in powers:
                part *= polys[keys[position]] ** power
            numerator += part
        return numerator

    def denominator(self) -> Any:
        """``D`` (exact, in FLINT)."""
        denominator = self.space.from_terms({tuple(book[2] for book in self.symbol_books): 1})
        for key in self.keys:
            if self.add_books[key][2]:
                denominator *= self.polys[key] ** self.add_books[key][2]
        return denominator

    def combined_numerator_keeps_bases(self) -> bool:
        """Whether ``gcd_terms``' combined numerator stays a sum apart from the bases (so ``D`` is together's)."""
        parsed, keys, base_terms = self.parsed, self.keys, self.base_terms
        symbol_books, add_books = self.symbol_books, self.add_books
        # After extracting content and clearing denominators, terms
        # with sum factors may remain distinct. Monomials and rational
        # multiples of a single sum can combine after distribution.
        solid: set[tuple[Any, ...]] = set()
        flat: dict[tuple[int, ...], Any] = {}
        for coefficient, exponents, adds in parsed:
            monomial = tuple(e - book[0] + book[1] for e, book in zip(exponents, symbol_books, strict=True))
            remaining = {}
            for key in keys:
                power = adds.get(key, 0) - add_books[key][0] + add_books[key][1]
                if power:
                    remaining[key] = power
            if not remaining:
                flat[monomial] = flat.get(monomial, 0) + coefficient
            elif not any(monomial) and list(remaining.values()) == [1]:
                ((key, _),) = remaining.items()
                for base_monomial, c in base_terms[key].items():
                    shifted = tuple(m + b for m, b in zip(monomial, base_monomial, strict=True))
                    flat[shifted] = flat.get(shifted, 0) + coefficient * fmpq(int(c))
            else:
                signature = (monomial, frozenset(remaining.items()))
                if signature in solid:
                    return False  # (two terms merge in the combined numerator)
                solid.add(signature)
        flat = {monomial: c for monomial, c in flat.items() if c}
        if len(solid) + len(flat) < 2:
            return False  # (the combined numerator collapses to one term and merges with the bases)
        if not solid:
            # The combined numerator (an Add of monomials) would merge with an
            # identical base that stays in the result as content or denominator.
            flat_primitive = primitive(flat)[1]
            if any(flat_primitive == base_terms[key] for key in keys if add_books[key][:2] != (0, 0)):
                return False
        return True


def _together_numerator(expr: sp.Expr, space: PolynomialSpace, add_cache: dict[sp.Expr, Any] | None = None) -> Any:
    """Reproduce the expanded numerator of ``together(expr)`` up to positive rational scale.

    The common denominator depends on the structure of the expression.
    Choosing a different one could introduce or remove polynomial factors.
    Split each sum factor with :func:`_together_add_factor` into content,
    monomial and primitive base. Account for SymPy distributing a rational
    multiple over a single sum, including the sign of the multiplier.

    For terms ``c_i * prod(b**e_ib)`` in symbol and sum bases, the common
    denominator up to rational scale is ``D = prod(b**max(0, -min_i e_ib))``.
    Evaluate ``expr * D`` in FLINT. Combining terms can change the bases if
    the numerator collapses to a single term or coincides with a base.
    In ambiguous cases return ``None`` so the caller can use SymPy directly.
    """
    terms = _TogetherTerms.parse(expr, space, add_cache)
    if terms is None:
        return None
    numerator = terms.numerator()
    if numerator.is_zero() or len(terms.parsed) < 2:
        return numerator  # A single term needs no common-denominator calculation.
    return numerator if terms.combined_numerator_keeps_bases() else None


def _exact_fraction(expr: sp.Expr, space: PolynomialSpace, add_cache: dict[sp.Expr, Any] | None = None) -> Any:
    """Return a FLINT numerator and denominator representing ``expr``, or ``None``.

    Only their ratio matters here, so matching the syntax of ``together``
    is unnecessary.
    """
    terms = _TogetherTerms.parse(expr, space, add_cache)
    return None if terms is None else (terms.numerator(), terms.denominator())


def _cleared_primitive_numerator(
    expr: sp.Expr,
    space: PolynomialSpace | None = None,
    add_cache: dict[sp.Expr, Any] | None = None,
) -> sp.Expr:
    """Clear denominators and return the primitive numerator with canonical sign.

    For polynomial expressions the result depends only on the polynomial.
    For rational functions, :func:`_together_numerator` reproduces SymPy's
    choice of denominator when possible. Delegate unsupported forms to
    ``together``. Pass ``space`` and ``add_cache`` to reuse conversions of
    repeated sums across calls.
    """
    if space is None:
        symbols = expr.free_symbols
        space = _polynomial_space(symbols) if symbols else None
    if space is not None:
        # Parse the expression before evaluating products. This also
        # handles polynomial inputs built from repeated sum factors.
        numerator = _together_numerator(expr, space, add_cache)
        if numerator is None:
            numerator = space.to_fmpq_mpoly(expr)
        if numerator is None:
            note_sympy_fallback(
                "_cleared_primitive_numerator", "a denominator shape the together model does not cover"
            )
        elif numerator.is_zero():
            return sp.S.Zero
        elif not numerator.is_constant():
            return _sign_canonical_primitive_expr(space, numerator)
        elif not expr.is_Rational:
            # A nonzero constant is together's own scaling of the value.
            note_sympy_fallback("_cleared_primitive_numerator", "a constant numerator")
    numerator, _ = sp.fraction(sp.together(expr))
    numerator = sp.expand(numerator)
    if numerator == 0:
        return numerator
    try:
        numerator = sp.primitive(numerator)[1]
    except Exception:
        pass
    return _canonical_sign(numerator)
