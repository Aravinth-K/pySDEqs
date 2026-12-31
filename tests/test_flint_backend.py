"""FLINT resultants, shared polynomial operations and fallback diagnostics."""

from __future__ import annotations

import logging
import random
import warnings

import pytest
import sympy as sp

from loop_equations.solver import _flint_backend as fb
from loop_equations.solver.flint_cascade import _rank_reduce, eliminate_by_flint_cascade
from loop_equations.solver.poly_bridge import PolynomialSpace

X, Y, W, T3 = sp.symbols("x y w t3")


def test_flint_resultant_is_the_canonical_expanded_resultant():
    f = X**2 * Y + 3 * X * W - Y**2 + sp.Rational(7, 2) * X**3 - 2
    g = sp.Rational(1, 3) * X * Y**2 - 5 * X**2 + W * Y - 11
    via_flint = fb.flint_resultant(f, g, (X, Y, W))
    # Restoring the rational scale and canonical form preserves count_ops ordering.
    assert sp.srepr(via_flint) == sp.srepr(sp.expand(sp.resultant(f, g, X)))
    assert fb.flint_resultant(Y + 1, X * Y - 2, (X, Y)) is None  # degree 0 in x: SymPy handles it


def test_flint_entry_points_decline_loudly():
    before = fb.FLINT_FALLBACKS["flint_resultant"]
    with pytest.warns(RuntimeWarning, match="flint_resultant"):
        assert fb.flint_resultant(X**2 - sp.sqrt(2) * Y, X * Y - 1, (X, Y)) is None
    assert fb.FLINT_FALLBACKS["flint_resultant"] == before + 1
    with pytest.warns(RuntimeWarning, match="flint_factor_list"):
        assert fb.flint_factor_list(X / (Y + 1), (X, Y)) is None


def test_fallback_announcement_is_never_raised(caplog):
    """Count and log fallbacks when warnings are treated as errors.

    Raising here could cause the solver to skip a valid pair or row.
    """
    before = fb.FLINT_FALLBACKS["flint_resultant"]
    with warnings.catch_warnings(), caplog.at_level(logging.WARNING, logger=fb.__name__):
        warnings.simplefilter("error")
        assert fb.flint_resultant(X**2 - sp.sqrt(2) * Y, X * Y - 1, (X, Y)) is None
    assert fb.FLINT_FALLBACKS["flint_resultant"] == before + 1
    assert any("flint_resultant: FLINT path declined" in record.getMessage() for record in caplog.records)


def test_together_numerator_replicates_sympy_together():
    space = PolynomialSpace((X, Y, T3), "lex")
    expanded = [
        X / (2 * T3) + Y / 3 - 1,
        -4 * X * Y / (3 * T3**2) + sp.Rational(2, 9) * X / T3,
        X / T3 + Y / T3,  # the coupling clears away entirely
        sp.Rational(-3, 7) * X**2 + 6 * Y,
    ]
    for expr in expanded:
        expected = sp.expand(sp.fraction(sp.together(expr))[0])
        poly = fb.together_numerator(space, expr, "test", expand_first=True)
        assert sp.srepr(space.to_expr(poly)) == sp.srepr(expected)
        integer = fb.together_numerator(space, expr, "test", expand_first=True, integer=True)
        assert sp.srepr(space.to_expr(integer)) == sp.srepr(expected)
    unexpanded = (X + 1) * (Y - 2) / (3 * T3)
    with pytest.warns(RuntimeWarning, match="test"):
        poly = fb.together_numerator(space, unexpanded, "test", expand_first=False)
    assert sp.srepr(space.to_expr(poly)) == sp.srepr(sp.expand(sp.fraction(sp.together(unexpanded))[0]))


def test_pool_normalizations():
    space = PolynomialSpace((X, Y), "lex")
    _, poly = space.to_fmpz_mpoly(-6 * X**3 * Y + 4 * X**2 * Y**2)
    assert space.to_expr(fb.primitive_monomial_free(poly)) == 3 * X - 2 * Y
    rational = space.to_fmpq_mpoly(sp.Rational(-3, 2) * X**2 * Y + X * Y**2)
    assert space.to_expr(fb.without_monomial_content(rational)) == sp.Rational(-3, 2) * X + Y


def test_distinct_polynomials_keeps_first_occurrences_in_order():
    space = PolynomialSpace((X, Y), "lex")
    exprs = [X + Y, X - Y, X + Y, 2 * X + 2 * Y, X - Y, Y + X]
    polys = [space.to_fmpq_mpoly(e) for e in exprs]
    distinct = fb.distinct_polynomials(polys)
    assert [space.to_expr(p) for p in distinct] == [X + Y, X - Y, 2 * X + 2 * Y]
    assert distinct[0] is polys[0] and distinct[1] is polys[1]


def test_substitute_linear_pivot_is_the_cleared_substitution():
    space = PolynomialSpace((X, Y, W), "lex")
    lead, tail = 2 * Y + 1, W - 3 * Y  # pivot: lead*x + tail
    pool = [X**2 * W - Y, X * Y + W**2, Y - W, X**3 - 2]
    polys = [space.to_fmpq_mpoly(e) for e in pool]
    out = fb.substitute_linear_pivot(
        polys, 0, space.to_fmpq_mpoly(lead), space.to_fmpq_mpoly(tail), lambda p: p
    )
    expected = []
    for e in pool:
        degree = sp.degree(e, X)
        expected.append(sp.expand(sp.cancel(e.subs(X, -tail / lead) * lead**degree)))
    assert [space.to_expr(p) for p in out] == expected
    # The pivot itself eliminates to zero and is dropped; skip leaves it out too.
    pivot = space.to_fmpq_mpoly(lead * X + tail)
    lead_poly, tail_poly = space.to_fmpq_mpoly(lead), space.to_fmpq_mpoly(tail)
    assert fb.substitute_linear_pivot([pivot], 0, lead_poly, tail_poly, lambda p: p) == []


def test_rank_reduce_keeps_the_greedy_independent_subset():
    rng = random.Random(7)
    space = PolynomialSpace((X, Y, W), "lex")
    monomials = [X**i * Y**j * W**k for i in range(3) for j in range(3) for k in range(2)]
    for _ in range(20):
        basis = [sum(rng.randint(-3, 3) * m for m in rng.sample(monomials, 4)) for _ in range(5)]
        exprs = []
        for _ in range(9):  # planted dependencies among the pool
            if exprs and rng.random() < 0.5:
                exprs.append(sp.expand(sum(rng.randint(-2, 2) * e for e in rng.sample(exprs, min(2, len(exprs))))))
            else:
                exprs.append(rng.choice(basis))
        exprs = [e for e in exprs if e != 0]
        polys = [space.to_fmpz_mpoly(e)[1] for e in exprs]
        kept = _rank_reduce(polys, space.fmpq_context)
        expected, rank = [], 0
        for index, _ in enumerate(exprs):
            candidate = [exprs[i] for i in expected] + [exprs[index]]
            rows = [[sp.Poly(e, X, Y, W).coeff_monomial(m) for m in monomials] for e in candidate]
            if sp.Matrix(rows).rank() > rank:
                expected.append(index)
                rank += 1
        assert [next(i for i, q in enumerate(polys) if q is p) for p in kept] == expected


def test_engine_sympy_fallbacks_are_reported_in_diagnostics():
    z, omega, t2 = sp.symbols("z omega t2")
    u = sp.Symbol("omega__1")
    # Clearing the non-monomial denominator requires SymPy's together().
    equations = [u - z / (t2 + 1), omega**2 - u * omega - 1]
    with pytest.warns(RuntimeWarning, match="eliminate_by_flint_cascade"):
        result = eliminate_by_flint_cascade(equations, omega, z, [z, t2])
    assert result.diagnostics["sympy_fallbacks"] == {"eliminate_by_flint_cascade": 1}
    assert result.spectral_polynomial == sp.expand((t2 + 1) * omega**2 - z * omega - t2 - 1)
