"""Canonical conversion between SymPy expressions and polynomial representations.

Deduplication uses structural equality and pivot ranking uses operation counts.
Both depend on preserving SymPy's expanded form.
"""

import random
from fractions import Fraction

import pytest
import sympy as sp
from flint import fmpq, fmpq_mpoly, fmpz, fmpz_mpoly

from loop_equations import generate_correlator_loop_equations, generate_resolvent_loop_equations
from loop_equations.benchmarks._models import build_three_state_potts_model
from loop_equations.solver.common.normalize import _expanded
from loop_equations.solver.poly_bridge import (
    PolynomialSpace,
    clear_denominators,
    coefficients_by_power,
    mpoly_context,
    primitive,
)
from loop_equations.variables import is_expanded_polynomial

# Include symbols with identical printed names, a Dummy, names that collide
# with FLINT's positional names and symbols from the solver.
A_PLAIN = sp.Symbol("a")
A_POSITIVE = sp.Symbol("a", positive=True)
A_DUMMY = sp.Dummy("a")
TRICKY_GENS = (
    A_PLAIN,
    A_POSITIVE,
    A_DUMMY,
    sp.Symbol("x1"),
    sp.Symbol("x0"),
    sp.Symbol("omega__1_0_2"),
    sp.Symbol("q__0_1"),
    sp.Symbol("z"),
)


def _same(a, b):
    return sp.srepr(a) == sp.srepr(b) and hash(a) == hash(b) and a == b


def _random_rational(rng):
    kind = rng.random()
    if kind < 0.25:
        return sp.Integer(rng.choice([1, -1]))
    if kind < 0.5:
        return sp.Integer(rng.randint(-50, 50) or 7)
    if kind < 0.75:
        return sp.Rational(rng.randint(-(10**40), 10**40) or 1, rng.randint(1, 10**30))
    return sp.Rational(rng.randint(-9, 9) or 1, rng.randint(1, 12))


def _random_terms(rng, nvars, nterms, max_degree, *, laurent=False, density=0.3):
    terms = {}
    for _ in range(nterms):
        low = -max_degree if laurent else 0
        monomial = tuple(rng.randint(low, max_degree) if rng.random() < density else 0 for _ in range(nvars))
        terms[monomial] = _random_rational(rng)
    if rng.random() < 0.5:
        terms[(0,) * nvars] = _random_rational(rng)
    return terms


def _public_expr(terms, gens):
    """The polynomial through SymPy's public constructors."""
    return sp.Add(*[sp.Mul(c, *[sp.Pow(g, e) for g, e in zip(gens, m, strict=True) if e]) for m, c in terms.items()])


def _real_equations():
    model, _ = build_three_state_potts_model(6)
    return generate_resolvent_loop_equations(model, 4) + generate_correlator_loop_equations(model, 3)


@pytest.fixture(scope="module")
def real_equations():
    return _real_equations()


@pytest.fixture(scope="module")
def real_space(real_equations):
    symbols = set().union(*(e.free_symbols for e in real_equations))
    return PolynomialSpace(sorted(symbols, key=sp.default_sort_key))


# ---------------------------------------------------------------------------- canonical builder


@pytest.mark.parametrize("seed", range(12))
def test_builder_is_canonical_expand_on_random_polynomials(seed):
    rng = random.Random(seed)
    gens = TRICKY_GENS if seed % 2 else tuple(sp.symbols(f"g0:{3 + 4 * seed}"))
    space = PolynomialSpace(gens)
    terms = _random_terms(rng, len(gens), rng.randint(1, 60), max_degree=rng.choice([1, 3, 30]))
    public = _public_expr(terms, gens)
    built = space.to_expr(terms)
    assert _same(built, public)
    assert _same(built, sp.expand(public))
    assert space.terms(built) == {m: c for m, c in terms.items() if c}


@pytest.mark.parametrize("seed", range(6))
def test_builder_is_canonical_on_laurent_terms(seed):
    rng = random.Random(100 + seed)
    gens = TRICKY_GENS
    space = PolynomialSpace(gens)
    terms = _random_terms(rng, len(gens), rng.randint(1, 40), max_degree=4, laurent=True)
    public = _public_expr(terms, gens)
    assert _same(space.to_expr(terms), public)
    if any(e < 0 for monomial in terms for e in monomial):
        assert space.terms(public) is None  # negative exponents need laurent=True
    assert space.terms(public, laurent=True) == {m: c for m, c in terms.items() if c}


@pytest.mark.parametrize("laurent", [False, True])
def test_large_builder_preserves_sympy_argument_order(laurent):
    # Large sums rank repeated factors rather than comparing each Mul
    # recursively. Include singleton powers, Symbols and two same-name Dummies:
    # their class order is not the same as that of an ordinary Symbol.
    gens = (*TRICKY_GENS, sp.Dummy("a"))
    rng = random.Random(401)
    terms = _random_terms(rng, len(gens), 512, 5, laurent=laurent, density=0.65)
    for position in range(len(gens)):
        for exponent in (-2, 1, 3) if laurent else (1, 3):
            monomial = tuple(exponent if i == position else 0 for i in range(len(gens)))
            terms[monomial] = sp.S.One
    terms[(0,) * len(gens)] = sp.Rational(-7, 13)
    expected = _public_expr(terms, gens)
    assert sum(term.is_Mul for term in expected.args) > 64
    space = PolynomialSpace(gens)
    actual = space.to_expr(terms)
    assert actual.args == expected.args
    assert _same(actual, expected)
    # Input insertion order and a previously populated power cache cannot
    # change the canonical argument order.
    assert _same(space.to_expr(dict(reversed(list(terms.items())))), expected)


def test_builder_edge_cases():
    x, y = sp.symbols("x y")
    space = PolynomialSpace((x, y))
    cases = {
        "zero": {},
        "zero coefficient": {(1, 0): 0},
        "constant": {(0, 0): sp.Rational(-3, 7)},
        "one": {(0, 0): 1},
        "lone generator": {(1, 0): 1},
        "negated generator": {(0, 1): -1},
        "lone power": {(0, 5): sp.Rational(1, 2)},
        "binomial with constant": {(0, 0): 2, (1, 1): -1},
        "two monomials": {(2, 0): 3, (0, 2): 3},
    }
    for label, terms in cases.items():
        assert _same(space.to_expr(terms), sp.expand(_public_expr(terms, (x, y)))), label


def test_builder_accepts_every_exact_coefficient_type():
    x, y = sp.symbols("x y")
    space = PolynomialSpace((x, y))
    reference = sp.Rational(-5, 3) * x**2 * y + 7 * y - 1
    for coeffs in (
        (sp.Rational(-5, 3), sp.Integer(7), sp.Integer(-1)),
        (Fraction(-5, 3), 7, -1),
        (fmpq(-5, 3), fmpz(7), fmpq(-1)),
    ):
        terms = dict(zip([(2, 1), (0, 1), (0, 0)], coeffs, strict=True))
        assert _same(space.to_expr(terms), reference)


# ---------------------------------------------------------------------------- term walk


def _poly_reference(equation, space):
    """Limit the reference polynomial to the generators that occur in the equation."""
    present = [g for g in space.gens if g in equation.free_symbols]
    return present, sp.Poly(equation, *present, domain="QQ")


def test_term_walk_round_trips_real_loop_equations(real_equations, real_space):
    for k, equation in enumerate(real_equations):
        terms = real_space.terms(equation)
        assert terms is not None
        assert _same(real_space.to_expr(terms), equation)
        if k % 5 == 0:
            present, poly = _poly_reference(equation, real_space)
            positions = [real_space.index[g] for g in present]
            projected = {tuple(m[i] for i in positions): c for m, c in terms.items()}
            assert projected == {m: c for m, c in zip(poly.monoms(), poly.coeffs(), strict=True) if c}


def test_term_walk_rejects_everything_that_is_not_an_expanded_rational_polynomial():
    x, y, w = sp.symbols("x y w")
    space = PolynomialSpace((x, y))
    rejected = [
        sp.Float(0.5) * x + y,  # Float coefficient
        sp.Float(2.0),
        sp.sqrt(2) * x,  # algebraic coefficient
        sp.I * x + 1,
        x ** sp.Rational(1, 2),  # non-integer exponent
        1 / x + y,  # negative exponent (without laurent=True)
        sp.sin(x) + y,  # non-Symbol base
        w * x,  # symbol outside the generators
        2**x,
        x / (1 + y),  # non-monomial denominator
        sp.Mul(2, x + y, evaluate=False),  # unexpanded composite factors
        (x + y) ** 2,
        x * (x + y),
        sp.oo,
        sp.nan,
        sp.zoo * x,
        sp.Eq(x, y),
        "x + y",
    ]
    for expr in rejected:
        assert space.terms(expr) is None, expr
        assert space.terms(expr, laurent=True) is None or expr == 1 / x + y, expr
        assert space.cleared_numerator(expr) is None or expr == 1 / x + y, expr
    assert space.terms(0) == {} and space.terms(sp.Integer(0)) == {}
    assert space.terms(3) == {(0, 0): 3}


def test_same_name_generators_with_different_assumptions_do_not_collide():
    space = PolynomialSpace((A_PLAIN, A_POSITIVE, A_DUMMY))
    expr = 2 * A_PLAIN + 3 * A_POSITIVE**2 - A_DUMMY * A_PLAIN
    assert space.terms(expr) == {(1, 0, 0): 2, (0, 2, 0): 3, (1, 0, 1): -1}
    poly = space.to_fmpq_mpoly(expr)
    assert poly.context().names() == ("x0", "x1", "x2")
    assert _same(space.to_expr(poly), expr)
    with pytest.raises(ValueError):
        PolynomialSpace((A_PLAIN, A_PLAIN))
    with pytest.raises(TypeError):
        PolynomialSpace((sp.Symbol("n", commutative=False),))
    with pytest.raises(TypeError):
        PolynomialSpace((sp.Integer(2),))


# ---------------------------------------------------------------------------- FLINT


def test_contexts_are_positional_and_shared():
    ctx = mpoly_context(3)
    assert ctx.names() == ("x0", "x1", "x2")
    assert mpoly_context(3) is ctx
    assert mpoly_context(3, "degrevlex") is not ctx
    assert mpoly_context(3, integer=True).names() == ("x0", "x1", "x2")
    assert mpoly_context(0).nvars() == 0
    space = PolynomialSpace(TRICKY_GENS, "degrevlex")
    assert space.fmpq_context is mpoly_context(len(TRICKY_GENS), "degrevlex")
    assert space.fmpz_context is mpoly_context(len(TRICKY_GENS), "degrevlex", integer=True)
    with pytest.raises(ValueError):
        PolynomialSpace(TRICKY_GENS, "grevlex")  # SymPy name, not a FLINT ordering


@pytest.mark.parametrize("ordering", ["lex", "deglex", "degrevlex"])
def test_flint_round_trip_on_real_loop_equations(real_equations, real_space, ordering):
    space = PolynomialSpace(real_space.gens, ordering)
    stride = 1 if ordering == "lex" else 5  # the ordering never changes the Expr form
    for k, equation in enumerate(real_equations[::stride]):
        poly = space.to_fmpq_mpoly(equation)
        assert isinstance(poly, fmpq_mpoly)
        assert _same(space.to_expr(poly), equation)
        denominator, integer_poly = space.to_fmpz_mpoly(equation)
        assert isinstance(integer_poly, fmpz_mpoly)
        if k % 5 == 0:
            scale, cleared = _poly_reference(equation, space)[1].clear_denoms(convert=True)
            assert denominator == int(scale)
            assert _same(space.to_expr(integer_poly), cleared.as_expr())


@pytest.mark.parametrize("seed", range(8))
def test_flint_round_trip_on_random_polynomials(seed):
    rng = random.Random(200 + seed)
    gens = TRICKY_GENS
    space = PolynomialSpace(gens, rng.choice(["lex", "deglex", "degrevlex"]))
    terms = _random_terms(rng, len(gens), rng.randint(1, 80), max_degree=rng.choice([2, 12, 40]))
    expr = _public_expr(terms, gens)
    poly = space.to_fmpq_mpoly(expr)
    assert _same(space.to_expr(poly), expr)
    assert space.terms(space.to_expr(space.from_terms(terms))) == {m: c for m, c in terms.items() if c}
    denominator, integer_poly = space.to_fmpz_mpoly(expr)
    assert integer_poly == space.from_terms(clear_denominators(terms)[1], integer=True)
    assert _same(space.to_expr(integer_poly), sp.expand(denominator * expr))


@pytest.mark.parametrize("seed", range(6))
def test_flint_evaluates_unexpanded_polynomials_exactly(seed):
    rng = random.Random(300 + seed)
    gens = tuple(sp.symbols("u v w t"))
    space = PolynomialSpace(gens)

    def random_poly():
        return _public_expr(_random_terms(rng, 4, rng.randint(1, 5), 3, density=0.5), gens)

    expr = sp.Mul(random_poly(), random_poly(), evaluate=False) ** rng.randint(1, 3) + 2 * (random_poly() - gens[0]) * (
        gens[1] + sp.Rational(1, 3)
    )
    expected = sp.expand(expr)
    assert _same(space.to_expr(space.to_fmpq_mpoly(expr)), expected)
    denominator, integer_poly = space.to_fmpz_mpoly(expr)
    assert _same(space.to_expr(integer_poly), sp.expand(denominator * expected))
    collected = sp.collect(expected, gens[0])  # the solver's curve form: omega**k*(Add)
    assert _same(space.to_expr(space.to_fmpq_mpoly(collected)), expected)


def test_flint_conversion_returns_none_off_the_polynomial_ring():
    x, y, w = sp.symbols("x y w")
    space = PolynomialSpace((x, y))
    for expr in (
        sp.Float(0.5) * x,
        w * x,
        1 / x,
        x / (1 + y),
        (x + 1) ** -2,
        sp.sqrt(2) * (x + y),
        sp.sin(x) * (x + 1),
    ):
        assert space.to_fmpq_mpoly(expr) is None, expr
        assert space.to_fmpz_mpoly(expr) is None, expr
    assert space.to_fmpq_mpoly(0) == space.fmpq_context.from_dict({})
    with pytest.raises(ValueError):
        space.to_expr(mpoly_context(3).gen(0))


def test_flint_factor_and_primitive_sign_conventions():
    """Check the sign, content and factor conventions of the polynomial bridge."""
    x, y = sp.symbols("x y")
    space = PolynomialSpace((x, y), "degrevlex")
    _, integer_poly = space.to_fmpz_mpoly(-6 * x + 4 * y**2 + 2)
    content, prim = integer_poly.primitive()
    assert content == 2 and _same(space.to_expr(prim), -3 * x + 2 * y**2 + 1)  # sign kept, like sp.primitive
    _, product = space.to_fmpz_mpoly(-(x - y**2) * (y + 3))
    _, factors = product.factor()
    assert all(f.leading_coefficient() > 0 for f, _ in factors)  # leading term positive in the ordering
    rational_poly = space.to_fmpq_mpoly(sp.Rational(-6, 5) * x**2 * y + sp.Rational(4, 3) * x * y)
    assert _same(space.to_expr(rational_poly.term_content()), x * y)  # monomial only, coefficient 1


def test_coefficients_by_power_matches_term_bucketing():
    rng = random.Random(7)
    gens = TRICKY_GENS
    space = PolynomialSpace(gens)
    for _ in range(10):
        terms = _random_terms(rng, len(gens), 50, max_degree=6, density=0.5)
        for integer in (False, True):
            poly = space.from_terms(clear_denominators(terms)[1] if integer else terms, integer=integer)
            for position in range(len(gens)):
                parts = coefficients_by_power(poly, position)
                assert len(parts) == max(poly.degrees()[position], 0) + 1
                generator = poly.context().gen(position)
                assert sum((part * generator**k for k, part in enumerate(parts)), poly.context().from_dict({})) == poly
                for k, part in enumerate(parts):
                    bucket = {
                        m[:position] + (0,) + m[position + 1 :]: c
                        for m, c in zip(poly.monoms(), poly.coeffs(), strict=True)
                        if m[position] == k
                    }
                    assert part == poly.context().from_dict(bucket)
    zero = space.fmpq_context.from_dict({})
    assert coefficients_by_power(zero, 0) == [zero]


# ---------------------------------------------------------------------------- denominators, content


@pytest.mark.parametrize("seed", range(10))
def test_cleared_numerator_matches_together_on_laurent_polynomials(seed):
    rng = random.Random(400 + seed)
    gens = TRICKY_GENS[3:] if seed % 2 else TRICKY_GENS
    space = PolynomialSpace(gens)
    terms = _random_terms(rng, len(gens), rng.randint(1, 30), max_degree=3, laurent=seed % 3 != 0)
    expr = _public_expr(terms, gens)
    expected = sp.expand(sp.fraction(sp.together(expr))[0])
    assert _same(space.to_expr(space.cleared_numerator(expr)), expected)


def test_cleared_numerator_matches_together_on_real_rational_substitutions(real_equations, real_space):
    """Closure-style equations: correlator rules with monomial coupling denominators."""
    t2, t3 = sp.symbols("t2 t3")
    rules = {
        sp.Symbol("p__0"): (2 * t3 * sp.Symbol("p__0_1") - 1) / (3 * t3**2),
        sp.Symbol("p__1"): sp.Rational(5, 7) * sp.Symbol("p__0_1") / t2 + t3 / 4,
    }
    checked = 0
    for equation in real_equations[::7]:
        expr = sp.expand(equation.xreplace(rules))
        cleared = real_space.cleared_numerator(expr)
        assert cleared is not None and all(isinstance(c, int) for c in cleared.values())
        assert _same(real_space.to_expr(cleared), sp.expand(sp.fraction(sp.together(expr))[0]))
        checked += expr != sp.expand(equation)
    assert checked > 5


@pytest.mark.parametrize("seed", range(6))
def test_laurent_pairs_support_exact_flint_arithmetic(seed):
    rng = random.Random(450 + seed)
    gens = TRICKY_GENS
    space = PolynomialSpace(gens)
    first, second = (
        _public_expr(_random_terms(rng, len(gens), rng.randint(1, 25), max_degree=3, laurent=True), gens)
        for _ in range(2)
    )
    (p, dp), (q, dq) = space.to_laurent_fmpq_mpoly(first), space.to_laurent_fmpq_mpoly(second)
    assert all(e >= 0 for e in dp) and _same(space.to_expr(p, monomial_denominator=dp), first)
    product_shift = tuple(a + b for a, b in zip(dp, dq, strict=True))
    assert _same(space.to_expr(p * q, monomial_denominator=product_shift), sp.expand(first * second))
    common = tuple(max(a, b) for a, b in zip(dp, dq, strict=True))
    lift = [space.from_terms({tuple(c - a for a, c in zip(d, common, strict=True)): 1}) for d in (dp, dq)]
    total = p * lift[0] + q * lift[1]
    assert _same(space.to_expr(total, monomial_denominator=common), sp.expand(first + second))
    assert space.to_laurent_fmpq_mpoly(first / (gens[0] + 1)) is None


@pytest.mark.parametrize("seed", range(6))
def test_laurent_pairs_evaluate_unexpanded_monomial_quotients(seed):
    rng = random.Random(470 + seed)
    gens = tuple(sp.symbols("u v w t"))
    u, v, w, t = gens
    space = PolynomialSpace(gens)

    def random_laurent():
        return _public_expr(_random_terms(rng, 4, rng.randint(1, 6), 2, laurent=True, density=0.5), gens)

    candidates = [
        random_laurent() / (3 * t**2 * u),
        (random_laurent() + v) * (random_laurent() - sp.Rational(1, 2)) / (5 * w),
        (2 * u * t) ** -2 * (random_laurent() + 1) ** 2 + random_laurent(),
        sp.Mul(random_laurent(), random_laurent() * t, evaluate=False) / (7 * v**3),
    ]
    for expr in candidates:
        expanded = sp.expand(expr)
        pair = space.to_laurent_fmpq_mpoly(expr)
        assert pair is not None, expr
        assert _same(space.to_expr(pair[0], monomial_denominator=pair[1]), expanded)
        # The minimal monomial denominator makes the pair unique: same as the expanded fast path.
        reference = space.to_laurent_fmpq_mpoly(expanded)
        assert pair[1] == reference[1] and pair[0] == reference[0]
    t2, t3, z = sp.symbols("t2 t3 z")
    real = PolynomialSpace((t2, t3, z))
    coefficient = (4 * t2 - 2 * t3 * z - 4) / (3 * t3)  # a levelwise dependency coefficient
    poly, monomial_denominator = real.to_laurent_fmpq_mpoly(coefficient)
    assert monomial_denominator == (0, 1, 0)
    assert _same(real.to_expr(poly, monomial_denominator=monomial_denominator), sp.expand(coefficient))
    for rejected in (u / (1 + v), (u + v) ** -1, sp.sqrt(u) / t, 1 / (u - u * v) + t, sp.zoo * u):
        assert space.to_laurent_fmpq_mpoly(rejected) is None, rejected


def test_cleared_numerator_edge_cases():
    x, t = sp.symbols("x t")
    space = PolynomialSpace((x, t))
    for expr in (
        sp.Integer(0),
        sp.Rational(3, 4),
        -x / (2 * t),
        2 * x + 4 * t,
        x * t + x / t,
        sp.Rational(2, 3) * x / t**2,
    ):
        assert _same(space.to_expr(space.cleared_numerator(expr)), sp.expand(sp.fraction(sp.together(expr))[0])), expr


@pytest.mark.parametrize("seed", range(8))
def test_clear_denominators_and_primitive_match_sympy(seed):
    rng = random.Random(500 + seed)
    gens = TRICKY_GENS
    terms = _random_terms(rng, len(gens), rng.randint(2, 40), max_degree=5)
    terms[(1,) + (0,) * (len(gens) - 1)] = _random_rational(rng)  # never a constant
    poly = sp.Poly(_public_expr(terms, gens), *gens, domain="QQ")
    scale, cleared = poly.clear_denoms(convert=True)
    denominator, integer_terms = clear_denominators(terms)
    assert denominator == int(scale)
    assert integer_terms == {m: int(c) for m, c in zip(cleared.monoms(), cleared.coeffs(), strict=True)}
    content, primitive_terms = primitive(terms)
    expected_content, expected_primitive = sp.primitive(_public_expr(terms, gens))
    assert content == expected_content and content > 0
    space = PolynomialSpace(gens)
    assert _same(space.to_expr(primitive_terms), expected_primitive)


def test_primitive_constant_and_zero():
    x = sp.Symbol("x")
    assert primitive({(0,): sp.Rational(-3, 2)}) == (sp.Rational(3, 2), {(0,): -1})
    assert sp.primitive(sp.Rational(-3, 2), x) == (sp.Rational(3, 2), -1)
    assert primitive({}) == (0, {}) and primitive({(1,): 0}) == (0, {})
    assert clear_denominators({}) == (1, {})


# ---------------------------------------------------------------------------- canonical form (expand skip)


@pytest.mark.parametrize("seed", range(8))
def test_canonical_form_predicate_accepts_every_canonical_expansion(seed):
    """The predicate should recognize canonical polynomials built by either constructor."""
    rng = random.Random(500 + seed)
    gens = TRICKY_GENS if seed % 2 else tuple(sp.symbols(f"g0:{3 + seed}"))
    laurent = seed % 4 >= 2
    terms = _random_terms(rng, len(gens), rng.randint(1, 40), max_degree=rng.choice([1, 3, 9]), laurent=laurent)
    expr = _public_expr(terms, gens)
    has_negative = any(e < 0 for monomial, c in terms.items() if c for e in monomial)
    assert is_expanded_polynomial(expr, laurent=True)
    assert is_expanded_polynomial(expr) is not has_negative
    assert _same(_expanded(expr), expr) and _expanded(expr) is expr


def test_canonical_form_predicate_on_real_loop_equations(real_equations):
    assert all(is_expanded_polynomial(equation) for equation in real_equations)
    assert all(_expanded(equation) is equation for equation in real_equations)


def _identical(a, b):
    """Structurally identical: srepr alone does not see argument order (it prints sorted terms)."""
    return sp.srepr(a) == sp.srepr(b) and a == b


def test_expand_helper_is_sympy_expand_on_every_shape(real_equations):
    """Skipping expansion is safe only when sp.expand preserves the expression tree."""
    x, y, t = sp.symbols("x y t")
    A, B = sp.symbols("A B", commutative=False)
    non_canonical = [
        sp.Mul(sp.Rational(1, 7), 1, evaluate=False),
        sp.Mul(1, x, evaluate=False),  # a unit coefficient
        sp.Mul(0, x, evaluate=False),
        sp.Mul(x, x, evaluate=False),  # a repeated base
        sp.Mul(x, y**2, x, evaluate=False),
        sp.Mul(x, sp.Pow(x, 2, evaluate=False), evaluate=False),
        sp.Mul(y, x, evaluate=False),  # factors out of canonical order
        sp.Mul(2, x, sp.Rational(1, 3), evaluate=False),
        sp.Add(sp.Mul(1, x, evaluate=False), y, evaluate=False),
        sp.Pow(x, 1, evaluate=False) + y,
        sp.Pow(x, 0, evaluate=False) + y,
        x * (y + 1),  # unexpanded trees
        (x + y) ** 3 - x / t,
        (x / t + y) ** 2 * (x - 1),
        sp.sqrt(47) * x + y,  # outside QQ
        sp.Float(0.5) * x + y,
        sp.I * x + 2,
        x ** sp.Rational(1, 2) + y,
        x / (1 + y),
        sp.exp(x) + y,
        A * B + x,  # noncommutative
        B * A + A * B,
    ]
    for expr in non_canonical:
        assert not is_expanded_polynomial(expr, laurent=True), expr
        assert _identical(_expanded(expr), sp.expand(expr)), expr
    canonical = [
        sp.Integer(0),
        sp.Integer(-5),
        sp.Rational(2, 3),
        x,
        -x,
        2 * x * y**3 - y + 1,
        # Unevaluated Adds of canonical terms: sp.expand does not rebuild them either.
        sp.Add(x, x, evaluate=False),
        sp.Add(y, x, evaluate=False),
        sp.Add(x, 0, evaluate=False),
        sp.Add(3, x, 2, evaluate=False),
    ]
    for expr in canonical:
        assert is_expanded_polynomial(expr) and _expanded(expr) is expr, expr
        assert _identical(sp.expand(expr), expr), expr
    for expr in [x**-2 * y, sp.Rational(-3, 2) * x**2 / t, x * y / t + 3]:
        assert is_expanded_polynomial(expr, laurent=True) and not is_expanded_polynomial(expr)
        assert _identical(sp.expand(expr), expr)
    # Real equations with polynomial and Laurent rules substituted: unexpanded trees.
    rules = {
        sp.Symbol("p__0"): (2 * t * sp.Symbol("p__0_1") - 1) / (3 * t**2),
        sp.Symbol("p__1"): sp.Rational(5, 7) * sp.Symbol("p__0_1") ** 2 - t / 4,
        sp.Symbol("omega__1"): (sp.Symbol("omega") - 1) * (sp.Symbol("z") + 2),
    }
    substituted = [equation.xreplace(rules) for equation in real_equations[::5]]
    assert sum(not is_expanded_polynomial(expr, laurent=True) for expr in substituted) > 10
    for expr in substituted:
        expanded = sp.expand(expr)
        assert _identical(_expanded(expr), expanded)
        assert is_expanded_polynomial(expanded, laurent=True) and _expanded(expanded) is expanded
