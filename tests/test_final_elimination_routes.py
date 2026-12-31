"""Compare final elimination with the reference SymPy implementation.

Deduplication, pivot selection and pair ordering depend on expression structure
and operation counts. Even algebraically equivalent expressions can change the
selected curve. The stored digests use SymPy's ``srepr`` from the earlier solver.
"""

import hashlib
import random
import warnings
from collections import Counter
from itertools import combinations

import pytest
import sympy as sp

from loop_equations.solver._flint_backend import FLINT_FALLBACKS, fallbacks_since
from loop_equations.solver.spectral import find_spectral_curve_polynomial_data
from loop_equations.solver.spectral import resultant as R
from loop_equations.solver.spectral.candidate import _admits_decaying_branch, _top_diagonal_has_moduli
from loop_equations.solver.spectral.eliminate import (
    _collect_powers,
    _integer_fraction_field,
    _linear_split,
    _quadratic_coefficients,
    _quadratic_pencil_parameter_elimination,
)

a, b, t, x, y, z = sp.symbols("a b t x y z")


def _together_reference(expr):
    """The generic route of ``_cleared_primitive_numerator``."""
    numerator = sp.expand(sp.fraction(sp.together(expr))[0])
    if numerator == 0:
        return numerator
    try:
        numerator = sp.primitive(numerator)[1]
    except Exception:
        pass
    return R._canonical_sign(numerator)


def _assert_cleared_like_together(expr):
    assert sp.srepr(R._cleared_primitive_numerator(expr)) == sp.srepr(_together_reference(expr))


@pytest.mark.parametrize(
    "expr",
    [
        a + x / t + y / t**2,  # monomial denominators
        y / t + x * (a * t + b * t) / t**2,  # an Add factor shares the denominator's monomial
        x * (a + b) / t + y * (a + b) / t**2,  # an Add base common to every term
        sp.Integer(3) * x / t - (a * t + b * t) / t,  # a negative multiple of an Add, distributed
        x / (a + b) + y / (-a - b) + z / (a + 2 * b),  # a base and its negative are different bases
        3 * (a + b) ** 2 * x / (a - b) - y / (a - b) ** 2 + z * (a + b),  # Add powers both ways
        2 * x * (a / t + b) + y * (a / t + b) / t + a / t**3,  # a Laurent Add factor
        x * (a + b) / (x * (a + 2 * b)) + 1,  # numerator equal to a base after cancellation
        (a * t + b) / t - b / t,  # together cancels t and leaves a
        (a * t + b) / t - b / t + x / t,
        (x + y) / (2 * t) - (x + y) / (2 * t),  # vanishes
        (x + 1) / (x + 1) + 2 / t - 2 / t,  # a constant
        sp.Rational(3, 7) * x**2 * (a + b) ** -2 * t**-1,  # a single term
        a / (t * (a + b)) + b / (t * (a + b)),  # the common factor a + b cancels
        a * (a + b) / t + b * (a + b) / t,  # the numerator becomes (a + b)**2
        # Multiplication can distribute a prefactor over an unevaluated sum
        # from cancel/together when the sum has unit content.
        -3 * sp.Mul(sp.Rational(1, 72), 2 * x + 4 * y, evaluate=False) + x / (x + a),
        -3 * sp.Mul(sp.Rational(1, 72), x + y, evaluate=False) / t + y / (-x - y),
        sp.Mul(sp.Rational(-5, 2), 3 * x * t - 6 * y, evaluate=False) / t - (x + y) / t,
    ],
)
def test_cleared_numerator_reproduces_together(expr):
    _assert_cleared_like_together(expr)


def test_together_model_declines_a_collapsing_numerator():
    space = R._polynomial_space((a, b, t))
    # Clearing the common denominator gives a*t, but together cancels t.
    assert R._together_numerator((a * t + b) / t - b / t, space) is None
    assert R._together_numerator((a * t + b) / t - b / t + x / t, R._polynomial_space((a, b, t, x))) is not None
    # Here together cancels the shared factor a + b.
    assert R._together_numerator(a / (t * (a + b)) + b / (t * (a + b)), space) is None


def _random_value(rng):
    def coefficient():
        return sp.Rational(rng.choice([1, -1, 2, -2, 3, -6]), rng.choice([1, 1, 2, 3]))

    def monomial(laurent=False):
        result = sp.Integer(1)
        for symbol in rng.sample((a, b, t, x), rng.randint(0, 2)):
            power = rng.randint(1, 2)
            result *= symbol ** (-power if laurent and rng.random() < 0.3 else power)
        return result

    def polynomial(laurent=False):
        return sp.expand(sp.Add(*[coefficient() * monomial(laurent) for _ in range(rng.randint(2, 3))]) * monomial())

    numerator = polynomial(laurent=rng.random() < 0.3)
    kind = rng.random()
    if kind < 0.1:  # cancel can preserve a product over a polynomial
        return sp.cancel(polynomial() / (coefficient() * (polynomial() if rng.random() < 0.5 else 1)))
    if kind < 0.2:
        return sp.Mul(coefficient(), sp.expand(rng.choice([1, 2, 3]) * polynomial()), evaluate=False)
    if kind < 0.25:
        return numerator
    if kind < 0.45:
        return numerator / (coefficient() * monomial())
    return coefficient() * numerator / polynomial() ** rng.randint(1, 2)


def test_cleared_numerator_matches_together_on_substituted_equations():
    """Substitute rational functions into expanded equations as in bulk elimination."""
    rng = random.Random(20261020)
    u, v, w = sp.symbols("u v w")
    modeled = 0
    for _ in range(120):
        shared = _random_value(rng)
        substitution = {
            aux: rng.choice([shared, -shared, 2 * shared, _random_value(rng), _random_value(rng)]) for aux in (u, v, w)
        }
        equation = sp.expand(
            sp.Add(
                *[
                    sp.Rational(rng.randint(-4, 4) or 1, rng.randint(1, 3))
                    * rng.choice((1, x, t, a * b, x**2))
                    * sp.Mul(*rng.choices((u, v, w, 1), k=rng.randint(1, 3)))
                    for _ in range(rng.randint(2, 6))
                ]
            )
        )
        expr = equation.xreplace(substitution)
        if not expr.free_symbols:
            continue
        _assert_cleared_like_together(expr)
        space = R._polynomial_space(expr.free_symbols)
        modeled += space.to_fmpq_mpoly(expr) is not None or R._together_numerator(expr, space) is not None
    assert modeled >= 100  # Require direct coverage of the optimized numerator calculation.


def test_degree_in_matches_sympy_degree():
    expressions = [
        sp.expand((x + y * z) ** 3 - z**2 / t),  # expanded, Laurent in another symbol
        sp.collect(sp.expand((x + 2 * y) ** 4 + x * y), x),  # a collected curve
        (x + 1) ** 2 * (y - x),  # an unexpanded tree
        -(x**2) + x * (x + 1) - x,  # an unexpanded zero: -oo in every variable, also an absent one
        sp.sqrt(2) * x**2 + y,  # an algebraic coefficient (one multivariate Poly)
        sp.collect(sp.expand(sp.sqrt(47) * (x + y) ** 3 + z), x),
        sp.Float(0.5) * x**3 + y,
        x**2 / (1 + y) + x,  # a rational-function coefficient: sp.degree itself
        x * y + 3,
        sp.Integer(0),
        sp.Integer(5),
    ]

    def outcome(degree, expr, variable):
        try:
            return degree(expr, variable)
        except sp.PolynomialError as error:
            return type(error)

    for expr in expressions:
        for variable in (x, y, z):
            assert outcome(R._degree_in, expr, variable) == outcome(sp.degree, expr, variable), (expr, variable)


def test_safe_degree_is_the_multivariate_poly_degree():
    """Use every free symbol as a generator in the reference polynomial."""
    from loop_equations.solver.spectral.curve import _coerce_degree, _safe_degree

    def reference(expr, symbol):
        try:
            poly = sp.Poly(expr, *R.canonical_variable_sort(expr.free_symbols | {symbol}))
        except Exception:
            try:
                return _coerce_degree(sp.degree(expr, symbol))
            except Exception:
                return None
        return _coerce_degree(poly.degree(symbol))

    A = sp.Symbol("A", commutative=False)
    expressions = [
        sp.expand((x + y * z) ** 3 - z**2 / t),
        sp.collect(sp.expand((x + 2 * y) ** 4 + x * y), x),
        -(x**2) + x * (x + 1) - x,
        sp.sqrt(47) * x**2 * y + y,
        sp.Float(0.5) * x**3 + y,
        x / (1 + x),
        sp.sqrt(x) + x**2,
        sp.exp(y) * x**2,
        A * x**2 + x,  # noncommutative
        sp.Integer(0),
        sp.Integer(5),
    ]
    for expr in expressions:
        for symbol in (x, y, A):
            assert _safe_degree(expr, symbol) == reference(expr, symbol), (expr, symbol)


@pytest.mark.parametrize(
    "expr",
    [
        sp.Add(x, -x, evaluate=False),
        sp.Add(x * y, -x * y, 1, evaluate=False),
        sp.Add(x**3, -x**3, x**2, evaluate=False),
        sp.Add(x * y, 2 * x * y, evaluate=False),
        sp.Add(sp.Mul(x, x, evaluate=False), -x**2, y, evaluate=False),
        sp.Add(x / t, -x / t, y, evaluate=False),
    ],
)
def test_degree_combines_unevaluated_add_terms(expr):
    from loop_equations.solver.spectral.curve import _safe_degree

    for variable in (x, y, z):
        expected = sp.degree(expr, variable)
        assert R._degree_in(expr, variable) == expected
        assert _safe_degree(expr, variable) == (None if expected == -sp.oo else int(expected))


def test_degree_of_canonical_polynomial_keeps_term_scan(monkeypatch):
    expr = sp.expand((x + y + z) ** 5)

    def unexpected_conversion(*args, **kwargs):
        raise AssertionError("a canonical polynomial should use the direct degree scan")

    monkeypatch.setattr(R, "_polynomial_space", unexpected_conversion)
    assert R._degree_in(expr, x) == 5


def _eager_pair_order(equations, eliminate_var, resolvent_var, *, prefer_probe_degree=False):
    """Reference order obtained by scoring every pair before sorting."""
    pair_indices = [
        (left, right)
        for left, right in combinations(range(len(equations)), 2)
        if equations[left].has(eliminate_var)
        and equations[right].has(eliminate_var)
        and (equations[left].has(resolvent_var) or equations[right].has(resolvent_var))
    ]
    if not pair_indices:
        return []
    probe_rules = R._resultant_probe_rules(equations, eliminate_var, resolvent_var)
    ops_by_index = [sp.count_ops(eq) for eq in equations]
    structured_by_index = [set(R._structured_loop_symbols([eq])) for eq in equations]
    probed_by_index = [sp.expand(eq.xreplace(probe_rules)) for eq in equations]
    deferred_pairs = []
    if len(pair_indices) > R._MAX_PROBED_PAIRS:
        pair_indices.sort(key=lambda pair: ops_by_index[pair[0]] + ops_by_index[pair[1]])
        deferred_pairs = pair_indices[R._MAX_PROBED_PAIRS :]
        pair_indices = pair_indices[: R._MAX_PROBED_PAIRS]
    scored_pairs, unscored_pairs = [], []
    for left, right in pair_indices:
        pair_equation_ops = ops_by_index[left] + ops_by_index[right]
        pair_structured_var_count = len(structured_by_index[left] | structured_by_index[right])
        probe_resultant = R._fast_resultant(probed_by_index[left], probed_by_index[right], eliminate_var)
        if probe_resultant != 0 and probe_resultant.has(resolvent_var):
            degree = sp.degree(probe_resultant, resolvent_var)
            if degree > 0:
                ops = sp.count_ops(probe_resultant)
                if prefer_probe_degree:
                    score = (-int(degree), pair_structured_var_count, pair_equation_ops, ops, left + right)
                else:
                    score = (0, pair_structured_var_count, pair_equation_ops, ops, -int(degree), left + right)
                scored_pairs.append((score, (left, right)))
                continue
        unscored_pairs.append(((pair_equation_ops, left + right), (left, right)))
    ordered = [pair for _, pair in sorted(scored_pairs, key=lambda item: item[0])]
    ordered.extend(pair for _, pair in sorted(unscored_pairs, key=lambda item: item[0]))
    ordered.extend(deferred_pairs)
    return ordered


@pytest.mark.parametrize("prefer_probe_degree", [False, True])
@pytest.mark.parametrize("max_probed", [None, 7])
def test_lazy_pair_order_is_the_eager_order(monkeypatch, prefer_probe_degree, max_probed):
    if max_probed is not None:  # also exercise the unprobed, ops-sorted tail
        monkeypatch.setattr(R, "_MAX_PROBED_PAIRS", max_probed)
    omega, omega_1, omega_2, q_0, q_01 = sp.symbols("omega omega__1 omega__2 q__0 q__0_1")
    rng = random.Random(7)
    pool = (omega, omega_1, omega_2, q_0, q_01, z)
    for _ in range(4):
        equations = []
        for _ in range(9):
            terms = [
                rng.choice([1, -1, 2, 3]) * sp.Mul(*rng.choices(pool + (1,), k=rng.randint(1, 3)))
                for _ in range(rng.randint(2, 4))
            ]
            equation = sp.expand(sp.Add(*terms) + rng.choice([0, 1, omega_1 * omega, omega_1**2]))
            if equation != 0:
                equations.append(equation)
        expected = _eager_pair_order(equations, omega_1, omega, prefer_probe_degree=prefer_probe_degree)
        got = list(R._resultant_pair_order(equations, omega_1, omega, prefer_probe_degree=prefer_probe_degree))
        assert got == expected


def _admits_reference(candidate, resolvent_var, spectral_parameter):
    """The Poly route of ``_admits_decaying_branch`` (top ``z - omega`` diagonal)."""
    try:
        poly = sp.Poly(candidate, resolvent_var, spectral_parameter)
    except Exception:
        return True
    top, diagonal = None, {}
    for (omega_power, z_power), coeff in poly.terms():
        key = int(z_power) - int(omega_power)
        if top is None or key > top:
            top, diagonal = key, {int(omega_power): coeff}
        elif key == top:
            diagonal[int(omega_power)] = diagonal.get(int(omega_power), sp.Integer(0)) + coeff
    entries = {power: coeff for power, coeff in diagonal.items() if coeff != 0}
    if len(entries) != 1:
        return True
    return bool(next(iter(entries.values())).free_symbols)


def test_admits_decaying_branch_term_route_matches_poly_route():
    omega, q = sp.symbols("omega q")
    rng = random.Random(3)
    candidates = [
        sp.expand(omega * z - 1),
        sp.expand(omega * z - q),
        sp.expand(omega**2 * z**2 + omega * z * q + 1),
        sp.expand(omega - z**2),  # a polynomial branch omega = z**2
        sp.expand(omega * z / t + omega**2 * z**2 - 3),  # Laurent modulus coefficient
        sp.Integer(4),
    ]
    for _ in range(40):
        candidates.append(
            sp.expand(
                sp.Add(
                    *[
                        rng.choice([1, -2, 3])
                        * omega ** rng.randint(0, 3)
                        * z ** rng.randint(0, 3)
                        * rng.choice([1, 1, q, t])
                        for _ in range(rng.randint(1, 5))
                    ]
                )
            )
        )
    for candidate in candidates:
        if candidate != 0:  # Check that the optimized path handled the input.
            assert _top_diagonal_has_moduli(candidate, omega, z) is not None, candidate
        assert _admits_decaying_branch(candidate, omega, z) == _admits_reference(candidate, omega, z)


def test_quadratic_coefficients_match_poly_all_coeffs():
    p = sp.Symbol("p")
    for equation in [
        sp.expand(3 * p**2 * x - p * (y + 2) + x * y / 2),
        sp.expand(p * x + y),
        sp.expand(x * y + 1),
        sp.expand(p**2 / t + p),  # Laurent: the Poly route
    ]:
        reference = sp.Poly(equation, p).all_coeffs()
        reference = [sp.Integer(0)] * (3 - len(reference)) + reference
        assert [sp.srepr(c) for c in _quadratic_coefficients(equation, p)] == [sp.srepr(c) for c in reference]
    assert _quadratic_coefficients(sp.expand(p**3 + x), p) is None


def test_primitive_polynomial_expr_matches_ex_domain_route():
    for expr in [
        sp.expand(6 * x**2 * y / 5 - 4 * x / 15 + 2),
        sp.expand(-((x + y) ** 3) / 7),
        sp.expand(x / t + y / t**2),  # Laurent: together's numerator
        -7 / t**3,  # a constant numerator: SymPy's primitive has no generators there
        sp.Rational(3, 4) / (x * t),
    ]:
        numerator = sp.fraction(sp.together(expr))[0]
        try:
            poly = sp.Poly(numerator, x, domain="EX")
            _, cleared = poly.clear_denoms()
            reference = sp.expand(sp.primitive(cleared.as_expr())[1])
        except Exception:
            reference = sp.expand(numerator)
        assert sp.srepr(R._primitive_polynomial_expr(expr, x)) == sp.srepr(reference)


def test_collect_powers_is_sympy_collect():
    omega = sp.Symbol("omega")
    rng = random.Random(11)
    polynomials = [
        sp.expand((omega * x + y) ** 3 * (z - omega) / 3 + omega / t),  # rational and Laurent coefficients
        sp.expand(omega**2 * x + omega**2 * y + 5),  # a group with several terms
        sp.expand(4 * omega**3 * x),  # a single term
        sp.expand(x * y + 2),  # omega-free
        omega,
    ]
    for _ in range(60):
        polynomials.append(
            sp.expand(
                sp.Add(
                    *[
                        sp.Rational(rng.randint(-5, 5), rng.randint(1, 3))
                        * omega ** rng.randint(-2, 4)
                        * x ** rng.randint(0, 3)
                        * t ** rng.randint(-2, 2)
                        for _ in range(rng.randint(1, 8))
                    ]
                )
            )
        )
    before = Counter(FLINT_FALLBACKS)
    for polynomial in polynomials:
        for variable in (omega, x):
            collected = _collect_powers(polynomial, variable)
            assert sp.srepr(collected) == sp.srepr(sp.collect(polynomial, variable))
            assert collected == sp.collect(polynomial, variable)  # (srepr does not see argument order)
    assert fallbacks_since(before) == {}


def test_count_ops_reads_canonical_polynomials_exactly():
    """Pair selection uses the exact operation count as an ordering key."""
    rng = random.Random(4)
    symbols = (a, b, t, x, y)
    expressions = [
        sp.Integer(1),
        sp.Integer(-1),
        sp.Rational(-3, 2),
        x,
        -x,
        x**-1,
        -(x**-2),
        sp.Rational(-1, 3) * x**2 / t,
        -x - y,  # all terms negative: NEG
        -x + y,
        3 * x * y**2 / (5 * t**3) - 7,
        sp.Mul(x, x, evaluate=False),  # not canonical: counted by sp.count_ops
        (x + 1) / (y - 2),
    ]
    for _ in range(400):
        terms = []
        for _ in range(rng.randint(1, 5)):
            monomial = sp.Integer(1)
            for symbol in rng.sample(symbols, rng.randint(0, 3)):
                monomial *= symbol ** rng.choice([1, 1, 2, 3, -1, -2])
            terms.append(sp.Rational(rng.choice([1, -1, 2, -2, 3, -7]), rng.choice([1, 1, 2, 3])) * monomial)
        expressions.append(sp.Add(*terms))
    for expr in expressions:
        assert R._count_ops(expr) == sp.count_ops(expr)


def test_noncommutative_input_preserves_order_on_the_sympy_routes():
    """Preserve SymPy's treatment of noncommutative generators.

    Treating A*B as a commutative monomial reordered factors in collect,
    miscounted operations in z/A and changed branch and candidate selection.
    """
    A, B, C = sp.symbols("A B C", commutative=False)
    omega = sp.Symbol("omega")
    with pytest.raises(AttributeError, match="noncommutative"):  # sp.collect rejects this input
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            find_spectral_curve_polynomial_data([3 * A * B + B**2 * z - 1], B, eliminate_variables=[])
    assert _admits_decaying_branch(sp.expand(omega * z**2 + omega + A), omega, z) is True
    rows = [2 * omega**2 * t + A * B * A * B, -3 * omega * A**2]
    for row in rows:
        direct = find_spectral_curve_polynomial_data([row], omega, eliminate_variables=[])
        assert direct.polynomial == row
    # For generic A, the second equation forces omega = 0. This leaves
    # A*B*A*B in the first equation, which need not vanish.
    with pytest.raises(ValueError, match="no common spectral factor"):
        find_spectral_curve_polynomial_data(rows, omega, eliminate_variables=[])
    with pytest.raises(ValueError, match="non-commutative generators"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            find_spectral_curve_polynomial_data([C**2 - omega * z + 1, C * omega - 2], omega, eliminate_variables=[C])
    for expr in [z * A**-1, z * A**-2, 3 * A * B / z + A]:
        assert R._count_ops(expr) == sp.count_ops(expr)
    assert R._expanded_degree(A * B * x**2 + x, x) is None
    with pytest.raises(sp.PolynomialError):  # (as sp.degree raises)
        R._degree_in(A * B * x**2 + x, x)


def test_integer_fraction_field_is_construct_domain():
    """Compare the domain and canonical elements with SymPy's construct_domain."""
    from sympy.polys.constructor import construct_domain

    rng = random.Random(8)
    value_sets = [
        [x * y / 3 - 2, sp.Integer(0), sp.Rational(5, 7) * t, x],  # polynomials
        [x / t + y, 3 * a / (2 * t**2), sp.Integer(1)],  # Laurent
        [(a + 1) / (a - 2), 6 * x / (3 * a**2 - 3 * a), sp.Mul(sp.Rational(1, 72), x + y, evaluate=False) / a],
    ]
    for _ in range(20):
        value_sets.append([_random_value(rng) for _ in range(4)])
    before = Counter(FLINT_FALLBACKS)
    for values in value_sets:
        expected_domain, expected = construct_domain(values, field=True, extension=True)
        got = _integer_fraction_field(values)
        assert got is not None, values  # All these inputs admit the direct field construction.
        domain, elements = got
        assert domain == expected_domain and str(domain) == str(expected_domain)
        assert all(e.numer == f.numer and e.denom == f.denom for e, f in zip(elements, expected, strict=True))
    assert fallbacks_since(before) == {}
    assert _integer_fraction_field([sp.sqrt(2) * x]) is None


def test_linear_split_is_coeff_and_zero_substitution():
    u, v, w = sp.symbols("u v w")
    aux = (u, v, w)
    aux_index = {var: position for position, var in enumerate(aux)}
    rng = random.Random(9)
    equations = [sp.expand(3 * u * x / t - v + 2 * w * x * y + x**2 - sp.Rational(1, 2)), sp.expand(-u), u * x + 1]
    for _ in range(50):
        equations.append(
            sp.expand(
                sp.Add(
                    *[
                        sp.Rational(rng.choice([1, -1, 3, -5]), rng.choice([1, 2, 3]))
                        * rng.choice([1, x, y, x**2 / t, x * y])
                        * rng.choice((u, v, w, 1, 1))
                        for _ in range(rng.randint(1, 6))
                    ]
                )
            )
        )
    for equation in equations:
        coefficients, residual = _linear_split(equation, aux_index)
        assert [sp.srepr(c) for c in coefficients] == [sp.srepr(sp.expand(equation.coeff(var))) for var in aux]
        assert sp.srepr(residual) == sp.srepr(sp.expand(equation.xreplace({var: 0 for var in aux})))
    assert _linear_split(sp.expand(u * v + x), aux_index) is None  # two auxiliaries in a term
    assert _linear_split(sp.expand(u**2 + x), aux_index) is None


class _FailingKernels:
    """An ``fmpz_mpoly`` whose resultant and factorization report FLINT's failure flag."""

    def __init__(self, poly):
        self._poly = poly

    def __getattr__(self, name):
        return getattr(self._poly, name)

    def resultant(self, other, var):
        raise RuntimeError("failed to compute resultant with respect to x0")

    def factor(self):
        raise RuntimeError("factorisation failed")


def test_flint_kernel_failures_fall_back_loudly_to_the_previous_routes(monkeypatch):
    """A FLINT failure should emit a warning and preserve the resultant or factorization."""
    from loop_equations.solver._flint_backend import flint_resultant
    from loop_equations.solver.poly_bridge import PolynomialSpace

    f = sp.expand((x * y - 2) * (x**2 + t * y) / 3 + x)
    g = sp.expand(x**3 * t - y * x + 5)
    expected_resultant = R._fast_resultant(f, g, x)
    product = sp.expand((x * y - 2) * (x**2 + t * y + 1) * (y - t))
    expected_factors = tuple(sp.expand(factor) for factor, _ in sp.factor_list(product)[1])

    convert = PolynomialSpace.to_fmpz_mpoly

    def failing(self, expr):
        converted = convert(self, expr)
        return None if converted is None else (converted[0], _FailingKernels(converted[1]))

    via_flint = flint_resultant(f, g, (x, *R.canonical_variable_sort({t, y})))
    monkeypatch.setattr(PolynomialSpace, "to_fmpz_mpoly", failing)
    with pytest.warns(RuntimeWarning, match="FLINT resultant raised"):
        resultant = R._fast_resultant(f, g, x)
    assert sp.srepr(resultant) == sp.srepr(expected_resultant)
    assert sp.srepr(resultant) == sp.srepr(via_flint)
    R._nonconstant_factor_list_cached.cache_clear()
    try:
        with pytest.warns(RuntimeWarning, match="FLINT's factorization failed"):
            assert tuple(R._nonconstant_factor_list(product)) == expected_factors
    finally:
        R._nonconstant_factor_list_cached.cache_clear()


def test_probe_resultant_failure_keeps_the_pair_order(monkeypatch):
    omega, omega_1, q_0 = sp.symbols("omega omega__1 q__0")
    equations = [
        sp.expand(omega_1**2 * q_0 + omega * omega_1 - z),
        sp.expand(omega_1 * omega**2 - q_0 * z + 1),
        sp.expand(omega_1**3 - omega * q_0 + 2),
        sp.expand(omega_1 * z - omega**2 + q_0),
    ]
    expected = _eager_pair_order(equations, omega_1, omega)
    probe = R._PairProbes._probe

    def failing_probe(self, index):
        probed = probe(self, index)
        return None if probed is None else (probed[0], _FailingKernels(probed[1]), probed[2])

    monkeypatch.setattr(R._PairProbes, "_probe", failing_probe)
    with pytest.warns(RuntimeWarning, match="FLINT's resultant failed"):
        assert list(R._resultant_pair_order(equations, omega_1, omega)) == expected


def _srepr_digest(expr):
    return hashlib.sha256(sp.srepr(expr).encode()).hexdigest()[:16]


_O, _O1, _O2, _O11, _O12, _T2, _T3 = sp.symbols("omega omega__1 omega__2 omega__1_1 omega__1_2 t2 t3")

# Reference curve digests for two systems that require SymPy during final elimination.
_FALLBACK_SYSTEMS = {
    # The radical coefficient lies outside QQ.
    "algebraic": (
        [_O1**2 - sp.sqrt(47) * _O * z + 1 - _O, _O1 * _O * z - z + 2 * _O],
        [_O1],
        "d1d1e78344cd10c5",
    ),
    # Some parametrized rows with Laurent coefficients require SymPy's together.
    "laurent": (
        [
            -_O12 * z**2 / 3 + _T3,
            4 * _O * _O1 * _T2 + 3 * _O * _O11 / 2 - 3 * _O * _O2 / _T3 - _O,
            -_O * _O11 / 3 - 3 * _O * _O12 * z + _O1 * _T2 * z - _O2 / _T2 - _T2,
            -3 * _O * _O1 - 2 * _O * _O11 * z + 4 * _O * _O2 * _T2 / _T3**2 + 2 * _O * z + _O12 * z,
            -3 * _O * _O1 + 2 * _O * _O12 * _T2 / 3 - _O * z / _T3**2 - 6 * _O11 + _O2,
            3 * _O**2 * z / _T2 + _O * z - _O1**2 + 2 * _O1,
        ],
        [_O1, _O2, _O11, _O12],
        "52118cd4ca490e80",
    ),
}


@pytest.mark.parametrize("system", sorted(_FALLBACK_SYSTEMS))
def test_fallback_announcements_never_change_the_route(system):
    """Warnings treated as errors must preserve the curve and elimination diagnostics.

    Callers skip pairs or rows on exceptions. Raising a fallback warning
    inside those handlers could therefore change the equations used.
    """
    equations, aux, main_digest = _FALLBACK_SYSTEMS[system]
    with pytest.warns(RuntimeWarning, match="FLINT path declined"):
        default = find_spectral_curve_polynomial_data(equations, _O, eliminate_variables=aux, simplify_result=False)
    before = Counter(FLINT_FALLBACKS)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        strict = find_spectral_curve_polynomial_data(equations, _O, eliminate_variables=aux, simplify_result=False)
    assert fallbacks_since(before)  # Strict filters must still record fallbacks.
    assert sp.srepr(strict.polynomial) == sp.srepr(default.polynomial)
    assert strict.diagnostics == default.diagnostics
    assert _srepr_digest(default.polynomial) == main_digest


def test_primitive_integer_part_is_sympy_primitive():
    """``_primitive_integer_part`` == ``sp.expand(sp.primitive(expand(e))[1])`` (pencil and pairwise stages)."""
    for expr in [
        -2 * x - 4,
        (2 * x + 4) * (3 * y - 6) - 6 * (x + 1) ** 2,  # an unexpanded tree, evaluated in FLINT
        sp.Rational(2, 3) * x**2 - sp.Rational(4, 9) * y,
        -(sp.Rational(3, 5) * x * y - 6) * (x - y / 2) ** 2,
    ]:
        assert sp.srepr(R._primitive_integer_part(expr)) == sp.srepr(sp.expand(sp.primitive(sp.expand(expr))[1]))
    for expr in [x / t + y, sp.sqrt(47) * x + 2 * y, sp.I * x + 2, 2.0 * x + 4, sp.Integer(6)]:
        assert R._primitive_integer_part(expr) is None  # (the callers then take SymPy's route)
    # An unexpanded zero: the callers skip a zero combination either way.
    assert R._primitive_integer_part((x + y) ** 2 - (x - y) ** 2 - 4 * x * y) == 0


# The registered benchmarks do not exercise pairwise resultant reduction.
_PAIRWISE_SYSTEMS = {
    "rational": (
        lambda o, o1, o2: [o2**2 - o1 - z, o2**2 * o1 - o, o2**3 - o1 * o - 1, o1**2 - o * z - 2],
        "98451683e8e391a8",
    ),
    "laurent": (
        lambda o, o1, o2: [o2**2 - o1 / _T2 - z, o2**2 * o1 - o, o2**3 - o1 * o - 1, o1**2 - o * z - 2],
        "f8af9ec5072f6277",
    ),
    # SymPy computes the primitive part over the algebraic extension.
    "algebraic": (
        lambda o, o1, o2: [o2**2 - o1, o2**2 - sp.sqrt(47) * z, o2**2 * o1 - o, o1**2 - o * z - 2],
        "067cd38ab419a198",
    ),
}


@pytest.mark.parametrize("system", sorted(_PAIRWISE_SYSTEMS))
def test_pairwise_resultant_reduction_matches_main(system):
    build, main_digest = _PAIRWISE_SYSTEMS[system]
    omega, omega_1, omega_2 = sp.symbols("omega omega__1 omega__2")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # expected for the algebraic system
        data = find_spectral_curve_polynomial_data(
            build(omega, omega_1, omega_2), omega, eliminate_variables=[omega_2, omega_1], simplify_result=False
        )
    (stage,) = data.diagnostics["IteratedEliminations"]  # no linear pivot for omega__2
    assert stage["Action"] == "PairwiseResultants"
    assert (stage["PartnerCount"], stage["FailedResultantCount"], stage["NonzeroResultantCount"]) == (2, 0, 2)
    assert _srepr_digest(data.polynomial) == main_digest


_p, _w = sp.symbols("p w")
# No equation is linear in the kernel parameter, so the solver combines quadratic pencils.
_PENCIL_SYSTEMS = {
    "rational": (
        [_p**2 + x * _p + 1, 2 * _p**2 + y * _p - z, 3 * _p**2 - x + y],
        ["7913f7d50239a31c", "45b4b65c15b94868", "ed41ee5fbc8c3133"],
    ),
    # The Laurent coefficient requires SymPy's primitive part.
    "laurent": (
        [_p**2 + x * _p / _T2 + 1, 2 * _p**2 + y * _p - z, 3 * _p**2 - x + y],
        ["18e2a60d2e580414", "37a29068a35b15c3", "3939d2c72e2f83a8"],
    ),
    # One combination is free of p and passes straight through.
    "passing": (
        [_p**2 + x * _p + 1, 2 * _p**2 + 2 * x * _p + 2 + y, 3 * _p**2 + z * _p - x],
        ["a20ecfa7bd60b379", "55f46c47cca086c7", "cd940372cd391e8b"],
    ),
    "with_passthrough_equation": (
        [_p**2 + z * _p + _w, 2 * _p**2 - _p + z - 3 * _w, sp.Rational(1, 2) * _p**2 * z + _w * _p - 1, _w**2 - z],
        ["becfa526f5bf5e00", "2a088a4741aca368", "25e4d09810f6ffe8", "98a171dfdc9aeb4c"],
    ),
}


@pytest.mark.parametrize("system", sorted(_PENCIL_SYSTEMS))
def test_pencil_combination_branch_matches_main(system):
    equations, main_digests = _PENCIL_SYSTEMS[system]
    results, diagnostics = _quadratic_pencil_parameter_elimination([sp.expand(e) for e in equations], _p)
    assert diagnostics["PencilCombinationCount"] == 2
    assert [_srepr_digest(e) for e in results] == main_digests
