from __future__ import annotations

import json
from functools import cache
from pathlib import Path

import sympy as sp

from loop_equations.solver.spectral import (
    CriticalLocusAnalysis,
    FormalSeriesAnalysis,
    ParametrizedCurveSeriesConditions,
    QuadraticRadicalBasis,
    RationalParametrizationConditions,
    ResolventCurveAnalysis,
    SingularityLineParametrization,
    affine_normalize_plane_curve,
    analyze_resolvent_curve,
    critical_locus_from_resolvent_curve,
    decaying_resolvent_moments,
    moduli_free_prefix,
    parametrized_curve_first_variation_conditions,
    parametrized_curve_series_conditions,
    polynomial_coefficients_in_symbol,
    rational_parametrization_conditions,
    rational_parametrization_from_singularity,
    solve_formal_series,
    solve_plane_curve_derivative_critical_point,
)
from loop_equations.variables import loop_symbol

Z = sp.Symbol("z")
OMEGA = loop_symbol("omega")

GOLDEN_DIR = Path(__file__).resolve().parent / "golden"


@cache
def _load_fixed_potts_symbolic_curve() -> sp.Expr:
    """F(x, y) for the fixed-boundary 3-Potts curve, from committed golden data."""
    checkpoint = json.loads((GOLDEN_DIR / "potts_fixed_symbolic.json").read_text())["solver_checkpoint"]
    return sp.sympify(checkpoint["curve_fxy"])


def test_decaying_resolvent_moments_are_solver_side_api():
    curve = OMEGA**2 - Z * OMEGA + 1
    assert decaying_resolvent_moments(curve, Z, OMEGA, 6) == [0, 1, 0, 2, 0, 5]


def test_moduli_free_prefix_is_solver_side_api():
    q = sp.Symbol("p__0")
    assert moduli_free_prefix([0, 1, q + Z], {Z, OMEGA}) == [0, 1]


def test_analyze_resolvent_curve_reports_basic_fields():
    q = sp.Symbol("p__0")
    curve = OMEGA**2 - Z * OMEGA + 1 + q * OMEGA

    analysis = analyze_resolvent_curve(curve, Z, OMEGA, keep_symbols={Z, OMEGA}, moment_order=2)

    assert isinstance(analysis, ResolventCurveAnalysis)
    assert analysis.degree_omega == 2
    assert analysis.degree_z == 1
    assert analysis.moduli == ["p__0"]
    assert analysis.has_decaying_branch
    assert analysis.moments == [q, q**2 + 1]
    assert analysis.moduli_free_moments == []


def test_solve_formal_series_solves_coefficients_order_by_order():
    epsilon = sp.Symbol("epsilon")
    a, b, t = sp.symbols("a b t")

    analysis = solve_formal_series(
        [a - t**2, a + b - t],
        epsilon,
        [a, b],
        order=3,
        base_values={a: 1, b: 0},
        substitutions={t: 1 + epsilon},
    )

    assert isinstance(analysis, FormalSeriesAnalysis)
    assert analysis.diagnostics["status"] == "ok"
    assert analysis.series[a] == 1 + 2 * epsilon + epsilon**2
    assert analysis.series[b] == -epsilon - epsilon**2
    assert analysis.residuals == []


def test_rational_parametrization_conditions_clear_denominators():
    s = sp.Symbol("s")
    x, y = sp.symbols("x y")
    a, b = sp.symbols("a b")

    conditions = rational_parametrization_conditions(
        y - x**2,
        x,
        y,
        s,
        1 / s,
        1 / s**2 + a * s + b,
    )

    assert isinstance(conditions, RationalParametrizationConditions)
    assert conditions.diagnostics["status"] == "ok"
    assert conditions.conditions == [a, b]


def test_polynomial_coefficients_in_symbol_preserves_factored_coefficients():
    s = sp.Symbol("s")
    a, b = sp.symbols("a b")

    coefficients = polynomial_coefficients_in_symbol((s - 1) ** 2 * (a + b), s)

    assert coefficients == {2: a + b, 1: -2 * (a + b), 0: a + b}


def test_quadratic_radical_basis_reduces_without_expanding_coefficients():
    r, s = sp.symbols("r s")
    a, b = sp.symbols("a b")
    basis = QuadraticRadicalBasis(r, s, 47, 105)

    assert basis.split((a + b) * r**3 * s**2 + r * s + s**2) == (
        105,
        47 * 105 * (a + b),
        0,
        1,
    )
    assert basis.split(1 / r) == (0, sp.Rational(1, 47), 0, 0)
    assert basis.split(1 / (r + s)) == (0, -sp.Rational(1, 58), sp.Rational(1, 58), 0)


def test_parametrized_curve_series_conditions_collect_by_epsilon_order():
    s, epsilon = sp.symbols("s epsilon")
    x, y = sp.symbols("x y")
    a, b = sp.symbols("a b")

    conditions = parametrized_curve_series_conditions(
        y - x**2,
        x,
        y,
        s,
        s + epsilon * a,
        s**2 + epsilon * b,
        epsilon,
        order=1,
    )

    assert isinstance(conditions, ParametrizedCurveSeriesConditions)
    assert conditions.diagnostics["status"] == "ok"
    assert conditions.conditions_by_order[0] == []
    assert conditions.conditions_by_order[1] == [-2 * a, b]


def test_parametrized_curve_first_variation_conditions_uses_directional_derivative():
    s = sp.Symbol("s")
    x, y = sp.symbols("x y")
    a, b = sp.symbols("a b")

    conditions = parametrized_curve_first_variation_conditions(
        y - x**2,
        x,
        y,
        s,
        s,
        s**2,
        {x: a, y: b},
    )

    assert conditions.diagnostics["status"] == "ok"
    assert conditions.conditions == [-2 * a, b]


def test_critical_locus_reports_maximal_positive_univariate_parameter():
    g = sp.Symbol("g")
    curve = OMEGA**2 - Z * OMEGA + (1 - g) * (2 - g)

    analysis = critical_locus_from_resolvent_curve(curve, Z, OMEGA)

    assert isinstance(analysis, CriticalLocusAnalysis)
    assert analysis.parameters == [g]
    assert sp.factor(analysis.critical_polynomial) == (g - 2) * (g - 1)
    assert analysis.real_parameter_values == [1, 2]
    assert analysis.positive_parameter_values == [1, 2]
    assert analysis.maximal_critical_value == 2


def test_leading_degree_drop_is_not_a_finite_branch_collision():
    g = sp.Symbol("g")
    curve = OMEGA**2 + (1 + (g - 1) * Z**2) * (1 - Z * OMEGA)
    # The Gaussian curve at g=1 has simple branch points at ±2. At 15/16
    # the two repeated zeros of the discriminant satisfy z**2 = 8.
    disc = sp.discriminant(curve, OMEGA)
    for value, expected in [(1, 1), (sp.Rational(15, 16), Z**2 - 8)]:
        specialized = sp.Poly(disc.subs(g, value), Z)
        assert specialized.gcd(specialized.diff()).monic().as_expr() == expected

    result = critical_locus_from_resolvent_curve(curve, Z, OMEGA)
    assert result.real_parameter_values == [sp.Rational(15, 16)]
    assert result.maximal_critical_value == sp.Rational(15, 16)


def test_degree_drop_with_a_finite_multiple_root_survives():
    g = sp.Symbol("g")
    # At g=1 the cubic drops to z**2 and still has a double zero.
    curve = OMEGA**2 - ((g - 1) * (Z**3 + 1) + Z**2)
    result = critical_locus_from_resolvent_curve(curve, Z, OMEGA)
    assert 1 in result.real_parameter_values


def test_identically_zero_discriminant_is_not_an_isolated_collision():
    g = sp.Symbol("g")
    curve = OMEGA**2 - (g - 2) * (Z**2 + g - 1)
    result = critical_locus_from_resolvent_curve(curve, Z, OMEGA)
    assert result.real_parameter_values == [1]


def test_higher_derivatives_must_vanish_at_the_same_point():
    g = sp.Symbol("g")
    curve = OMEGA**2 - (Z**2 * (Z - 1) * (2 * Z - 3) + g - 1)
    # At g=1, D and D' share z=0. D and D'' share z=1.
    disc = sp.discriminant(curve, OMEGA).subs(g, 1)
    assert not sp.gcd_list([disc, disc.diff(Z), disc.diff(Z, 2)], Z).has(Z)
    result = critical_locus_from_resolvent_curve(curve, Z, OMEGA, branch_derivative_order=2)
    assert result.real_parameter_values == []
    assert result.maximal_critical_value is None


def test_close_exact_critical_values_remain_distinct():
    g = sp.Symbol("g")
    upper = 1 + sp.Rational(1, 10**20)
    curve = OMEGA**2 - (Z**2 + (g - 1) * (g - upper))
    result = critical_locus_from_resolvent_curve(curve, Z, OMEGA)
    assert result.real_parameter_values == [1, upper]
    assert result.maximal_critical_value == upper


def test_modulus_shifting_the_collision_point_preserves_the_critical_value():
    g, p = sp.symbols("g p")
    curve = OMEGA**2 - ((Z - p) ** 2 + g - 1)
    result = critical_locus_from_resolvent_curve(curve, Z, OMEGA, target_parameter=g)
    assert result.real_parameter_values == [1]


def test_critical_locus_leaves_free_moduli_symbolic_until_substituted():
    g = sp.Symbol("g")
    p = sp.Symbol("p__0_0")
    curve = OMEGA**2 - Z * OMEGA + 1 - g * p

    symbolic = critical_locus_from_resolvent_curve(curve, Z, OMEGA, target_parameter=g)

    assert symbolic.parameters == [g, p]
    assert sp.factor(symbolic.critical_polynomial) == g * p - 1
    assert symbolic.real_parameter_values == []
    assert symbolic.maximal_critical_value is None

    numeric_modulus = critical_locus_from_resolvent_curve(
        curve,
        Z,
        OMEGA,
        target_parameter=g,
        substitutions={p: 2},
    )
    assert numeric_modulus.real_parameter_values == [sp.Rational(1, 2)]
    assert numeric_modulus.maximal_critical_value == sp.Rational(1, 2)


def test_critical_locus_can_impose_higher_branch_derivative_order():
    a = sp.Symbol("a")
    b = sp.Symbol("b")
    curve = OMEGA**2 - (Z**3 + a * Z + b)

    ordinary = critical_locus_from_resolvent_curve(curve, Z, OMEGA)
    assert len(ordinary.conditions) == 1
    assert sp.factor(ordinary.critical_polynomial) == 4 * a**3 + 27 * b**2

    cusp = critical_locus_from_resolvent_curve(
        curve,
        Z,
        OMEGA,
        target_parameter=a,
        substitutions={b: 0},
        branch_derivative_order=2,
        positive=False,
    )
    assert cusp.diagnostics["branch_derivative_order"] == 2
    assert len(cusp.branch_conditions) == 3
    assert len(cusp.conditions) == 1
    assert sp.factor(cusp.conditions[0]) == a
    assert cusp.real_parameter_values == [0]
    assert cusp.maximal_critical_value == 0


def test_fixed_potts_derivative_critical_parameters_match_scaling_notebook():
    curve = _load_fixed_potts_symbolic_curve()
    x, y = sp.symbols("x y")
    t2, t3 = sp.symbols("t2 t3")
    p0, p01, p012, p0101 = sp.symbols("p__0 p__0_1 p__0_1_2 p__0_1_0_1")
    p0102 = sp.Symbol("p__0_1_0_2")

    critical = solve_plane_curve_derivative_critical_point(
        curve,
        x,
        y,
        parameter_values={t2: 3 + sp.sqrt(47), t3: -sp.sqrt(105) / 2},
        point_derivatives=((0, 4), (1, 3), (2, 2), (4, 0)),
        sequential_derivatives=(
            ((0, 3), p0),
            ((0, 2), p01),
            ((0, 1), p012),
            ((0, 0), p0101),
        ),
    )

    assert critical.diagnostics["status"] == "ok"
    assert critical.selected_point == {
        x: 2 * sp.sqrt(105) / 35 + sp.sqrt(4935) / 105,
        y: 4 * sp.sqrt(105) / 35 + sp.sqrt(4935) / 35,
    }
    assert sp.simplify(critical.rules[p0] - (-83 * sp.sqrt(105) / 1575 + sp.sqrt(4935) / 105)) == 0
    assert sp.simplify(critical.rules[p01] - (sp.Rational(7519, 9800) - 166 * sp.sqrt(47) / 1575)) == 0
    assert (
        sp.simplify(
            critical.rules[p012]
            - (-30981 * sp.sqrt(105) / 343000 + 41351 * sp.sqrt(4935) / 3087000)
        )
        == 0
    )
    # The saved fixed curve includes the universal-family p__0_1_0_2 symbol, so
    # the last fixed-boundary modulus is determined relative to that basis choice.
    expected_p0101 = 5 * p0102 / 3 - sp.Rational(7061041, 9261000) + 102559 * sp.sqrt(47) / 926100
    assert sp.simplify(critical.rules[p0101] - expected_p0101) == 0


def test_fixed_potts_critical_seed_can_be_recovered_as_formal_series_order_zero():
    curve = _load_fixed_potts_symbolic_curve()
    epsilon = sp.Symbol("epsilon")
    x, y = sp.symbols("x y")
    t2, t3 = sp.symbols("t2 t3")
    p0, p01, p012, p0101 = sp.symbols("p__0 p__0_1 p__0_1_2 p__0_1_0_1")
    p0102 = sp.Symbol("p__0_1_0_2")
    derivatives = ((0, 4), (1, 3), (2, 2), (4, 0), (0, 3), (0, 2), (0, 1), (0, 0))
    conditions = [sp.diff(curve, x, dx_order, y, dy_order) for dx_order, dy_order in derivatives]

    analysis = solve_formal_series(
        conditions,
        epsilon,
        [x, y, p0, p01, p012, p0101],
        order=0,
        substitutions={t2: 3 + sp.sqrt(47), t3: -sp.sqrt(105) / 2},
    )

    assert analysis.diagnostics["status"] == "ok"
    assert sp.simplify(analysis.series[x] - (2 * sp.sqrt(105) / 35 + sp.sqrt(4935) / 105)) == 0
    assert sp.simplify(analysis.series[y] - (4 * sp.sqrt(105) / 35 + sp.sqrt(4935) / 35)) == 0
    assert sp.simplify(analysis.series[p0] - (-83 * sp.sqrt(105) / 1575 + sp.sqrt(4935) / 105)) == 0
    assert sp.simplify(analysis.series[p01] - (sp.Rational(7519, 9800) - 166 * sp.sqrt(47) / 1575)) == 0
    assert (
        sp.simplify(
            analysis.series[p012]
            - (-30981 * sp.sqrt(105) / 343000 + 41351 * sp.sqrt(4935) / 3087000)
        )
        == 0
    )
    expected_p0101 = 5 * p0102 / 3 - sp.Rational(7061041, 9261000) + 102559 * sp.sqrt(47) / 926100
    assert sp.simplify(analysis.series[p0101] - expected_p0101) == 0


def test_fixed_potts_critical_curve_has_line_parametrization_from_multiplicity_five_point():
    curve = _load_fixed_potts_symbolic_curve()
    u = sp.Symbol("u")
    x, y = sp.symbols("x y")
    t2, t3 = sp.symbols("t2 t3")
    p0, p01, p012, p0101 = sp.symbols("p__0 p__0_1 p__0_1_2 p__0_1_0_1")
    p0102 = sp.Symbol("p__0_1_0_2")
    xc = 2 * sp.sqrt(105) / 35 + sp.sqrt(4935) / 105
    yc = 4 * sp.sqrt(105) / 35 + sp.sqrt(4935) / 35

    parametrization = rational_parametrization_from_singularity(
        curve,
        x,
        y,
        {x: xc, y: yc},
        u,
        substitutions={
            t2: 3 + sp.sqrt(47),
            t3: -sp.sqrt(105) / 2,
            p0: -83 * sp.sqrt(105) / 1575 + sp.sqrt(4935) / 105,
            p01: sp.Rational(7519, 9800) - 166 * sp.sqrt(47) / 1575,
            p012: -30981 * sp.sqrt(105) / 343000 + 41351 * sp.sqrt(4935) / 3087000,
            p0101: 5 * p0102 / 3 - sp.Rational(7061041, 9261000) + 102559 * sp.sqrt(47) / 926100,
        },
    )

    assert isinstance(parametrization, SingularityLineParametrization)
    assert parametrization.diagnostics["status"] == "ok"
    assert parametrization.multiplicity == 5
    assert parametrization.diagnostics["residual_degree"] == 1
    expected_x = xc - 8 * sp.sqrt(105) * u**5 / (105 * (u - 1) ** 2 * (2 * u - 1) ** 2)
    expected_y = yc + u * (expected_x - xc)
    assert sp.simplify(parametrization.x_parameterization - expected_x) == 0
    assert sp.simplify(parametrization.y_parameterization - expected_y) == 0


def test_fixed_potts_critical_curve_affine_normalization_is_rational_small():
    curve = _load_fixed_potts_symbolic_curve()
    x, y = sp.symbols("x y")
    X, Y = sp.symbols("X Y")
    t2, t3 = sp.symbols("t2 t3")
    p0, p01, p012, p0101 = sp.symbols("p__0 p__0_1 p__0_1_2 p__0_1_0_1")
    p0102 = sp.Symbol("p__0_1_0_2")
    xc = 2 * sp.sqrt(105) / 35 + sp.sqrt(4935) / 105
    yc = 4 * sp.sqrt(105) / 35 + sp.sqrt(4935) / 35
    local_scale = -8 * sp.sqrt(105) / 105

    normalized = affine_normalize_plane_curve(
        curve,
        x,
        y,
        point={x: xc, y: yc},
        x_scale=local_scale,
        normalized_variables=(X, Y),
        substitutions={
            t2: 3 + sp.sqrt(47),
            t3: -sp.sqrt(105) / 2,
            p0: -83 * sp.sqrt(105) / 1575 + sp.sqrt(4935) / 105,
            p01: sp.Rational(7519, 9800) - 166 * sp.sqrt(47) / 1575,
            p012: -30981 * sp.sqrt(105) / 343000 + 41351 * sp.sqrt(4935) / 3087000,
            p0101: -sp.Rational(7061041, 9261000) + 102559 * sp.sqrt(47) / 926100,
            p0102: 0,
        },
    )

    expected = X**6 - 6 * X**5 * Y + 13 * X**4 * Y**2 - 12 * X**3 * Y**3 + 4 * X**2 * Y**4 - Y**5
    assert sp.expand(normalized.curve - expected) == 0
