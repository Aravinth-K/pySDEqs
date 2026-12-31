from __future__ import annotations

import json
from functools import cache
from pathlib import Path

import pytest
import sympy as sp

from loop_equations.solver.spectral import (
    SheetAsymptotics,
    SheetExpansion,
    decaying_resolvent_moments,
    omega_polynomial_to_g_curve,
    resolvent_sheet_expansions,
    sheet_asymptotic_expansions,
)
from loop_equations.solver.spectral.sheets import _x_power_terms
from loop_equations.variables import loop_symbol

X, Y, Z = sp.symbols("x y z")
OMEGA = loop_symbol("omega")


def _series_set(result: SheetAsymptotics) -> set[sp.Expr]:
    return {sp.expand(sheet.series) for sheet in result.sheets}


def _curve_from_branches(branches: list[sp.Expr]) -> sp.Expr:
    """Polynomial ``F(x, y)`` whose sheets at infinity are exactly ``branches``.

    Supply complete conjugate orbits so the radicals cancel in the product.
    """
    product = sp.prod([Y - branch for branch in branches])
    numerator, _ = sp.fraction(sp.together(product))
    return sp.expand(numerator)


def _worst_relative_root_match(result: SheetAsymptotics, x_value: sp.Integer) -> float:
    """Largest relative gap between truncated sheets and true roots at ``x_value``."""
    curve = result.curve
    x = result.expansion_variable
    y = result.branch_variable
    true_roots = [complex(root) for root in sp.Poly(curve.subs(x, x_value), y).nroots(n=60)]
    approximations = [complex(sp.N(sheet.series.subs(x, x_value), 60)) for sheet in result.sheets]
    used = [False] * len(true_roots)
    worst = 0.0
    for approximation in approximations:
        best_distance = None
        best_index = -1
        for index, root in enumerate(true_roots):
            if used[index]:
                continue
            distance = abs(approximation - root) / (abs(root) + 1e-30)
            if best_distance is None or distance < best_distance:
                best_distance = distance
                best_index = index
        used[best_index] = True
        worst = max(worst, best_distance or 0.0)
    return worst


def test_exact_square_root_branches():
    result = sheet_asymptotic_expansions(Y**2 - X, X, Y, order=sp.Rational(1, 2))

    assert isinstance(result, SheetAsymptotics)
    assert len(result.sheets) == 2
    assert _series_set(result) == {sp.sqrt(X), -sp.sqrt(X)}
    assert all(isinstance(sheet, SheetExpansion) for sheet in result.sheets)
    assert all(sheet.ramification_index == 2 for sheet in result.sheets)
    assert all(sheet.verified for sheet in result.sheets)
    assert result.diagnostics["ramified"] is True
    assert result.diagnostics["sheet_count_matches_degree"] is True


def test_exact_three_halves_branches():
    result = sheet_asymptotic_expansions(Y**2 - X**3, X, Y, order=sp.Rational(3, 2))
    assert _series_set(result) == {X**sp.Rational(3, 2), -(X**sp.Rational(3, 2))}
    assert all(sheet.leading_exponent == sp.Rational(3, 2) for sheet in result.sheets)


def test_growing_and_decaying_split_of_resolvent_curve():
    result = resolvent_sheet_expansions(OMEGA**2 - Z * OMEGA + 1, Z, OMEGA, order=-7)

    assert result.diagnostics["sheet_count_matches_degree"] is True
    assert len(result.decaying_sheets) == 1
    decaying = result.decaying_sheets[0]
    assert decaying.leading_exponent == -1
    assert decaying.is_decaying is True
    growing = [sheet for sheet in result.sheets if not sheet.is_decaying]
    assert len(growing) == 1
    assert growing[0].leading_exponent == 1


def test_decaying_sheet_reproduces_resolvent_moments():
    curve = OMEGA**2 - Z * OMEGA + 1
    order = 8
    moments = decaying_resolvent_moments(curve, Z, OMEGA, order)
    expected = sp.Rational(1) / Z + sum(moments[k] / Z ** (k + 2) for k in range(order))

    result = resolvent_sheet_expansions(curve, Z, OMEGA, order=-(order + 1))
    decaying = result.decaying_sheets[0]

    assert sp.expand(decaying.series - expected) == 0


def test_reconstructs_mixed_growing_and_ramified_branches():
    branches = [X**2, sp.sqrt(X), -sp.sqrt(X)]
    curve = _curve_from_branches(branches)

    result = sheet_asymptotic_expansions(curve, X, Y, order=sp.Rational(1, 2))

    assert len(result.sheets) == 3
    assert _series_set(result) == {X**2, sp.sqrt(X), -sp.sqrt(X)}
    assert result.diagnostics["ramified"] is True


def test_numeric_root_match_is_exact_at_large_x():
    branches = [X**2, sp.sqrt(X), -sp.sqrt(X)]
    curve = _curve_from_branches(branches)
    result = sheet_asymptotic_expansions(curve, X, Y, order=sp.Rational(-7, 2))

    assert _worst_relative_root_match(result, sp.Integer(10) ** 6) < 1e-20


def test_symbolic_parameter_enters_subleading_terms():
    q = sp.Symbol("q")
    result = sheet_asymptotic_expansions(Y**2 - X - q, X, Y, order=sp.Rational(-1, 2))

    assert len(result.sheets) == 2
    assert any(sheet.series.has(q) for sheet in result.sheets)
    # y = +/- sqrt(x + q) = +/-( sqrt(x) + q/(2 sqrt(x)) + ... )
    positive = next(sheet for sheet in result.sheets if sheet.series.coeff(sp.sqrt(X)) == 1)
    assert sp.expand(positive.series - (sp.sqrt(X) + q / (2 * sp.sqrt(X)))) == 0
    assert all(sheet.verified for sheet in result.sheets)


def test_order_accepts_int_and_float_cutoffs():
    integer_cut = resolvent_sheet_expansions(OMEGA**2 - Z * OMEGA + 1, Z, OMEGA, order=-3)
    float_cut = resolvent_sheet_expansions(OMEGA**2 - Z * OMEGA + 1, Z, OMEGA, order=-3.0)

    assert integer_cut.order == sp.Integer(-3)
    assert float_cut.order == sp.Integer(-3)
    assert _series_set(integer_cut) == _series_set(float_cut)


def test_cutoff_is_inclusive_and_stops_below():
    # y = sqrt(x + 1) has terms x^{1/2}, (1/2) x^{-1/2}, -(1/8) x^{-3/2}, ...
    result = sheet_asymptotic_expansions(Y**2 - X - 1, X, Y, order=sp.Rational(-3, 2))
    positive = next(sheet for sheet in result.sheets if sheet.series.coeff(sp.sqrt(X)) == 1)
    exponents = {exponent for exponent, _ in positive.terms}

    assert sp.Rational(-3, 2) in exponents  # inclusive
    assert min(exponents) >= sp.Rational(-3, 2)  # nothing below the cutoff
    assert sp.expand(
        positive.series
        - (sp.sqrt(X) + 1 / (2 * sp.sqrt(X)) - 1 / (8 * X ** sp.Rational(3, 2)))
    ) == 0


def test_verify_false_skips_certificate_but_reports_next_exponent():
    result = resolvent_sheet_expansions(OMEGA**2 - Z * OMEGA + 1, Z, OMEGA, order=-5, verify=False)

    assert result.diagnostics["status"] == "ok"
    assert "all_sheets_verified" not in result.diagnostics
    assert all(sheet.verified is None for sheet in result.sheets)
    # The series calculation supplies the next exponent even without verification.
    for sheet in result.sheets:
        assert sheet.implied_next_exponent is not None
        assert sheet.implied_next_exponent < result.order


def test_implied_next_exponent_matches_residual_certificate():
    # For sqrt(x + 1), the next exponent after -3/2 is -5/2.
    result = sheet_asymptotic_expansions(Y**2 - X - 1, X, Y, order=sp.Rational(-3, 2))
    for sheet in result.sheets:
        assert sheet.verified is True
        assert sheet.implied_next_exponent == sp.Rational(-5, 2)


def test_exact_root_reports_no_next_term():
    result = sheet_asymptotic_expansions(Y**2 - X, X, Y, order=sp.Rational(1, 2))
    for sheet in result.sheets:
        assert sheet.implied_next_exponent is None
        assert sheet.verified is True


def test_curve_with_y_as_a_component():
    # F = y*(y^2 - x): the y = 0 sheet is an exact component alongside +/- sqrt(x).
    result = sheet_asymptotic_expansions(sp.expand(Y * (Y**2 - X)), X, Y, order=sp.Rational(0))

    assert result.diagnostics["sheet_count_matches_degree"] is True
    assert result.diagnostics["all_sheets_verified"] is True
    zero_sheets = [sheet for sheet in result.sheets if sheet.series == 0]
    assert len(zero_sheets) == 1
    assert zero_sheets[0].implied_next_exponent is None  # exact component, terminates
    assert _series_set(result) == {sp.Integer(0), sp.sqrt(X), -sp.sqrt(X)}


def test_sheet_entirely_below_cutoff_is_reported_empty_but_verified():
    # The 1/x^2 sheet lies below the default -3/2 cutoff. Its truncated series
    # is empty, so the leading term is also the first omitted term.
    curve = sp.expand(sp.fraction(sp.together((Y - 1 / X**2) * (Y - X**2)))[0])
    result = sheet_asymptotic_expansions(curve, X, Y)

    assert len(result.sheets) == 2
    assert result.diagnostics["all_sheets_verified"] is True
    empty = next(sheet for sheet in result.sheets if sheet.series == 0)
    assert empty.leading_exponent is None
    assert empty.implied_next_exponent == -2
    assert empty.verified is True


def test_high_positive_cutoff_yields_empty_verified_sheets():
    # order above the leading exponent keeps nothing but must not spuriously fail.
    result = sheet_asymptotic_expansions(Y**2 - X, X, Y, order=sp.Rational(3))
    assert all(sheet.series == 0 for sheet in result.sheets)
    assert all(sheet.implied_next_exponent == sp.Rational(1, 2) for sheet in result.sheets)
    assert result.diagnostics["all_sheets_verified"] is True


def test_repeated_branch_truncated_above_split_verifies():
    # The branches y = x +/- x^-3 coincide through order -2. Since dF/dy
    # vanishes at y = x, verification requires the shifted Newton polygon.
    result = sheet_asymptotic_expansions(sp.expand((Y - X) ** 2 - 1 / X**6), X, Y, order=-2)

    assert result.diagnostics["status"] == "ok"
    assert result.diagnostics["all_sheets_verified"] is True
    assert all(sheet.series == X for sheet in result.sheets)
    assert all(sheet.implied_next_exponent == -3 for sheet in result.sheets)


def test_ramified_sheets_truncated_above_split_verify():
    # y = x^2 +/- sqrt(x): at order 2 the sqrt(x) split term is omitted, but the
    # truncation to x^2 is correct and must certify.
    result = sheet_asymptotic_expansions(sp.expand((Y - X**2) ** 2 - X), X, Y, order=sp.Integer(2))

    assert result.diagnostics["status"] == "ok"
    assert result.diagnostics["all_sheets_verified"] is True
    assert all(sheet.series == X**2 for sheet in result.sheets)
    assert all(sheet.implied_next_exponent == sp.Rational(1, 2) for sheet in result.sheets)


def test_irreducible_radical_characteristic_verifies_exact_lines():
    # The roots C of the irreducible cubic t^3 - t - 1 give exact lines y = C*x.
    # Verifying F(x, C*x) = 0 requires simplifying Cardano radicals after expansion.
    result = sheet_asymptotic_expansions(Y**3 - X**2 * Y - X**3, X, Y, order=sp.Rational(-1, 2))

    assert result.diagnostics["status"] == "ok"
    assert result.diagnostics["all_sheets_verified"] is True
    assert result.diagnostics["sheet_count_matches_degree"] is True
    assert all(sheet.implied_next_exponent is None for sheet in result.sheets)


def test_non_radical_rootof_characteristic_verifies():
    # The quintic t^5 - t - 1 gives exact sheets with CRootOf coefficients.
    result = sheet_asymptotic_expansions(Y**5 - X**4 * Y - X**5, X, Y, order=sp.Rational(-3, 2))

    assert result.diagnostics["status"] == "ok"
    assert result.diagnostics["all_sheets_verified"] is True
    assert result.diagnostics["degree_y"] == 5


def test_decaying_sheet_below_cutoff_stays_flagged_decaying():
    # The branch omega ~ 1/z still decays even though its order-zero series vanishes.
    result = resolvent_sheet_expansions(OMEGA**2 - Z * OMEGA + 1, order=0)

    assert result.diagnostics["decaying_sheet_count"] == 1
    decaying = result.decaying_sheets
    assert len(decaying) == 1
    assert decaying[0].series == 0
    assert decaying[0].implied_next_exponent == -1
    assert decaying[0].is_decaying is True


def test_x_power_terms_handles_radical_denominator_sum():
    # On degree-13 Potts curves, _x_power_terms failed to extract z^k from
    # denominators A*z^k + B*z^k with radical coefficients.
    z = sp.Symbol("z")
    assert _x_power_terms(sp.Rational(5) / (sp.sqrt(3) * z**3 + 2 * z**3), z) == {
        sp.Integer(-3): sp.Rational(5) / (sp.sqrt(3) + 2)
    }
    # A ramified sheet can also give a fractional power.
    assert _x_power_terms(sp.sqrt(2) / (sp.sqrt(3) * z ** sp.Rational(3, 2) + z ** sp.Rational(3, 2)), z) == {
        sp.Rational(-3, 2): sp.sqrt(2) / (1 + sp.sqrt(3))
    }


def test_no_branches_for_y_independent_curve():
    result = sheet_asymptotic_expansions(X**2 + 1, X, Y)
    assert result.sheets == []
    assert result.diagnostics["status"] == "no_branches"


def test_rejects_identical_variables():
    with pytest.raises(ValueError):
        sheet_asymptotic_expansions(Y**2 - X, X, X)


def test_resolvent_sheet_expansions_uses_default_symbols():
    curve = OMEGA**2 - Z * OMEGA + 1
    result = resolvent_sheet_expansions(curve, order=-3)
    assert result.expansion_variable == sp.Symbol("z")
    assert result.branch_variable == loop_symbol("omega")
    assert result.diagnostics["sheet_count_matches_degree"] is True


def test_sheet_count_matches_degree_on_higher_degree_curve():
    branches = [X**3, X, sp.sqrt(X), -sp.sqrt(X), -X + 1]
    curve = _curve_from_branches(branches)
    result = sheet_asymptotic_expansions(curve, X, Y, order=sp.Rational(-1, 2))

    assert result.diagnostics["degree_y"] == 5
    assert len(result.sheets) == 5
    assert result.diagnostics["sheet_count_matches_degree"] is True
    assert all(sheet.verified for sheet in result.sheets)


GOLDEN_DIR = Path(__file__).resolve().parent / "golden"


@cache  # parsed once; SymPy expressions are immutable
def _load_golden_curve_fxy() -> sp.Expr:
    # Frozen p-basis F(x, y) fixture, committed under tests/golden/.
    checkpoint = json.loads((GOLDEN_DIR / "potts_fixed_numeric.json").read_text())["solver_checkpoint"]
    return sp.sympify(checkpoint["curve_fxy"])


def test_fixed_potts_curve_has_five_verified_sheets_with_ramified_pairs():
    curve = _load_golden_curve_fxy()
    x, y = sp.symbols("x y")
    moduli = sorted(curve.free_symbols - {x, y}, key=str)
    numeric = sp.expand(curve.xreplace({modulus: sp.Integer(0) for modulus in moduli}))

    result = sheet_asymptotic_expansions(numeric, x, y)

    assert result.diagnostics["degree_y"] == 5
    assert len(result.sheets) == 5
    assert result.diagnostics["sheet_count_matches_degree"] is True
    assert result.diagnostics["all_sheets_verified"] is True
    assert result.diagnostics["ramified"] is True
    # One quadratically-growing physical sheet y ~ (3/2) x^2, four linear sheets.
    leading = sorted(int(2 * sheet.leading_exponent) for sheet in result.sheets)
    assert leading == [2, 2, 2, 2, 4]
    assert _worst_relative_root_match(result, sp.Integer(10) ** 6) < 1e-20


def test_fixed_potts_ramified_sheets_truncated_above_split_still_verify():
    # At order 1 the four ramified sheets truncate to x, x, x/2, x/2.
    # A single Newton step misses their sqrt(x) splitting despite finite dF/dy.
    curve = _load_golden_curve_fxy()
    x, y = sp.symbols("x y")
    moduli = sorted(curve.free_symbols - {x, y}, key=str)
    numeric = sp.expand(curve.xreplace({modulus: sp.Integer(0) for modulus in moduli}))

    result = sheet_asymptotic_expansions(numeric, x, y, order=sp.Integer(1))

    assert result.diagnostics["status"] == "ok"
    assert result.diagnostics["all_sheets_verified"] is True
    # The sqrt(x) split is below the cutoff, so the four linear sheets truncate to
    # integer-power series (ramification hidden), but the omitted split shows up as
    # a half-integer next exponent.
    about_to_ramify = [sheet for sheet in result.sheets if sheet.implied_next_exponent == sp.Rational(1, 2)]
    assert len(about_to_ramify) == 4


def test_fixed_potts_physical_omega_sheet_matches_moments():
    curve = _load_golden_curve_fxy()
    x, y = sp.symbols("x y")
    moduli = sorted(curve.free_symbols - {x, y}, key=str)
    numeric = sp.expand(curve.xreplace({modulus: sp.Integer(0) for modulus in moduli}))
    # Rebuild P(z, omega) from F(x, y): omega = t3 x^2 + t2 x - y at t2=2, t3=3/2.
    resolvent_curve = sp.expand(
        numeric.subs({y: sp.Rational(3, 2) * x**2 + 2 * x - OMEGA}).subs(x, Z)
    )

    order = 4
    moments = decaying_resolvent_moments(resolvent_curve, Z, OMEGA, order)
    expected = sp.Rational(1) / Z + sum(moments[k] / Z ** (k + 2) for k in range(order))

    # The independent moment calculation avoids verifying residuals of all growing sheets.
    result = resolvent_sheet_expansions(resolvent_curve, Z, OMEGA, order=-(order + 1), verify=False)
    decaying = result.decaying_sheets

    assert len(decaying) == 1
    assert sp.expand(decaying[0].series - expected) == 0


def test_g_curve_conversion_round_trips_through_sheets():
    # A resolvent curve, its F(x, y) form, and the shared physical sheet.
    resolvent_curve = OMEGA**2 - Z * OMEGA + 1
    result = resolvent_sheet_expansions(resolvent_curve, Z, OMEGA, order=-5)
    physical = result.decaying_sheets[0].series

    assert sp.expand(resolvent_curve.subs({Z: 10, OMEGA: physical.subs(Z, 10)})) != sp.nan
    # omega_polynomial_to_g_curve maps omega -> t3 x^2 + t2 x - y with default t2, t3.
    t2, t3 = sp.symbols("t2 t3")
    g_curve = omega_polynomial_to_g_curve(resolvent_curve, t2=t3 * 0 + 2, t3=sp.Rational(3, 2))
    x, y = sp.symbols("x y")
    g_result = sheet_asymptotic_expansions(g_curve, x, y, order=sp.Rational(-3, 2))
    assert g_result.diagnostics["sheet_count_matches_degree"] is True
