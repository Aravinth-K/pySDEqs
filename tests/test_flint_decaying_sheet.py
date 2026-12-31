from __future__ import annotations

from collections import Counter

import pytest
import sympy as sp

from loop_equations.solver._flint_backend import FLINT_FALLBACKS, fallbacks_since
from loop_equations.solver.spectral import decaying_resolvent_moments, resolvent_sheet_expansions
from loop_equations.solver.spectral.curve import _order_by_order_moments
from loop_equations.variables import loop_symbol

Z = sp.Symbol("z")
OMEGA = loop_symbol("omega")
SEMICIRCLE = OMEGA**2 - Z * OMEGA + 1  # decaying branch = Catalan generating series
CATALAN_MOMENTS = [sp.Integer(c) for c in (0, 1, 0, 2, 0, 5, 0, 14)]


def _sheets_moments(curve, order):
    """Extract m_k from the coefficient of z^(-k-1) in the independent sheet expansion."""
    result = resolvent_sheet_expansions(curve, Z, OMEGA, order=-(order + 2), verify=False)
    series = result.decaying_sheets[0].series
    return [sp.expand(series.coeff(Z, -(k + 2))) for k in range(order)]


def _moments_without_fallback(curve, order):
    """Check the fallback counter because warning filters can redirect warnings to the log."""
    before = Counter(FLINT_FALLBACKS)
    moments = decaying_resolvent_moments(curve, Z, OMEGA, order)
    assert fallbacks_since(before) == {}
    return moments


def test_series_path_matches_catalan_moments_past_the_flint_cap():
    # The previous fmpq_series implementation truncated at flint.ctx.cap = 10.
    moments = _moments_without_fallback(SEMICIRCLE, 24)
    assert moments[:8] == CATALAN_MOMENTS
    assert moments[21] == sp.Integer(58786)  # m_22 = a_23 = Catalan(11)
    assert moments[22] == sp.Integer(0)  # m_23 = a_24 (even) = 0


def test_series_path_agrees_with_sheets_with_and_without_moduli():
    # Keep the moduli symbolic when comparing against the Newton-Puiseux expansion.
    q, r = sp.symbols("q r")
    other = sp.expand((2 * OMEGA**2 - Z * OMEGA + 1) * (OMEGA - Z - 3))
    curves = (
        SEMICIRCLE,
        2 * OMEGA**2 - Z * OMEGA + 1,
        other,
        SEMICIRCLE + q / Z,
        sp.expand(SEMICIRCLE + q * OMEGA / Z**3 + r * OMEGA**2 / Z**2),
    )
    for curve in curves:
        order = 8
        via_moments = _moments_without_fallback(curve, order)
        assert via_moments is not None
        via_sheets = _sheets_moments(curve, order)
        assert all(sp.expand(a - b) == 0 for a, b in zip(via_moments, via_sheets, strict=True))


def test_missing_leading_one_branch_is_none_without_fallback():
    # The line grows at infinity and the quadratic's decaying branch starts with 3/z.
    assert _moments_without_fallback(OMEGA - (2 * Z + 4), 3) is None
    assert _moments_without_fallback(OMEGA**2 - 3 * Z * OMEGA + 9, 6) is None


def test_monomial_pivot_gives_laurent_moments_without_fallback():
    # The monomial pivot H_v(0, 1) = 4*g**2 gives Laurent polynomials in g.
    g, r = sp.symbols("g r")
    curve = sp.expand(4 * g**2 * SEMICIRCLE + g * r * OMEGA / Z**3 - r / Z**2)
    moments = _moments_without_fallback(curve, 6)
    assert moments == _order_by_order_moments(curve, Z, OMEGA, 6)
    assert moments[1] == 1 - r / (4 * g**2)
    assert all(sp.expand(a - b) == 0 for a, b in zip(moments, _sheets_moments(curve, 6), strict=True))


@pytest.mark.parametrize(
    ("curve", "order"),
    [
        # Doubled branch: the pivot H_v(0, 1) vanishes, sp.solve's roots[0] decides.
        (sp.expand(SEMICIRCLE**2), 4),
        # Pivot 1 + q is not a monomial: the moments are rational functions.
        (OMEGA**2 - (1 + sp.Symbol("q")) * Z * OMEGA + 1 + sp.Symbol("q"), 2),
        # Radical coefficients are outside QQ[moduli].
        (SEMICIRCLE + sp.sqrt(2) / Z**2, 4),
    ],
)
def test_out_of_scope_curves_fall_back_loudly_to_the_sympy_solve(curve, order):
    before = Counter(FLINT_FALLBACKS)
    with pytest.warns(RuntimeWarning, match="does not apply"):
        moments = decaying_resolvent_moments(curve, Z, OMEGA, order)
    assert fallbacks_since(before) == {"decaying_resolvent_moments": 1}
    assert moments == _order_by_order_moments(curve, Z, OMEGA, order)
