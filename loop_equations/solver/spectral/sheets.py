"""Asymptotic (Puiseux) expansions of the sheets of a spectral curve at infinity.

A plane spectral curve ``F(x, y) = 0`` of degree ``n`` in ``y`` defines an
``n``-sheeted cover of the ``x``-line. Over the point at infinity each sheet is a
branch ``y_i(x)`` with a Puiseux expansion in descending (possibly fractional)
powers of ``x``:

``y_i(x) = c_0 x^{e_0} + c_1 x^{e_1} + ...`` with ``e_0 > e_1 > ...``.

For a resolvent spectral curve ``P(z, omega) = 0`` the same construction applied
with ``x = z``, ``y = omega`` returns the asymptotics of every resolvent sheet;
the physical sheet is the decaying one, ``omega = 1/z + m_1/z^2 + ...``, and
reproduces :func:`decaying_resolvent_moments` on its own.

The expansion is computed by the Newton--Puiseux algorithm specialised to the
place at infinity: leading exponents come from the upper Newton polygon of the
support, leading coefficients from the associated characteristic polynomial, and
each branch is continued (simple root) or blown up (repeated root) until every
term of order ``>= order`` has been produced. Ramification at infinity (square
roots and higher) is handled by carrying rational exponents throughout, so no
``x = t^e`` uniformising substitution is needed.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from math import comb
from typing import Any

import sympy as sp

from ...variables import loop_symbol
from .curve import _approximate_root

_CHAR_ROOT = sp.Symbol("_puiseux_C")
_DEFAULT_ORDER = sp.Rational(-3, 2)
#: A residual ``sum_j A_j(x) w^j`` as ``{j: {x-exponent: x-free coefficient}}`` --
#: each ``A_j`` split into its rational powers of ``x``, zero coefficients dropped.
_Residual = dict[int, dict[sp.Rational, sp.Expr]]


@dataclass(frozen=True)
class SheetExpansion:
    """Puiseux expansion of one sheet ``y_i(x)`` of a spectral curve at infinity.

    ``implied_next_exponent`` is the exponent of the first omitted term, and is
    ``None`` when the branch terminates as an exact root (no further term).
    ``verified`` is the outcome of the independent Newton-polygon certificate:
    ``True`` / ``False`` when ``verify`` was requested, ``None`` when it was
    skipped.
    """

    index: int
    series: sp.Expr
    terms: list[tuple[sp.Rational, sp.Expr]]
    leading_exponent: sp.Rational | None
    ramification_index: int
    is_decaying: bool
    implied_next_exponent: sp.Rational | None
    verified: bool | None


@dataclass
class SheetAsymptotics:
    """All sheet expansions of a spectral curve at ``x -> oo``."""

    curve: sp.Expr
    expansion_variable: sp.Symbol
    branch_variable: sp.Symbol
    order: sp.Rational
    sheets: list[SheetExpansion]
    diagnostics: dict[str, Any] = field(default_factory=dict)

    @property
    def series(self) -> list[sp.Expr]:
        """The bare truncated series of each sheet, in the returned order."""
        return [sheet.series for sheet in self.sheets]

    @property
    def decaying_sheets(self) -> list[SheetExpansion]:
        """Sheets that vanish at infinity (leading exponent ``< 0``)."""
        return [sheet for sheet in self.sheets if sheet.is_decaying]


def sheet_asymptotic_expansions(
    curve: sp.Expr,
    x: sp.Symbol,
    y: sp.Symbol,
    *,
    order: sp.Rational | int | float = _DEFAULT_ORDER,
    verify: bool = True,
    max_sheets: int | None = None,
) -> SheetAsymptotics:
    """Expand every sheet ``y(x)`` of ``F(x, y) = 0`` as ``x -> oo``.

    Parameters
    ----------
    curve:
        A plane-curve polynomial ``F(x, y)``. Rational expressions are accepted;
        only the numerator matters for the branch structure.
    x:
        The variable sent to infinity (the sheets are expanded in powers of it).
    y:
        The variable solved for (one branch per sheet).
    order:
        Cutoff exponent, inclusive: every term with exponent ``>= order`` is
        kept and the expansion stops once the next term would fall below it. The
        default ``-3/2`` captures the leading growth plus the first few
        subleading corrections of each sheet, including the leading
        ramification (half-integer) term.
    verify:
        When true (default), each sheet gets an independent certificate: the
        first-omitted-term exponent is recomputed from the Newton polygon of
        ``F(x, series + eta)`` and must be strictly below ``order`` and agree with
        the recursion, and the total sheet count is checked against ``deg_y F``.
        The certificate is exact for simple, ramified, and repeated branches, and
        recognises exact algebraic (``RootOf`` / radical) roots. It substitutes
        the whole series into the curve, so it dominates the cost of a deep
        expansion -- pass ``verify=False`` (the recursion alone is fast) to skip
        it and leave ``verified`` unset (``None``).
    max_sheets:
        Optional safety cap on the number of produced branches; a run that would
        exceed it stops early and flags ``truncated_sheet_count`` in
        diagnostics. ``None`` (default) means ``deg_y F``.

    Returns
    -------
    SheetAsymptotics
        The list of :class:`SheetExpansion` objects (one per sheet, counted with
        multiplicity) together with diagnostics.
    """
    if x == y:
        raise ValueError("x and y must be distinct symbols")

    cutoff = _as_rational(order)
    numerator = _curve_numerator(curve)
    y_poly = sp.Poly(numerator, y)
    degree = y_poly.degree()
    if degree <= 0:
        return SheetAsymptotics(
            curve=numerator,
            expansion_variable=x,
            branch_variable=y,
            order=cutoff,
            sheets=[],
            diagnostics={
                "status": "no_branches",
                "degree_y": int(degree) if degree != -sp.oo else 0,
            },
        )

    cap = degree if max_sheets is None else min(int(max_sheets), int(degree) + 1)
    split_curve = _residual_terms(numerator, x, y)
    tails, status = _branch_tails(split_curve, x, cutoff, upper=None, cap=cap)

    sheets: list[SheetExpansion] = []
    for index, (tail, next_exponent) in enumerate(tails):
        sheets.append(_build_sheet(split_curve, x, tail, next_exponent, index, cutoff, verify=verify))

    verified_all = all(sheet.verified for sheet in sheets) if verify else None
    count_matches = len(sheets) == int(degree)
    diagnostics: dict[str, Any] = {
        "status": status if status != "ok" else ("ok" if (not verify or verified_all) else "verification_failed"),
        "degree_y": int(degree),
        "sheet_count": len(sheets),
        "sheet_count_matches_degree": count_matches,
        "ramified": any(sheet.ramification_index > 1 for sheet in sheets),
        "decaying_sheet_count": sum(1 for sheet in sheets if sheet.is_decaying),
        "cutoff_exponent": cutoff,
    }
    if verify:
        diagnostics["all_sheets_verified"] = verified_all
    if not count_matches and status == "ok":
        diagnostics["status"] = "sheet_count_mismatch"

    return SheetAsymptotics(
        curve=numerator,
        expansion_variable=x,
        branch_variable=y,
        order=cutoff,
        sheets=sheets,
        diagnostics=diagnostics,
    )


def resolvent_sheet_expansions(
    curve: sp.Expr,
    z: sp.Symbol | None = None,
    omega: sp.Symbol | None = None,
    *,
    order: sp.Rational | int | float = _DEFAULT_ORDER,
    verify: bool = True,
    max_sheets: int | None = None,
) -> SheetAsymptotics:
    """Sheet asymptotics of a resolvent curve ``P(z, omega) = 0`` at ``z -> oo``.

    A convenience wrapper around :func:`sheet_asymptotic_expansions` bound to the
    repository's resolvent convention (spectral parameter ``z``, resolvent
    ``omega``). The physical resolvent lives on the decaying sheet
    ``omega = 1/z + ...``; raise ``order`` (e.g. ``order=-9``) to read off its
    moments.
    """
    z_symbol = z if z is not None else sp.Symbol("z")
    omega_symbol = omega if omega is not None else loop_symbol("omega")
    return sheet_asymptotic_expansions(
        curve,
        z_symbol,
        omega_symbol,
        order=order,
        verify=verify,
        max_sheets=max_sheets,
    )


# ---------------------------------------------------------------------------
# Newton--Puiseux recursion (at infinity, with rational exponents throughout)
# ---------------------------------------------------------------------------


def _branch_tails(
    residual: _Residual,
    x: sp.Symbol,
    cutoff: sp.Rational,
    *,
    upper: sp.Rational | None,
    cap: int,
) -> tuple[list[tuple[sp.Expr, sp.Rational | None]], str]:
    """Return ``(tail, next_exponent)`` for every branch of ``residual`` in ``w``.

    ``residual = sum_j A_j(x) w^j`` with ``A_j`` sums of ``const * x**rational``.
    Only branches whose leading exponent is strictly below ``upper`` are
    returned (``upper is None`` at the top level returns them all). Each tail is
    the sum of ``c * x**exponent`` leading terms with exponent ``>= cutoff``, and
    ``next_exponent`` is the exponent of the first omitted term (``None`` when
    the branch terminates as an exact root, so there is no further term).
    """
    if not residual:
        return [], "zero_residual"

    lowest_power = min(residual)
    results: list[tuple[sp.Expr, sp.Rational | None]] = []
    status = "ok"

    # An exact ``w = 0`` root (vanishing constant-in-w coefficient) terminates a
    # branch: emit one exact zero tail per unit of multiplicity.
    for _ in range(lowest_power):
        results.append((sp.Integer(0), None))

    # For each power ``j`` of ``w`` only the highest ``x``-exponent term of ``A_j``
    # can dominate as ``x -> oo``: one Newton-polygon point per ``j``.
    leading_terms = {power: _dominant_term(terms) for power, terms in residual.items() if terms}
    points = [(power, exponent) for power, (exponent, _) in leading_terms.items()]
    for start, end in _upper_hull_edges(points):
        exponent = -sp.Rational(end[1] - start[1], end[0] - start[0])
        if upper is not None and exponent >= upper:
            continue
        span = end[0] - start[0]
        if exponent < cutoff:
            # Leading term already below the cutoff: these branches contribute no
            # further terms. Count them so the sheet total still matches deg_y;
            # ``exponent`` is exactly the size of that first omitted term.
            results.extend((sp.Integer(0), exponent) for _ in range(span))
            continue

        characteristic = _characteristic_polynomial(start, end, leading_terms)
        roots = _roots_with_multiplicity(characteristic)
        if roots is None:
            status = "unsolved_characteristic"
            results.extend((sp.Integer(0), exponent) for _ in range(span))
            continue

        for root, multiplicity in roots:
            leading = sp.expand(root * x**exponent)
            reduced = _shifted_residual(residual, {exponent: root})
            sub_tails, sub_status = _branch_tails(reduced, x, cutoff, upper=exponent, cap=cap)
            if sub_status != "ok" and status == "ok":
                status = sub_status
            emitted = 0
            for sub_tail, sub_next in sub_tails:
                results.append((sp.expand(leading + sub_tail), sub_next))
                emitted += 1
            # A well-formed blow-up returns exactly ``multiplicity`` branches. A
            # shortfall is expected when ``leading`` is an exact root whose
            # termination the structural filter missed (algebraic ``RootOf`` /
            # radical roots, where ``F(x, leading)`` is zero only after canonical
            # reduction): those branches terminate here. Only a genuine shortfall
            # -- ``F(x, leading)`` not canonically zero -- is a count mismatch.
            if emitted < multiplicity:
                results.extend((leading, None) for _ in range(multiplicity - emitted))
                if status == "ok" and not _is_zero(_x_series(reduced.get(0, {}), x)):
                    status = "recursion_count_mismatch"
            if len(results) > cap:
                return results[:cap], "truncated_sheet_count"

    return results, status


def _residual_terms(expr: sp.Expr, x: sp.Symbol, w: sp.Symbol) -> _Residual:
    """``expr`` (polynomial in ``w``) as a :data:`_Residual`, split termwise.

    A ``w``-power whose ``x``-split is empty stays as an empty row: it still
    counts towards the exact-zero-root multiplicity, as its coefficient did.
    """
    return {power: _x_power_terms(coefficient, x) for power, coefficient in _coefficients_in(expr, w).items()}


def _shifted_residual(residual: _Residual, shift: dict[sp.Rational, sp.Expr]) -> _Residual:
    """``residual`` at ``w -> w + S(x)``, ``S = sum_p s_p x^p``, on the split form.

    ``A_j(x) (w + S)^j = sum_i C(j, i) A_j(x) S^(j-i) w^i``: every contribution
    lands directly in its ``(w^i, x^p)`` bucket, and each bucket's ``x``-free
    coefficient is expanded on its own -- the same canonical sums the
    whole-curve ``expand(F.subs(w, S + w))`` collects, without ever multiplying
    out the ``x`` and ``w`` powers (which dominated deep expansions). Buckets
    are filtered with the structural ``!= 0`` test, as in the recursion.
    """
    shift_powers: list[dict[sp.Rational, sp.Expr]] = [{sp.Integer(0): sp.Integer(1)}]
    buckets: dict[int, dict[sp.Rational, list[sp.Expr]]] = {}
    for power, terms in residual.items():
        while len(shift_powers) <= power:
            shift_powers.append(_split_product(shift_powers[-1], shift))
        for lower in range(power + 1):
            binomial = comb(power, lower)
            bucket = buckets.setdefault(lower, {})
            for shift_exponent, shift_value in shift_powers[power - lower].items():
                for x_exponent, coefficient in terms.items():
                    bucket.setdefault(x_exponent + shift_exponent, []).append(binomial * shift_value * coefficient)
    shifted: _Residual = {}
    for power in sorted(buckets):
        terms = _expanded_buckets(buckets[power])
        if terms:
            shifted[power] = terms
    return shifted


def _split_product(left: dict[sp.Rational, sp.Expr], right: dict[sp.Rational, sp.Expr]) -> dict[sp.Rational, sp.Expr]:
    """Product of two ``{x-exponent: coefficient}`` series."""
    buckets: dict[sp.Rational, list[sp.Expr]] = {}
    for left_exponent, left_value in left.items():
        for right_exponent, right_value in right.items():
            buckets.setdefault(left_exponent + right_exponent, []).append(left_value * right_value)
    return _expanded_buckets(buckets)


def _expanded_buckets(buckets: dict[sp.Rational, list[sp.Expr]]) -> dict[sp.Rational, sp.Expr]:
    expanded = {exponent: sp.expand(sp.Add(*parts)) for exponent, parts in buckets.items()}
    return {exponent: value for exponent, value in expanded.items() if not _structural_zero(value)}


def _dominant_term(terms: dict[sp.Rational, sp.Expr]) -> tuple[sp.Rational, sp.Expr]:
    exponent = max(terms)
    return exponent, terms[exponent]


def _x_series(terms: dict[sp.Rational, sp.Expr], x: sp.Symbol) -> sp.Expr:
    """``sum_p c_p x^p`` from its split form."""
    return sp.Add(*(coefficient * x**x_exponent for x_exponent, coefficient in terms.items()))


def _coefficients_in(expr: sp.Expr, w: sp.Symbol) -> dict[int, sp.Expr]:
    """Coefficients ``A_j`` of ``expr = sum_j A_j w^j`` keyed by the power ``j``.

    Collected termwise rather than through ``sp.Poly(expr, w)``: the coefficients
    carry rational powers of the expansion variable, which forces ``Poly`` into
    the slow ``EX`` domain. Zero coefficients are dropped by the fast structural
    ``!= 0`` test (the verifier reduces the split coefficients canonically).
    """
    coefficients: dict[int, sp.Expr] = {}
    for term in sp.Add.make_args(sp.expand(expr)):
        coefficient, monomial = term.as_independent(w)
        if monomial == 1:
            power = 0
        else:
            base, exponent = monomial.as_base_exp()
            if base != w or not exponent.is_Integer:
                base, exponent = sp.expand(monomial).as_base_exp()
                if base != w or not exponent.is_Integer:
                    raise ValueError(f"non-polynomial dependence on {w}: {term}")
            power = int(exponent)
        coefficients[power] = coefficients.get(power, sp.Integer(0)) + coefficient
    return {power: coeff for power, coeff in coefficients.items() if not _structural_zero(coeff)}


def _x_power_terms(expr: sp.Expr, x: sp.Symbol) -> dict[sp.Rational, sp.Expr]:
    """Decompose ``expr`` into ``{rational power of x: x-free coefficient}``."""
    expr = sp.expand(expr)
    if expr == 0:
        return {}
    terms: dict[sp.Rational, sp.Expr] = {}
    for term in sp.Add.make_args(expr):
        if term == 0:
            continue
        coefficient, monomial = term.as_independent(x)
        if monomial != 1 and monomial.as_base_exp()[0] != x:
            # ``x`` is present but not a clean power, e.g. it sits in an
            # un-factored denominator sum ``1/(A*x**k + B*x**k)`` with radical
            # coefficients. Pull the common power out and re-split so the
            # coefficient stays x-free.
            coefficient, monomial = sp.factor_terms(term).as_independent(x)
        if monomial == 1:
            power: sp.Rational = sp.Integer(0)
        else:
            base, exponent = monomial.as_base_exp()
            if base != x:
                base, exponent = sp.expand(monomial).as_base_exp()
                if base != x:
                    raise ValueError(f"non-monomial dependence on {x}: {term}")
            power = sp.Rational(exponent)
        terms[power] = terms.get(power, sp.Integer(0)) + coefficient
    return {power: coeff for power, coeff in terms.items() if not _structural_zero(coeff)}


def _upper_hull_edges(
    points: Sequence[tuple[int, sp.Rational]],
) -> list[tuple[tuple[int, sp.Rational], tuple[int, sp.Rational]]]:
    """Edges of the upper convex hull of ``points`` (one point per ``j``), ``j`` ascending."""
    ordered = sorted(points, key=lambda point: point[0])
    if len(ordered) < 2:
        return []
    hull: list[tuple[int, sp.Rational]] = []
    for point in ordered:
        while len(hull) >= 2:
            first, second = hull[-2], hull[-1]
            cross = (second[0] - first[0]) * (point[1] - first[1]) - (second[1] - first[1]) * (point[0] - first[0])
            if cross >= 0:
                hull.pop()
            else:
                break
        hull.append(point)
    return [(hull[index], hull[index + 1]) for index in range(len(hull) - 1)]


def _characteristic_polynomial(
    start: tuple[int, sp.Rational],
    end: tuple[int, sp.Rational],
    leading_terms: dict[int, tuple[sp.Rational, sp.Expr]],
) -> sp.Expr:
    """Characteristic polynomial in the leading coefficient along a hull edge."""
    start_power, start_exponent = start
    end_power, end_exponent = end
    slope = sp.Rational(end_exponent - start_exponent, end_power - start_power)
    characteristic = sp.Integer(0)
    for power in range(start_power, end_power + 1):
        entry = leading_terms.get(power)
        if entry is None:
            continue
        exponent, value = entry
        if exponent == start_exponent + slope * (power - start_power):
            characteristic += value * _CHAR_ROOT ** (power - start_power)
    return sp.expand(characteristic)


def _roots_with_multiplicity(characteristic: sp.Expr) -> list[tuple[sp.Expr, int]] | None:
    """Nonzero roots of the characteristic polynomial with multiplicities."""
    poly = sp.Poly(characteristic, _CHAR_ROOT)
    degree = poly.degree()
    if degree <= 0:
        return []
    root_map = sp.roots(poly)
    if root_map and sum(root_map.values()) == degree:
        return [(sp.expand(root), multiplicity) for root, multiplicity in root_map.items() if root != 0]
    try:
        all_roots = poly.all_roots()
    except Exception:
        return None
    if len(all_roots) != degree:
        return None
    counts = Counter(all_roots)
    return [(sp.expand(root), multiplicity) for root, multiplicity in counts.items() if root != 0]


# ---------------------------------------------------------------------------
# Sheet assembly and verification
# ---------------------------------------------------------------------------


def _build_sheet(
    split_curve: _Residual,
    x: sp.Symbol,
    tail: sp.Expr,
    next_exponent: sp.Rational | None,
    index: int,
    cutoff: sp.Rational,
    *,
    verify: bool,
) -> SheetExpansion:
    series = sp.expand(tail)
    terms = _series_terms(series, x)
    leading_exponent = terms[0][0] if terms else None
    ramification = _ramification_index(terms)
    # A sheet whose whole expansion falls below the cutoff truncates to 0, so its
    # leading exponent is not in ``terms``; the recorded ``next_exponent`` is that
    # true leading exponent and must still drive the decay classification (a
    # decaying resolvent sheet stays decaying even when its 1/z term is dropped).
    if leading_exponent is not None:
        is_decaying = leading_exponent < 0
    else:
        is_decaying = next_exponent is not None and next_exponent < 0

    verified: bool | None = None
    if verify:
        verified = _verify_sheet(split_curve, x, series, cutoff, next_exponent)

    return SheetExpansion(
        index=index,
        series=series,
        terms=terms,
        leading_exponent=leading_exponent,
        ramification_index=ramification,
        is_decaying=bool(is_decaying),
        implied_next_exponent=next_exponent,
        verified=verified,
    )


def _series_terms(series: sp.Expr, x: sp.Symbol) -> list[tuple[sp.Rational, sp.Expr]]:
    terms = _x_power_terms(series, x)
    return [(exponent, sp.expand(terms[exponent])) for exponent in sorted(terms, reverse=True)]


def _ramification_index(terms: Sequence[tuple[sp.Rational, sp.Expr]]) -> int:
    denominator = 1
    for exponent, _ in terms:
        denominator = sp.ilcm(denominator, sp.Rational(exponent).q)
    return int(denominator)


def _verify_sheet(
    split_curve: _Residual,
    x: sp.Symbol,
    series: sp.Expr,
    cutoff: sp.Rational,
    expected_next: sp.Rational | None,
) -> bool:
    """Independently certify the truncation from the shifted-curve Newton polygon.

    Substituting ``y = series + eta`` turns the omitted tail into the branch
    ``eta(x)`` of ``F(x, series + eta) = 0`` nearest the series. Its leading
    exponent -- the smallest branch exponent of the Newton polygon of
    ``F(x, series + eta)`` at infinity -- is the exponent of the first omitted
    term. This is exact for simple, ramified, and repeated branches alike (unlike
    a single ``val(F) - val(dF/dy)`` step, which needs ``dF/dy`` nonzero on the
    series and fails at a multiple branch). The certificate passes when that
    exponent is strictly below ``cutoff`` and agrees with the exponent the
    recursion reported independently (``expected_next``); an exact root has no
    further term.
    """
    if sp.expand(series) == 0:
        # Empty truncation: every term of this branch is below the cutoff (or the
        # branch is identically zero), so there is nothing to certify beyond the
        # recursion's next-term exponent.
        return expected_next is None or bool(expected_next < cutoff)
    next_exponent = _next_term_exponent(split_curve, x, series)
    if next_exponent is None:
        # ``F(x, series)`` is (canonically) zero: an exact root is a valid
        # truncation to every order.
        return True
    if not next_exponent < cutoff:
        return False
    return expected_next is None or next_exponent == expected_next


def _next_term_exponent(split_curve: _Residual, x: sp.Symbol, series: sp.Expr) -> sp.Rational | None:
    """Exponent of the first omitted term of ``series``, or ``None`` for an exact root.

    Independent of the recursion: it is the smallest branch exponent of
    ``F(x, series + eta) = 0`` at ``x -> oo`` (the nearest branch to the series),
    read straight off the Newton polygon. The whole series is substituted in one
    shift of the split curve, and the coefficients are reduced with the canonical
    :func:`_is_zero` so exact algebraic roots are detected.
    """
    shifted = _shifted_residual(split_curve, dict(_series_terms(series, x)))
    nonzero: _Residual = {}
    for power, terms in shifted.items():
        kept = {x_exponent: value for x_exponent, value in terms.items() if not _is_zero(value)}
        if kept:
            nonzero[power] = kept
    if 0 not in nonzero:
        return None  # F(x, series) canonically zero -> exact root
    edges = _upper_hull_edges([(power, max(terms)) for power, terms in nonzero.items()])
    if not edges:
        return None
    return min(-sp.Rational(end[1] - start[1], end[0] - start[0]) for start, end in edges)


def _curve_numerator(curve: sp.Expr) -> sp.Expr:
    numerator, _ = sp.fraction(sp.together(sp.sympify(curve)))
    return sp.expand(numerator)


def _as_rational(order: sp.Rational | int | float) -> sp.Rational:
    value = sp.nsimplify(order) if isinstance(order, float) else sp.sympify(order)
    return sp.Rational(value)


def _structural_zero(expr: sp.Expr) -> bool:
    """Fast structural zero-test (exact for rational / expand-reducible radicals)."""
    return expr == 0


def _has_algebraic_constant(expr: sp.Expr) -> bool:
    """Whether ``expr`` carries an algebraic constant (``RootOf`` or a radical number).

    A pure power of the expansion variable (``x**(1/2)``) is not one; its base is a
    symbol, so it is excluded and the common path stays structural.
    """
    if expr.has(sp.RootOf):
        return True
    return any(
        power.base.is_number and power.exp.is_Rational and not power.exp.is_Integer
        for power in expr.atoms(sp.Pow)
    )


def _is_zero(expr: sp.Expr) -> bool:
    """Zero-test that also sees exact algebraic cancellations.

    Structural (exact) for rational / expand-reducible expressions -- the fast,
    rigorous common path. Only when an algebraic constant is present (a ``RootOf``
    or a radical, from an irreducible characteristic block) does it fall back to a
    bounded high-precision numeric test, which recognises exact cancellations such
    as ``CRootOf(t**5 - t - 1)**5 - CRootOf(...) - 1`` that ``expand`` leaves
    unreduced. The numeric fallback only ever flips a diagnostic (``verified`` /
    ``status``); it never changes a produced series, and the exact
    ``sp.equals``-style test is avoided because it can hang on nested radicals.
    """
    expr = sp.expand(sp.sympify(expr))
    if expr == 0:
        return True
    if not _has_algebraic_constant(expr):
        return False
    return _numeric_is_zero(expr)


def _numeric_is_zero(expr: sp.Expr, *, precision: int = 40, tolerance: float = 1e-24) -> bool:
    """Whether ``expr`` vanishes to high precision at a couple of sample points.

    Used only for expressions carrying algebraic constants, where an exact
    cancellation evaluates to ~``10**-precision`` while a genuine value stays
    ``O(1)``. Two distinct positive samples of every free symbol guard against an
    accidental root of a genuinely non-zero expression.

    ``RootOf`` atoms are replaced by a fixed-precision numeric value FIRST: taking
    ``sp.N`` of ``CRootOf(...)**k - ...`` directly makes ``evalf`` chase unbounded
    working precision to resolve the (near-zero) cancellation, which hangs for
    complex roots. Evaluating the roots once and then doing plain float arithmetic
    avoids that.
    """
    root_values = {root: _approximate_root(root, precision) for root in expr.atoms(sp.RootOf)}
    base = expr.xreplace(root_values)
    free_symbols = sorted(base.free_symbols, key=sp.default_sort_key)
    for offset in (0, 1):
        assignment = {symbol: sp.Integer(2 + 2 * index + 3 * offset) for index, symbol in enumerate(free_symbols)}
        try:
            value = complex(sp.N(base.xreplace(assignment), precision))
        except (TypeError, ValueError):
            return False
        if abs(value) > tolerance:
            return False
    return True


__all__ = [
    "SheetAsymptotics",
    "SheetExpansion",
    "resolvent_sheet_expansions",
    "sheet_asymptotic_expansions",
]
