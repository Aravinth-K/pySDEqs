"""Exact polynomial arithmetic in FLINT for spectral elimination.

The shared :mod:`.poly_bridge` converts SymPy expressions to polynomials
over the rationals. Resultants and factorizations use ``fmpz_mpoly``
after clearing coefficient denominators. The resultant computation
restores the scale of the original inputs.

Unsupported inputs can require a much slower SymPy calculation. Use
:func:`note_sympy_fallback` to record the reason and count each handoff.
"""

from __future__ import annotations

import logging
import warnings
from collections import Counter
from functools import lru_cache
from typing import Any

import flint
import sympy as sp

from .poly_bridge import PolynomialSpace, coefficients_by_power

#: Counts by entry point. Compare snapshots to isolate one run.
FLINT_FALLBACKS: Counter[str] = Counter()

_LOG = logging.getLogger(__name__)


def note_sympy_fallback(entry_point: str, reason: str, route: str = "the much slower SymPy path") -> None:
    """Count a handoff to SymPy and report its cause.

    A fixed message per entry point and reason lets the default warning
    filter suppress repeats. Some callers skip failing rows or resultant
    pairs on any exception. To keep a warnings-as-errors filter from
    changing that choice, log escalated warnings and track every event in
    :data:`FLINT_FALLBACKS`.
    """
    FLINT_FALLBACKS[entry_point] += 1
    message = f"{entry_point}: FLINT path declined ({reason}); falling back to {route}"
    try:
        warnings.warn(message, RuntimeWarning, stacklevel=3)
    except Warning:  # A warnings-as-errors filter escalated the warning.
        _LOG.warning(message)


def fallbacks_since(snapshot: Counter[str]) -> dict[str, int]:
    """SymPy fallbacks counted since ``snapshot`` (a copy of :data:`FLINT_FALLBACKS`), for diagnostics."""
    return {key: count - snapshot[key] for key, count in FLINT_FALLBACKS.items() if count > snapshot[key]}


@lru_cache(maxsize=64)
def _polynomial_space(gens: tuple[sp.Symbol, ...]) -> PolynomialSpace:
    # The generator order determines the leading term in degrevlex order.
    # FLINT makes its coefficient positive, fixing factor signs for selection.
    return PolynomialSpace(gens, "degrevlex")


def _integer_polynomial(expr: sp.Expr, gens: tuple[sp.Symbol, ...]) -> tuple[PolynomialSpace, int, Any] | None:
    """``(space, denominator, fmpz_mpoly)`` with ``fmpz_mpoly == denominator * expr``, or ``None``."""
    try:
        space = _polynomial_space(tuple(gens))
        converted = space.to_fmpz_mpoly(expr)
    except Exception:  # e.g. generators that are not distinct commutative Symbols
        return None
    if converted is None:
        return None
    return space, converted[0], converted[1]


def flint_resultant(f: sp.Expr, g: sp.Expr, gens: tuple[sp.Symbol, ...]) -> sp.Expr | None:
    """Compute the resultant in ``gens[0]`` as an expanded SymPy expression.

    Clear coefficient denominators before calling ``fmpz_mpoly.resultant``
    and undo the scaling using the degrees in the eliminated variable.
    """
    if len(gens) < 2:
        return None
    converted_f = _integer_polynomial(f, gens)
    converted_g = _integer_polynomial(g, gens) if converted_f is not None else None
    if converted_f is None or converted_g is None:
        note_sympy_fallback("flint_resultant", "input is not a polynomial over QQ in the generators")
        return None
    space, f_denominator, f_poly = converted_f
    _, g_denominator, g_poly = converted_g
    m, n = f_poly.degrees()[0], g_poly.degrees()[0]
    if m < 1 or n < 1:
        return None
    try:
        resultant = f_poly.resultant(g_poly, 0)
    except Exception:  # pragma: no cover - defensive: FLINT refused the input
        note_sympy_fallback("flint_resultant", "FLINT resultant raised")
        return None
    # The integer inputs are scaled: Res(a*f, b*g) = a**n * b**m * Res(f, g).
    scale = f_denominator**n * g_denominator**m
    if scale != 1:
        resultant = flint.fmpq_mpoly(resultant, space.fmpq_context) / scale
    return space.to_expr(resultant)


def together_numerator(
    space: PolynomialSpace,
    expr: sp.Expr,
    entry_point: str,
    *,
    expand_first: bool,
    integer: bool = False,
) -> Any:
    """Return the expanded numerator of ``sp.together(expr)`` over ``space``.

    Preserve the sign and rational scale because subsequent substitutions
    remove only monomial factors. The bridge handles expanded Laurent
    polynomials directly. Other inputs fall back to SymPy, where
    ``expand_first`` controls expansion before ``together``. Set ``integer=True``
    to clear coefficient denominators and return an ``fmpz_mpoly``.
    """
    terms = space.cleared_numerator(expr)
    if terms is not None:
        return space.from_terms(terms, integer=integer)
    note_sympy_fallback(entry_point, "equation is not an expanded polynomial with monomial denominators")
    numerator = sp.expand(sp.fraction(sp.together(sp.expand(expr) if expand_first else expr))[0])
    converted = space.to_fmpz_mpoly(numerator) if integer else space.to_fmpq_mpoly(numerator)
    if converted is None:
        raise ValueError(f"{entry_point}: equation is not a polynomial over QQ in {list(space.gens)}")
    return converted[1] if integer else converted


def without_monomial_content(poly: Any) -> Any:
    """``poly`` divided by its largest monomial factor (``fmpq_mpoly``: the scale is kept)."""
    return poly if poly.is_zero() else poly / poly.term_content()


def primitive_monomial_free(poly: Any) -> Any:
    """Canonical representative of ``poly`` up to rational scale and monomial factors.

    For ``fmpz_mpoly``: divide by the integer content times the largest
    monomial factor (``term_content``) and make the leading coefficient (in
    the context ordering) positive.
    """
    if poly.is_zero():
        return poly
    poly = poly / poly.term_content()
    return -poly if poly.leading_coefficient() < 0 else poly


def distinct_polynomials(polys: Any) -> list[Any]:
    """Keep the first occurrence of each distinct polynomial.

    FLINT polynomials are unhashable. Grouping by length and degree vector
    before exact comparison avoids converting large polynomials to strings.
    """
    buckets: dict[tuple, list[Any]] = {}
    distinct = []
    for poly in polys:
        bucket = buckets.setdefault((len(poly), tuple(poly.degrees())), [])
        if any(poly == other for other in bucket):
            continue
        bucket.append(poly)
        distinct.append(poly)
    return distinct


def substitute_linear_pivot(
    pool: list[Any],
    variable: int,
    pivot_lead: Any,
    pivot_tail: Any,
    normalize: Any,
    *,
    skip: int | None = None,
) -> list[Any]:
    """Substitute ``u = -pivot_tail/pivot_lead`` for generator ``variable``.

    For ``E = sum_k C_k u^k`` of positive degree ``d``, normalize
    ``sum_k C_k (-pivot_tail)^k pivot_lead^(d-k)``. Keep entries independent
    of ``u`` unchanged. Preserve order and omit zeros and the pivot at ``skip``.
    """
    neg_tail = -pivot_tail
    one = pivot_lead.context().from_dict({(0,) * pivot_lead.context().nvars(): 1})
    lead_powers, tail_powers = [one], [one]
    out = []
    for index, poly in enumerate(pool):
        if index == skip:
            continue
        degree = poly.degrees()[variable]
        if degree == 0:
            out.append(poly)
            continue
        while len(lead_powers) <= degree:
            lead_powers.append(lead_powers[-1] * pivot_lead)
            tail_powers.append(tail_powers[-1] * neg_tail)
        cleared = None
        for k, coefficient in enumerate(coefficients_by_power(poly, variable)):
            if coefficient.is_zero():
                continue
            term = coefficient * tail_powers[k] * lead_powers[degree - k]
            cleared = term if cleared is None else cleared + term
        if cleared is not None and not cleared.is_zero():
            out.append(normalize(cleared))
    return out


def flint_factor_list(expr: sp.Expr, gens: tuple[sp.Symbol, ...]) -> list[tuple[sp.Expr, int]] | None:
    """Factor over the rationals in FLINT, dropping the content."""
    if not gens:
        return None
    converted = _integer_polynomial(expr, gens)
    if converted is None:
        note_sympy_fallback("flint_factor_list", "input is not a polynomial over QQ in the generators")
        return None
    space, _, poly = converted
    try:
        _, factors = poly.factor()
    except Exception:  # pragma: no cover - defensive: FLINT refused the input
        note_sympy_fallback("flint_factor_list", "FLINT factor raised")
        return None
    return [(space.to_expr(factor), int(multiplicity)) for factor, multiplicity in factors]
