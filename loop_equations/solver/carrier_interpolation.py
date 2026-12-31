"""Eliminate one remaining auxiliary by interpolating a resultant.

For the mixed Potts insertion ``M0 = X0 + a*X1``, a generic weight breaks
all permutation symmetries of the insertion. Five auxiliary resolvents
remain after closure. Eliminating the longest words first removes four
by linear substitution, leaving equations nonlinear in the fifth, ``u``.

Clearing pivot denominators can introduce common factors that make
pairwise resultants vanish. We factor the smaller equations and take the
two smallest distinct irreducible factors containing ``u`` (carriers).
Their resultant in ``u`` is a polynomial in ``a``. At weights preserving
both degrees in ``u``, specialization commutes with the resultant and
fixes its scale. Computing at integer weights limits the memory needed
for intermediate polynomials.

An exact Vandermonde solve recovers the coefficients in ``a``, in blocks
of monomials in the other generators. Rows above the resultant degree
bound must vanish. This checks the interpolation. The caller checks
the resulting curve candidate against an independent numeric solve.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import sympy as sp
from flint import fmpq, fmpq_mat

from ._flint_backend import (
    FLINT_FALLBACKS,
    distinct_polynomials,
    fallbacks_since,
    substitute_linear_pivot,
    together_numerator,
    without_monomial_content,
)
from .common.loop_symbols import loop_variable_depth
from .poly_bridge import PolynomialSpace, coefficients_by_power

#: Limit factorization costs. A carrier appearing only in larger equations
#: will be missed, so this search need not enumerate all factors.
_CARRIER_FACTOR_SIZE_CAP = 400_000

#: Sample beyond the degree bound to check that higher coefficients vanish.
_EXTRA_SAMPLES = 6


@dataclass
class CarrierInterpolationResult:
    """Outcome of :func:`eliminate_by_carrier_interpolation`."""

    spectral_polynomial: sp.Expr | None
    diagnostics: dict[str, Any] = field(default_factory=dict)


def eliminate_by_carrier_interpolation(
    equations: list[sp.Expr],
    resolvent_var: sp.Symbol,
    eliminate_vars: list[sp.Symbol],
    interpolation_var: sp.Symbol,
    keep_symbols: list[sp.Symbol],
    *,
    progress_callback: Callable[[str, dict[str, Any]], None] | None = None,
) -> CarrierInterpolationResult:
    """Eliminate ``eliminate_vars`` from the post-closure equations.

    ``interpolation_var`` is the symbolic weight. ``keep_symbols`` contains
    the spectral parameter and free moduli. Return the primitive part of
    the resultant in ``resolvent_var``, or a diagnostic if the linear steps
    leave a different number of auxiliaries or interpolation fails.
    """

    def progress(event: str, payload: dict[str, Any]) -> None:
        if progress_callback is not None:
            progress_callback(event, payload)

    fallbacks_at_start = Counter(FLINT_FALLBACKS)
    a = interpolation_var
    space = PolynomialSpace(
        dict.fromkeys([resolvent_var] + [s for s in keep_symbols if s != a] + [a] + list(eliminate_vars)),
        "lex",
    )
    gens = list(space.gens)
    idx = space.index
    a_index = idx[a]

    eqs = distinct_polynomials(
        without_monomial_content(poly)
        for poly in (
            together_numerator(space, equation, "eliminate_by_carrier_interpolation", expand_first=True)
            for equation in equations
        )
        if not poly.is_zero()
    )

    # Prefer linear pivots for the longest words.
    remaining = list(eliminate_vars)
    eliminated: list[sp.Symbol] = []
    while remaining:
        chosen = None
        for var in sorted(remaining, key=lambda s: (loop_variable_depth(s), str(s)), reverse=True):
            u = idx[var]
            linear = [e for e in eqs if e.degrees()[u] == 1]
            if linear:
                chosen = (min(linear, key=len), var)
                break
        if chosen is None:
            break
        equation, var = chosen
        u = idx[var]
        pivot_tail, pivot_lead = coefficients_by_power(equation, u)
        eqs = distinct_polynomials(substitute_linear_pivot(eqs, u, pivot_lead, pivot_tail, without_monomial_content))
        remaining.remove(var)
        eliminated.append(var)
        progress("carrier_cascade_eliminated", {"variable": str(var), "equation_count": len(eqs)})

    diagnostics: dict[str, Any] = {
        "cascade_eliminated": [str(v) for v in eliminated],
        "cascade_leftover": [str(v) for v in remaining],
        "survivor_count": len(eqs),
    }
    if fallbacks := fallbacks_since(fallbacks_at_start):
        diagnostics["sympy_fallbacks"] = fallbacks

    if len(remaining) != 1:
        # With no auxiliaries left there is no resultant to take.
        # More than one would require further elimination.
        diagnostics["failure"] = f"expected exactly one leftover auxiliary, got {len(remaining)}"
        return CarrierInterpolationResult(None, diagnostics)

    u = idx[remaining[0]]

    # Collect distinct irreducible factors involving the last auxiliary.
    carriers = distinct_polynomials(
        factor
        for equation in sorted(eqs, key=len)
        if len(equation) <= _CARRIER_FACTOR_SIZE_CAP
        for factor, _multiplicity in equation.factor()[1]
        if factor.degrees()[u] > 0
    )
    carriers.sort(key=len)
    diagnostics["carrier_term_counts"] = [len(f) for f in carriers]
    progress("carrier_factors_found", {"count": len(carriers), "sizes": [len(f) for f in carriers]})
    if len(carriers) < 2:
        diagnostics["failure"] = "fewer than two distinct irreducible carriers"
        return CarrierInterpolationResult(None, diagnostics)

    Q, R = carriers[0], carriers[1]
    # Use Python integers for serializable progress events.
    dQ, dR = int(Q.degrees()[u]), int(R.degrees()[u])
    a_bound = dR * int(Q.degrees()[a_index]) + dQ * int(R.degrees()[a_index])
    sample_target = a_bound + _EXTRA_SAMPLES
    progress(
        "carrier_resultant_plan",
        {"carrier_degrees": (dQ, dR), "a_degree_bound": a_bound, "samples": sample_target},
    )

    # Compute each sample in FLINT, then omit the specialized and eliminated generators.
    dropped = {a_index, *(idx[v] for v in eliminate_vars)}
    sample_positions = [i for i in range(len(gens)) if i not in dropped]
    sample_gens = [gens[i] for i in sample_positions]
    if any(Q.degrees()[i] or R.degrees()[i] for i in dropped - {a_index, u}):
        raise ValueError("carrier polynomials still carry an eliminated auxiliary")

    def resultant_at(a_value: int) -> dict[tuple[int, ...], Any] | None:
        Qa = Q.subs({a_index: a_value})
        Ra = R.subs({a_index: a_value})
        if Qa.degrees()[u] != dQ or Ra.degrees()[u] != dR:
            return None  # A degree drop can change the specialized resultant.
        res = Qa.resultant(Ra, u)
        if res.is_zero():
            return None
        return {
            tuple(int(monomial[i]) for i in sample_positions): coefficient
            for monomial, coefficient in zip(res.monoms(), res.coeffs(), strict=True)
        }

    samples: list[int] = []
    data: list[dict[tuple[int, ...], Any]] = []
    magnitude, sign = 2, 1
    while len(samples) < sample_target:
        a_value = sign * magnitude
        if sign == 1:
            sign = -1
        else:
            sign = 1
            magnitude += 1
        result = resultant_at(a_value)
        if result is None:
            progress("carrier_sample_skipped", {"a": str(a_value)})
            continue
        samples.append(a_value)
        data.append(result)
        if len(samples) % 20 == 0:
            progress("carrier_sweep_progress", {"done": len(samples), "target": sample_target})

    basis = sorted({monomial for row in data for monomial in row})
    count = len(samples)
    vandermonde = fmpq_mat([[fmpq(ai) ** j for j in range(count)] for ai in samples])
    coefficient_rows: list[dict[tuple[int, ...], Any]] = [dict() for _ in range(count)]
    column_block = 400
    zero = fmpq(0)
    for start in range(0, len(basis), column_block):
        block = basis[start : start + column_block]
        rhs = fmpq_mat([[data[i].get(monomial, zero) for monomial in block] for i in range(count)])
        solved = vandermonde.solve(rhs)
        for j in range(count):
            for k, monomial in enumerate(block):
                value = solved[j, k]
                if value != 0:
                    coefficient_rows[j][monomial] = value
    overdegree_rows = [j for j in range(a_bound + 1, count) if coefficient_rows[j]]
    diagnostics["interpolation_certificate_rows"] = overdegree_rows
    if overdegree_rows:
        diagnostics["failure"] = "interpolation certificate failed (nonzero rows above degree bound)"
        return CarrierInterpolationResult(None, diagnostics)
    progress("carrier_interpolation_done", {"monomials": len(basis), "samples": count})

    # Reinsert the weight, then remove content independent of the resolvent.
    final_gens = sample_gens[:2] + [a] + sample_gens[2:] if len(sample_gens) >= 2 else sample_gens + [a]
    final_space = PolynomialSpace(final_gens, "lex")
    final_positions = [final_space.index[g] for g in sample_gens]
    final_a = final_space.index[a]
    assembled: dict[tuple[int, ...], Any] = {}
    for j in range(count):
        for monomial, value in coefficient_rows[j].items():
            key = [0] * len(final_gens)
            for position, exponent in zip(final_positions, monomial, strict=True):
                key[position] = exponent
            key[final_a] = j
            assembled[tuple(key)] = value
    resultant_poly = final_space.from_terms(assembled)

    content = None
    for coefficient in coefficients_by_power(resultant_poly, final_space.index[resolvent_var]):
        if not coefficient.is_zero():
            content = coefficient if content is None else content.gcd(coefficient)
    curve_poly = resultant_poly / content if content is not None else resultant_poly
    progress(
        "carrier_curve_extracted",
        {
            "resultant_terms": len(resultant_poly),
            "curve_terms": len(curve_poly),
            "curve_degrees": [int(d) for d in curve_poly.degrees()],
        },
    )

    diagnostics["resultant_term_count"] = len(resultant_poly)
    diagnostics["curve_term_count"] = len(curve_poly)
    return CarrierInterpolationResult(final_space.to_expr(curve_poly), diagnostics)


__all__ = [
    "CarrierInterpolationResult",
    "eliminate_by_carrier_interpolation",
]
