"""Fraction-free elimination for systems with symbolic couplings.

In the quartic Potts benchmark, substituting rational expressions for
auxiliary resolvents introduces large denominators in ``t2, t3, t4``.
For a pivot ``A*u + B = 0`` and a polynomial ``E = sum_k C_k u^k`` of
degree ``d`` we form ``A^d E(-B/A) = sum_k C_k (-B)^k A^(d-k)``.
This keeps the equations in ``fmpz_mpoly``. The substitution assumes
``A != 0``. We also remove integer content and common monomial factors
and periodically keep a basis of the rows over the rationals.

When no linear pivot remains, the solver takes resultants of distinct
irreducible factors containing the auxiliary (carriers). Factoring first
avoids zero resultants caused by shared factors from denominator clearing.

With a numeric reference, candidates are compared up to scale using the
leading coefficients in ``omega`` that are independent of the moduli.
The two solves can use different correlator bases. This check leaves the
lower coefficients untested. Keeping the comparison in FLINT also avoids
SymPy's EX domain for polynomials in ``omega`` alone.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

import flint
import sympy as sp

from ._flint_backend import (
    FLINT_FALLBACKS,
    distinct_polynomials,
    fallbacks_since,
    primitive_monomial_free,
    substitute_linear_pivot,
    together_numerator,
)
from .common.loop_symbols import loop_variable_depth
from .poly_bridge import PolynomialSpace, clear_denominators, coefficients_by_power, mpoly_context


def _emit(progress_callback: Any, stage: str, payload: dict[str, Any]) -> None:
    if progress_callback is not None:
        progress_callback(stage, payload)


@dataclass
class FlintCascadeResult:
    """Outcome of :func:`eliminate_by_flint_cascade`."""

    spectral_polynomial: sp.Expr | None
    #: Exponent tuples over ``generator_names`` mapped to integer coefficients.
    #: This is retained even when the curve exceeds ``sympy_term_limit``.
    curve_dict: dict[tuple[int, ...], int] | None
    generator_names: list[str]
    eliminated: list[str]
    resultant_stages: list[str]
    diagnostics: dict[str, Any] = field(default_factory=dict)


def _cleared_equation(space: PolynomialSpace, expr: sp.Expr) -> Any:
    """Clear denominators to an integer polynomial up to rational and monomial factors.

    The next normalization removes both factors, so an unexpanded expression
    with monomial denominators can be evaluated directly in FLINT.
    """
    terms = space.cleared_numerator(expr)
    if terms is not None:
        return space.from_terms(terms, integer=True)
    pair = space.to_laurent_fmpq_mpoly(expr)
    if pair is not None:
        _, integer_terms = clear_denominators(dict(zip(pair[0].monoms(), pair[0].coeffs(), strict=True)))
        return space.from_terms(integer_terms, integer=True)
    return together_numerator(space, expr, "eliminate_by_flint_cascade", expand_first=False, integer=True)


def _rank_reduce(pool: list, rational_context: Any) -> list:
    """Take the first independent rows in input order over the rationals.

    The reduced basis rows have distinct leading monomials. A linear
    combination can only lead with one of these, so repeatedly cancelling
    matching leading terms reduces a dependent row to zero.
    """
    pivots: dict[tuple, Any] = {}
    kept = []
    for poly in pool:
        work = flint.fmpq_mpoly(poly, rational_context)
        while not work.is_zero():
            row = pivots.get(work.monomial(0))
            if row is None:
                break
            work = work - work.coefficient(0) * row
        if not work.is_zero():
            pivots[work.monomial(0)] = work / work.coefficient(0)
            kept.append(poly)
    return kept


def _linear_eliminate(pool: list, vi: int) -> list | None:
    """Remove variable ``vi`` via its cheapest linear pivot, if available."""
    best = None
    for idx, p in enumerate(pool):
        if p.degrees()[vi] != 1:
            continue
        tail, lead = coefficients_by_power(p, vi)
        size = (len(lead), len(p))
        if best is None or size < best[0]:
            best = (size, idx, lead, tail)
    if best is None:
        return None
    _, pidx, lead, tail = best
    return substitute_linear_pivot(pool, vi, lead, tail, primitive_monomial_free, skip=pidx)


def _distinct_carriers(pool: list, vi: int, oi: int, zi: int):
    """Collect distinct irreducible factors containing variable ``vi``.

    Retain factors independent of ``vi`` separately if they contain ``omega``
    or ``z``.
    """
    factors = []
    others = []
    for p in pool:
        if p.degrees()[vi] == 0:
            others.append(p)
            continue
        _, facs = p.factor()
        factors.extend(primitive_monomial_free(fac) for fac, _mult in facs)
    seen = distinct_polynomials(factors)
    carriers = [f for f in seen if f.degrees()[vi] > 0]
    passthrough = [
        f for f in seen if f.degrees()[vi] == 0 and (f.degrees()[oi] > 0 or f.degrees()[zi] > 0)
    ]
    carriers.sort(key=len)
    return carriers, others + passthrough


def _proportionality(a: Any, b: Any) -> Any:
    """The scalar ``s`` with ``a == s*b`` for nonzero FLINT polynomials, else None."""
    s = a.leading_coefficient() / b.leading_coefficient()
    return s if a == s * b else None


def specialize_curve_dict(
    curve_dict: dict[tuple[int, ...], int],
    names: list[str],
    values: dict[str, sp.Rational],
) -> dict[tuple[int, ...], Fraction]:
    """Collapse named generators to rational values in a curve dictionary."""
    substitution = {}
    for name, value in values.items():
        if name in names:
            rational = sp.Rational(value)
            substitution.setdefault(names.index(name), flint.fmpq(int(rational.p), int(rational.q)))
    exact = {monomial: Fraction(c) for monomial, c in curve_dict.items()}
    poly = mpoly_context(len(names), "lex").from_dict(
        {monomial: flint.fmpq(c.numerator, c.denominator) for monomial, c in exact.items()}
    )
    poly = poly.subs(substitution)
    return {
        tuple(int(e) for e in monomial): Fraction(int(c.p), int(c.q))
        for monomial, c in zip(poly.monoms(), poly.coeffs(), strict=True)
    }


def proportional_curve_dicts(
    a: dict[tuple[int, ...], Fraction],
    b: dict[tuple[int, ...], Fraction],
) -> Fraction | None:
    """Single rational scale ``s`` with ``a == s*b``, or None."""
    if set(a) != set(b):
        return None
    key0 = next(iter(a))
    s = a[key0] / b[key0]
    for k, v in b.items():
        if a[k] != s * v:
            return None
    return s


def reference_curve_dict(expr: sp.Expr, names: list[str]) -> dict[tuple[int, ...], Fraction]:
    """A SymPy curve as ``{full_monomial: Fraction}`` over the cascade ring."""
    syms = sorted(expr.free_symbols, key=sp.default_sort_key)
    missing = [s for s in syms if str(s) not in names]
    if missing:
        raise ValueError(f"reference symbols outside the cascade ring: {missing}")
    poly = PolynomialSpace(syms).to_fmpq_mpoly(expr)
    if poly is None:
        raise ValueError("reference curve is not a polynomial over QQ")
    pos = [names.index(str(s)) for s in syms]
    out: dict[tuple[int, ...], Fraction] = {}
    for mono, c in zip(poly.monoms(), poly.coeffs(), strict=True):
        full = [0] * len(names)
        for local, e in enumerate(mono):
            full[pos[local]] = int(e)
        key = tuple(full)
        out[key] = out.get(key, Fraction(0)) + Fraction(int(c.p), int(c.q))
    return {k: v for k, v in out.items() if v}


def eliminate_by_flint_cascade(
    equations: list[sp.Expr],
    resolvent_var: sp.Symbol,
    spectral_parameter: sp.Symbol,
    keep_symbols: list[sp.Symbol],
    *,
    coupling_sample: dict[sp.Symbol, sp.Expr] | None = None,
    reference_curve: sp.Expr | None = None,
    sympy_term_limit: int = 300_000,
    progress_callback: Any = None,
) -> FlintCascadeResult:
    """Eliminate auxiliary resolvents and correlators outside ``keep_symbols``.

    Keep the spectral parameter, couplings and free moduli. Start with
    linear pivots for the deepest words, then use resultants. Search the
    20 smallest eligible equations for factors of degree at least two in
    ``resolvent_var``.

    With ``reference_curve``, compare the leading coefficients after
    substitution of ``coupling_sample``. Otherwise consider every candidate.
    Return a curve only if exactly one factor qualifies.
    """
    fallbacks_at_start = Counter(FLINT_FALLBACKS)
    nonzero = [e for e in equations if e != 0]
    candidates = sorted(set().union(*(e.free_symbols for e in nonzero)), key=sp.default_sort_key)
    space = PolynomialSpace(candidates, "lex")
    pool = [p for p in (_cleared_equation(space, e) for e in nonzero) if not p.is_zero()]
    if not pool:
        raise ValueError("no nonzero equations to eliminate")
    # A coupling that appears only in a common denominator may now be absent.
    used = [i for i in range(space.nvars) if any(p.degrees()[i] > 0 for p in pool)]
    if len(used) < space.nvars:
        space = PolynomialSpace([space.gens[i] for i in used], "lex")
        mapping = {old: new for new, old in enumerate(used)}
        pool = [p.project_to_context(space.fmpz_context, mapping=mapping) for p in pool]
    syms = list(space.gens)
    names = [str(s) for s in syms]
    rational_context = space.fmpq_context
    pool = _rank_reduce([primitive_monomial_free(p) for p in pool], rational_context)
    _emit(progress_callback, "cascade_pool_ready", {"equations": len(pool), "generators": len(names)})

    depth = {str(s): loop_variable_depth(s) for s in syms}
    oi = names.index(str(resolvent_var))
    zi = names.index(str(spectral_parameter))
    keep_names = {str(s) for s in keep_symbols} | {str(resolvent_var), str(spectral_parameter)}
    eliminable = [n for n in names if n not in keep_names and ("__" in n)]
    eliminable.sort(key=lambda n: (-depth[n], 0 if not n.startswith("omega") else 1, n))
    _emit(progress_callback, "cascade_eliminable", {"variables": list(eliminable)})

    eliminated: list[str] = []
    remaining = list(eliminable)
    since = 0
    changed = True
    while changed:
        changed = False
        for name in list(remaining):
            vi = names.index(name)
            if not any(p.degrees()[vi] > 0 for p in pool):
                remaining.remove(name)
                continue
            nxt = _linear_eliminate(pool, vi)
            if nxt is None:
                continue
            pool = nxt
            since += 1
            if since >= 3:
                pool = _rank_reduce(pool, rational_context)
                since = 0
            remaining.remove(name)
            eliminated.append(name)
            changed = True
            _emit(
                progress_callback,
                "cascade_linear_eliminated",
                {"variable": name, "pool": len(pool)},
            )
    pool = _rank_reduce(pool, rational_context)

    # Eliminate the remaining nonlinear variables by resultants.
    resultant_stages: list[str] = []
    for name in sorted(remaining, key=lambda n: (-depth[n], n)):
        vi = names.index(name)
        if not any(p.degrees()[vi] > 0 for p in pool):
            continue
        carriers, passthrough = _distinct_carriers(pool, vi, oi, zi)
        _emit(
            progress_callback,
            "cascade_resultant_stage",
            {"variable": name, "carriers": len(carriers), "passthrough": len(passthrough)},
        )
        if len(carriers) == 1:
            # Over the algebraic closure a single carrier has a root
            # wherever its leading coefficient remains nonzero. It adds
            # no generic constraint on the other variables.
            pool = _rank_reduce(passthrough, rational_context)
            eliminated.append(name)
            _emit(
                progress_callback,
                "cascade_projected_single_carrier",
                {"variable": name, "pool": len(pool)},
            )
            continue
        results = list(passthrough)
        base = carriers[0]
        for other in carriers[1:]:
            resultant = base.resultant(other, vi)
            if resultant.is_zero():
                # Distinct irreducibles should be coprime.
                continue
            _, facs = resultant.factor()
            for fac, _mult in facs:
                if fac.degrees()[oi] == 0 and fac.degrees()[zi] == 0:
                    continue
                results.append(primitive_monomial_free(fac))
        pool = _rank_reduce(results, rational_context)
        resultant_stages.append(name)
        eliminated.append(name)
        _emit(progress_callback, "cascade_stage_done", {"variable": name, "pool": len(pool)})

    # Restrict the factor search to small equations free of auxiliaries.
    elim_idx = [names.index(n) for n in eliminable]
    finals = [
        p for p in pool if p.degrees()[oi] >= 2 and not any(p.degrees()[u] for u in elim_idx)
    ]
    finals.sort(key=len)
    factors = distinct_polynomials(
        primitive_monomial_free(fac)
        for e in finals[:20]
        for fac, _mult in e.factor()[1]
        if fac.degrees()[oi] >= 2
    )
    factors.sort(key=len)
    _emit(
        progress_callback,
        "cascade_candidates",
        {"aux_free_equations": len(finals), "distinct_factors": len(factors)},
    )

    collapse: dict[int, Any] = {}
    for symbol, value in (coupling_sample or {}).items():
        if str(symbol) in names:
            rational = sp.Rational(value)
            collapse[names.index(str(symbol))] = flint.fmpq(int(rational.p), int(rational.q))

    def entry_for(fac) -> dict[str, Any]:
        return {"deg_omega": int(fac.degrees()[oi]), "deg_z": int(fac.degrees()[zi]), "terms": len(fac)}

    report: list[dict[str, Any]] = []
    winners = []
    if reference_curve is not None:
        reference = space.from_terms(reference_curve_dict(reference_curve, names))
        reference_degree = reference.degrees()[oi]
        if reference_degree < 0:
            raise ValueError("reference curve is zero")
        p_positions = [i for i, n in enumerate(names) if n.startswith(("p__", "q__"))]
        reference_block: list[tuple[int, Any]] = []
        reference_coefficients = coefficients_by_power(reference, oi)
        for power in range(reference_degree, -1, -1):
            bucket = reference_coefficients[power]
            if any(bucket.degrees()[i] > 0 for i in p_positions):
                break
            reference_block.append((power, bucket))
        for fac in factors:
            deg_o = int(fac.degrees()[oi])
            entry = entry_for(fac)
            if deg_o == reference_degree and reference_block:
                specialized = flint.fmpq_mpoly(fac, rational_context).subs(collapse)
                cand = coefficients_by_power(specialized, oi)
                scale = None
                matches = True
                for power, ref_bucket in reference_block:
                    cand_bucket = cand[power] if power < len(cand) else None
                    if cand_bucket is not None and cand_bucket.is_zero():
                        cand_bucket = None
                    if ref_bucket.is_zero():
                        # A zero coefficient must match but cannot fix the scale.
                        if cand_bucket is not None:
                            matches = False
                            break
                        continue
                    s = _proportionality(cand_bucket, ref_bucket) if cand_bucket is not None else None
                    if s is None or (scale is not None and s != scale):
                        matches = False
                        break
                    scale = s
                entry["matches_reference_block"] = matches
                if matches:
                    winners.append(fac)
            report.append(entry)
    else:
        report = [entry_for(fac) for fac in factors]
        if len(factors) == 1:
            winners = list(factors)

    diagnostics: dict[str, Any] = {
        "generator_count": len(names),
        "pool_size_final": len(pool),
        "candidate_factors": report,
        "winner_count": len(winners),
    }
    if fallbacks := fallbacks_since(fallbacks_at_start):
        diagnostics["sympy_fallbacks"] = fallbacks
    if len(winners) != 1:
        return FlintCascadeResult(
            spectral_polynomial=None,
            curve_dict=None,
            generator_names=names,
            eliminated=eliminated,
            resultant_stages=resultant_stages,
            diagnostics={**diagnostics, "failure": f"{len(winners)} winning factors"},
        )
    winner = winners[0]
    curve_dict = {tuple(int(m) for m in mo): int(c) for mo, c in zip(winner.monoms(), winner.coeffs(), strict=True)}
    term_count = len(curve_dict)
    spectral_polynomial = space.to_expr(winner) if term_count <= sympy_term_limit else None
    diagnostics["terms"] = term_count
    diagnostics["degrees"] = {n: int(d) for n, d in zip(names, winner.degrees(), strict=True) if d}
    _emit(progress_callback, "cascade_curve_selected", diagnostics["degrees"])
    return FlintCascadeResult(
        spectral_polynomial=spectral_polynomial,
        curve_dict=curve_dict,
        generator_names=names,
        eliminated=eliminated,
        resultant_stages=resultant_stages,
        diagnostics=diagnostics,
    )


__all__ = [
    "FlintCascadeResult",
    "eliminate_by_flint_cascade",
    "proportional_curve_dicts",
    "reference_curve_dict",
    "specialize_curve_dict",
]
