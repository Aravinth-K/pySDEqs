"""Eliminate auxiliary loop variables by linear substitution in FLINT.

A pivot ``A*u + B = 0`` determines ``u`` where ``A`` is nonzero. Clearing
denominators after substitution can introduce additional factors. The solver
tests the remaining factors against the resolvent normalization and, when
available, a reference curve at fixed potential couplings.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import sympy as sp
from flint import fmpq, fmpq_mpoly

from ._flint_backend import (
    FLINT_FALLBACKS,
    distinct_polynomials,
    fallbacks_since,
    substitute_linear_pivot,
    together_numerator,
    without_monomial_content,
)
from .common.loop_symbols import loop_variable_depth
from .common.normalize import normalize_equation
from .poly_bridge import PolynomialSpace, coefficients_by_power, matches_resolvent_normalization
from .spectral.resultant import _degree_in

# Once a smaller equation yields a factor, limit the cost of factoring
# larger equations. The resulting candidate search need not be exhaustive.
_SELECTION_FACTOR_SIZE_CAP = 200_000


@dataclass
class SubstitutionEliminationResult:
    """Outcome of :func:`eliminate_by_substitution`."""

    spectral_polynomial: sp.Expr | None
    free_moduli: list[sp.Symbol]
    surviving_correlators: list[sp.Symbol]
    eliminated: list[sp.Symbol]
    diagnostics: dict[str, Any] = field(default_factory=dict)


def _is_resolvent(symbol: sp.Symbol, resolvent_base: str) -> bool:
    return str(symbol).startswith(resolvent_base + "__")


def _is_correlator(symbol: sp.Symbol, correlator_base: str) -> bool:
    return str(symbol).startswith(correlator_base + "__")


def _depth_then_name(symbol: sp.Symbol) -> tuple[int, str]:
    return loop_variable_depth(symbol), str(symbol)


def _expanded_nonzero(equations: list[sp.Expr]) -> list[sp.Expr]:
    """``[sp.expand(e) for e in equations]`` without the zeros (already expanded ones kept as they are)."""
    return [e for e in map(normalize_equation, equations) if e != 0]


def eliminate_by_substitution(
    equations: list[sp.Expr],
    resolvent_var: sp.Symbol,
    keep_symbols: list[sp.Symbol],
    *,
    spectral_parameter: sp.Symbol | None = None,
    resolvent_normalization: int | sp.Rational = 1,
    coupling_sample: dict[sp.Symbol, sp.Expr] | None = None,
    reference_curve: sp.Expr | None = None,
    resolvent_base: str = "omega",
    correlator_base: str = "p",
    prefer_deepest: bool = False,
    progress_callback: Any = None,
) -> SubstitutionEliminationResult:
    """Eliminate resolvent words and correlators outside ``keep_symbols``.

    Each expression in ``equations`` is equated to zero. The default pivot
    comes from the shortest equation with a linear auxiliary. Setting
    ``prefer_deepest`` prioritizes the longest word, leaving shorter words
    available as boundary data.

    Given ``spectral_parameter=z``, a factor must satisfy the leading equation
    for ``omega ~ resolvent_normalization/z`` identically in the couplings and
    retained moduli. The normalized trace has coefficient 1. A sum over two
    normalized channels has coefficient 2. This test alone cannot identify
    the physical branch.

    A ``reference_curve`` also requires equal resolvent degree and proportional
    leading coefficients at ``coupling_sample``, up to the first coefficient
    containing a modulus. The smallest matching factor by term count wins.
    Without a reference, require one nonlinear factor common to all direct
    resolvent equations. Return ``spectral_polynomial=None`` if none qualifies
    or if several components remain possible.
    """
    fallbacks_at_start = Counter(FLINT_FALLBACKS)
    eqs_sym = _expanded_nonzero(equations)
    allsyms: set[sp.Symbol] = set().union(*[e.free_symbols for e in eqs_sym]) if eqs_sym else set()

    keep = list(dict.fromkeys([resolvent_var, *keep_symbols]))
    keepset = set(keep)
    eliminable = sorted(
        (
            s
            for s in allsyms
            if s not in keepset
            and (_is_resolvent(s, resolvent_base) or _is_correlator(s, correlator_base))
        ),
        key=_depth_then_name,
    )
    other = [s for s in allsyms if s not in keepset and s not in set(eliminable)]
    gens = keep + eliminable + other
    space = PolynomialSpace(gens, "lex")
    idx = space.index
    OI = idx[resolvent_var]

    eqs = distinct_polynomials(
        without_monomial_content(poly)
        for poly in (
            together_numerator(space, e, "eliminate_by_substitution", expand_first=True) for e in eqs_sym
        )
        if not poly.is_zero()
    )

    elim_indices = [idx[s] for s in eliminable]
    eliminated_order: list[sp.Symbol] = []
    while elim_indices:
        chosen: tuple[Any, int] | None = None
        if prefer_deepest:
            for u in sorted(elim_indices, key=lambda i: _depth_then_name(gens[i]), reverse=True):
                linear = [e for e in eqs if e.degrees()[u] == 1]
                if linear:
                    chosen = (min(linear, key=len), u)
                    break
        else:
            for candidate in sorted(eqs, key=len):
                degrees = candidate.degrees()
                u = next((u for u in elim_indices if degrees[u] == 1), None)
                if u is not None:
                    chosen = (candidate, u)
                    break
        if chosen is None:
            break
        equation, u = chosen
        tail, lead = coefficients_by_power(equation, u)  # equation == lead*u + tail
        eqs = distinct_polynomials(substitute_linear_pivot(eqs, u, lead, tail, without_monomial_content))
        elim_indices.remove(u)
        eliminated_order.append(gens[u])
        if progress_callback is not None:
            progress_callback(
                "substitution_eliminated",
                {"variable": str(gens[u]), "remaining": len(elim_indices), "equation_count": len(eqs)},
            )

    kept_correlators = [s for s in keep if _is_correlator(s, correlator_base)]
    modset = set(kept_correlators)
    leftover_resolvents = [gens[u] for u in elim_indices if _is_resolvent(gens[u], resolvent_base)]
    zi = idx.get(spectral_parameter) if spectral_parameter is not None else None

    def matches_normalization(factor: fmpq_mpoly) -> bool:
        if spectral_parameter is None:
            return True
        return zi is not None and matches_resolvent_normalization(factor, OI, zi, resolvent_normalization)

    direct = [e for e in eqs if e.degrees()[OI] and not any(e.degrees()[u] for u in elim_indices)]
    candidates = [e for e in direct if e.degrees()[OI] >= 2]
    candidates.sort(key=len)  # smallest first
    found: list[Any] = []
    # A common factor has to divide the smallest row. An anchored solve
    # compares leading blocks across different presentations of the moduli.
    for candidate in (candidates if reference_curve is not None else candidates[:1]):
        if found and len(candidate) > _SELECTION_FACTOR_SIZE_CAP:
            continue
        found.extend(factor for factor, _mult in candidate.factor()[1] if factor.degrees()[OI] >= 2)
    factors = distinct_polynomials(found)

    best: sp.Expr | None = None
    best_degree = None
    best_flint = None
    candidate_factor_scores: list[dict[str, Any]] = []

    if reference_curve is not None:
        coupling_substitution = {}
        for symbol, value in (coupling_sample or {}).items():
            if symbol in keepset and symbol not in modset and symbol not in (resolvent_var, spectral_parameter):
                rational = sp.Rational(value)
                coupling_substitution[idx[symbol]] = fmpq(int(rational.p), int(rational.q))

        def _specialize_couplings(coefficient: fmpq_mpoly) -> sp.Expr:
            return space.to_expr(coefficient.subs(coupling_substitution))

        reference = sp.expand(reference_curve)
        reference_poly = sp.Poly(reference, resolvent_var)
        reference_degree = int(reference_poly.degree())
        # The two solves can express their free correlators in different
        # bases. Stop comparing coefficients once a correlator appears.
        reference_block: list[tuple[int, sp.Expr]] = []
        for power in range(reference_degree, -1, -1):
            coeff = sp.expand(reference_poly.coeff_monomial(resolvent_var**power))
            if coeff.free_symbols & modset:
                break
            reference_block.append((power, coeff))
        anchored: list[fmpq_mpoly] = []
        for factor in factors:
            if int(factor.degrees()[OI]) != reference_degree or not reference_block:
                continue
            by_power = coefficients_by_power(factor, OI)
            leading = _specialize_couplings(by_power[reference_degree])
            if leading == 0:
                continue
            scale = sp.cancel(leading / reference_block[0][1])
            if scale == 0 or scale.free_symbols:
                continue
            if matches_normalization(factor) and all(
                sp.expand(_specialize_couplings(by_power[power]) - scale * coeff) == 0
                for power, coeff in reference_block
            ):
                anchored.append(factor)
                candidate_factor_scores.append(
                    {
                        "omega_degree": reference_degree,
                        "matches_reference_leading_block": True,
                        "term_count": len(factor),
                    }
                )
        if anchored:
            best_flint = min(anchored, key=len)
    else:
        common = []
        for factor in factors:
            matches = matches_normalization(factor)
            candidate_factor_scores.append(
                {
                    "omega_degree": int(factor.degrees()[OI]),
                    "admits_decaying_branch": matches,
                    "term_count": len(factor),
                }
            )
            if matches and all((row % factor).is_zero() for row in direct):
                common.append(factor)
        if len(common) == 1:
            best_flint = common[0]

    if best_flint is not None:
        best_degree = int(best_flint.degrees()[OI])
        if progress_callback is not None:
            progress_callback("substitution_curve_selected", {"resolvent_degree": best_degree})
        best = space.to_expr(best_flint)

    curve_moduli = (
        sorted(modset & best.free_symbols, key=_depth_then_name)
        if best is not None
        else kept_correlators
    )
    surviving_correlators = sorted(
        (gens[u] for u in elim_indices if _is_correlator(gens[u], correlator_base)),
        key=_depth_then_name,
    )
    diagnostics = {
        "generator_count": len(gens),
        "eliminated_count": len(eliminated_order),
        "leftover_resolvents": leftover_resolvents,
        "curve_degree_resolvent": best_degree,
        "candidate_factor_scores": candidate_factor_scores,
    }
    if reference_curve is not None:
        diagnostics["reference_matched"] = best is not None
    if fallbacks := fallbacks_since(fallbacks_at_start):
        diagnostics["sympy_fallbacks"] = fallbacks
    return SubstitutionEliminationResult(
        spectral_polynomial=best,
        free_moduli=curve_moduli,
        surviving_correlators=surviving_correlators,
        eliminated=eliminated_order,
        diagnostics=diagnostics,
    )


def complete_free_moduli(
    rules: dict[sp.Symbol, sp.Expr],
    reduced_equations: list[sp.Expr],
    free: list[sp.Symbol],
) -> list[sp.Symbol]:
    """Resolve any remaining linear constraints among tentative free moduli.

    Try the deepest correlator first and record each solution in ``rules``.
    Substitution can expose another linear relation, so restart the scan
    after each successful pivot. Preserve the order of the surviving moduli.
    """
    free = list(free)
    changed = True
    while changed:
        changed = False
        for candidate in sorted(free, key=loop_variable_depth, reverse=True):  # deepest first
            for equation in reduced_equations:
                if equation.has(candidate) and sp.degree(sp.Poly(equation, candidate)) == 1:
                    solution = sp.solve(equation, candidate)
                    if solution and not solution[0].has(candidate):
                        rules[candidate] = sp.expand(solution[0])
                        free.remove(candidate)
                        reduced_equations = [
                            r
                            for r in (sp.expand(x.xreplace({candidate: solution[0]})) for x in reduced_equations)
                            if r != 0
                        ]
                        changed = True
                        break
            if changed:
                break
    return free


def solve_spectral_curve_by_substitution(
    resolvent_equations: list[sp.Expr],
    correlator_equations: list[sp.Expr],
    unknown_vars: list[sp.Symbol],
    resolvent_var: sp.Symbol,
    keep_symbols: list[sp.Symbol],
    *,
    spectral_parameter: sp.Symbol | None = None,
    resolvent_normalization: int | sp.Rational = 1,
    coupling_sample: dict[sp.Symbol, sp.Expr] | None = None,
    reference_curve: sp.Expr | None = None,
    protect_resolvent_levels: tuple[int, ...] | None = (1, 2),
    return_levelwise: bool = False,
    progress_callback: Any = None,
) -> SubstitutionEliminationResult | tuple[SubstitutionEliminationResult, Any]:
    """Run levelwise reduction and protected closure before FLINT substitution.

    With ``coupling_sample`` and no explicit ``reference_curve``, the standard
    solver computes a reference from the same equations at the sample. The
    substitution solve keeps the couplings symbolic. See
    :func:`eliminate_by_substitution` for normalization and factor selection.
    """
    from ..options import (
        FinalEliminationOptions,
        ResolventClosureOptions,
        SpectralCurveOptions,
    )
    from .correlators import solve_correlator_constraints_levelwise_linear
    from .pipeline import solve_spectral_curve

    reference_solution = None
    if reference_curve is None and coupling_sample:
        if progress_callback is not None:
            progress_callback("substitution_reference_curve_start", {"coupling_sample_size": len(coupling_sample)})
        reference_solution = solve_spectral_curve(
            resolvent_equations,
            correlator_equations,
            unknown_vars,
            resolvent_var,
            options=SpectralCurveOptions(
                parameter_substitution_rules=dict(coupling_sample),
                closure=ResolventClosureOptions(protect_resolvent_levels=protect_resolvent_levels),
                final_elimination=FinalEliminationOptions(
                    stop_before_eliminate=False,
                    linear_pre_eliminate=False,
                    equation_source="PostClosureEquations",
                    simplify_result=False,
                ),
                simplify_intermediate=False,
            ),
        )
        reference_curve = reference_solution.spectral_polynomial
    reference_degree = int(_degree_in(reference_curve, resolvent_var)) if reference_curve is not None else None
    if reference_solution is not None and progress_callback is not None:
        progress_callback("substitution_reference_curve_done", {"reference_omega_degree": reference_degree})

    # Only the free symbols from this solve are needed downstream.
    # Substitute its rules once to expose any residual linear constraints.
    correlator_vars = [v for v in unknown_vars if _is_correlator(v, "p") or _is_correlator(v, "q")]
    ccr = solve_correlator_constraints_levelwise_linear(
        _expanded_nonzero(correlator_equations), correlator_vars, simplify_equations=False
    )
    rules = {lhs: sp.expand(rhs) for lhs, rhs in ccr.rules}
    reduced_cor = [r for r in (sp.expand(e.xreplace(rules)) for e in correlator_equations) if r != 0]
    correlator_base = "q" if any(_is_correlator(v, "q") for v in unknown_vars) else "p"
    all_correlators = {
        s for e in correlator_equations for s in e.free_symbols if _is_correlator(s, correlator_base)
    }
    sector_moduli = complete_free_moduli(rules, reduced_cor, sorted(all_correlators - set(rules), key=_depth_then_name))
    # A reference can also contain moduli that occur only in the resolvent
    # equations, for example q__0_1_0_1 at the fixed Potts boundary.
    free_moduli = sector_moduli + sorted(
        (
            s
            for s in (reference_curve.free_symbols if reference_curve is not None else ())
            if _is_correlator(s, correlator_base) and s not in sector_moduli
        ),
        key=_depth_then_name,
    )

    levelwise = solve_spectral_curve(
        resolvent_equations,
        correlator_equations,
        unknown_vars,
        resolvent_var,
        options=SpectralCurveOptions(
            closure=ResolventClosureOptions(protect_resolvent_levels=protect_resolvent_levels),
            final_elimination=FinalEliminationOptions(
                stop_before_eliminate=True,
                equation_source="PostClosureEquations",
                simplify_result=False,
            ),
            simplify_intermediate=False,
            progress_callback=progress_callback,
        ),
    )
    # Closure has already substituted the derived correlator rules.
    constraints = _expanded_nonzero(levelwise.resolvent_closure.post_equations)
    result = eliminate_by_substitution(
        constraints,
        resolvent_var,
        list(keep_symbols) + list(free_moduli),
        spectral_parameter=spectral_parameter,
        resolvent_normalization=resolvent_normalization,
        coupling_sample=coupling_sample,
        reference_curve=reference_curve,
        correlator_base=correlator_base,
        progress_callback=progress_callback,
    )
    result.diagnostics["post_levelwise_constraint_count"] = len(constraints)
    result.diagnostics["nonlinear_start_level"] = levelwise.linear.closure_start_level
    result.diagnostics["correlator_sector_moduli"] = [str(m) for m in sector_moduli]
    result.diagnostics["reference_curve_omega_degree"] = reference_degree
    if return_levelwise:
        return result, levelwise
    return result


__all__ = [
    "SubstitutionEliminationResult",
    "complete_free_moduli",
    "eliminate_by_substitution",
    "solve_spectral_curve_by_substitution",
]
