from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import Any

import sympy as sp

from ...variables import canonical_variable_sort
from .._flint_backend import note_sympy_fallback
from ..common import loop_variable_depth
from ..common.normalize import _expanded
from ..poly_bridge import PolynomialSpace, matches_resolvent_normalization
from .correlator_rules import _infer_correlator_variables
from .resultant import (
    _canonical_sign,
    _degree_in,
    _nonconstant_factor_list,
    _polynomial_space,
    _primitive_polynomial_expr,
    _remove_divisible_factors,
)


def _numeric_anchor_moduli_substitution(
    curves: Iterable[sp.Expr],
    keep: set[sp.Symbol],
) -> dict[sp.Symbol, sp.Rational]:
    moduli = sorted({symbol for curve in curves for symbol in curve.free_symbols} - keep, key=str)
    return {modulus: sp.Rational(3 + index, 2 + index) for index, modulus in enumerate(moduli)}


def _factor_entries_from_anchor_input(
    eliminant_or_factors: sp.Expr | Iterable[sp.Expr | tuple[sp.Expr, Any]],
) -> list[sp.Expr]:
    if isinstance(eliminant_or_factors, sp.Expr):
        _, factors = sp.factor_list(sp.expand(eliminant_or_factors))
        return [sp.expand(factor) for factor, _multiplicity in factors if factor not in (0, 1, -1)]

    factors: list[sp.Expr] = []
    for entry in eliminant_or_factors:
        factor = entry[0] if isinstance(entry, tuple) and len(entry) == 2 else entry
        expr = sp.sympify(factor)
        if expr not in (0, 1, -1):
            factors.append(sp.expand(expr))
    return factors


def _has_degree(expr: sp.Expr, variable: sp.Symbol, degree: int) -> bool:
    try:
        actual = _degree_in(expr, variable)
        return actual is not None and int(actual) == degree
    except Exception:
        return False


def _specializes_to_numeric_anchor(
    factor: sp.Expr,
    numeric_reference_curve: sp.Expr,
    coupling_sample: Mapping[sp.Symbol, sp.Expr],
    comparison_symbols: set[sp.Symbol],
    moduli_keep_symbols: set[sp.Symbol],
) -> bool:
    """Whether ``factor`` at the numeric coupling equals the anchor up to scale."""
    substitutions = _numeric_anchor_moduli_substitution(
        [factor, numeric_reference_curve],
        moduli_keep_symbols,
    )
    candidate = sp.expand(factor.subs(coupling_sample).subs(substitutions))
    reference = sp.expand(numeric_reference_curve.subs(substitutions))
    if candidate == 0 or reference == 0:
        return False
    ratio = sp.cancel(candidate / reference)
    return not any(ratio.has(symbol) for symbol in comparison_symbols)


def select_factor_by_numeric_anchor(
    eliminant_or_factors: sp.Expr | Iterable[sp.Expr | tuple[sp.Expr, Any]],
    numeric_reference_curve: sp.Expr,
    coupling_sample: Mapping[sp.Symbol, sp.Expr],
    resolvent_var: sp.Symbol,
    *,
    kept_symbols: Iterable[sp.Symbol] = (),
    spectral_parameter: sp.Symbol | None = None,
    target_degree: int | None = None,
) -> sp.Expr | None:
    """Select the symbolic factor whose numeric specialization matches an anchor.

    ``eliminant_or_factors`` may be either the full symbolic eliminant or a list
    of factors, including ``sympy.factor_list``-style ``(factor, multiplicity)``
    entries. Couplings are specialized with ``coupling_sample``. Every remaining
    non-kept symbol is treated as a modulus and assigned a deterministic rational
    value before comparing with ``numeric_reference_curve`` up to a scalar.
    """
    degree = target_degree
    if degree is None:
        try:
            reference_degree = _degree_in(numeric_reference_curve, resolvent_var)
            degree = int(reference_degree) if reference_degree is not None else None
        except Exception:
            degree = None
        if degree is None:
            return None

    extra_kept = set(kept_symbols)
    comparison_symbols = {resolvent_var, *extra_kept}
    if spectral_parameter is not None:
        comparison_symbols.add(spectral_parameter)
    moduli_keep_symbols = comparison_symbols | set(coupling_sample)

    candidates: list[sp.Expr] = []
    if isinstance(eliminant_or_factors, sp.Expr):
        candidates.append(sp.expand(eliminant_or_factors))
    candidates.extend(_factor_entries_from_anchor_input(eliminant_or_factors))

    for factor in candidates:
        if _has_degree(factor, resolvent_var, degree) and _specializes_to_numeric_anchor(
            factor,
            numeric_reference_curve,
            coupling_sample,
            comparison_symbols,
            moduli_keep_symbols,
        ):
            return sp.expand(factor)
    return None


def _target_free_reducer(
    constraints: list[sp.Expr],
    resolvent_var: sp.Symbol,
) -> Callable[[sp.Expr], sp.Expr]:
    """Reduce rows modulo the same ideal regardless of constraint order."""
    variables = _infer_correlator_variables(constraints, resolvent_var)
    if not variables:
        return _expanded

    def priority(var: sp.Symbol) -> tuple[int, int, str]:
        degree = max(int(_degree_in(row, var) or 0) for row in constraints)
        return -degree, -loop_variable_depth(var), str(var)

    variables.sort(key=priority)
    # Construct a basis for the small correlator system only. Potential
    # couplings are coefficients, so this assumes generic parameter values.
    basis = sp.groebner(constraints, *variables, order="lex", domain="EX")
    if list(basis) == [1]:
        raise ValueError("inconsistent target-free correlator constraints")
    parameters = set().union(*(row.free_symbols for row in basis)) - set(variables)

    def reduce_row(expr: sp.Expr) -> sp.Expr:
        if not expr.has(*variables):
            return _expanded(expr)
        others = (expr.free_symbols - set(variables)) | parameters
        gens = [*variables, *canonical_variable_sort(others)]
        space = PolynomialSpace(gens) if all(v.is_commutative for v in gens) else None
        poly = space.to_fmpq_mpoly(expr) if space else None
        divisors = [space.to_fmpq_mpoly(row) for row in basis] if space else []
        if space is None or poly is None or any(divisor is None for divisor in divisors):
            note_sympy_fallback("_target_free_reducer", "the constraint system has non-polynomial coefficients")
            return _expanded(basis.reduce(expr)[1])
        # Each division replaces divisible monomials by lexicographically
        # smaller ones. A later divisor can expose an earlier leading term.
        while True:
            before = poly
            for divisor in divisors:
                poly = poly % divisor
            if poly == before:
                return space.to_expr(poly)

    return reduce_row


def _denominator_target_factors(denominators: list[sp.Expr], resolvent_var: sp.Symbol) -> list[sp.Expr]:
    factors: list[sp.Expr] = []
    for denominator in denominators:
        for factor in _nonconstant_factor_list(denominator):
            if factor.has(resolvent_var):
                factors.append(factor)
    return list(dict.fromkeys(factors))


def _top_diagonal_has_moduli(
    candidate: sp.Expr,
    resolvent_var: sp.Symbol,
    spectral_parameter: sp.Symbol,
) -> dict[int, bool] | None:
    """``{omega power: coefficient has free symbols}`` on the top ``z - omega`` diagonal.

    Read off the terms of an expanded polynomial (Rational times Symbol
    powers): its terms are distinct monomials, so the coefficient of each
    ``omega**a * z**b`` is a nonzero sum of the matching terms, carrying free
    symbols iff one of them carries another symbol. ``None`` for any other
    structure (noncommutative input included) -- the caller then takes the
    ``Poly`` route.
    """
    if candidate == 0 or not candidate.is_commutative:
        return None
    top: int | None = None
    diagonal: dict[int, bool] = {}
    for term in sp.Add.make_args(candidate):
        omega_power = z_power = 0
        has_moduli = False
        for factor in sp.Mul.make_args(term):
            if factor.is_Symbol:
                base, exponent = factor, 1
            elif factor.is_Pow and factor.args[0].is_Symbol and factor.args[1].is_Integer:
                base, exponent = factor.args[0], int(factor.args[1])
            elif factor.is_Rational:
                continue
            else:
                return None
            if base == resolvent_var or base == spectral_parameter:
                if exponent < 0:
                    return None
                if base == resolvent_var:
                    omega_power += exponent
                else:
                    z_power += exponent
            else:
                has_moduli = True
        key = z_power - omega_power
        if top is None or key > top:
            top = key
            diagonal = {omega_power: has_moduli}
        elif key == top:
            diagonal[omega_power] = diagonal.get(omega_power, False) or has_moduli
    return diagonal


def _admits_decaying_branch(
    candidate: sp.Expr,
    resolvent_var: sp.Symbol,
    spectral_parameter: sp.Symbol,
) -> bool:
    """Necessary condition for a curve to carry the physical resolvent branch.

    The resolvent behaves as ``omega ~ C/z`` (``C != 0``) at large ``z``, so on
    a monomial ``z**a * omega**b`` the branch contributes ``z**(a-b)``. The sum
    of coefficients along the highest ``a - b`` diagonal therefore has to vanish
    for some nonzero ``C`` (coefficient ``c_{a,b}`` contributing ``c * C**b``).
    A top diagonal that is a single omega-power with a constant nonzero
    coefficient admits no such root: that factor is a spurious branch (e.g.
    a polynomial solution ``omega = poly(z)``), not the curve.
    """
    diagonal = _top_diagonal_has_moduli(candidate, resolvent_var, spectral_parameter)
    if diagonal is not None:
        # Same rule as below, read off the terms of the expanded candidate.
        if len(diagonal) != 1:
            return True
        return next(iter(diagonal.values()))
    try:
        poly = sp.Poly(candidate, resolvent_var, spectral_parameter)
    except Exception:
        return True
    top: int | None = None
    diagonal: dict[int, sp.Expr] = {}
    for (omega_power, z_power), coeff in poly.terms():
        key = int(z_power) - int(omega_power)
        if top is None or key > top:
            top = key
            diagonal = {int(omega_power): coeff}
        elif key == top:
            diagonal[int(omega_power)] = diagonal.get(int(omega_power), sp.Integer(0)) + coeff
    entries = {power: coeff for power, coeff in diagonal.items() if coeff != 0}
    if len(entries) != 1:
        # empty: degenerate, do not reject; two or more powers: the diagonal
        # polynomial in C has a nonzero root, so a decaying branch can exist.
        return True
    coeff = next(iter(entries.values()))
    # A single surviving power forces C = 0 unless the coefficient itself can
    # vanish for special values of the undetermined correlators.
    return bool(coeff.free_symbols)


def _unit_trace_factor(factor: sp.Expr, omega: sp.Symbol, z: sp.Symbol) -> bool:
    """Check the leading equation at infinity for a unit-normalized trace."""
    space = _polynomial_space(factor.free_symbols | {omega, z})
    poly = space.to_fmpq_mpoly(factor) if space is not None else None
    if poly is not None:
        return matches_resolvent_normalization(poly, space.index[omega], space.index[z])
    # Algebraic coefficients can fall outside the rational polynomial ring.
    note_sympy_fallback("_unit_trace_factor", "the factor has non-rational coefficients")
    t = sp.Dummy("t")
    numerator, _ = sp.together(factor.xreplace({omega: t / z})).as_numer_denom()
    try:
        leading = sp.Poly(numerator, z).LC()
    except sp.PolynomialError:
        return False
    return sp.cancel(leading.subs(t, 1)) == 0


def _spectral_target_factor_candidates(
    target_factors: list[sp.Expr],
    resolvent_var: sp.Symbol,
    spectral_parameter: sp.Symbol | None = None,
) -> list[sp.Expr]:
    """Prefer a unique normalized component before the generic algebraic ranking."""
    target_factors = [_expanded(factor) for factor in target_factors if factor.has(resolvent_var)]
    if len(target_factors) <= 1:
        return target_factors
    if spectral_parameter is not None:
        normalized = [
            factor for factor in target_factors if _unit_trace_factor(factor, resolvent_var, spectral_parameter)
        ]
        if normalized:
            # Multiple branches can have the same normalization. Degree alone
            # cannot identify a physical solution in that case.
            return normalized if len(normalized) == 1 else []

    # General elimination also accepts algebraic problems with no 1/z branch.
    degrees = [_degree_in(factor, resolvent_var) for factor in target_factors]
    max_degree = max(degrees)
    highest = [factor for factor, degree in zip(target_factors, degrees, strict=True) if degree == max_degree]
    if len(highest) == 1:
        return highest

    correlator_symbols = set(_infer_correlator_variables(highest, resolvent_var))
    correlator_highest = [factor for factor in highest if factor.free_symbols & correlator_symbols]
    return correlator_highest if len(correlator_highest) == 1 else []


def _common_target_factors(
    eliminated: list[tuple[int, sp.Expr]],
    resolvent_var: sp.Symbol,
    denominator_factors: list[sp.Expr] | None,
    spectral_parameter: sp.Symbol | None,
) -> tuple[list[sp.Expr], list[int], Callable[[sp.Expr], sp.Expr]]:
    """Intersect irreducible components over the generic coefficient field.

    A relation and a multiple of it impose the same constraint as the relation
    alone. Ranking factors within individual rows first loses that invariance.
    Keep the source rows that narrow the intersection, including modulus rules.
    """
    removable = _denominator_target_factors(denominator_factors or [], resolvent_var)
    constraints = []
    sources = []
    rows = []
    for idx, expr in eliminated:
        if removable:
            expr = _remove_divisible_factors(expr, removable, resolvent_var)
        if spectral_parameter is not None and expr.has(resolvent_var) and not expr.has(spectral_parameter):
            # A normalized resolvent is nonzero. A row omega**k * F(moduli)
            # therefore constrains the moduli alone. Such rows can arise
            # after linear elimination in a model with broken symmetry.
            factors = _nonconstant_factor_list(expr)
            if resolvent_var in factors and _infer_correlator_variables(factors, resolvent_var):
                expr = _remove_divisible_factors(expr, [resolvent_var], resolvent_var)
        if expr.has(resolvent_var):
            rows.append((idx, expr))
        elif expr != 0 and _infer_correlator_variables([expr], resolvent_var):
            # A product vanishes without each factor vanishing. Only an
            # independent target-free row supplies a modulus constraint.
            factors = _nonconstant_factor_list(expr)
            constraints.append(factors[0] if len(factors) == 1 else expr)
            sources.append(idx)

    if not rows:
        return [], [], _expanded
    reduce_row = _target_free_reducer(constraints, resolvent_var)
    factored = []
    for idx, expr in rows:
        candidate = reduce_row(expr)
        if candidate == 0:
            continue
        candidate = _primitive_polynomial_expr(candidate, resolvent_var)
        factors = {
            _canonical_sign(factor): factor
            for factor in _nonconstant_factor_list(candidate)
            if factor.has(resolvent_var)
        }
        if not factors:
            raise ValueError("elimination left a nonzero constraint independent of the resolvent")
        factored.append((idx, factors))
    if not factored:
        return [], [], _expanded

    # Start with the most restrictive row, so redundant multiples do not
    # enter the reported support when a row already isolates the component.
    factored.sort(key=lambda row: len(row[1]))
    first, common = factored[0]
    sources.append(first)
    for idx, factors in factored[1:]:
        if common.keys() <= factors.keys():
            continue
        common = {key: value for key, value in common.items() if key in factors}
        if not common:
            raise ValueError("direct constraints have no common spectral factor over the coefficient field")
        sources.append(idx)
    return list(common.values()), sorted(sources), reduce_row


def _select_spectral_polynomial_candidate_from_eliminated(
    eliminated: list[tuple[int, sp.Expr]],
    resolvent_var: sp.Symbol,
    *,
    spectral_parameter: sp.Symbol | None = None,
    denominator_factors: list[sp.Expr] | None = None,
    simplify_result: bool = True,
) -> tuple[sp.Expr, list[int]]:
    common, sources, _ = _common_target_factors(eliminated, resolvent_var, denominator_factors, spectral_parameter)
    if not common:
        raise ValueError("elimination produced no constraint containing the resolvent variable")
    candidates = _spectral_target_factor_candidates(common, resolvent_var, spectral_parameter)
    if not candidates:
        raise ValueError("elimination produced no unambiguous spectral factor")
    factor = _primitive_polynomial_expr(candidates[0], resolvent_var)
    return (_expanded(sp.factor(factor)) if simplify_result else factor), sources
