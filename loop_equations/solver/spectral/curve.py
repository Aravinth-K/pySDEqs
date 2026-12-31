from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import flint
import sympy as sp

from ...variables import canonical_variable_sort, is_expanded_polynomial, loop_symbol
from .._flint_backend import note_sympy_fallback
from ..common.normalize import _expanded
from ..poly_bridge import PolynomialSpace, Terms, primitive
from .resultant import _degree_in


@dataclass
class ResolventCurveAnalysis:
    """Basic diagnostics for a resolvent spectral curve."""

    degree_omega: int | None
    degree_z: int | None
    moduli: list[str] = field(default_factory=list)
    has_decaying_branch: bool = False
    moments: list[sp.Expr] | None = None
    moduli_free_moments: list[sp.Expr] = field(default_factory=list)


@dataclass
class PlaneCurveAffineNormalization:
    """Plane-curve polynomial after an affine shift/scale of its coordinates."""

    curve: sp.Expr
    substitutions: dict[sp.Symbol, sp.Expr]
    inverse_substitutions: dict[sp.Symbol, sp.Expr]
    diagnostics: dict[str, object] = field(default_factory=dict)


def normalize_polynomial_leading_coefficient(
    polynomial: sp.Expr,
    variables: Sequence[sp.Symbol],
    *,
    leading_coefficient: sp.Expr = 1,
) -> sp.Expr:
    """Scale a polynomial so the highest-exponent term has the requested coefficient."""

    expr = sp.sympify(polynomial)
    variables = tuple(variables)
    others = canonical_variable_sort(expr.free_symbols - set(variables))
    rational = _rational_terms(expr, (*variables, *others)) if variables else None
    if rational is not None:
        return _normalize_rational_leading_coefficient(expr, *rational, len(variables), leading_coefficient)

    expr = sp.expand(expr)
    if expr == 0:
        return expr

    try:
        poly = sp.Poly(expr, *variables, domain="EX")
    except Exception:
        return expr

    terms = poly.terms()
    if not terms:
        return expr

    _, current = max(
        terms,
        key=lambda term: (max(term[0]), sum(term[0]), tuple(term[0])),
    )
    if current == 0:
        return expr
    return sp.expand(expr * sp.sympify(leading_coefficient) / current)


def _normalize_rational_leading_coefficient(
    expr: sp.Expr,
    space: PolynomialSpace,
    terms: Terms,
    variable_count: int,
    leading_coefficient: sp.Expr,
) -> sp.Expr:
    """:func:`normalize_polynomial_leading_coefficient` for a sum of rational monomials.

    ``terms`` are those of ``expr`` over ``space`` = ``(*variables, *others)``.
    The ``EX`` ``Poly`` in the variables alone keys each variable monomial to
    the sum of its terms' remaining factors; the same sums are read off the
    terms -- the leading one as the identical canonical ``Add`` -- without the
    slow ``EX`` domain. A leading coefficient ``c*M`` (``c`` rational, ``M`` a
    monomial in the other symbols such as ``t3**k``, or 1) with a rational
    target ``lc`` scales every term by ``lc/c`` and divides it by ``M``: the
    canonical expansion of ``expr * lc / (c*M)``, built by the bridge.
    """
    if not terms:
        return expr
    by_variable_monomial: dict[tuple[int, ...], dict[tuple[int, ...], Any]] = {}
    for monomial, coefficient in terms.items():
        by_variable_monomial.setdefault(monomial[:variable_count], {})[monomial[variable_count:]] = coefficient
    leading = max(by_variable_monomial, key=lambda monomial: (max(monomial), sum(monomial), monomial))
    leading_parts = by_variable_monomial[leading]
    current = PolynomialSpace(space.gens[variable_count:]).to_expr(leading_parts)
    if current == 0:
        return expr
    target = sp.sympify(leading_coefficient)
    if len(leading_parts) != 1 or not target.is_Rational:
        return sp.expand(expr * target / current)
    ((divisor, constant),) = leading_parts.items()
    factor = target / constant
    return space.to_expr(
        {monomial: coefficient * factor for monomial, coefficient in terms.items()},
        monomial_denominator=(0,) * variable_count + divisor,
    )


def affine_normalize_plane_curve(
    curve: sp.Expr,
    x: sp.Symbol,
    y: sp.Symbol,
    *,
    point: Mapping[sp.Symbol, sp.Expr],
    x_scale: sp.Expr,
    y_scale: sp.Expr | None = None,
    normalized_variables: Sequence[sp.Symbol] | None = None,
    substitutions: Mapping[sp.Symbol, sp.Expr] | None = None,
    primitive: bool = True,
    monic: bool = False,
) -> PlaneCurveAffineNormalization:
    """Shift and scale a plane curve around a chosen point.

    The normalized variables ``X, Y`` are defined by

    ``x = x0 + x_scale*X`` and ``y = y0 + y_scale*Y``.

    This is useful near a critical point where the natural local coordinates
    have large algebraic offsets/scales, but the translated curve has small
    rational coefficients.
    """

    if x not in point or y not in point:
        raise ValueError("point must include x and y")
    if x_scale == 0:
        raise ValueError("x_scale must be nonzero")
    y_scale_expr = x_scale if y_scale is None else y_scale
    if y_scale_expr == 0:
        raise ValueError("y_scale must be nonzero")

    if normalized_variables is None:
        normalized_x, normalized_y = sp.symbols("X Y")
    else:
        if len(normalized_variables) != 2:
            raise ValueError("normalized_variables must contain exactly two symbols")
        normalized_x, normalized_y = normalized_variables

    base_rules = dict(substitutions or {})
    transform_rules = {
        x: sp.sympify(point[x]) + sp.sympify(x_scale) * normalized_x,
        y: sp.sympify(point[y]) + sp.sympify(y_scale_expr) * normalized_y,
    }
    inverse_rules = {
        normalized_x: (x - sp.sympify(point[x])) / sp.sympify(x_scale),
        normalized_y: (y - sp.sympify(point[y])) / sp.sympify(y_scale_expr),
    }

    normalized = sp.expand(sp.sympify(curve).xreplace(base_rules).xreplace(transform_rules))
    if primitive:
        normalized = _primitive_expr(normalized, (normalized_x, normalized_y))
    if monic:
        normalized = normalize_polynomial_leading_coefficient(normalized, (normalized_x, normalized_y))

    return PlaneCurveAffineNormalization(
        curve=normalized,
        substitutions=transform_rules,
        inverse_substitutions=inverse_rules,
        diagnostics={
            "primitive": primitive,
            "monic": monic,
            "x_scale": sp.sympify(x_scale),
            "y_scale": sp.sympify(y_scale_expr),
        },
    )


def omega_polynomial_to_g_curve(
    polynomial: sp.Expr,
    *,
    omega_var: sp.Symbol | None = None,
    spectral_parameter: sp.Symbol | None = None,
    x: sp.Symbol | None = None,
    y: sp.Symbol | None = None,
    t2: sp.Expr | None = None,
    t3: sp.Expr | None = None,
    primitive: bool = True,
    monic: bool = False,
    monic_variables: Sequence[sp.Symbol] | None = None,
) -> sp.Expr:
    """Convert ``P(x, omega(x)) == 0`` to ``F(x, y) == 0``.

    The convention is

    ``y = G_1^0(x) = t3*x**2 + t2*x - omega(x)``.

    Therefore ``omega(x) = t3*x**2 + t2*x - y`` and
    ``F(x, y) = P(x, t3*x**2 + t2*x - y)``.
    """

    omega = omega_var or loop_symbol("omega")
    z = spectral_parameter or sp.Symbol("z")
    x_symbol = x or sp.Symbol("x")
    y_symbol = y or sp.Symbol("y")
    t2_expr = t2 if t2 is not None else sp.Symbol("t2")
    t3_expr = t3 if t3 is not None else sp.Symbol("t3")

    replacements = {
        omega: t3_expr * x_symbol**2 + t2_expr * x_symbol - y_symbol,
    }
    if z != x_symbol:
        replacements[z] = x_symbol

    normalized_curve = sp.expand(sp.sympify(polynomial).xreplace(replacements))
    if primitive:
        normalized_curve = _primitive_expr(normalized_curve, (y_symbol, x_symbol))
    if not monic:
        return normalized_curve

    variables = tuple(monic_variables or (x_symbol, y_symbol))
    return normalize_polynomial_leading_coefficient(normalized_curve, variables)


def decaying_resolvent_moments(
    curve: sp.Expr,
    z: sp.Symbol,
    omega: sp.Symbol,
    order: int,
) -> list[sp.Expr] | None:
    """Resolvent moments from the decaying branch ``omega = 1/z + m1/z^2 + ...``.

    Solves ``P(z, omega) = 0`` order by order in ``t = 1/z`` for the series
    ``omega = t + m_1 t^2 + m_2 t^3 + ...`` (leading coefficient fixed to 1, the
    physical normalization ``<tr 1/(z-A)> ~ 1/z``). Returns ``[m_1, ...,
    m_order]`` (each possibly an expression in the free moduli), or ``None`` if
    the curve admits no such leading-1 decaying branch.

    The usual case -- a simple branch of a curve over ``QQ[moduli]`` whose pivot
    is a monomial in the moduli (a constant for numeric couplings, ``c*g**k`` for a
    symbolic coupling ``g``) -- is solved exactly by power-series Newton iteration
    in FLINT with the moduli kept as generators (:func:`_simple_branch_moments`,
    seconds-to-minutes of SymPy work down to milliseconds). Every other case
    (non-rational or non-polynomial coefficients, a non-simple branch, a pivot
    that is not a monomial) runs the order-by-order SymPy solve
    (:func:`_order_by_order_moments`), announced by
    :func:`~loop_equations.solver._flint_backend.note_sympy_fallback` because it
    can be orders of magnitude slower.
    """
    if order >= 1:
        try:
            return _simple_branch_moments(curve, z, omega, order)
        except _NotASimpleRationalBranch as reason:
            declined = str(reason)
        note_sympy_fallback(
            "decaying_resolvent_moments",
            f"the exact series path does not apply: {declined}",
            "the order-by-order SymPy solve",
        )
    return _order_by_order_moments(curve, z, omega, order)


class _NotASimpleRationalBranch(Exception):
    """The exact FLINT series path does not apply; the message says why."""


def _simple_branch_moments(
    curve: sp.Expr,
    z: sp.Symbol,
    omega: sp.Symbol,
    order: int,
) -> list[sp.Expr] | None:
    """Moments of a simple leading-1 decaying branch, by exact power-series Newton in FLINT.

    With ``t = 1/z`` and ``omega = t*v``, ``H(t, v) = t^(D-p) * P(1/t, t*v)`` (``D`` the
    top ``z``-power, ``p`` the lowest resulting ``t``-power) is a polynomial over
    ``QQ[moduli]``, and the leading-1 branch is its root ``v = 1 + m_1 t + m_2 t^2 + ...``.
    In the order-by-order solve the lowest equation is ``H(0, 1)`` and the one ``k``
    powers up is ``H_v(0, 1)*m_k + (lower moments)`` -- a monomial of the moduli-free
    weight ``k`` cannot hold a higher moment. Hence:

    * ``H(0, 1) != 0``: no leading-1 branch, ``None`` (a constraint with no unknown left);
    * ``H_v(0, 1) = c*M``, ``c`` a nonzero rational and ``M`` a monomial in the moduli:
      each ``m_k`` is solved linearly with that pivot, so the moments are the unique
      root's coefficients -- Laurent polynomials in the moduli (powers of ``1/M``;
      plain polynomials when ``M = 1``), whose expanded form is canonical. Newton's
      iteration produces them exactly in ``QQ[t, moduli, u]/(M*u - 1)``, truncated
      mod ``t^(order+1)``.

    Any other shape raises :class:`_NotASimpleRationalBranch`: a vanishing pivot (the
    order-by-order solve's ``roots[0]`` then picks the branch) or a pivot that is not
    a monomial (the moments are rational functions whose expanded form follows
    ``sp.solve``) is left to that solve.
    """
    moduli, terms = _laurent_terms(curve, z, omega)
    if not terms:
        raise _NotASimpleRationalBranch("zero curve")
    top_z = max(z_exp for z_exp, _, _ in terms)
    lowest = min(top_z - z_exp + omega_exp for z_exp, omega_exp, _ in terms)

    # Generators (t, moduli..., u), u = 1/M once the pivot c*M is known. Positional
    # names: str-named contexts would merge same-name symbols.
    ctx = flint.fmpq_mpoly_ctx.get(("t", *(f"x{index}" for index in range(len(moduli))), "u"), "lex")
    t = ctx.gens()[0]
    columns: dict[int, dict[tuple[int, ...], Any]] = {}
    for (z_exp, omega_exp, moduli_exps), value in terms.items():
        monomial = (top_z - z_exp + omega_exp - lowest, *moduli_exps, 0)
        columns.setdefault(omega_exp, {})[monomial] = flint.fmpq(int(value.p), int(value.q))
    coefficients = [ctx.from_dict(columns.get(power, {})) for power in range(max(columns) + 1)]

    at_origin = [divmod(coefficient, t)[1] for coefficient in coefficients]
    if not sum(at_origin[1:], at_origin[0]).is_zero():
        return None
    pivot = sum((power * value for power, value in enumerate(at_origin)), ctx.from_dict({}))
    if pivot.is_zero():
        raise _NotASimpleRationalBranch("non-simple decaying branch")
    pivot_terms = pivot.to_dict()
    if len(pivot_terms) != 1:
        raise _NotASimpleRationalBranch("branch pivot is not a monomial in the moduli")
    ((pivot_exponents, pivot_coefficient),) = pivot_terms.items()
    pivot_monomial = pivot_exponents[1:-1]  # its t and u exponents are 0
    # 1/(c*M) = u/c; a constant pivot (M = 1) never brings in u.
    inverse_exponents = (0, *(0 for _ in moduli), 1 if any(pivot_monomial) else 0)
    inverse_pivot = ctx.from_dict({inverse_exponents: 1 / pivot_coefficient})
    to_normal_form = _monomial_inverse_normal_form(pivot_monomial)

    def trim(series: Any, precision: int) -> Any:
        """``series mod t^precision`` (the remainder by a monomial keeps exactly the
        lower terms), in normal form modulo ``M*u - 1``."""
        return to_normal_form(divmod(series, t**precision)[1])

    precision = order + 1  # v mod t^(order+1) carries m_1 .. m_order
    branch = ctx.constant(1)
    known = 1
    while known < precision:  # Newton doubles the number of exact coefficients
        known = min(2 * known, precision)
        value, slope = _horner_with_derivative(coefficients, branch, trim, known)
        branch = trim(branch - value * _series_inverse(slope, inverse_pivot, trim, known), known)

    by_power: list[dict[tuple[int, ...], Any]] = [{} for _ in range(precision)]
    for (t_exp, *moduli_exps, u_exp), value in branch.to_dict().items():
        # x^a u^j stands for x^(a - j*pivot_monomial); the normal form makes it unique.
        by_power[t_exp][tuple(exp - u_exp * m for exp, m in zip(moduli_exps, pivot_monomial, strict=True))] = value
    moduli_space = PolynomialSpace(moduli)
    return [moduli_space.to_expr(by_power[k]) for k in range(1, precision)]


def _laurent_terms(
    curve: sp.Expr,
    z: sp.Symbol,
    omega: sp.Symbol,
) -> tuple[list[sp.Symbol], dict[tuple[int, int, tuple[int, ...]], sp.Rational]]:
    """``(moduli, {(z_exp, omega_exp, moduli_exps): coefficient})`` of a curve over ``QQ``.

    The curve must be a Laurent polynomial in ``z`` with polynomial dependence on
    ``omega`` and the remaining symbols (the moduli), read off by the bridge;
    anything else raises :class:`_NotASimpleRationalBranch`.
    """
    expanded = _expanded(curve)
    moduli = sorted(expanded.free_symbols - {z, omega}, key=sp.default_sort_key)
    try:
        space = PolynomialSpace((z, omega, *moduli))
    except (TypeError, ValueError) as error:  # e.g. an Indexed or noncommutative modulus
        raise _NotASimpleRationalBranch(f"unsupported generator ({error})") from None
    terms = space.terms(expanded, laurent=True)
    if terms is None:
        raise _NotASimpleRationalBranch("not a Laurent polynomial over QQ in z, omega and the moduli")
    if any(exponent < 0 for monomial in terms for exponent in monomial[1:]):
        raise _NotASimpleRationalBranch("a negative power of omega or a modulus")
    return moduli, {(monomial[0], monomial[1], monomial[2:]): value for monomial, value in terms.items()}


def _monomial_inverse_normal_form(monomial: Sequence[int]) -> Callable[[Any], Any]:
    """Normal form modulo ``M*u - 1`` (``M = x^monomial``, ``u`` the last generator).

    Each term ``t^i x^a u^j`` trades ``M*u`` for 1 while both are there, so every
    Laurent monomial ``x^(a - j*monomial)`` keeps exactly one representative.
    """
    support = [(index, exponent) for index, exponent in enumerate(monomial) if exponent]
    if not support:
        return lambda series: series

    def to_normal_form(series: Any) -> Any:
        reduced: dict[tuple[int, ...], Any] = {}
        for (t_exp, *moduli_exps, u_exp), value in series.to_dict().items():
            cancel = min(u_exp, *(moduli_exps[index] // exponent for index, exponent in support))
            for index, exponent in support:
                moduli_exps[index] -= cancel * exponent
            key = (t_exp, *moduli_exps, u_exp - cancel)
            reduced[key] = reduced[key] + value if key in reduced else value
        return series.context().from_dict({key: value for key, value in reduced.items() if value != 0})

    return to_normal_form


def _horner_with_derivative(
    coefficients: list[Any],
    point: Any,
    trim: Callable[[Any, int], Any],
    precision: int,
) -> tuple[Any, Any]:
    """``(sum_j c_j point^j, sum_j j c_j point^(j-1))``, trimmed to ``precision``."""
    value = trim(coefficients[-1], precision)
    slope = value.context().from_dict({})
    for coefficient in reversed(coefficients[:-1]):
        slope = trim(slope * point + value, precision)
        value = trim(value * point + coefficient, precision)
    return value, slope


def _series_inverse(series: Any, inverse_at_origin: Any, trim: Callable[[Any, int], Any], precision: int) -> Any:
    """``1/series`` trimmed to ``precision``, by Newton doubling from ``1/series(0)``."""
    inverse = inverse_at_origin
    known = 1
    while known < precision:
        known = min(2 * known, precision)
        inverse = trim(inverse * (2 - trim(series * inverse, known)), known)
    return inverse


def _order_by_order_moments(
    curve: sp.Expr,
    z: sp.Symbol,
    omega: sp.Symbol,
    order: int,
) -> list[sp.Expr] | None:
    """The general SymPy route: peel ``P(1/t, t + sum m_k t^(k+1))`` one ``t``-power at a time.

    The first equation that involves the next moment is solved for it
    (``roots[0]`` of :func:`sympy.solve`, which decides a non-simple branch); a
    nonzero equation with no unknown left means there is no leading-1 branch.
    """
    t = sp.Symbol("_t_closure", positive=True)
    coeffs = sp.symbols(f"_m1:{order + 2}_closure")
    series = t + sum(coeffs[k] * t ** (k + 2) for k in range(order))

    poly = sp.expand(curve.subs({z: 1 / t, omega: series}))
    poly = sp.together(poly)
    numerator, _ = sp.fraction(poly)
    numerator = sp.expand(numerator)
    poly_t = sp.Poly(numerator, t)

    # Order the equations by ascending power of t and peel off one moment at a time.
    powers = sorted(poly_t.monoms(), key=lambda monomial: monomial[0])
    moments: list[sp.Expr] = []
    solved: dict[sp.Symbol, sp.Expr] = {}
    for k in range(order):
        target = coeffs[k]
        equation_solved = False
        for (power,) in powers:
            equation = sp.expand(poly_t.coeff_monomial(t**power).xreplace(solved))
            if equation == 0:
                continue
            if not equation.has(target):
                # Lowest non-trivial equation does not yet involve the next moment.
                if not any(equation.has(c) for c in coeffs[k:]):
                    # A pure constraint with no remaining unknowns: inconsistent
                    # leading-1 branch (e.g. degree-1 collapse with wrong leading).
                    return None
                continue
            roots = sp.solve(equation, target, dict=False)
            if not roots:
                return None
            solved[target] = sp.expand(roots[0].xreplace(solved))
            moments.append(solved[target])
            equation_solved = True
            break
        if not equation_solved:
            return None
    return [sp.expand(m.xreplace(solved)) for m in moments]


def moduli_free_prefix(moments: list[sp.Expr] | None, keep_symbols: set[sp.Symbol]) -> list[sp.Expr]:
    """Leading moments that are free of moduli (constants / functions of kept symbols)."""
    if not moments:
        return []
    prefix: list[sp.Expr] = []
    for moment in moments:
        moment_expr = sp.sympify(moment)
        extra = moment_expr.free_symbols - keep_symbols
        if extra:
            break
        prefix.append(sp.expand(moment_expr))
    return prefix


def analyze_resolvent_curve(
    curve: sp.Expr | None,
    z: sp.Symbol,
    omega: sp.Symbol,
    *,
    keep_symbols: set[sp.Symbol] | None = None,
    moment_order: int = 6,
    degree_omega: int | None = None,
    degree_z: int | None = None,
    compute_missing_degrees: bool = True,
) -> ResolventCurveAnalysis:
    """Return degree, modulus, and decaying-branch diagnostics for a resolvent curve."""
    keep = set(keep_symbols) if keep_symbols is not None else {z, omega}
    omega_degree = _coerce_degree(degree_omega)
    z_degree = _coerce_degree(degree_z)
    if curve is None:
        return ResolventCurveAnalysis(degree_omega=omega_degree, degree_z=z_degree)

    curve_expr = sp.sympify(curve)
    if compute_missing_degrees and omega_degree is None:
        omega_degree = _safe_degree(curve_expr, omega)
    if compute_missing_degrees and z_degree is None:
        z_degree = _safe_degree(curve_expr, z)

    moduli: list[str] = []
    moments: list[sp.Expr] | None = None
    moduli_free_moments: list[sp.Expr] = []
    if omega_degree is not None and omega_degree >= 1:
        moduli = sorted(str(symbol) for symbol in (curve_expr.free_symbols - keep))
        moments = decaying_resolvent_moments(curve_expr, z, omega, moment_order)
        moduli_free_moments = moduli_free_prefix(moments, keep)

    return ResolventCurveAnalysis(
        degree_omega=omega_degree,
        degree_z=z_degree,
        moduli=moduli,
        has_decaying_branch=moments is not None,
        moments=moments,
        moduli_free_moments=moduli_free_moments,
    )


def _coerce_degree(degree: int | None) -> int | None:
    if degree is None or degree == -sp.oo:
        return None
    try:
        return int(degree)
    except (TypeError, ValueError):
        return None


def _safe_degree(expr: sp.Expr, symbol: sp.Symbol) -> int | None:
    """Degree of ``expr`` in ``symbol`` (:func:`~.resultant._degree_in`); ``None`` for zero or a non-polynomial."""
    try:
        return _coerce_degree(_degree_in(expr, symbol))
    except Exception:
        return None


def _approximate_root(root: sp.CRootOf, digits: int) -> sp.Expr:
    """``root`` to ``digits`` digits by ``eval_approx`` (mpmath Newton in its isolating interval).

    ``evalf`` refines the exact isolating interval instead, which takes seconds
    per complex root of a quintic for the same digits; it stays as the fallback
    for when mpmath does not converge.
    """
    try:
        return root.eval_approx(digits)
    except Exception:
        return root.evalf(digits)


def _rational_terms(expr: sp.Expr, gens: Sequence[sp.Symbol]) -> tuple[PolynomialSpace, Terms] | None:
    """``(space, terms)`` of ``expr`` over ``gens`` when it is a canonical sum of rational monomials, else ``None``."""
    if not is_expanded_polynomial(expr):
        return None
    try:
        space = PolynomialSpace(gens)
    except (TypeError, ValueError):  # a repeated or non-Symbol generator
        return None
    terms = space.terms(expr)
    return None if terms is None else (space, terms)  # (None: a symbol outside ``gens``)


def _primitive_expr(expr: sp.Expr, gens: Sequence[sp.Symbol] | None = None) -> sp.Expr:
    """The expanded primitive (denominator- and content-cleared) numerator of ``expr``.

    A sum of rational monomials (resultants, substituted curves) is read straight
    off its terms: ``together`` would only scale it by a positive rational,
    which its primitive part (built canonically by the bridge) ignores.
    Otherwise a numerator with rational coefficients takes ONE ``QQ``
    ``Poly.primitive``: the same integer polynomial, sign kept, as the general
    route below, without its slow ``EX`` domain. Algebraic coefficients
    (``sqrt(47)`` couplings) keep that ``EX`` route verbatim -- an auto-domain
    ``Poly`` would build ``ZZ[sqrt(.)]`` rings whose ``clear_denoms`` differs;
    ``gens`` are its polynomial generators (default: every free symbol,
    canonically sorted).
    """
    expr = sp.sympify(expr)
    symbols = tuple(canonical_variable_sort(expr.free_symbols))
    rational = _rational_terms(expr, symbols) if symbols else None
    if rational is not None:
        space, terms = rational
        return space.to_expr(primitive(terms)[1])
    numerator, _ = sp.fraction(sp.together(expr))
    symbols = tuple(canonical_variable_sort(numerator.free_symbols))
    if gens is None:
        if not symbols:
            return sp.expand(numerator)
        gens = symbols
    try:
        # (QQ would silently rationalize a Float, which the EX route keeps.)
        rational = None if numerator.has(sp.Float) else sp.Poly(numerator, *symbols, domain=sp.QQ)
    except Exception:
        rational = None  # algebraic / non-polynomial coefficients
    if rational is not None:
        # A constant numerator is returned as is, exactly like the EX route (where
        # ``sp.primitive`` of a constant raises into its fallback).
        return sp.expand(numerator) if rational.is_ground else sp.expand(rational.primitive()[1].as_expr())
    try:
        poly = sp.Poly(numerator, *gens, domain="EX")
        _, cleared = poly.clear_denoms()
        return sp.expand(sp.primitive(cleared.as_expr())[1])
    except Exception:
        return sp.expand(numerator)
