from __future__ import annotations

from typing import Any

import sympy as sp
from sympy.core.add import _addsort

from ...results import SpectralPolynomialResult
from ...variables import (
    expression_loop_symbols,
    expression_symbols,
    is_expanded_polynomial,
)
from .._flint_backend import note_sympy_fallback
from ..common import (
    NoSpectralEquationsError,
    _has_invalid_values,
    _resolvent_symbol_from_variable,
    _ResultantNoCandidate,
    _structured_loop_symbols,
    normalize_equation_list_with_indices,
)
from ..poly_bridge import PolynomialSpace, clear_denominators
from .candidate import (
    _admits_decaying_branch,
    _common_target_factors,
    _denominator_target_factors,
    _select_spectral_polynomial_candidate_from_eliminated,
    _spectral_target_factor_candidates,
)
from .correlator_rules import _resultant_derived_correlator_rules
from .resultant import (
    _MAX_RESULTANT_PARTNERS,
    _canonical_sign,
    _count_ops,
    _degree_in,
    _exact_fraction,
    _fast_resultant,
    _nonconstant_factor_list,
    _polynomial_space,
    _primitive_integer_part,
    _primitive_polynomial_expr,
    _resultant_pair_order,
    _substituted_cleared_numerators,
)


def _canonical_add(terms: list[sp.Expr]) -> sp.Expr:
    """``sp.Add(*terms)`` for distinct canonical monomials (at most one Number) and products.

    Nothing combines, so ``Add.flatten`` would only sort: the Number first,
    then the rest in ``_addsort`` order -- built here without re-flattening.
    """
    numbers = [term for term in terms if term.is_Number]
    rest = [term for term in terms if not term.is_Number]
    _addsort(rest)
    args = numbers + rest
    if not args:
        return sp.S.Zero
    return args[0] if len(args) == 1 else sp.Add._from_args(args)


def _linear_split(equation: sp.Expr, aux_index: dict[sp.Symbol, int]) -> tuple[list[sp.Expr], sp.Expr] | None:
    """``([sp.expand(equation.coeff(v)) for v in aux], sp.expand(equation.xreplace({v: 0})))`` in one pass.

    For a canonical expanded equation whose terms carry at most one auxiliary,
    as a plain factor: ``coeff(v)`` collects the terms with the factor ``v``
    with ``v`` removed, and setting the auxiliaries to zero keeps the terms
    without any. What is left of a canonical term is canonical and distinct
    terms stay distinct, so both are assembled as SymPy would build them.
    ``None`` for any other shape.
    """
    if not is_expanded_polynomial(equation, laurent=True):
        return None
    rows: list[list[sp.Expr]] = [[] for _ in aux_index]
    free_terms: list[sp.Expr] = []
    for term in sp.Add.make_args(equation):
        factors = term.args if term.is_Mul else (term,)
        found = None
        for position, factor in enumerate(factors):
            if factor in aux_index:
                if found is not None:
                    return None
                found = position
            elif factor.is_Pow and factor.args[0] in aux_index:
                return None
        if found is None:
            free_terms.append(term)
            continue
        others = factors[:found] + factors[found + 1 :]
        rows[aux_index[factors[found]]].append(
            sp.Mul._from_args(others) if len(others) > 1 else others[0] if others else sp.S.One
        )
    return [_canonical_add(row) for row in rows], _canonical_add(free_terms)


def _collect_powers(polynomial: sp.Expr, variable: sp.Symbol) -> sp.Expr:
    """``sp.collect(polynomial, variable)`` for an expanded (Laurent) polynomial.

    ``collect`` re-parses every term and factor (recursively, with pattern
    matching) only to group the terms by their power of ``variable``; on a
    curve-sized polynomial that is seconds to tens of seconds. For a
    canonical sum of Rational x Symbol-power terms (:func:`is_expanded_polynomial`)
    the grouping is read off the factors and the result built exactly as
    ``collect`` builds it -- ``Add(*[variable**k * Add(*rest_k)])`` with the
    ``variable``-free terms at top level. The pieces are canonical already
    (what is left of a canonical Mul without its ``variable`` factor is still
    sorted; distinct monomials never combine), so they are assembled without
    re-flattening. Anything else is collected by ``collect`` itself.
    """
    if not is_expanded_polynomial(polynomial, laurent=True):
        note_sympy_fallback("_collect_powers", "the polynomial is not an expanded sum of monomials")
        return sp.collect(polynomial, variable)
    groups: dict[int, list[sp.Expr]] = {}
    free_terms: list[sp.Expr] = []
    for term in sp.Add.make_args(polynomial):
        power = 0
        others: list[sp.Expr] = []
        for factor in sp.Mul.make_args(term):
            if factor == variable:
                power += 1
            elif factor.is_Pow and factor.base == variable:
                power += int(factor.exp)
            else:
                others.append(factor)
        if not power:
            free_terms.append(term)
        elif len(others) > 1:
            groups.setdefault(power, []).append(sp.Mul._from_args(others))
        else:
            groups.setdefault(power, []).append(others[0] if others else sp.S.One)
    products = [sp.Mul(variable**power, _canonical_add(rest)) for power, rest in groups.items()]
    return _canonical_add(products + free_terms)


def _highest_degree_fewest_ops(items: list[tuple[int, sp.Expr]]) -> tuple[int, sp.Expr]:
    """``min(items, key=(-degree, count_ops))``, counting ops only to break a degree tie."""
    top_degree = max(degree for degree, _ in items)
    top = [item for item in items if item[0] == top_degree]
    if len(top) == 1:
        return top[0]
    return min(top, key=lambda item: _count_ops(item[1]))


def _one_variable_resultant_eliminate(
    equations: list[sp.Expr],
    eliminate_var: sp.Symbol,
    resolvent_var: sp.Symbol,
    *,
    simplify_result: bool = True,
    correlator_variables: list[sp.Symbol] | None = None,
    spectral_parameter: sp.Symbol | None = None,
    denominator_factors: list[sp.Expr] | None = None,
    prefer_probe_degree: bool = False,
) -> SpectralPolynomialResult:
    """Eliminate one auxiliary by the resultant of the most promising equation pair.

    Test pairs in :func:`_resultant_pair_order` against any direct target
    constraints. Prefer the first compatible factor that admits a decaying
    branch. Return the expanded candidate for collection by the caller.
    """
    pairs_tested = 0
    last_error: Exception | None = None
    raw_resultants: list[sp.Expr] = []
    fallback_candidate: tuple[sp.Expr, int, int, int] | None = None
    parameter_required = spectral_parameter is not None and any(eq.has(spectral_parameter) for eq in equations)
    direct_candidates = [(i, eq) for i, eq in enumerate(equations, 1) if not eq.has(eliminate_var)]
    direct_factors, direct_sources, reduce_row = _common_target_factors(
        direct_candidates, resolvent_var, denominator_factors, spectral_parameter
    )
    allowed = {_canonical_sign(factor) for factor in direct_factors}
    excluded = {_canonical_sign(f) for f in _denominator_target_factors(denominator_factors or [], resolvent_var)}
    for left, right in _resultant_pair_order(
        equations,
        eliminate_var,
        resolvent_var,
        prefer_probe_degree=prefer_probe_degree,
    ):
        pairs_tested += 1
        try:
            resultant = _fast_resultant(equations[left], equations[right], eliminate_var)
        except Exception as exc:
            last_error = exc
            continue
        resultant = reduce_row(resultant)
        raw_resultants.append(resultant)
        if resultant == 0:
            continue
        factors = _nonconstant_factor_list(resultant) or [resultant]
        constraint_factors = [
            factor
            for factor in factors
            if not factor.has(resolvent_var)
            and not factor.has(eliminate_var)
            and (spectral_parameter is None or not factor.has(spectral_parameter))
        ]
        target_factors = [factor for factor in factors if factor not in constraint_factors]
        pair_candidates: list[tuple[bool, int, sp.Expr]] = []
        if excluded:
            target_factors = [f for f in target_factors if _canonical_sign(f) not in excluded]
        if allowed:
            target_factors = [f for f in target_factors if _canonical_sign(f) in allowed]
        for target_factor in _spectral_target_factor_candidates(target_factors, resolvent_var, spectral_parameter):
            # Expanded (canonical) from here on: the primitive part is built expanded.
            candidate = _primitive_polynomial_expr(target_factor, resolvent_var)
            if simplify_result:
                candidate = sp.expand(sp.factor(candidate))
            if candidate == 0 or candidate.has(eliminate_var) or not candidate.has(resolvent_var):
                continue
            if parameter_required and spectral_parameter is not None and not candidate.has(spectral_parameter):
                continue
            degree = _degree_in(candidate, resolvent_var)
            if degree is None or degree < 1:
                continue
            if constraint_factors and candidate.free_symbols <= {resolvent_var}:
                continue
            admits = spectral_parameter is None or _admits_decaying_branch(
                candidate, resolvent_var, spectral_parameter
            )
            pair_candidates.append((admits, int(degree), candidate))
        if not pair_candidates:
            continue
        admitting = [(degree, expr) for admits, degree, expr in pair_candidates if admits]
        if not admitting:
            # No factor of this pair can carry the physical decaying branch
            # (omega ~ C/z). Remember the best spurious candidate as a
            # fallback for non-resolvent systems, but keep scanning pairs.
            if fallback_candidate is None:
                _, expr = _highest_degree_fewest_ops([(degree, expr) for _, degree, expr in pair_candidates])
                fallback_candidate = (expr, left, right, pairs_tested)
            continue
        _, candidate = _highest_degree_fewest_ops(admitting)
        rules = _resultant_derived_correlator_rules(
            raw_resultants,
            resolvent_var,
            eliminate_variables=[eliminate_var],
            correlator_variables=correlator_variables,
            spectral_parameter=spectral_parameter,
        )
        return SpectralPolynomialResult(
            polynomial=candidate,
            diagnostics={
                "EliminationMode": "ResultantPair",
                "ResultantVariable": eliminate_var,
                "ResultantPairOriginalIndices": [left + 1, right + 1],
                **({"DirectTargetOriginalIndices": direct_sources} if direct_sources else {}),
                "ResultantPairsTested": pairs_tested,
                "DerivedCorrelatorRules": rules,
            },
        )

    rules = _resultant_derived_correlator_rules(
        raw_resultants,
        resolvent_var,
        eliminate_variables=[eliminate_var],
        correlator_variables=correlator_variables,
        spectral_parameter=spectral_parameter,
    )

    if fallback_candidate is not None:
        # Every pair produced only factors with no decaying branch; accept the
        # best of them (legitimate for non-resolvent systems, and better than
        # failing outright for resolvent ones).
        expr, left, right, tested_at = fallback_candidate
        return SpectralPolynomialResult(
            polynomial=expr,
            diagnostics={
                "EliminationMode": "ResultantPair",
                "ResultantVariable": eliminate_var,
                "ResultantPairOriginalIndices": [left + 1, right + 1],
                **({"DirectTargetOriginalIndices": direct_sources} if direct_sources else {}),
                "ResultantPairsTested": pairs_tested,
                "NoDecayingBranchCandidate": True,
                "DerivedCorrelatorRules": rules,
            },
        )

    if direct_factors:
        if any(raw_resultants):
            raise _ResultantNoCandidate("no resultant component agrees with the direct constraints")
        candidates = _spectral_target_factor_candidates(direct_factors, resolvent_var, spectral_parameter)
        if not candidates:
            raise _ResultantNoCandidate("direct target constraints have no unambiguous spectral factor")
        direct = _primitive_polynomial_expr(candidates[0], resolvent_var)
        if parameter_required and spectral_parameter is not None and not direct.has(spectral_parameter):
            raise _ResultantNoCandidate("direct target constraint does not contain the spectral parameter")
        if rules:
            direct = sp.expand(direct.xreplace(dict(rules)))
        if direct == 0 or not direct.has(resolvent_var):
            raise _ResultantNoCandidate("direct target constraint vanished after correlator constraints")
        return SpectralPolynomialResult(
            polynomial=sp.expand(direct),
            diagnostics={
                "EliminationMode": "DirectTargetConstraint",
                "ResultantVariable": eliminate_var,
                "ResultantPairsTested": pairs_tested,
                "DirectTargetOriginalIndices": direct_sources,
                "DerivedCorrelatorRules": rules,
            },
        )

    if rules:
        raise _ResultantNoCandidate("resultants produced only target-free correlator constraints")

    if pairs_tested == 0:
        raise _ResultantNoCandidate("resultant pair probe found no viable equation pair")
    raise ValueError(f"one-variable resultant elimination failed: {last_error!r}")


class _BulkSubstitution:
    """A parametrization of the auxiliaries, substituted into the remaining equations on demand.

    The leftover linear rows are processed in order, and the scan may stop at
    the first row that does not vanish (all the rank-descent decision needs)
    and resume later; the outputs are those of one uninterrupted pass over the
    linear rows and then the nonlinear ones.
    """

    def __init__(
        self,
        aux_substitution: dict[sp.Symbol, sp.Expr],
        free_columns: list[int],
        parameters: list[sp.Symbol],
        leftover_linear: list[sp.Expr],
        nonlinear: list[sp.Expr],
    ):
        self.aux_substitution = aux_substitution
        self.free_columns = free_columns
        self.parameters = parameters
        self._leftover_linear = leftover_linear
        self._nonlinear = nonlinear
        self._cleared = _substituted_cleared_numerators(aux_substitution, [*leftover_linear, *nonlinear])
        self._next_linear = 0
        self._nonlinear_done = False
        self.parametrized: list[sp.Expr] = []
        self._seen: set[sp.Expr] = set()
        self.vanished_linear_count = 0
        self.leftover_linear_count = 0
        self.unresolved_nonlinear_count = 0

    def _keep(self, value: sp.Expr) -> None:
        if value not in self._seen:
            self._seen.add(value)
            self.parametrized.append(value)

    def substitute_linear(self, *, stop_at_nonvanishing: bool = False) -> bool:
        """Continue through the leftover linear rows; with ``stop_at_nonvanishing``, stop
        at (and report) the first row that does not vanish."""
        while self._next_linear < len(self._leftover_linear):
            equation = self._leftover_linear[self._next_linear]
            self._next_linear += 1
            self.leftover_linear_count += 1
            try:
                value = self._cleared(equation)
            except Exception:
                if stop_at_nonvanishing:
                    return True
                continue
            if value == 0:
                self.vanished_linear_count += 1
                continue
            self._keep(value)
            if stop_at_nonvanishing:
                return True
        return False

    def substitute_nonlinear(self) -> None:
        if self._nonlinear_done:
            return
        self._nonlinear_done = True
        for equation in self._nonlinear:
            try:
                value = self._cleared(equation)
            except Exception:
                self.unresolved_nonlinear_count += 1
                continue
            if value != 0:
                self._keep(value)


def _integer_fraction_field(values: list[sp.Expr]) -> tuple[Any, list[Any]] | None:
    """``construct_domain(values, field=True, extension=True)`` for rational functions over QQ, in FLINT.

    For such values SymPy picks ``ZZ(gens)`` -- ``as_numer_denom`` leaves
    integer numerators and denominators -- with ``gens`` the symbols present
    in ``_sort_gens`` order, and builds every element as numerator over
    denominator in that field, which cancels it to its unique reduced form
    (denominator with positive leading coefficient). So only each value
    matters: polynomials are read off their terms and rational values
    evaluated exactly as ``numerator / denominator`` in FLINT
    (:func:`_exact_fraction`), without ``as_numer_denom`` and
    ``parallel_dict_from_basic``. ``None`` -- the caller then calls
    ``construct_domain`` -- for anything else (an algebraic or Float
    coefficient, a shape the model does not cover, or no symbols at all).
    """
    from sympy.polys.domains import ZZ
    from sympy.polys.polyutils import _sort_gens

    symbols = set().union(*(value.free_symbols for value in values))
    if not symbols:
        return None
    gens = _sort_gens(symbols)
    try:
        space = PolynomialSpace(gens)
    except (TypeError, ValueError):
        return None
    add_cache: dict[sp.Expr, Any] = {}
    constant = (0,) * len(gens)
    fractions = []
    for value in values:
        terms = space.terms(value)
        if terms is not None:
            denominator, numerator = clear_denominators(terms)
            fractions.append((numerator, {constant: denominator}))
            continue
        pair = _exact_fraction(value, space, add_cache)
        if pair is None:
            note_sympy_fallback("_integer_fraction_field", "a coefficient outside the exact rational-function model")
            return None
        (numerator_scale, numerator), (denominator_scale, denominator) = (
            clear_denominators({tuple(map(int, m)): c for m, c in zip(poly.monoms(), poly.coeffs(), strict=True)})
            for poly in pair
        )
        # value = (numerator / numerator_scale) / (denominator / denominator_scale)
        fractions.append(
            (
                {m: c * denominator_scale for m, c in numerator.items()},
                {m: c * numerator_scale for m, c in denominator.items()},
            )
        )
    domain = ZZ.frac_field(*gens)
    return domain, [domain(fraction) for fraction in fractions]


def _quadratic_coefficients(equation: sp.Expr, parameter: sp.Symbol) -> list[sp.Expr] | None:
    """``[a, b, c]`` with ``equation = a p**2 + b p + c``, or ``None`` past degree 2 or for a non-polynomial.

    The coefficients are ``Poly(equation, p).all_coeffs()`` (front-padded with
    zeros); an expanded polynomial over QQ is split by the exponent of ``p``
    directly, without the composite coefficient domain.
    """
    space = _polynomial_space(equation.free_symbols | {parameter})
    terms = space.terms(equation) if space is not None else None
    if terms is None:
        try:
            poly = sp.Poly(equation, parameter)
        except Exception:
            return None
        if poly.degree() > 2:
            return None
        coefficients = poly.all_coeffs()
        while len(coefficients) < 3:
            coefficients.insert(0, sp.Integer(0))
        return coefficients
    position = space.index[parameter]
    by_power: dict[int, dict[tuple[int, ...], Any]] = {}
    for monomial, coefficient in terms.items():
        power = monomial[position]
        if power > 2:
            return None
        by_power.setdefault(power, {})[monomial[:position] + (0,) + monomial[position + 1 :]] = coefficient
    return [space.to_expr(by_power.get(power, {})) for power in (2, 1, 0)]


def _quadratic_pencil_parameter_elimination(
    equations: list[sp.Expr],
    parameter: sp.Symbol,
) -> tuple[list[sp.Expr], dict[str, Any]] | None:
    """Eliminate a kernel parameter from a system of quadratics without resultants.

    For quadratics ``q_i = a_i p**2 + b_i p + c_i`` the pencil combinations
    ``a_i q_0 - a_0 q_i`` are linear in ``p``; the smallest gives a rational
    solution for ``p``, which is then substituted into every remaining
    combination AND every original quadratic (the quadratics evaluated at the
    solution carry content the linear combinations alone cannot reproduce).
    Returns ``None`` when the system is not a pure pencil of quadratics in the
    parameter; pairwise resultants handle those cases instead.
    """
    # count_ops values are ordering keys here: memoized, never approximated.
    ops_by_equation: dict[sp.Expr, int] = {}

    def ops(expr: sp.Expr) -> int:
        value = ops_by_equation.get(expr)
        if value is None:
            value = ops_by_equation[expr] = _count_ops(expr)
        return value

    containing = sorted((eq for eq in equations if eq.has(parameter)), key=ops)
    passing = [eq for eq in equations if not eq.has(parameter)]
    if len(containing) < 2:
        return None
    coefficient_rows: list[tuple[sp.Expr, sp.Expr, sp.Expr, sp.Expr]] = []
    for eq in containing:
        coefficients = _quadratic_coefficients(eq, parameter)
        if coefficients is None:
            return None
        coefficient_rows.append((eq, *coefficients))

    linear_in_parameter = [(eq, b, c) for eq, a, b, c in coefficient_rows if a == 0]
    pencil_combination_count = 0
    if not linear_in_parameter:
        pivot_eq, a0, _, _ = coefficient_rows[0]
        seen: set[sp.Expr] = set()
        for eq, a_i, _, _ in coefficient_rows[1:]:
            # Evaluated in FLINT straight from the product tree (the primitive
            # part only depends on the polynomial); SymPy expands only what
            # FLINT does not take (a constant, Laurent or algebraic case).
            primitive_part = _primitive_integer_part(a_i * pivot_eq - a0 * eq)
            if primitive_part is None:
                combination = sp.expand(a_i * pivot_eq - a0 * eq)
                if combination == 0:
                    continue
                primitive_part = sp.primitive(combination)[1]
            elif primitive_part == 0:
                continue
            combination = _canonical_sign(primitive_part)
            if combination in seen:
                continue
            seen.add(combination)
            degree = _degree_in(combination, parameter)
            if degree is not None and degree > 1:
                return None
            if combination.has(parameter):
                linear_in_parameter.append(
                    (combination, sp.expand(combination.coeff(parameter)), None)
                )
            else:
                passing.append(combination)
            pencil_combination_count += 1
        if not linear_in_parameter:
            return None

    def linear_size(item: tuple[sp.Expr, sp.Expr, Any]) -> int:
        return ops(item[0])

    pivot_linear, pivot_coefficient, _ = min(linear_in_parameter, key=linear_size)
    rest = sp.expand(pivot_linear - pivot_coefficient * parameter)
    if pivot_coefficient == 0:
        return None
    parameter_solution = sp.cancel(-rest / pivot_coefficient)
    if _has_invalid_values(parameter_solution):
        return None

    results: list[sp.Expr] = list(passing)
    seen_results: set[sp.Expr] = set(results)
    substitution_targets = [item[0] for item in linear_in_parameter if item[0] is not pivot_linear]
    substitution_targets += [eq for eq, *_ in coefficient_rows]
    # (xreplace builds exactly the Expr subs builds for a Symbol key -- the
    # same evaluated rebuild of every changed node, new**e for a power of it.)
    cleared = _substituted_cleared_numerators({parameter: parameter_solution}, substitution_targets)
    for eq in substitution_targets:
        try:
            value = cleared(eq)
        except Exception:
            continue
        if value != 0 and value not in seen_results:
            seen_results.add(value)
            results.append(value)
    return results, {
        "Action": "QuadraticPencil",
        "Variable": parameter,
        "ContainingEquationCount": len(containing),
        "PencilCombinationCount": pencil_combination_count,
        "ParameterSolutionOps": int(sp.count_ops(parameter_solution)),
        "OutputEquationCount": len(results),
    }


def _linear_first_auxiliary_elimination(
    equations: list[sp.Expr],
    aux_vars: list[sp.Symbol],
) -> tuple[list[sp.Expr], dict[str, Any]] | None:
    """Eliminate several auxiliaries at once using the linear bulk of the system.

    Choose a basis of small linear rows to limit denominator growth in
    the affine parametrization. Substitute into every other equation to
    retain consistency conditions. For the remaining kernel parameters,
    try quadratic-pencil linearization before pairwise resultants.
    Return ``None`` if there are too few linear equations or their
    coefficients do not fit an exact domain.
    """
    from sympy.polys.constructor import construct_domain
    from sympy.polys.domains import EX, EXRAW
    from sympy.polys.matrices import DomainMatrix

    from ..linalg import equations_linear_in_variables

    aux_set = set(aux_vars)
    aux_free_equations: list[sp.Expr] = []
    linear_equations: list[sp.Expr] = []
    nonlinear_equations: list[sp.Expr] = []
    for equation in equations:
        if not (equation.free_symbols & aux_set):
            # Already free of the auxiliaries: passes straight through (it must
            # not enter the linear system, where its zero coefficient row would
            # masquerade as an inconsistency).
            aux_free_equations.append(equation)
        elif equations_linear_in_variables([equation], aux_vars):
            linear_equations.append(equation)
        else:
            nonlinear_equations.append(equation)
    if not linear_equations:
        return None

    width = len(aux_vars)
    try:
        zero_map = {var: sp.Integer(0) for var in aux_vars}
        linear_equations = sorted(linear_equations, key=_count_ops)
        aux_index = {var: position for position, var in enumerate(aux_vars)}
        coefficient_rows: list[list[sp.Expr]] = []
        residuals: list[sp.Expr] = []
        for eq in linear_equations:
            split = _linear_split(eq, aux_index)
            if split is None:
                split = [sp.expand(eq.coeff(var)) for var in aux_vars], sp.expand(eq.xreplace(zero_map))
            coefficient_rows.append(split[0])
            residuals.append(split[1])
        values: list[sp.Expr] = [value for row in coefficient_rows for value in row] + residuals
        exact_field = _integer_fraction_field(values)
        domain, converted = exact_field or construct_domain(values, field=True, extension=True)
        if domain in (EX, EXRAW):
            return None
        row_count = len(coefficient_rows)
        coefficients_dom = [converted[i * width : (i + 1) * width] for i in range(row_count)]
        residuals_dom = converted[row_count * width :]

        # Greedy minimal full-rank subset over the exact field: scan rows in
        # ascending size and keep each one that raises the rank. The subset
        # matrices stay at most (width+1) x width, so the repeated rank checks
        # are cheap, and the resulting parametrization entries are as small as
        # the system allows.
        selected_rows: list[list[Any]] = []
        selected_indices: list[int] = []
        rank = 0
        for row_index in range(row_count):
            candidate = selected_rows + [list(coefficients_dom[row_index])]
            candidate_dm = DomainMatrix(candidate, (len(candidate), width), domain)
            new_rank = len(candidate_dm.rref()[1])
            if new_rank > rank:
                selected_rows.append(list(coefficients_dom[row_index]))
                selected_indices.append(row_index)
                rank = new_rank
                if rank == width:
                    break

    except Exception:
        return None

    diagnostics: dict[str, Any] = {
        "Action": "LinearBulkElimination",
        "Variables": list(aux_vars),
        "LinearEquationCount": len(linear_equations),
        "NonlinearEquationCount": len(nonlinear_equations),
        "LinearRank": rank,
        "SelectedRowIndices": selected_indices,
    }

    def _parametrize(target_rank: int) -> _BulkSubstitution | None:
        """Parametrize from the first ``target_rank`` greedy rows (substitution pending)."""
        subset_indices = selected_indices[:target_rank]
        try:
            augmented = [
                list(coefficients_dom[row_index]) + [-residuals_dom[row_index]] for row_index in subset_indices
            ]
            augmented_dm = DomainMatrix(augmented, (len(augmented), width + 1), domain)
            reduced_dm, pivot_columns_raw = augmented_dm.rref()
            pivot_columns = [int(column) for column in pivot_columns_raw]
            if width in pivot_columns:
                # The subset rows alone are contradictory over the field;
                # defer to the pairwise machinery rather than risk losing the
                # branch.
                return None
            reduced_dok = reduced_dm.to_dok()
        except Exception:
            return None

        pivot_variable_columns = [column for column in pivot_columns if column < width]
        free_columns = [column for column in range(width) if column not in set(pivot_variable_columns)]
        parameters = [sp.Symbol(f"_loop_equations_bulk_t{position}") for position in range(len(free_columns))]
        parameter_by_column = dict(zip(free_columns, parameters, strict=True))

        reduced_rows: dict[int, dict[int, Any]] = {}
        for (row_index, column_index), value in reduced_dok.items():
            reduced_rows.setdefault(int(row_index), {})[int(column_index)] = value

        aux_substitution: dict[sp.Symbol, sp.Expr] = {
            aux_vars[column]: parameter_by_column[column] for column in free_columns
        }
        try:
            for pivot_position, pivot_column in enumerate(pivot_variable_columns):
                row = reduced_rows.get(pivot_position, {})
                expression: sp.Expr = sp.Integer(0)
                rhs_value = row.get(width)
                if rhs_value:
                    expression += domain.to_sympy(rhs_value)
                for column in free_columns:
                    coefficient = row.get(column)
                    if coefficient:
                        expression -= domain.to_sympy(coefficient) * parameter_by_column[column]
                aux_substitution[aux_vars[pivot_column]] = sp.together(expression)
        except Exception:
            return None

        subset_index_set = set(subset_indices)
        leftover_linear = [
            equation for row_index, equation in enumerate(linear_equations) if row_index not in subset_index_set
        ]
        return _BulkSubstitution(aux_substitution, free_columns, parameters, leftover_linear, nonlinear_equations)

    # Full-rank parametrization first. When it has an empty kernel but the
    # leftover linear rows do NOT all vanish, the linear system is generically
    # inconsistent: the genuine solutions live where the coefficient rank
    # drops, exactly where the full-rank parametrization is invalid (its
    # denominators are the rank minors). Descend one rank level so a kernel
    # parameter survives to carry the rank-deficient branch. Only the first
    # leftover row that does not vanish is needed to decide; the rest of the
    # full-rank substitution is finished only if the descent fails.
    attempt = _parametrize(rank)
    if attempt is None:
        return None
    descended = False
    if not attempt.parameters and rank > 1 and attempt.substitute_linear(stop_at_nonvanishing=True):
        lower = _parametrize(rank - 1)
        if lower is not None:
            attempt = lower
            descended = True
    attempt.substitute_linear()
    attempt.substitute_nonlinear()
    parametrized = attempt.parametrized
    aux_substitution = attempt.aux_substitution
    free_columns = attempt.free_columns
    parameters = attempt.parameters
    unresolved_nonlinear_count = attempt.unresolved_nonlinear_count
    diagnostics["ParametrizationOps"] = [int(sp.count_ops(value)) for value in aux_substitution.values()]
    diagnostics["VanishedLinearCount"] = attempt.vanished_linear_count
    diagnostics["DescendedRank"] = descended

    # Eliminate the kernel parameters (usually one): quadratic-pencil
    # linearization where the system allows it, pairwise resultants otherwise.
    parameter_stages: list[dict[str, Any]] = []
    current = parametrized
    for parameter in parameters:
        if not any(eq.has(parameter) for eq in current):
            continue
        pencil = _quadratic_pencil_parameter_elimination(current, parameter)
        if pencil is not None:
            current, stage_diagnostics = pencil
        else:
            current, stage_diagnostics = _single_variable_resultant_reduction(current, parameter)
        parameter_stages.append(stage_diagnostics)

    new_system = aux_free_equations + [
        equation
        for equation in current
        if equation != 0 and not (equation.free_symbols & (aux_set | set(parameters)))
    ]
    new_system = list(dict.fromkeys(new_system))
    diagnostics.update(
        {
            "AuxiliaryFreeEquationCount": len(aux_free_equations),
            "KernelDimension": len(free_columns),
            "ParametrizedNonlinearCount": len(parametrized),
            "UnresolvedNonlinearCount": unresolved_nonlinear_count,
            "ParameterEliminationStages": parameter_stages,
            "OutputEquationCount": len(new_system),
        }
    )
    if not new_system:
        return None
    return new_system, diagnostics


def _single_variable_resultant_reduction(
    equations: list[sp.Expr],
    eliminate_var: sp.Symbol,
) -> tuple[list[sp.Expr], dict[str, Any]]:
    """Remove ``eliminate_var`` from the system by pairwise resultants.

    The smallest equation containing the variable (lowest degree, then fewest
    ops) is the pivot; every other containing equation is replaced by its
    resultant with the pivot. Equations free of the variable pass through.
    Unlike back-substitution of a solved rational expression, the cost grows
    pairwise, which keeps trivial-stabilizer weighted resolvents tractable.
    """
    containing: list[sp.Expr] = []
    passing: list[sp.Expr] = []
    for equation in equations:
        (containing if equation.has(eliminate_var) else passing).append(equation)

    diagnostics: dict[str, Any] = {
        "Variable": eliminate_var,
        "ContainingEquationCount": len(containing),
        "PassthroughEquationCount": len(passing),
    }
    if not containing:
        diagnostics["Action"] = "VariableAbsent"
        return equations, diagnostics
    if len(containing) == 1:
        # A single equation containing the variable only determines the
        # variable itself; dropping it is exact existential elimination.
        diagnostics["Action"] = "DroppedSoleContainingEquation"
        return passing, diagnostics

    def pivot_key(equation: sp.Expr) -> tuple[int, int]:
        try:
            degree = _degree_in(equation, eliminate_var)
        except Exception:
            degree = 10**9
        return (int(degree) if degree is not None else 10**9, _count_ops(equation))

    keyed = sorted(((pivot_key(equation), equation) for equation in containing), key=lambda item: item[0])
    pivot_degree = keyed[0][0][0]
    ordered = [equation for _, equation in keyed]
    pivot = ordered[0]
    partners = ordered[1:]
    dropped_partner_count = 0
    if len(partners) > _MAX_RESULTANT_PARTNERS:
        dropped_partner_count = len(partners) - _MAX_RESULTANT_PARTNERS
        partners = partners[:_MAX_RESULTANT_PARTNERS]

    resultants: dict[sp.Expr, None] = {}
    failed_count = 0
    for partner in partners:
        try:
            resultant = _fast_resultant(pivot, partner, eliminate_var)
        except Exception:
            failed_count += 1
            continue
        if resultant == 0:
            continue
        primitive_part = _primitive_integer_part(resultant)
        if primitive_part is not None:
            resultant = primitive_part
        else:
            try:
                _, resultant = sp.primitive(resultant)
            except Exception:
                pass
            resultant = sp.expand(resultant)
        if resultant != 0:
            resultants.setdefault(resultant)

    diagnostics.update(
        {
            "Action": "PairwiseResultants",
            "PivotDegree": pivot_degree,
            "PartnerCount": len(partners),
            "DroppedPartnerCount": dropped_partner_count,
            "FailedResultantCount": failed_count,
            "NonzeroResultantCount": len(resultants),
        }
    )
    return passing + list(resultants), diagnostics


def find_spectral_curve_polynomial_data(
    equations: list[sp.Expr],
    resolvent_var: sp.Symbol,
    *,
    eliminate_variables: list[sp.Symbol] | None = None,
    simplify_result: bool = True,
    correlator_variables: list[sp.Symbol] | None = None,
    spectral_parameter: sp.Symbol | None = None,
    denominator_factors: list[sp.Expr] | None = None,
) -> SpectralPolynomialResult:
    """Eliminate auxiliary variables and return the polynomial plus diagnostics."""
    selected = normalize_equation_list_with_indices(equations)
    eqs = selected["Equations"]
    if not eqs:
        raise NoSpectralEquationsError("no equations remain after filtering")
    if spectral_parameter is None and any(eq.has(sp.Symbol("z")) for eq in eqs):
        spectral_parameter = sp.Symbol("z")

    keep_var_set = {resolvent_var}
    if eliminate_variables is None:
        all_loop_vars = expression_loop_symbols(eqs)
        eliminate_vars = [var for var in all_loop_vars if var not in keep_var_set]
    else:
        present = set(expression_symbols(eqs))
        eliminate_vars = [var for var in dict.fromkeys(eliminate_variables) if var in present]

    if len(eliminate_vars) == 0:
        selected_indexed_eqs = list(zip(selected["OriginalIndices"], eqs, strict=True))
        polynomial, direct_sources = _select_spectral_polynomial_candidate_from_eliminated(
            selected_indexed_eqs,
            resolvent_var,
            spectral_parameter=spectral_parameter,
            denominator_factors=denominator_factors,
            simplify_result=simplify_result,
        )
        diagnostics = {
            "EliminationMode": "DirectTargetConstraint",
            "DirectTargetOriginalIndices": direct_sources,
            "DerivedCorrelatorRules": [],
        }
    elif len(eliminate_vars) == 1:
        resultant_data = _one_variable_resultant_eliminate(
            eqs,
            eliminate_vars[0],
            resolvent_var,
            simplify_result=simplify_result,
            correlator_variables=correlator_variables,
            spectral_parameter=spectral_parameter,
            denominator_factors=denominator_factors,
        )
        polynomial = resultant_data.polynomial
        diagnostics = resultant_data.diagnostics
        for key in ("ResultantPairOriginalIndices", "DirectTargetOriginalIndices"):
            if key in diagnostics:
                diagnostics[key] = [selected["OriginalIndices"][i - 1] for i in diagnostics[key]]
    else:
        # More than one unsolved auxiliary (the caller orders the list so the
        # protected critical variable comes last). First try to eliminate all
        # the leading auxiliaries at once from the linear bulk of the system
        # (exact dependency constraints, no extraneous factors); only fall
        # back to one-variable pairwise resultant stages when the system is
        # not linear enough for that. The usual single-variable elimination,
        # whose candidate selection owns the curve choice, runs last. Stage
        # indices no longer map back to the caller's equations, so the
        # positional index diagnostics are omitted.
        reduced_equations = eqs
        iterated_stages: list[dict[str, Any]] = []
        working_eliminate = list(eliminate_vars)
        bulk = _linear_first_auxiliary_elimination(reduced_equations, working_eliminate[:-1])
        if bulk is not None:
            reduced_equations, bulk_diagnostics = bulk
            iterated_stages.append(bulk_diagnostics)
            present_after = set(expression_symbols(reduced_equations))
            working_eliminate = [var for var in working_eliminate if var in present_after]
        while len(working_eliminate) > 1:
            stage_var = working_eliminate[0]
            reduced_equations, stage_diagnostics = _single_variable_resultant_reduction(reduced_equations, stage_var)
            iterated_stages.append(stage_diagnostics)
            if not reduced_equations:
                raise ValueError(
                    f"iterated resultant elimination of {stage_var} left no equations"
                )
            present_after = set(expression_symbols(reduced_equations))
            working_eliminate = [var for var in working_eliminate[1:] if var in present_after]
        if working_eliminate:
            resultant_data = _one_variable_resultant_eliminate(
                reduced_equations,
                working_eliminate[0],
                resolvent_var,
                simplify_result=simplify_result,
                correlator_variables=correlator_variables,
                spectral_parameter=spectral_parameter,
                denominator_factors=denominator_factors,
                prefer_probe_degree=True,
            )
            polynomial = resultant_data.polynomial
            diagnostics = dict(resultant_data.diagnostics)
        else:
            indexed = list(enumerate(reduced_equations, start=1))
            polynomial, _ = _select_spectral_polynomial_candidate_from_eliminated(
                indexed,
                resolvent_var,
                spectral_parameter=spectral_parameter,
                denominator_factors=denominator_factors,
                simplify_result=simplify_result,
            )
            diagnostics = {
                "EliminationMode": "DirectTargetConstraint",
                "DerivedCorrelatorRules": [],
            }
        diagnostics["EliminationMode"] = "IteratedResultant"
        diagnostics["IteratedEliminations"] = iterated_stages
        diagnostics.pop("DirectTargetOriginalIndices", None)
        diagnostics.pop("ResultantPairOriginalIndices", None)
    if polynomial is None:
        raise ValueError("elimination failed for the provided equations")
    # Every elimination mode returns its candidate expanded (canonical), so
    # only the simplified form needs re-expanding before the single collect.
    if simplify_result:
        polynomial = sp.simplify(sp.expand(polynomial))
    if any(polynomial.has(var) for var in eliminate_vars):
        raise ValueError("elimination result still contains eliminated variables")
    remaining_auxiliary_resolvents = [
        var
        for var in _structured_loop_symbols([polynomial])
        if _resolvent_symbol_from_variable(var) == _resolvent_symbol_from_variable(resolvent_var)
        and var != resolvent_var
    ]
    if remaining_auxiliary_resolvents:
        raise ValueError("elimination result still contains auxiliary resolvent variables")
    if not polynomial.has(resolvent_var):
        raise ValueError("elimination result does not contain the target resolvent variable")
    if simplify_result:
        polynomial = sp.expand(polynomial)
    polynomial = _collect_powers(polynomial, resolvent_var)
    return SpectralPolynomialResult(
        polynomial=polynomial,
        diagnostics={
            "SelectedEquationOriginalIndices": selected["OriginalIndices"],
            "SelectedEquationCount": len(eqs),
            "EliminateVariables": eliminate_vars,
            **diagnostics,
        },
    )
