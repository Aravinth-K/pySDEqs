from __future__ import annotations

import sympy as sp

from ...variables import (
    canonical_variable_sort,
    expression_symbols,
    parse_loop_symbol,
)
from ..common import (
    _has_invalid_values,
    _resolvent_symbol_from_variable,
    loop_variable_depth,
)
from .resultant import _degree_in, _nonconstant_factor_list


def _infer_correlator_variables(expressions: list[sp.Expr], resolvent_var: sp.Symbol) -> list[sp.Symbol]:
    resolvent_base = _resolvent_symbol_from_variable(resolvent_var)
    variables: list[sp.Symbol] = []
    for symbol in expression_symbols(expressions):
        parsed = parse_loop_symbol(symbol)
        if parsed is not None and parsed[1] and parsed[0] != resolvent_base:
            variables.append(symbol)
    return canonical_variable_sort(variables)


def _linear_correlator_rule_from_constraint(
    constraint: sp.Expr,
    correlator_variables: list[sp.Symbol],
    *,
    excluded_symbols: set[sp.Symbol],
) -> tuple[sp.Symbol, sp.Expr] | None:
    present = [var for var in correlator_variables if constraint.has(var)]
    if not present:
        return None
    for target in sorted(present, key=lambda var: (-loop_variable_depth(var), str(var))):
        try:
            degree = _degree_in(constraint, target)
        except Exception:
            continue
        if degree != 1:
            continue
        coeff = sp.expand(constraint.coeff(target))
        rest = sp.expand(constraint - coeff * target)
        if coeff == 0 or coeff.has(target) or rest.has(target):
            continue
        rhs = sp.cancel(-rest / coeff)
        numerator, denominator = sp.fraction(sp.together(rhs))
        if denominator not in (0, 1, -1):
            continue
        rhs = sp.expand(numerator)
        if rhs.free_symbols & excluded_symbols or _has_invalid_values(rhs):
            continue
        other_correlators = set(correlator_variables) - {target}
        if not (rhs.free_symbols & other_correlators):
            continue
        return target, rhs
    return None


def _resultant_derived_correlator_rules(
    resultants: list[sp.Expr],
    resolvent_var: sp.Symbol,
    *,
    eliminate_variables: list[sp.Symbol],
    correlator_variables: list[sp.Symbol] | None = None,
    spectral_parameter: sp.Symbol | None = None,
) -> list[tuple[sp.Symbol, sp.Expr]]:
    correlators = correlator_variables or _infer_correlator_variables(resultants, resolvent_var)
    correlator_set = set(correlators)
    excluded = set(eliminate_variables) | {resolvent_var}
    if spectral_parameter is not None:
        excluded.add(spectral_parameter)
    rules: list[tuple[sp.Symbol, sp.Expr]] = []
    seen_lhs: set[sp.Symbol] = set()
    for resultant in resultants:
        factors = _nonconstant_factor_list(resultant)
        if not factors:
            factors = [sp.expand(resultant)]
        for factor in factors:
            symbols = factor.free_symbols
            if symbols & excluded or not (symbols & correlator_set):
                continue
            rule = _linear_correlator_rule_from_constraint(factor, correlators, excluded_symbols=excluded)
            if rule is None:
                continue
            lhs, _ = rule
            if lhs not in seen_lhs:
                rules.append(rule)
                seen_lhs.add(lhs)
    return rules
