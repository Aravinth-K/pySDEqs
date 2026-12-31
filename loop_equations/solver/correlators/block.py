from __future__ import annotations

from collections.abc import Callable
from typing import Any

import sympy as sp
from sympy.polys.polyerrors import PolynomialError

from ..common import (
    ProgressCallback,
    _emit_progress,
    _has_invalid_values,
)
from ..linalg import _independent_row_data
from ..poly_bridge import PolynomialSpace

#: ``({target: coefficient}, residual, -residual)`` of a row linear in its targets.
LinearRow = tuple[dict[sp.Symbol, sp.Expr], sp.Expr, sp.Expr]


def _linear_row(
    terms: dict[tuple[int, ...], sp.Rational], present: list[sp.Symbol], space: PolynomialSpace
) -> LinearRow | None:
    """Split a row linear in its targets, else ``None``, from its exact (Laurent) term dict.

    With ``Expr.coeff`` semantics: a top-level term contributes ``term/target``
    to a target's coefficient when the target is a direct factor and the only
    target in it; any other term mentioning a target makes the row nonlinear.
    The parts equal ``sp.expand(equation.coeff(target))``,
    ``sp.expand(equation - sum(coefficient*target))`` and its negation
    expanded: the canonical Exprs of the split term dict ARE those expansions.
    A row that is not a canonical (Laurent) polynomial is split on its Expr
    terms by :func:`_linear_expr_row`.
    """
    positions = [(var, space.index[var]) for var in present]
    coefficient_terms: dict[sp.Symbol, dict[tuple[int, ...], sp.Rational]] = {var: {} for var in present}
    residual_terms: dict[tuple[int, ...], sp.Rational] = {}
    for monomial, coefficient in terms.items():
        hits = [(var, position) for var, position in positions if monomial[position]]
        if not hits:
            residual_terms[monomial] = coefficient
            continue
        if len(hits) > 1 or monomial[hits[0][1]] != 1:
            return None
        var, position = hits[0]
        coefficient_terms[var][monomial[:position] + (0,) + monomial[position + 1 :]] = coefficient
    if not all(coefficient_terms.values()):
        return None
    return (
        {var: space.to_expr(part) for var, part in coefficient_terms.items()},
        space.to_expr(residual_terms),
        space.to_expr({monomial: -coefficient for monomial, coefficient in residual_terms.items()}),
    )


def _linear_expr_row(equation: sp.Expr, present: list[sp.Symbol], target_set: set[sp.Symbol]) -> LinearRow | None:
    """:func:`_linear_row` on the Expr terms (any expression shape, e.g. rational-function coefficients)."""
    pieces: dict[sp.Symbol, list[sp.Expr]] = {var: [] for var in present}
    remaining: list[sp.Expr] = []
    for term in sp.Add.make_args(equation):
        targets = term.free_symbols & target_set
        if not targets:
            remaining.append(term)
            continue
        if len(targets) > 1:
            return None
        (target,) = targets
        if term == target:
            pieces[target].append(sp.S.One)
        elif term.is_Mul and target in term.args:
            pieces[target].append(sp.Mul(*[factor for factor in term.args if factor != target]))
        else:
            return None
    coefficients: dict[sp.Symbol, sp.Expr] = {}
    for var in present:
        coefficient = sp.expand(sp.Add(*pieces[var]))
        if coefficient == 0 or coefficient.free_symbols & target_set:
            return None
        coefficients[var] = coefficient
    residual = sp.expand(sp.Add(*remaining))
    return coefficients, residual, sp.expand(-residual)


def _sparse_linear_block_rule_data(
    equations: list[sp.Expr],
    target_vars: list[sp.Symbol],
    *,
    simplify_equations: bool,
    simplify: Callable[[sp.Expr], sp.Expr] = sp.simplify,
    progress_callback: ProgressCallback | None = None,
    progress_prefix: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Solve the equations linear in ``target_vars`` for those targets.

    Returns ``Rules`` (target, rhs), ``UsedEquationIndices`` (1-based rows the
    rules come from), ``RuleEquationIndices`` (per rule, only when every
    target has a direct single-target row), ``PivotColumns``, ``Rank`` and
    ``EquationCount`` (linear rows used).
    """
    prefix = progress_prefix or {}
    empty = {"Rules": [], "UsedEquationIndices": [], "PivotColumns": [], "Rank": 0, "EquationCount": 0}
    if not equations or not target_vars:
        return empty

    target_set = set(target_vars)
    column_index = {var: index for index, var in enumerate(target_vars)}
    # Rows with an atom FLINT cannot take as a generator (a noncommutative
    # symbol, an Indexed coupling) are not term dicts: they split on their Exprs.
    symbols = set().union(*(equation.free_symbols for equation in equations))
    space = PolynomialSpace(
        sorted((symbol for symbol in symbols if isinstance(symbol, sp.Symbol) and symbol.is_commutative), key=str)
    )
    rows: list[dict[int, sp.Expr]] = []
    rhs_values: list[sp.Expr] = []
    used_indices: list[int] = []
    direct_rules: dict[sp.Symbol, tuple[sp.Expr, int, int]] = {}
    expr_row_count = 0

    for equation_index, equation in enumerate(equations, start=1):
        present = sorted(equation.free_symbols & target_set, key=lambda var: column_index[var])
        if not present:
            continue
        terms = space.terms(equation, laurent=True)
        if terms is None:
            expr_row_count += 1
            linear = _linear_expr_row(equation, present, target_set)
        else:
            linear = _linear_row(terms, present, space)
        if linear is None:
            continue
        coefficients, residual, negated_residual = linear
        row = {column_index[var]: coefficient for var, coefficient in coefficients.items()}
        rows.append(row)
        rhs_values.append(negated_residual)
        used_indices.append(equation_index)
        if len(row) == 1:
            ((target, coeff),) = coefficients.items()
            # The first valid row per target wins, so later rows need no cancel.
            if target in direct_rules:
                continue
            rhs = sp.cancel(-residual / coeff)
            if simplify_equations:
                rhs = simplify(rhs)
            if not _has_invalid_values(rhs) and not (rhs.free_symbols & target_set):
                direct_rules[target] = (sp.expand(rhs), equation_index, column_index[target])
    if not rows:
        return empty
    _emit_progress(
        progress_callback,
        "correlator_linear_block_scan_done",
        **prefix,
        linear_row_count=len(rows),
        expr_row_count=expr_row_count,
        direct_rule_count=len(direct_rules),
        variable_count=len(target_vars),
    )

    if len(direct_rules) == len(target_vars):
        ordered_direct = sorted(
            direct_rules.items(),
            key=lambda item: (item[1][2], item[1][1], str(item[0])),
        )
        direct_map = {var: rhs for var, (rhs, _, _) in ordered_direct}
        safe = True
        for equation in equations:
            reduced = sp.expand(equation.xreplace(direct_map))
            if _has_invalid_values(reduced) or (reduced.free_symbols & target_set):
                safe = False
                break
        if safe:
            return {
                "Rules": [(var, rhs) for var, (rhs, _, _) in ordered_direct],
                "UsedEquationIndices": [equation_index for _, (_, equation_index, _) in ordered_direct],
                "RuleEquationIndices": [equation_index for _, (_, equation_index, _) in ordered_direct],
                "PivotColumns": [col for _, (_, _, col) in ordered_direct],
                "Rank": len(ordered_direct),
                "EquationCount": len(rows),
            }

    independence = _independent_row_data(
        rows,
        len(target_vars),
        progress_callback=progress_callback,
        progress_prefix={**prefix, "phase": "correlator_block_independence"},
    )
    independent_rows = [int(row) - 1 for row in independence.independent_rows]
    if not independent_rows:
        return {**empty, "UsedEquationIndices": used_indices, "EquationCount": len(rows)}

    rhs_column = len(target_vars)
    matrix_entries: dict[tuple[int, int], sp.Expr] = {}
    selected_used_indices: list[int] = []
    for selected_row_index, source_row_index in enumerate(independent_rows):
        selected_used_indices.append(used_indices[source_row_index])
        for col, value in rows[source_row_index].items():
            matrix_entries[(selected_row_index, col)] = value
        rhs = rhs_values[source_row_index]
        if rhs != 0:
            matrix_entries[(selected_row_index, rhs_column)] = rhs

    augmented = sp.MutableSparseMatrix(len(independent_rows), len(target_vars) + 1, matrix_entries)
    try:
        reduced_domain_matrix, pivots = augmented.to_DM().rref()
        reduced = reduced_domain_matrix.to_Matrix()
    except PolynomialError:  # noncommutative entries fit no domain
        _emit_progress(progress_callback, "correlator_block_rref_expr_fallback", **prefix)
        reduced, pivots = augmented.rref(simplify=False)
    variable_pivots = [int(pivot) for pivot in pivots if pivot < len(target_vars)]
    if not variable_pivots:
        return {
            **empty,
            "UsedEquationIndices": selected_used_indices,
            "Rank": len(pivots),
            "EquationCount": len(independent_rows),
        }

    rules: list[tuple[sp.Symbol, sp.Expr]] = []
    for row_index, pivot_col in enumerate(variable_pivots):
        expr = reduced[row_index, rhs_column]
        others = [
            reduced[row_index, col] * target_vars[col]
            for col in range(len(target_vars))
            if col != pivot_col and reduced[row_index, col] != 0
        ]
        if others:
            expr = sp.expand(expr - sp.Add(*others))
        if simplify_equations:
            expr = simplify(expr)
        if not _has_invalid_values(expr):
            rules.append((target_vars[pivot_col], sp.expand(expr)))

    return {
        "Rules": rules,
        "UsedEquationIndices": selected_used_indices,
        "PivotColumns": variable_pivots,
        "Rank": len(pivots),
        "EquationCount": len(independent_rows),
    }
