from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import sympy as sp

from ...variables import is_expanded_polynomial


def _expanded(expr: Any) -> sp.Expr:
    """``sp.expand(expr)``, returning an expression already in canonical expanded form as it is.

    The ONE expand-skip helper of the package. Stages re-normalize equations
    that earlier stages already expanded, and ``sp.expand`` rebuilds every
    product term (``fraction`` and a division per term, for several hints)
    only to return an identical expression; on whatever
    :func:`~loop_equations.variables.is_expanded_polynomial` accepts it is the
    identity, so that is skipped. Anything else is expanded by SymPy, so the
    result is always exactly ``sp.expand``'s.
    """
    expr = sp.sympify(expr)
    return expr if is_expanded_polynomial(expr, laurent=True) else sp.expand(expr)


def normalize_equation(eq: sp.Expr | sp.Equality) -> sp.Expr:
    if isinstance(eq, sp.Equality):
        return _expanded(eq.lhs - eq.rhs)
    return _expanded(eq)


def normalize_equation_list_with_indices(equations: list[sp.Expr] | tuple[sp.Expr, ...]) -> dict[str, Any]:
    normalized = [normalize_equation(eq) for eq in equations]
    keep_positions = [idx for idx, eq in enumerate(normalized, start=1) if eq != 0]
    return {
        "Equations": [normalized[idx - 1] for idx in keep_positions],
        "OriginalIndices": keep_positions,
    }


def _equation_key(expr: sp.Expr) -> sp.Expr:
    """Canonical dedup key: the expanded expression itself.

    Expanded SymPy expressions hash and compare structurally, which makes the
    expression a much cheaper dictionary key than its ``srepr`` string.
    """
    return _expanded(expr)


def _dedup_equations(equations: Sequence[sp.Expr]) -> list[sp.Expr]:
    """Drop zero equations and deduplicate by :func:`_equation_key`, keeping first occurrences."""
    seen: dict[sp.Expr, sp.Expr] = {}
    for equation in equations:
        if equation != 0:
            seen.setdefault(_equation_key(equation), equation)
    return list(seen.values())
