from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from functools import lru_cache

import sympy as sp

from ...variables import (
    canonical_variable_sort,
    expression_loop_symbols,
    expression_symbols,
    parse_loop_symbol,
    symbol_depth,
)


def loop_variable_depth(var: sp.Expr) -> int:
    depth = symbol_depth(var)
    return depth if depth is not None else 0


def _zero(expr: sp.Expr) -> bool:
    return bool(sp.simplify(expr) == 0)


def _has_invalid_values(exprs: sp.Expr | Sequence[sp.Expr]) -> bool:
    if isinstance(exprs, sp.Expr):
        values = [exprs]
    else:
        values = list(exprs)
    return any(expr.has(sp.zoo, sp.oo, -sp.oo, sp.nan) for expr in values)


def _maybe_simplify_linear_coeff(expr: sp.Expr, simplify: bool) -> sp.Expr:
    if simplify:
        return sp.simplify(expr)
    try:
        return sp.cancel(expr)
    except Exception:
        return expr


def _linear_coeff_is_zero(expr: sp.Expr, simplify: bool) -> bool:
    if expr == 0:
        return True
    if simplify:
        return _zero(expr)
    try:
        return bool(sp.cancel(expr) == 0)
    except Exception:
        return False


def _structured_loop_symbols(exprs: sp.Expr | Sequence[sp.Expr]) -> list[sp.Symbol]:
    symbols = expression_symbols(exprs)
    structured = []
    for symbol in symbols:
        parsed = parse_loop_symbol(symbol)
        if parsed is not None and parsed[1]:
            structured.append(symbol)
    return canonical_variable_sort(structured)


def _resolvent_symbol_from_variable(var: sp.Symbol) -> str:
    parsed = parse_loop_symbol(var)
    return str(var) if parsed is None else parsed[0]


def _resolvent_variable_for_symbol(var: sp.Symbol, resolvent_base: str) -> bool:
    parsed = parse_loop_symbol(var)
    return parsed is not None and parsed[0] == resolvent_base


def _resolvent_variable_level(var: sp.Symbol, resolvent_base: str) -> int | None:
    parsed = parse_loop_symbol(var)
    if parsed is None or parsed[0] != resolvent_base:
        return None
    return len(parsed[1])


def _max_loop_symbol_level(expressions: sp.Expr | Sequence[sp.Expr], base: str) -> int:
    """Max word length (level) over the loop symbols of ``base`` in ``expressions``.

    Accepts a single expression or a list. Returns 0 when none are present.
    """
    depths = []
    for symbol in expression_loop_symbols(expressions, [base]):
        parsed = parse_loop_symbol(symbol)
        if parsed is not None:
            depths.append(len(parsed[1]))
    return max(depths, default=0)


def _loop_symbol_depth_counts(symbols: Sequence[sp.Symbol]) -> dict[int, int]:
    counts: Counter[int] = Counter()
    for symbol in symbols:
        parsed = parse_loop_symbol(symbol)
        if parsed is not None:
            counts[len(parsed[1])] += 1
    return dict(sorted(counts.items()))


@lru_cache(maxsize=4096)
def _numeric_probe_value(index: int, sample_index: int = 1) -> sp.Rational:
    offset = 97 * (sample_index - 1)
    # Past the cached sieve, sp.prime(n >= 1000) runs a slow li() bisection
    # (milliseconds per call); extending the sieve first makes it a lookup.
    sp.sieve.extend_to_no(index + 11 + offset)
    return sp.Rational(sp.prime(index + 3 + offset), sp.prime(index + 11 + offset))
