from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence

import sympy as sp

from ..common import (
    _has_invalid_values,
    loop_variable_depth,
)

#: An expression simplifier, ``sp.simplify`` or :func:`_memoized_simplify`'s.
Simplifier = Callable[[sp.Expr], sp.Expr]


def _memoized_simplify() -> Simplifier:
    """``sp.simplify`` remembered per input expression, for the expressions of one solve.

    ``sp.simplify`` is a deterministic function of its input, and one
    correlator solve keeps meeting the same inputs: the normalization pass
    that confirms a converged rule re-simplifies the expansion of a simplified
    rule, which is usually the very expression that produced it, and passes
    re-reduce equations to expressions already simplified. Reusing the result
    is exact.
    """
    results: dict[sp.Expr, sp.Expr] = {}

    def simplify(expr: sp.Expr) -> sp.Expr:
        result = results.get(expr)
        if result is None:
            result = results[expr] = sp.simplify(expr)
        return result

    return simplify


def _normalize_correlator_rules(
    rules: list[tuple[sp.Symbol, sp.Expr]],
    simplify: Simplifier | None,
) -> list[tuple[sp.Symbol, sp.Expr]]:
    """Substitute every later (shallower) rule into each earlier rule until nothing changes.

    Rules are ordered deepest first; each pass rewrites every rule's rhs with
    the rules after it (``expand``, then ``simplify`` when given), dropping
    rules that become invalid and identities.
    """
    dedup: dict[sp.Symbol, sp.Expr] = {}
    for lhs, rhs in rules:
        dedup.setdefault(lhs, rhs)
    current = sorted(dedup.items(), key=lambda item: (-loop_variable_depth(item[0]), str(item[0])))
    max_passes = max(1, 4 * len(current))
    for _ in range(max_passes):
        changed = False
        previous = current
        position = {lhs: index for index, (lhs, _) in enumerate(previous)}
        next_rules: list[tuple[sp.Symbol, sp.Expr]] = []
        for index, (lhs, rhs) in enumerate(previous):
            # Only the later rules for symbols of ``rhs`` can rewrite it.
            tail = {
                symbol: previous[position[symbol]][1] for symbol in rhs.free_symbols if position.get(symbol, -1) > index
            }
            new_rhs = sp.expand(rhs.xreplace(tail))
            if simplify is not None:
                new_rhs = simplify(new_rhs)
            if _has_invalid_values(new_rhs):
                changed = True
                continue
            changed = changed or new_rhs != rhs
            next_rules.append((lhs, new_rhs))
        current = [(lhs, rhs) for lhs, rhs in next_rules if lhs != rhs]
        if not changed:
            break
    return current


def _rules_fingerprint(rules: Sequence[tuple[sp.Symbol, sp.Expr]]) -> str:
    digest = hashlib.sha256()
    for lhs, rhs in sorted(rules, key=lambda item: str(item[0])):
        digest.update(sp.srepr(lhs).encode("utf-8"))
        digest.update(b"\0")
        digest.update(sp.srepr(sp.expand(rhs)).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()
