"""Rewrite correlators of transformed matrices in a symmetric reference basis.

When a model's matrices are linear combinations ``M_i = sum_j W[i][j] X_j`` of
the matrices of a permutation-symmetric reference model (e.g. the plain
3-state Potts action), every correlator ``<tr M_w1 ... M_wk>`` expands by
linearity of the trace into reference correlators ``<tr X_v1 ... X_vk>``.
Those reference correlators satisfy both the dihedral trace identities and the
index-permutation identities of the reference action, so rewriting the loop
equations in canonical reference correlators removes correlator unknowns that
the M-form of the action hides. The length-1 case is the familiar
``<tr M_0> = (sum_j W[0][j]) * <tr X_0>`` for an S3-symmetric Potts measure.

The resolvent unknowns are deliberately left untouched: the insertion
``1/(z - M_0)`` is only preserved by reference permutations that stabilize the
``M_0`` combination, so no analogous reduction exists for resolvent words of an
asymmetric combination.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import product
from typing import Any

import sympy as sp

from .variables import (
    Word,
    expression_loop_symbols,
    loop_symbol,
    parse_loop_symbol,
    substitute_and_expand,
)
from .words import canonical_dihedral_word


def orbit_canonical_correlator_word(word: Word, permutations: Sequence[Mapping[Any, Any]]) -> Word:
    """Canonical representative of a correlator word under trace + index symmetries.

    Minimizes the dihedral (cyclic + reversal) canonical form over the given
    index permutations of the reference model.
    """
    return min(
        canonical_dihedral_word(tuple(permutation.get(index, index) for index in word))
        for permutation in permutations
    )


def correlator_expansion_rules(
    correlator_symbols: Sequence[sp.Symbol],
    weight_rows: Mapping[Any, Mapping[Any, sp.Expr]],
    permutations: Sequence[Mapping[Any, Any]],
    *,
    source_base: str = "p",
    target_base: str = "q",
) -> dict[sp.Symbol, sp.Expr]:
    """Build substitution rules expanding M-word correlators into the reference basis.

    ``weight_rows[i]`` maps reference indices to the coefficients of
    ``M_i = sum_j weight_rows[i][j] X_j``. Each rule sends a ``source_base``
    correlator symbol to a linear combination of ``target_base`` symbols keyed
    by orbit-canonical reference words of the same length.
    """
    orbit_words: dict[Word, Word] = {}
    rules: dict[sp.Symbol, sp.Expr] = {}
    for symbol in correlator_symbols:
        parsed = parse_loop_symbol(symbol)
        if parsed is None:
            continue
        base, word = parsed
        if base != source_base or not word:
            continue
        letter_choices = [list(weight_rows[m_index].items()) for m_index in word]
        accumulated: dict[Word, sp.Expr] = {}
        for combination in product(*letter_choices):
            coefficient = sp.Integer(1)
            reference_word = []
            for x_index, weight in combination:
                coefficient *= weight
                reference_word.append(x_index)
            reference = tuple(reference_word)
            canonical = orbit_words.get(reference)
            if canonical is None:
                canonical = orbit_words[reference] = orbit_canonical_correlator_word(reference, permutations)
            accumulated[canonical] = accumulated.get(canonical, sp.Integer(0)) + coefficient
        expansion = sp.Integer(0)
        for canonical_word, total_coefficient in accumulated.items():
            if total_coefficient != 0:
                expansion += total_coefficient * loop_symbol(target_base, canonical_word)
        rules[symbol] = sp.expand(expansion)
    return rules


def expand_correlators_to_reference_basis(
    equations: Sequence[sp.Expr],
    weight_rows: Mapping[Any, Mapping[Any, sp.Expr]],
    permutations: Sequence[Mapping[Any, Any]],
    *,
    source_base: str = "p",
    target_base: str = "q",
) -> tuple[list[sp.Expr], dict[sp.Symbol, sp.Expr]]:
    """Rewrite every ``source_base`` correlator in ``equations`` in the reference basis.

    Returns the rewritten (expanded) equations and the substitution rules used.
    The rules are exact identities (linearity of the trace plus the reference
    model's symmetries), so the rewritten system is equivalent to the original.
    """
    symbols = expression_loop_symbols(list(equations), [source_base])
    rules = correlator_expansion_rules(
        symbols,
        weight_rows,
        permutations,
        source_base=source_base,
        target_base=target_base,
    )
    if not rules:
        return list(equations), {}
    return substitute_and_expand(equations, rules), rules


__all__ = [
    "correlator_expansion_rules",
    "expand_correlators_to_reference_basis",
    "orbit_canonical_correlator_word",
]
