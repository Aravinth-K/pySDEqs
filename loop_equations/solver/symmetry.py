from __future__ import annotations

from itertools import permutations
from math import factorial
from typing import Any

import sympy as sp

from ..model import LoopModel
from ..results import SymmetryReductionResult
from ..variables import (
    canonical_variable_sort,
    is_expanded_polynomial,
    loop_symbol,
    parse_loop_symbol,
)
from ..words import canonical_dihedral_word, canonical_reversal_word
from .common import ProgressCallback, _emit_progress


def _apply_permutation_to_word(word: tuple[Any, ...], permutation_map: dict[Any, Any]) -> tuple[Any, ...]:
    return tuple(permutation_map.get(index, index) for index in word)


def _apply_permutation_to_loop_symbol(symbol: sp.Symbol, model: LoopModel, permutation_map: dict[Any, Any]) -> sp.Expr:
    parsed = parse_loop_symbol(symbol)
    if parsed is None:
        return symbol
    base, word = parsed
    if base == model.resolvent_symbol:
        mapped = canonical_reversal_word(_apply_permutation_to_word(word, permutation_map))
        return loop_symbol(base, mapped)
    if base == model.correlator_symbol:
        mapped = canonical_dihedral_word(_apply_permutation_to_word(word, permutation_map))
        return sp.Integer(1) if not mapped else loop_symbol(base, mapped)
    return symbol


def _is_loop_variable_for_model(var: sp.Expr, model: LoopModel) -> bool:
    parsed = parse_loop_symbol(var)
    return parsed is not None and parsed[0] in {model.resolvent_symbol, model.correlator_symbol}


def _is_correlator_variable_for_model(var: sp.Expr, model: LoopModel) -> bool:
    parsed = parse_loop_symbol(var)
    return parsed is not None and parsed[0] == model.correlator_symbol


def _action_invariant(model: LoopModel, permutation_map: dict[Any, Any]) -> bool:
    """Whether ``permutation_map`` preserves the action as a single-trace polynomial.

    Compares the **ordered trace action** (cyclic+reversal canonical, the genuine
    operator content) rather than re-deriving from the commutative SymPy
    expression. This is correct for non-commutative interactions in both
    directions: a cyclic-only trace symmetry (e.g. the 3-cycle of ``tr(ABC)``) is
    found, and ``tr(ABAB)`` is never spuriously identified with ``tr(A^2 B^2)``.
    """
    permuted: dict[tuple[Any, ...], sp.Expr] = {}
    for word, coeff in model.ordered_action_terms.items():
        image = canonical_dihedral_word(_apply_permutation_to_word(word, permutation_map))
        permuted[image] = sp.expand(permuted.get(image, sp.Integer(0)) + coeff)

    original = {word: sp.expand(coeff) for word, coeff in model.ordered_action_terms.items()}
    permuted = {word: coeff for word, coeff in permuted.items() if coeff != 0}
    if original.keys() != permuted.keys():
        return False
    return all(sp.expand(original[word] - permuted[word]) == 0 for word in original)


def _permutation_candidates(
    model: LoopModel,
    *,
    fixed_indices: list[Any] | None = None,
    max_permutations: int = 720,
) -> list[dict[Any, Any]]:
    indices = tuple(model.matrix_indices)
    fixed = set(fixed_indices or [])
    permutable = tuple(index for index in indices if index not in fixed)
    if factorial(len(permutable)) > max_permutations:
        return [dict(zip(indices, indices, strict=True))]
    candidates = []
    for permuted in permutations(permutable):
        mapping = dict(zip(indices, indices, strict=True))
        mapping.update(dict(zip(permutable, permuted, strict=True)))
        candidates.append(mapping)
    return candidates


def _variable_orbits(
    vars_: list[sp.Symbol],
    permutations_: list[dict[Any, Any]],
    model: LoopModel,
) -> list[list[sp.Symbol]]:
    """Orbits of ``vars_`` under ``permutations_``, each canonically sorted, seeded in canonical order."""
    ordered = canonical_variable_sort(vars_)
    if all(all(perm.get(index, index) == index for index in model.matrix_indices) for perm in permutations_):
        return [[var] for var in ordered]

    remaining = set(ordered)
    orbits: list[list[sp.Symbol]] = []
    for seed in ordered:
        if seed not in remaining:
            continue
        orbit = {seed}
        frontier = [seed]
        remaining.discard(seed)
        while frontier:
            current = frontier.pop(0)
            for perm in permutations_:
                image = _apply_permutation_to_loop_symbol(current, model, perm)
                if isinstance(image, sp.Symbol) and image not in orbit:
                    orbit.add(image)
                    frontier.append(image)
                    remaining.discard(image)
        orbits.append(canonical_variable_sort(orbit))
    return orbits


def reduce_loop_equations_by_symmetry(
    equations: list[sp.Expr],
    unknown_vars: list[sp.Symbol],
    model: LoopModel,
    *,
    preserve_variables: list[sp.Symbol] | None = None,
    max_permutations: int = 720,
    progress_callback: ProgressCallback | None = None,
) -> SymmetryReductionResult:
    """Orbit-representative rules and reduced unknowns for the model's permutation symmetries.

    Loop symbols are identified along orbits of the action-preserving index
    permutations: resolvent words under those fixing the resolvent node (and every
    ``preserve_variables`` symbol), correlator words under the full invariance
    group. ``equations`` (expanded, as generated) only seed the orbits alongside
    ``unknown_vars``; ``representative_rules`` is a symbol-to-symbol map that
    callers apply themselves (``xreplace``), keeping their own provenance.
    """
    preserve = list(preserve_variables or [])

    _emit_progress(progress_callback, "symmetry_permutations_start")
    fixed_candidates = _permutation_candidates(
        model,
        fixed_indices=[model.resolvent_index],
        max_permutations=max_permutations,
    )
    invariant = [perm for perm in fixed_candidates if _action_invariant(model, perm)]
    if preserve:
        invariant = [
            perm
            for perm in invariant
            if all(_apply_permutation_to_loop_symbol(var, model, perm) == var for var in preserve)
        ]
    if not invariant:
        invariant = [dict(zip(model.matrix_indices, model.matrix_indices, strict=True))]
    full_candidates = _permutation_candidates(model, fixed_indices=[], max_permutations=max_permutations)
    full_invariant = [perm for perm in full_candidates if _action_invariant(model, perm)]
    _emit_progress(
        progress_callback,
        "symmetry_permutations_done",
        fixed_invariant_count=len(invariant),
        full_invariant_count=len(full_invariant),
    )

    loop_bases = {model.resolvent_symbol, model.correlator_symbol}
    loop_symbols: set[sp.Symbol] = set()
    for equation in equations:
        if not is_expanded_polynomial(equation):
            equation = sp.expand(equation)
        for symbol in equation.free_symbols:
            parsed = parse_loop_symbol(symbol)
            if parsed is not None and parsed[0] in loop_bases:
                loop_symbols.add(symbol)
    candidates = canonical_variable_sort(set(unknown_vars) | loop_symbols)
    loop_vars = [var for var in candidates if isinstance(var, sp.Symbol) and _is_loop_variable_for_model(var, model)]
    correlator_vars = [var for var in loop_vars if _is_correlator_variable_for_model(var, model)]

    _emit_progress(progress_callback, "symmetry_orbits_start", variable_count=len(loop_vars))
    representative_rules: dict[sp.Symbol, sp.Expr] = {}
    for orbit in _variable_orbits(loop_vars, invariant, model):
        for var in orbit[1:]:
            representative_rules[var] = orbit[0]
    for orbit in _variable_orbits(correlator_vars, full_invariant, model):
        if len(orbit) > 1:
            representative = orbit[0].xreplace(representative_rules)
            for var in orbit[1:]:
                representative_rules[var] = representative

    # Compose rules so p__2 -> p__1 and p__1 -> p__0 becomes p__2 -> p__0.
    for _ in range(max(1, 4 * len(representative_rules))):
        changed = False
        for lhs, rhs in list(representative_rules.items()):
            new_rhs = rhs.xreplace(representative_rules) if isinstance(rhs, sp.Expr) else rhs
            if new_rhs != rhs:
                representative_rules[lhs] = new_rhs
                changed = True
        if not changed:
            break
    representative_rules = {lhs: rhs for lhs, rhs in representative_rules.items() if lhs != rhs}

    reduced_unknown = canonical_variable_sort(
        expr for expr in (var.xreplace(representative_rules) for var in unknown_vars) if isinstance(expr, sp.Symbol)
    )
    _emit_progress(progress_callback, "symmetry_orbits_done", rule_count=len(representative_rules))
    return SymmetryReductionResult(
        applied=bool(representative_rules),
        reason="ReducedBySymmetry" if representative_rules else "NoNontrivialVariableOrbits",
        nontrivial_symmetry_count=max(0, len(invariant) - 1) + max(0, len(full_invariant) - 1),
        representative_rules=representative_rules,
        unknown_variables=reduced_unknown,
    )
