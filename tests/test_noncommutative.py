"""Ordered trace actions, their cyclic derivatives and the commutative shorthand."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from itertools import permutations
from typing import Any

import pytest
import sympy as sp
from sympy.utilities.iterables import partitions

from loop_equations.benchmarks._models import (
    build_generic_cubic_two_matrix_model,
    build_three_state_potts_free_boundary_model,
    build_three_state_potts_mixed_boundary_model,
    build_three_state_potts_model,
    build_three_state_potts_nonidentical_cubic_model,
    build_three_state_potts_quartic_node_model,
    build_three_state_potts_weighted_boundary_model,
)
from loop_equations.benchmarks.interpolating_boundary import (
    build_three_state_potts_interpolating_boundary_model,
)
from loop_equations.model import create_loop_model, matrix_symbols
from loop_equations.noncommutative import (
    AmbiguousCommutativeActionTerm,
    action_kernel_from_ordered,
    cyclic_derivative,
    noncommutative_symbols,
    ordered_action_from_commutative_sympy,
    ordered_action_from_nc_sympy,
    reversal_symmetrize,
)
from loop_equations.solver.symmetry import _action_invariant
from loop_equations.words import canonical_dihedral_word

Word = tuple[Any, ...]


def _split_scalar_and_word(expr: sp.Expr, matrix_to_index: Mapping[sp.Symbol, Any]) -> tuple[sp.Expr, Word]:
    expr = sp.sympify(expr)

    if expr in matrix_to_index:
        return sp.Integer(1), (matrix_to_index[expr],)

    if isinstance(expr, sp.Pow) and expr.base in matrix_to_index and expr.exp.is_integer and expr.exp > 0:
        return sp.Integer(1), tuple(matrix_to_index[expr.base] for _ in range(int(expr.exp)))

    if isinstance(expr, sp.Mul):
        scalar = sp.Integer(1)
        word: list[Any] = []
        for factor in expr.args:
            factor_scalar, factor_word = _split_scalar_and_word(factor, matrix_to_index)
            scalar *= factor_scalar
            word.extend(factor_word)
        return scalar, tuple(word)

    return expr, ()


def _derivative_kernel_association(
    derivative_expr: sp.Expr,
    matrix_to_index: Mapping[sp.Symbol, Any],
) -> dict[Word, sp.Expr]:
    expanded = sp.expand(derivative_expr)
    terms = expanded.args if isinstance(expanded, sp.Add) else (expanded,)
    merged: defaultdict[Word, sp.Expr] = defaultdict(lambda: sp.Integer(0))

    for term in terms:
        scalar, word = _split_scalar_and_word(term, matrix_to_index)
        merged[word] += scalar

    return {word: sp.expand(coeff) for word, coeff in merged.items() if coeff != 0}


def _legacy_commutative_action_kernel(
    action: sp.Expr,
    matrix_variables: Sequence[sp.Symbol],
    matrix_indices: Sequence[Any],
) -> tuple[tuple[Word, ...], dict[Any, tuple[sp.Expr, ...]]]:
    """Reference kernel from ordinary differentiation of commutative actions."""
    matrix_to_index = dict(zip(matrix_variables, matrix_indices, strict=True))
    derivative_exprs = {
        index: sp.diff(action, variable) for index, variable in zip(matrix_indices, matrix_variables, strict=True)
    }
    derivative_kernels = {
        index: _derivative_kernel_association(derivative_exprs[index], matrix_to_index) for index in matrix_indices
    }

    raw_schema = {tuple(sorted(word)) for kernels in derivative_kernels.values() for word in kernels}
    schema = sorted(raw_schema | {tuple(reversed(word)) for word in raw_schema}, key=lambda word: (-len(word), word))

    action_coefficient_vectors: dict[Any, tuple[sp.Expr, ...]] = {}
    for index in matrix_indices:
        kernel = derivative_kernels[index]
        coeffs: list[sp.Expr] = []
        for schema_word in schema:
            sorted_schema = tuple(sorted(schema_word))
            coeff = sum(
                value
                for word, value in kernel.items()
                if len(word) == len(schema_word) and tuple(sorted(word)) == sorted_schema
            )
            if schema_word != tuple(reversed(schema_word)):
                coeff = sp.Rational(1, 2) * coeff
            coeffs.append(sp.expand(coeff))
        action_coefficient_vectors[index] = tuple(coeffs)

    return tuple(schema), action_coefficient_vectors


def _kernel_maps(schema, coeffs, indices):
    """Induced ``{schema_word: coeff}`` per node, with zero coefficients dropped."""
    maps = {}
    for index in indices:
        expanded = ((word, sp.expand(coeff)) for word, coeff in zip(schema, coeffs[index], strict=True))
        maps[index] = {word: coeff for word, coeff in expanded if coeff != 0}
    return maps


ALL_BUILDERS = [
    build_three_state_potts_model,
    build_three_state_potts_mixed_boundary_model,
    build_three_state_potts_free_boundary_model,
    build_three_state_potts_weighted_boundary_model,
    build_three_state_potts_quartic_node_model,
    build_three_state_potts_nonidentical_cubic_model,
    build_generic_cubic_two_matrix_model,
    build_three_state_potts_interpolating_boundary_model,
]


@pytest.mark.parametrize("builder", ALL_BUILDERS, ids=lambda b: b.__name__)
def test_ordered_path_reproduces_legacy_kernel(builder):
    """Compare the two kernels on the cubic and pure-quartic benchmarks."""
    model, _ = builder(max_level=5)
    legacy_schema, legacy_coeffs = _legacy_commutative_action_kernel(
        model.action, model.matrix_variables, model.matrix_indices
    )
    legacy_map = _kernel_maps(legacy_schema, legacy_coeffs, model.matrix_indices)
    ordered_map = _kernel_maps(model.loop_schema, model.action_coefficient_vectors, model.matrix_indices)
    assert ordered_map == legacy_map


def test_cyclic_derivative_distinguishes_abab_from_aabb():
    """tr(ABAB) and tr(A^2 B^2) have genuinely different loop kernels."""
    A, B = noncommutative_symbols("X", 2)
    abab = ordered_action_from_nc_sympy(A * B * A * B, (A, B), (0, 1))
    aabb = ordered_action_from_nc_sympy(A * A * B * B, (A, B), (0, 1))

    d_abab = cyclic_derivative(reversal_symmetrize(abab), 0)
    d_aabb = cyclic_derivative(reversal_symmetrize(aabb), 0)

    # dA tr(ABAB) = 2 BAB ; dA tr(A^2 B^2) = ABB + BBA (distinct ordered words).
    assert d_abab == {(1, 0, 1): sp.Integer(2)}
    assert d_aabb == {(0, 1, 1): sp.Integer(1), (1, 1, 0): sp.Integer(1)}
    assert d_abab != d_aabb


def test_pure_quartic_kernel_is_a_single_palindrome():
    """A pure quartic tr(A^4) differentiates to 4 A^3 with no ordering ambiguity."""
    (A,) = noncommutative_symbols("X", 1)
    quartic = ordered_action_from_nc_sympy(A**4, (A,), (0,))
    assert cyclic_derivative(reversal_symmetrize(quartic), 0) == {(0, 0, 0): sp.Integer(4)}


@pytest.mark.parametrize("ordered", [False, True])
def test_matrix_symbols_must_match_the_action_mode(ordered):
    a, b = matrix_symbols("X", 2) if ordered else noncommutative_symbols("X", 2)
    with pytest.raises(ValueError, match="matrix_variables"):
        create_loop_model((a**2 + b**2) / 2, (a, b), 4, noncommutative=ordered)


def test_commutative_adapter_rejects_nonpolynomial_matrix_dependence():
    a, b = matrix_symbols("X", 2)
    n = sp.Symbol("n", integer=True, positive=True)
    for invalid in (1 / a, b / (1 + a), sp.sqrt(a), b * sp.sin(a), a**n):
        with pytest.raises(ValueError, match="polynomial in the matrix variables"):
            create_loop_model(a**2 / 2 + invalid, (a, b), 4)


def test_ordered_adapter_rejects_matrix_dependence_inside_a_scalar():
    (a,) = noncommutative_symbols("X", 1)
    scalar = sp.Function("f", commutative=True)(a)
    with pytest.raises(ValueError, match="polynomial in the matrix variables"):
        ordered_action_from_nc_sympy(scalar * a, (a,), (0,))


@pytest.mark.parametrize("ordered", [False, True])
def test_rational_scalar_couplings_survive_action_parsing(ordered):
    (a,) = noncommutative_symbols("X", 1) if ordered else matrix_symbols("X", 1)
    g = sp.Symbol("g")
    model = create_loop_model(a**2 / (1 + g) + 1 / g, (a,), 4, noncommutative=ordered)
    assert model.loop_schema == ((0,),)
    assert model.action_coefficient_vectors[0] == (2 / (1 + g),)


def test_trace_order_ambiguity_matches_exhaustive_permutations():
    # Integer partitions enumerate all multiplicity patterns up to renaming.
    variables = matrix_symbols("X", 6)
    indices = tuple(range(len(variables)))
    for length in range(1, 7):
        for partition in partitions(length):
            counts = [size for size, copies in partition.items() for _ in range(copies)]
            letters = tuple(i for i, count in enumerate(counts) for _ in range(count))
            classes = {canonical_dihedral_word(word) for word in permutations(letters)}
            term = sp.prod(variables[i] for i in letters)
            if len(classes) == 1:
                assert ordered_action_from_commutative_sympy(term, variables, indices) == {next(iter(classes)): 1}
            else:
                with pytest.raises(AmbiguousCommutativeActionTerm):
                    ordered_action_from_commutative_sympy(term, variables, indices)


def test_high_degree_pure_power_has_a_single_trace_order():
    (a,) = matrix_symbols("X", 1)
    assert ordered_action_from_commutative_sympy(a**20, (a,), (0,)) == {(0,) * 20: 1}


def test_noncommutative_input_accepts_mixed_quartic():
    """The explicit word AABB has a well-defined cyclic derivative."""
    A, B = noncommutative_symbols("X", 2)
    schema, coeffs = action_kernel_from_ordered(
        ordered_action_from_nc_sympy(A * A * B * B, (A, B), (0, 1)), (0, 1)
    )
    # Node 0 reaches ABB and BBA; node 1 reaches AAB and BAA (the reversal pair).
    node0 = {word: c for word, c in zip(schema, coeffs[0], strict=True) if c != 0}
    assert node0 == {(0, 1, 1): sp.Integer(1), (1, 1, 0): sp.Integer(1)}


def _build_two_matrix_quartic(alpha_val, beta_val, g_val=None):
    g_val = sp.Rational(1, 16) if g_val is None else g_val
    A, B = noncommutative_symbols("X", 2)
    g, alpha, beta = sp.symbols("g alpha beta")
    action = (
        sp.Rational(1, 2) * (A**2 + B**2)
        + (g / 4) * (A**4 + B**4)
        + (alpha / 2) * (A * B * A * B)
        + beta * (A * A * B * B)
    )
    action = action.subs({g: g_val, alpha: alpha_val, beta: beta_val})
    return create_loop_model(action, (A, B), 7, matrix_indices=(0, 1), resolvent_index=0, noncommutative=True)


def test_symmetry_two_matrix_quartic_finds_AB_swap_but_not_node_fixed():
    """A<->B is a full symmetry of the symmetric quartic; it does not fix node 0."""
    g = sp.Rational(1, 16)
    model = _build_two_matrix_quartic(alpha_val=g, beta_val=g)
    swap = {0: 1, 1: 0}
    identity = {0: 0, 1: 1}
    assert _action_invariant(model, swap)
    assert _action_invariant(model, identity)


def test_symmetry_not_invariant_when_only_one_matrix_has_a_self_term():
    """The cubic term in A breaks exchange symmetry."""
    A, B = noncommutative_symbols("X", 2)
    action = sp.Rational(1, 2) * (A**2 + B**2) + A**3  # asymmetric on purpose
    model = create_loop_model(action, (A, B), 5, matrix_indices=(0, 1), resolvent_index=0, noncommutative=True)
    assert not _action_invariant(model, {0: 1, 1: 0})
    assert _action_invariant(model, {0: 0, 1: 1})


def test_symmetry_three_matrix_cubic_finds_cyclic_trace_symmetry():
    """tr(ABC+ACB) is invariant under the 3-cycle -- a cyclic-only trace symmetry
    that a literal (non-cyclic) action comparison would miss."""
    A, B, C = noncommutative_symbols("X", 3)
    g = sp.Rational(1, 16)
    action = (
        sp.Rational(1, 2) * (A**2 + B**2 + C**2)
        + (g / 3) * (A**3 + B**3 + C**3)
        + g * (A * B * C + A * C * B)
    )
    model = create_loop_model(action, (A, B, C), 5, matrix_indices=(0, 1, 2), resolvent_index=0, noncommutative=True)
    three_cycle = {0: 1, 1: 2, 2: 0}
    swap_bc = {0: 0, 1: 2, 2: 1}
    assert _action_invariant(model, three_cycle)  # full S3 generator
    assert _action_invariant(model, swap_bc)  # fixes node 0 (resolvent node)
