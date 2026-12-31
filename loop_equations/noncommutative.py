"""Ordered trace polynomials and their cyclic derivatives.

An action maps a tuple of matrix indices to the coefficient of its trace.
Noncommuting SymPy symbols preserve the distinction between ``tr(ABAB)`` and
``tr(A²B²)``. Commuting symbols suffice when each multiset of letters has
only one ordering up to cyclic rotation and reversal.

The kernel averages each word with its reversal before differentiation.
For Hermitian matrices the reversed trace is the complex conjugate, so this
projection retains the real part of each trace.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

import sympy as sp

from .variables import Word
from .words import canonical_dihedral_word

#: An ordered trace action: each key ``word`` denotes the single-trace term
#: ``tr(X_{word[0]} X_{word[1]} ...)`` with the given scalar coefficient.
OrderedTraceAction = Mapping[Word, sp.Expr]


def noncommutative_symbols(prefix: str, count: int) -> tuple[sp.Symbol, ...]:
    """Create ``count`` non-commutative SymPy matrix symbols ``prefix0`` ..."""
    return tuple(sp.Symbol(f"{prefix}{i}", commutative=False) for i in range(count))


def _reverse(word: Word) -> Word:
    return tuple(reversed(word))


def _nonzero_expanded(coefficients: Mapping[Word, sp.Expr]) -> dict[Word, sp.Expr]:
    """Expand every coefficient once and drop the ones that vanish."""
    expanded = ((word, sp.expand(coeff)) for word, coeff in coefficients.items())
    return {word: coeff for word, coeff in expanded if coeff != 0}


def reversal_symmetrize(action: OrderedTraceAction) -> dict[Word, sp.Expr]:
    """Project an ordered action onto its reversal-invariant part.

    Replaces ``c * tr(W)`` by ``(c/2) (tr(W) + tr(W^R))``. For Hermitian
    matrix arguments the averaged trace is the real part of ``tr(W)``.
    The projection leaves a reversal-invariant trace action unchanged.
    """
    out: defaultdict[Word, sp.Expr] = defaultdict(lambda: sp.Integer(0))
    for word, coeff in action.items():
        word = tuple(word)
        half = sp.Rational(1, 2) * coeff
        out[word] += half
        out[_reverse(word)] += half
    return _nonzero_expanded(out)


def cyclic_derivative(action: OrderedTraceAction, index: Any) -> dict[Word, sp.Expr]:
    """Cyclic (loop) derivative of ``tr`` of the action with respect to node ``index``.

    For a single term ``tr(W)``, every occurrence ``W = U . index . V`` contributes
    the word ``V . U`` (delete the differentiated letter, read the rest cyclically).
    The result is a kernel ``{remainder_word: coeff}`` summed over all terms and
    occurrences; it depends only on the cyclic class of each ``W``.
    """
    out: defaultdict[Word, sp.Expr] = defaultdict(lambda: sp.Integer(0))
    for word, coeff in action.items():
        word = tuple(word)
        for position, letter in enumerate(word):
            if letter == index:
                remainder = word[position + 1 :] + word[:position]
                out[remainder] += coeff
    return _nonzero_expanded(out)


def action_kernel_from_ordered(
    action: OrderedTraceAction,
    indices: Sequence[Any],
) -> tuple[tuple[Word, ...], dict[Any, tuple[sp.Expr, ...]]]:
    """Build ``(loop_schema, action_coefficient_vectors)`` from an ordered action.

    The action is reversal-symmetrized, then the cyclic derivative is taken at
    every node. ``loop_schema`` is the sorted union of all kernel words; each
    node's coefficient vector is aligned to that schema (zero where a node's
    kernel does not reach a word), exactly as the generator consumes it (each
    action term of a variation ``(left, right)`` inserts ``right + schema_word + left``).
    """
    symmetrized = reversal_symmetrize(action)
    kernels = {index: cyclic_derivative(symmetrized, index) for index in indices}

    schema_words = {word for kernel in kernels.values() for word in kernel}
    schema = tuple(sorted(schema_words, key=lambda word: (-len(word), word)))

    coefficient_vectors: dict[Any, tuple[sp.Expr, ...]] = {}
    for index in indices:
        kernel = kernels[index]
        coefficient_vectors[index] = tuple(kernel.get(word, sp.Integer(0)) for word in schema)
    return schema, coefficient_vectors


def dihedral_canonical_terms(action: OrderedTraceAction) -> dict[Word, sp.Expr]:
    """Collapse an ordered action onto cyclic+reversal (dihedral) canonical words.

    The symmetry detector compares these maps for the reversal-projected
    actions. Coefficients are summed over each class and zero totals dropped.
    """
    out: defaultdict[Word, sp.Expr] = defaultdict(lambda: sp.Integer(0))
    for word, coeff in action.items():
        out[canonical_dihedral_word(tuple(word))] += coeff
    return _nonzero_expanded(out)


def _matrix_index_map(
    variables: Sequence[sp.Symbol], indices: Sequence[Any], *, commutative: bool
) -> dict[sp.Symbol, Any]:
    for variable in variables:
        if not isinstance(variable, sp.Symbol) or variable.is_commutative is not commutative:
            kind = "commutative" if commutative else "noncommutative"
            raise ValueError(f"matrix_variables must be {kind} SymPy symbols, got {variable!r}")
    return dict(zip(variables, indices, strict=True))


def _validate_scalar(coeff: sp.Expr, matrix_to_index: Mapping[sp.Symbol, Any]) -> None:
    if not coeff.is_commutative or coeff.has(*matrix_to_index):
        raise ValueError(f"expected a polynomial in the matrix variables, found invalid coefficient {coeff!r}")


def _term_to_ordered_word(term: sp.Expr, matrix_to_index: Mapping[sp.Symbol, Any]) -> tuple[sp.Expr, Word]:
    """Split a single (possibly non-commutative) monomial into ``(scalar, word)``.

    ``Expr.args_cnc`` separates commutative scalars from the ordered list of
    non-commutative factors, so the word order is preserved exactly.
    """
    commutative_part, noncommutative_part = term.args_cnc()
    scalar = sp.Mul(*commutative_part) if commutative_part else sp.Integer(1)
    _validate_scalar(scalar, matrix_to_index)
    word: list[Any] = []
    for factor in noncommutative_part:
        if isinstance(factor, sp.Pow) and isinstance(factor.exp, sp.Integer) and factor.exp > 0:
            base, exponent = factor.base, int(factor.exp)
            if base not in matrix_to_index:
                raise ValueError(f"unrecognized matrix factor {base!r} in action term {term!r}")
            word.extend(matrix_to_index[base] for _ in range(exponent))
        elif factor in matrix_to_index:
            word.append(matrix_to_index[factor])
        else:
            raise ValueError(f"unrecognized non-commutative factor {factor!r} in action term {term!r}")
    return scalar, tuple(word)


def ordered_action_from_nc_sympy(
    action: sp.Expr,
    matrix_variables: Sequence[sp.Symbol],
    indices: Sequence[Any],
) -> dict[Word, sp.Expr]:
    """Parse a non-commutative SymPy action into an ordered trace polynomial.

    ``matrix_variables`` must be non-commutative symbols. Each additive term maps
    to one single-trace word; constant (matrix-free) terms are dropped (their
    cyclic derivative vanishes).
    """
    matrix_to_index = _matrix_index_map(matrix_variables, indices, commutative=False)
    expanded = sp.expand(sp.sympify(action))
    terms = expanded.args if isinstance(expanded, sp.Add) else (expanded,)

    out: defaultdict[Word, sp.Expr] = defaultdict(lambda: sp.Integer(0))
    for term in terms:
        scalar, word = _term_to_ordered_word(term, matrix_to_index)
        if not word:
            continue
        out[word] += scalar
    return _nonzero_expanded(out)


def _has_unique_trace_order(letters: Sequence[Any]) -> bool:
    """Can rotation and reversal relate all arrangements of these letters?

    Through length three the dihedral action realizes every permutation.
    For longer words, at most one exceptional letter can always be rotated
    into place. Otherwise a repeated letter can form one or two cyclic runs,
    which rotation and reversal preserve. If all letters differ, exchanging
    two neighbours changes the set of unordered adjacent pairs.
    """
    size = len(letters)
    return size <= 3 or max(Counter(letters).values()) >= size - 1


class AmbiguousCommutativeActionTerm(ValueError):
    """A commutative action term does not determine a unique ordered trace word.

    A multiset with more than one cyclic+reversal (dihedral) class -- e.g.
    ``{A, A, B, B}`` (``AABB`` vs ``ABAB``) -- cannot be lifted to an ordered
    word from commutative input. Specify the action with non-commutative symbols
    (``ordered_action_from_nc_sympy`` / ``create_loop_model(..., noncommutative=True)``).
    """


def ordered_action_from_commutative_sympy(
    action: sp.Expr,
    matrix_variables: Sequence[sp.Symbol],
    indices: Sequence[Any],
) -> dict[Word, sp.Expr]:
    """Lift a commutative SymPy action to an ordered trace polynomial.

    A commutative monomial fixes only the multiset of letters. It maps to an
    ordered trace word unambiguously exactly when that multiset has a single
    cyclic+reversal class, as for cubics and pure powers. Otherwise
    :class:`AmbiguousCommutativeActionTerm` is raised. Coefficients may
    depend on coupling parameters but must be independent of the matrices.
    """
    matrix_to_index = _matrix_index_map(matrix_variables, indices, commutative=True)
    expanded = sp.expand(sp.sympify(action))
    terms = expanded.args if isinstance(expanded, sp.Add) else (expanded,)

    out: defaultdict[Word, sp.Expr] = defaultdict(lambda: sp.Integer(0))
    for term in terms:
        coeff, factors = term.as_coeff_mul()
        multiset: list[Any] = []
        for factor in factors:
            is_matrix_power = isinstance(factor, sp.Pow) and factor.base in matrix_to_index
            if is_matrix_power and isinstance(factor.exp, sp.Integer) and factor.exp > 0:
                multiset.extend(matrix_to_index[factor.base] for _ in range(int(factor.exp)))
            elif factor in matrix_to_index:
                multiset.append(matrix_to_index[factor])
            else:
                _validate_scalar(factor, matrix_to_index)
                coeff = coeff * factor
        if not multiset:
            continue
        if not _has_unique_trace_order(multiset):
            raise AmbiguousCommutativeActionTerm(
                f"commutative term {term!r} admits multiple trace words up to rotation and reversal. "
                "Specify the action with non-commutative symbols"
            )
        # The sorted word is the least permutation, hence canonical in the unique class.
        out[tuple(sorted(multiset))] += coeff
    return _nonzero_expanded(out)


__all__ = [
    "AmbiguousCommutativeActionTerm",
    "OrderedTraceAction",
    "action_kernel_from_ordered",
    "cyclic_derivative",
    "dihedral_canonical_terms",
    "noncommutative_symbols",
    "ordered_action_from_commutative_sympy",
    "ordered_action_from_nc_sympy",
    "reversal_symmetrize",
]
