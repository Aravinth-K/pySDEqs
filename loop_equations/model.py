from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial
from typing import Any, TypeVar

import sympy as sp

from .noncommutative import (
    action_kernel_from_ordered,
    dihedral_canonical_terms,
    ordered_action_from_commutative_sympy,
    ordered_action_from_nc_sympy,
)
from .variables import Word
from .words import unique_correlator_words, unique_resolvent_words, variations_for_level

_T = TypeVar("_T")


class _ByLevel(Mapping[int, tuple[_T, ...]]):
    """Read-only inventory of levels 1..max_level, enumerated once on access.

    The word horizon bounds what can occur in an equation. A level-5 variation
    can reference a level-8 word, but generating it needs no level-8 variations.
    """

    def __init__(self, max_level: int, enumerate_level: Callable[[int], Sequence[_T]]) -> None:
        self._levels = range(1, max_level + 1)
        self._enumerate_level = enumerate_level
        self._cache: dict[int, tuple[_T, ...]] = {}

    def __getitem__(self, level: int) -> tuple[_T, ...]:
        if level not in self._levels:
            raise KeyError(level)
        if level not in self._cache:
            self._cache[level] = tuple(self._enumerate_level(int(level)))
        return self._cache[level]

    def __contains__(self, key: object) -> bool:
        return key in self._levels

    def __iter__(self) -> Iterator[int]:
        return iter(self._levels)

    def __len__(self) -> int:
        return len(self._levels)


@dataclass(frozen=True)
class LoopModel:
    """Compiled matrix-model data used by the generator and solver."""

    action: sp.Expr
    matrix_variables: tuple[sp.Symbol, ...]
    max_level: int
    matrix_indices: tuple[Any, ...]
    resolvent_index: Any = 0
    resolvent_symbol: str = "omega"
    correlator_symbol: str = "p"
    spectral_parameter: sp.Symbol = sp.Symbol("z")
    loop_schema: tuple[Word, ...] = ()
    action_coefficient_vectors: Mapping[Any, tuple[sp.Expr, ...]] = field(default_factory=dict)
    #: The symmetry detector compares trace words up to rotation and reversal.
    #: In particular, ``tr(ABAB)`` and ``tr(A²B²)`` have different keys.
    ordered_action_terms: Mapping[Word, sp.Expr] = field(default_factory=dict)
    resolvent_words_by_level: Mapping[int, tuple[Word, ...]] = field(default_factory=dict)
    correlator_words_by_level: Mapping[int, tuple[Word, ...]] = field(default_factory=dict)
    variations_by_level: Mapping[int, tuple[tuple[Word, Word], ...]] = field(default_factory=dict)


def matrix_symbols(prefix: str, count: int) -> tuple[sp.Symbol, ...]:
    """Create commuting SymPy symbols named ``prefix0``, ``prefix1``, ..."""
    symbols = sp.symbols(" ".join(f"{prefix}{i}" for i in range(count)), commutative=True)
    if count == 1:
        return (symbols,)
    return tuple(symbols)


def create_loop_model(
    action: sp.Expr,
    matrix_variables: Sequence[sp.Symbol],
    max_level: int,
    *,
    matrix_indices: Sequence[Any] | None = None,
    resolvent_index: Any = 0,
    resolvent_symbol: str | sp.Symbol = "omega",
    correlator_symbol: str | sp.Symbol = "p",
    spectral_parameter: str | sp.Symbol = "z",
    noncommutative: bool = False,
) -> LoopModel:
    """Compile an action and matrix variables into a loop-equation model.

    The action must be polynomial in the matrix variables. Its scalar
    coefficients may be rational functions of the couplings. By default,
    use commuting symbols from :func:`matrix_symbols` for interactions
    unambiguous up to cyclic rotation and reversal.

    To distinguish ``tr(ABAB)`` from ``tr(A²B²)``, construct the action with
    :func:`noncommutative.noncommutative_symbols` and pass
    ``noncommutative=True``. The kernel takes cyclic derivatives of the
    reversal-symmetrized action in both modes.
    """
    if not isinstance(max_level, int) or max_level < 1:
        raise ValueError(f"max_level must be a positive integer, got {max_level!r}")

    variables = tuple(matrix_variables)
    if matrix_indices is None:
        indices = tuple(range(len(variables)))
    else:
        indices = tuple(matrix_indices)

    if len(indices) != len(variables):
        raise ValueError("matrix_indices must have the same length as matrix_variables")
    if len(set(variables)) != len(variables):
        raise ValueError("matrix_variables must not contain duplicate symbols")
    if len(set(indices)) != len(indices):
        raise ValueError("matrix_indices must not contain duplicate indices")
    if resolvent_index not in indices:
        raise ValueError(f"resolvent_index {resolvent_index!r} is not present in matrix_indices")

    action_expr = sp.expand(sp.sympify(action))
    if noncommutative:
        ordered_action = ordered_action_from_nc_sympy(action_expr, variables, indices)
    else:
        ordered_action = ordered_action_from_commutative_sympy(action_expr, variables, indices)
    loop_schema, action_coefficients = action_kernel_from_ordered(ordered_action, indices)
    ordered_action_terms = dihedral_canonical_terms(ordered_action)

    return LoopModel(
        action=action_expr,
        matrix_variables=variables,
        max_level=max_level,
        matrix_indices=indices,
        resolvent_index=resolvent_index,
        resolvent_symbol=str(resolvent_symbol),
        correlator_symbol=str(correlator_symbol),
        spectral_parameter=sp.Symbol(str(spectral_parameter))
        if isinstance(spectral_parameter, str)
        else spectral_parameter,
        loop_schema=loop_schema,
        action_coefficient_vectors=action_coefficients,
        ordered_action_terms=ordered_action_terms,
        resolvent_words_by_level=_ByLevel(
            max_level, partial(unique_resolvent_words, matrix_indices=indices, resolvent_index=resolvent_index)
        ),
        correlator_words_by_level=_ByLevel(max_level, partial(unique_correlator_words, matrix_indices=indices)),
        variations_by_level=_ByLevel(
            max_level, partial(variations_for_level, matrix_indices=indices, resolvent_index=resolvent_index)
        ),
    )
