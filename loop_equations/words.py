from __future__ import annotations

from functools import lru_cache
from itertools import product
from typing import Any

from .variables import Word, as_word


def canonical_reversal_word(word: Word) -> Word:
    resolved = as_word(word)
    reversed_word = tuple(reversed(resolved))
    return min(resolved, reversed_word)


def canonical_dihedral_word(word: Word) -> Word:
    """Least rotation of the word or its reversal: the single-trace (cyclic + reversal) class."""
    return _canonical_dihedral_word(as_word(word))


@lru_cache(maxsize=1 << 16)
def _canonical_dihedral_word(word: Word) -> Word:
    # Cached: a pure function of a short tuple, hit thousands of times per word by
    # generation, symmetry orbits and the correlator basis change.
    n = len(word)
    if n == 0:
        return ()
    reverse = word[::-1]
    return min(min(word[k:] + word[:k] for k in range(n)), min(reverse[k:] + reverse[:k] for k in range(n)))


def words_ending_with_non_resolvent(
    length: int,
    matrix_indices: tuple[Any, ...],
    non_resolvent_indices: tuple[Any, ...],
) -> list[Word]:
    if length < 0:
        return []
    if length == 0:
        return [()]
    return [
        tuple(prefix) + (last,)
        for prefix in product(matrix_indices, repeat=length - 1)
        for last in non_resolvent_indices
    ]


def all_resolvent_words(
    level: int,
    matrix_indices: tuple[Any, ...],
    non_resolvent_indices: tuple[Any, ...],
) -> list[Word]:
    if level < 1:
        return []
    if level == 1:
        return [(index,) for index in non_resolvent_indices]
    return [
        (first,) + tuple(inner) + (last,)
        for first in non_resolvent_indices
        for last in non_resolvent_indices
        for inner in product(matrix_indices, repeat=level - 2)
    ]


def unique_resolvent_words(level: int, matrix_indices: tuple[Any, ...], resolvent_index: Any) -> list[Word]:
    non_resolvent = tuple(index for index in matrix_indices if index != resolvent_index)
    seen: dict[Word, None] = {}
    for word in all_resolvent_words(level, matrix_indices, non_resolvent):
        seen.setdefault(canonical_reversal_word(word), None)
    return list(seen)


def unique_correlator_words(level: int, matrix_indices: tuple[Any, ...]) -> list[Word]:
    if level < 1:
        return []
    seen: dict[Word, None] = {}
    for word in product(matrix_indices, repeat=level):
        seen.setdefault(canonical_dihedral_word(tuple(word)), None)
    return list(seen)


def variations_for_level(level: int, matrix_indices: tuple[Any, ...], resolvent_index: Any) -> list[tuple[Word, Word]]:
    non_resolvent = tuple(index for index in matrix_indices if index != resolvent_index)
    if level == 0:
        return [((), ())]

    pairs: list[tuple[Word, Word]] = []
    for right_length in range(0, level // 2 + 1):
        left_words = words_ending_with_non_resolvent(level - right_length, matrix_indices, non_resolvent)
        right_words = words_ending_with_non_resolvent(right_length, matrix_indices, non_resolvent)
        pairs.extend((left, right) for left in left_words for right in right_words)
    return pairs


def variation_list_up_to_level(model: Any, level: int) -> list[tuple[Word, Word]]:
    if level == 0:
        return [((), ())]
    variations: list[tuple[Word, Word]] = [((), ())]
    upper = min(level, model.max_level)
    for current in range(1, upper + 1):
        variations.extend(model.variations_by_level.get(current, ()))
    return variations
