from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable, Sequence
from dataclasses import dataclass, replace
from typing import Any, TypeVar

import sympy as sp

from ...variables import expression_loop_symbols
from .normalize import normalize_equation

_Entry = TypeVar("_Entry")


@dataclass(frozen=True)
class TrackedEquation:
    """A normalized loop equation tagged with the 1-based source indices it came from.

    ``carry_constraint`` flags entries carried down from a higher level during
    levelwise linear elimination (the old ``WorkingEntryType == "CarryConstraint"``).
    """

    equation: sp.Expr
    sources: tuple[int, ...] = ()
    carry_constraint: bool = False


def _tracked_expressions(entries: Sequence[TrackedEquation]) -> list[sp.Expr]:
    return [entry.equation for entry in entries]


def _entry_loop_symbols(entries: Sequence[TrackedEquation], base: str) -> list[sp.Symbol]:
    return expression_loop_symbols(_tracked_expressions(entries), [base])


def _merge_exact_duplicates(
    entries: Iterable[_Entry],
    value: Callable[[_Entry], Any],
    bucket_key: Callable[[_Entry], Hashable],
    rebuild: Callable[[_Entry, tuple[int, ...]], _Entry],
) -> list[_Entry]:
    """Drop zero entries and merge exact duplicates into the first occurrence.

    ``value(entry)`` is the exact equation (an Expr or an engine polynomial)
    compared with ``==``; ``bucket_key`` is a cheap hashable key that equal
    values share. Each kept entry is ``rebuild(first occurrence, sources)``
    with the sorted union of its duplicates' ``sources``.
    """
    kept: list[_Entry] = []
    sources: list[set[int]] = []
    buckets: dict[Hashable, list[int]] = {}
    for entry in entries:
        entry_value = value(entry)
        if entry_value == 0:
            continue
        bucket = buckets.setdefault(bucket_key(entry), [])
        for index in bucket:
            if value(kept[index]) == entry_value:
                sources[index].update(entry.sources)
                break
        else:
            bucket.append(len(kept))
            kept.append(entry)
            sources.append(set(entry.sources))
    return [rebuild(entry, tuple(sorted(merged))) for entry, merged in zip(kept, sources, strict=True)]


def _canonical_tracked_entries(
    entries: Sequence[TrackedEquation],
    *,
    assume_normalized: bool = False,
) -> list[TrackedEquation]:
    """Drop zero entries and merge duplicates, unioning their sources.

    Pass ``assume_normalized=True`` when every entry equation is already
    expanded (e.g. it was just produced by ``sp.expand``); that skips a full
    re-expansion pass, which is a significant cost on large equation sets.
    """
    if not assume_normalized:
        entries = [replace(entry, equation=normalize_equation(entry.equation)) for entry in entries]
    # Normalized (expanded) equations are canonical, so each is its own bucket key.
    return _merge_exact_duplicates(
        entries,
        lambda entry: entry.equation,
        lambda entry: entry.equation,
        lambda entry, sources: replace(entry, sources=sources),
    )


def _source_indices_for_local(entries: Sequence[TrackedEquation], local_indices: list[int]) -> list[int]:
    sources: set[int] = set()
    for idx in local_indices:
        if 1 <= idx <= len(entries):
            sources.update(entries[idx - 1].sources)
    return sorted(sources)
