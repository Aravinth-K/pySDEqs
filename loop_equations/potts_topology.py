"""Connected ribbon-graph coefficients for the equal-cubic three-state Potts model.

With S = 1/2 sum (t2 I - J)_ij Tr Xi Xj + (t3/3) sum Tr Xi^3,
``PottsTopology(t2, boundaries).coefficient(lengths, genus=g, vertices=k)``
returns the coefficient of t3**k * N**(2-2*g-n) in the connected cumulant of
n *unnormalized* traces Tr(A_j**lengths[j]), A_j = sum_i boundaries[j][i] Xi.
These are the Laurent coefficients of n independently marked resolvents. The
expansion is formal about the centered Gaussian and uses orientable gluings.
No cut-off on generated word lengths or genus-zero spectral-curve input is used.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import combinations
from operator import index

import sympy as sp

_Word = tuple[int, ...]
_Traces = tuple[_Word, ...]


def _exact_scalar(value: sp.Expr) -> sp.Expr:
    value = sp.sympify(value)
    if not isinstance(value, sp.Expr) or value.is_commutative is not True or value.is_finite is False:
        raise ValueError("expected a finite commutative scalar")
    if value.has(sp.Float, sp.nan, sp.zoo):
        raise ValueError("expected an exact finite scalar")
    return value


def _nonnegative(value: int) -> int:
    result = index(value)
    if result < 0:
        raise ValueError("genus, vertex order and lengths must be nonnegative")
    return result


def _cyclic(word: _Word) -> _Word:
    # Reversing an individual spectator trace need not preserve the cumulant.
    return min((word[i:] + word[:i] for i in range(len(word))), default=())


class PottsTopology:
    """Coefficientwise Schwinger-Dyson recursion with independent boundary weights."""

    def __init__(self, t2: sp.Expr, boundaries: Sequence[Sequence[sp.Expr]]) -> None:
        mass = _exact_scalar(t2)
        if mass.is_zero or (mass - 3).is_zero:
            raise ValueError("the Potts quadratic form is singular at t2=0 and t2=3")
        if not boundaries or any(len(row) != 3 for row in boundaries):
            raise ValueError("supply at least one boundary, each with three Potts color weights")
        # The first three tokens are native colors. Further tokens stand for
        # complete boundary insertions, paired by bilinearity without expanding words.
        rows = list(sp.eye(3).tolist())
        self._tokens = []
        for weights in boundaries:
            row = [_exact_scalar(value) for value in weights]
            if row not in rows:
                rows.append(row)
            self._tokens.append(rows.index(row))
        letters = sp.Matrix(rows)
        propagator = sp.eye(3) / mass + sp.ones(3) / (mass * (mass - 3))
        self._pairs = (letters * propagator * letters.T).tolist()
        self._cache: dict[tuple[int, int, _Traces], sp.Expr] = {}

    def coefficient(self, lengths: Sequence[int], *, genus: int = 0, vertices: int = 0) -> sp.Expr:
        """Return [t3**vertices] at the specified genus and ordered boundary lengths."""
        if len(lengths) != len(self._tokens):
            raise ValueError("supply one length per boundary")
        traces = tuple((token,) * _nonnegative(n) for token, n in zip(self._tokens, lengths, strict=True))
        return self._connected(_nonnegative(genus), _nonnegative(vertices), traces)

    def _connected(self, genus: int, vertices: int, traces: _Traces) -> sp.Expr:
        if () in traces:
            return sp.S.One if len(traces) == 1 and genus == vertices == 0 else sp.S.Zero
        half_edges = sum(map(len, traces)) + 3 * vertices
        # Euler's formula requires at least one index face in a nonempty connected gluing.
        if half_edges % 2 or 1 + half_edges // 2 - vertices - len(traces) < 2 * genus:
            return sp.S.Zero
        traces = tuple(sorted(_cyclic(word) for word in traces))
        key = (genus, vertices, traces)
        if key in self._cache:
            return self._cache[key]
        marked, spectators = traces[0], traces[1:]
        root, tail = marked[0], marked[1:]
        total = sp.S.Zero
        # Gaussian integration by parts against the cubic drift.
        if vertices:
            for color in range(3):
                pair = self._pairs[root][color]
                if pair != 0:
                    total -= pair * self._connected(genus, vertices - 1, (tail + (color, color), *spectators))
        for pos, token in enumerate(tail):
            pair = self._pairs[root][token]
            if pair != 0:
                left, right = tail[:pos], tail[pos + 1:]
                split = self._separating(genus, vertices, left, right, spectators)
                if genus:
                    split += self._connected(genus - 1, vertices, (left, right, *spectators))
                total += pair * split
        # Hitting another labelled trace joins it to the marked trace. The
        # cyclic order of the other letters around the hit is preserved.
        for j, spectator in enumerate(spectators):
            others = spectators[:j] + spectators[j + 1:]
            for pos, token in enumerate(spectator):
                pair = self._pairs[root][token]
                if pair != 0:
                    joined = tail + spectator[pos + 1:] + spectator[:pos]
                    total += pair * self._connected(genus, vertices, (joined, *others))
        self._cache[key] = total
        return total

    def _separating(self, genus: int, vertices: int, left: _Word, right: _Word, spectators: _Traces) -> sp.Expr:
        total = sp.S.Zero
        for size in range(len(spectators) + 1):
            for subset in combinations(range(len(spectators)), size):
                first = (left, *(spectators[i] for i in subset))
                second = (right, *(word for i, word in enumerate(spectators) if i not in subset))
                for g in range(genus + 1):
                    for k in range(vertices + 1):
                        part = self._connected(g, k, first)
                        if part != 0:
                            total += part * self._connected(genus - g, vertices - k, second)
        return total
