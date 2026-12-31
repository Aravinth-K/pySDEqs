"""Block resolvent for the signed three-state Potts boundary transfer.

The proposed microscopic observable for the Affleck-Oshikawa-Saleur
"new" boundary (Kac label (2,2)) uses the color transfer
``T_ij = 1 - 3*delta_ij``, with ``exp(J_B) = -2``. For positive length L
its moment is ``W_L = (1/N) <Tr (A T)^L>`` with ``A = diag(X0, X1, X2)``.

The transfer is -3 times the orthogonal projection onto the plane
perpendicular to (1,1,1). Use its orthonormal basis
``g1 = (2,-1,-1)/sqrt(6)`` and ``g2 = (0,1,-1)/sqrt(2)``. Write
``h_s = (g1_s,g2_s)^T`` and ``D = diag(1,sqrt(3))``. The rational blocks
``C_s = -3 D h_s h_s^T D^-1`` are

    C_0 = [[-2, 0], [0, 0]],
    C_1 = [[-1/2,  1/2], [ 3/2, -3/2]],
    C_2 = [[-1/2, -1/2], [-3/2, -3/2]].

Since ``-3 h_i^T h_j = T_ij``, multiplying the rank-one blocks gives
``Tr_2(C_{s_1} ... C_{s_L}) = T_{s_1 s_2} ... T_{s_L s_1}`` for L >= 1.
The finite test :func:`transfer_identity_check` checks this identity up
to a given length. For the empty word the reduced trace is 2.

Let ``MM = sum_s C_s (x) X_s``, where (x) denotes a tensor product, and
``R = (z - MM)^-1``. Write ``Om_ab[w] = (1/N) <Tr(R_ab X_w)>`` and
``q_w = (1/N) <Tr X_w>``. The planar Schwinger-Dyson equations are

  (recursion)  z Om_ab[w] = delta_ab q_w + sum_{c,s} (C_s)_{ac} Om_cb[w + (s,)]
  (variation dX_s = X_u R_ab X_v)
     (t2-1) Om_ab[v+(s,)+u] + t3 Om_ab[v+(s,s)+u]
       - Om_ab[v+(s',)+u] - Om_ab[v+(s'',)+u]
   = sum_{u = u1 (s) u2} q_{u1} Om_ab[v+u2]
   + sum_{v = v1 (s) v2} Om_ab[v1+u] q_{v2}
   + sum_{c,d} (C_s)_{cd} Om_ac[u] Om_db[v],

Transposition in this basis gives ``Om_21[w] = 3 Om_12[rev w]`` and
``Om_aa[w] = Om_aa[rev w]``. Under the exchange ``X1 <-> X2`` the diagonal
entries are even and the off-diagonal entries are odd. The target
``Om_11[()] + Om_22[()]`` has leading term ``2/z`` from the
two channels, each normalized by N.

The correlator symbols use the S3 orbits of the Potts measure. In the
one-channel specialization ``C_0 = [1]`` and ``C_1 = C_2 = [0]`` the
target is the fixed-boundary resolvent of ``X0``.
"""
from __future__ import annotations

from functools import cache
from itertools import permutations, product

import sympy as sp

from ..correlator_basis import orbit_canonical_correlator_word
from ..variables import loop_symbol, parse_loop_symbol

Z = sp.Symbol("z")
T2, T3 = sp.symbols("t2 t3")

_HALF = sp.Rational(1, 2)
NEW_BOUNDARY_BLOCKS = {
    0: sp.ImmutableMatrix([[-2, 0], [0, 0]]),
    1: sp.ImmutableMatrix([[-_HALF, _HALF], [3 * _HALF, -3 * _HALF]]),
    2: sp.ImmutableMatrix([[-_HALF, -_HALF], [-3 * _HALF, -3 * _HALF]]),
}
SCALAR_FIXED_BLOCKS = {
    0: sp.ImmutableMatrix([[1]]),
    1: sp.ImmutableMatrix([[0]]),
    2: sp.ImmutableMatrix([[0]]),
}

_CHANNEL_TAG = {(1, 1): 7, (1, 2): 8, (2, 2): 9}
_S3_PERMS = [dict(zip((0, 1, 2), image, strict=True)) for image in permutations((0, 1, 2))]
UNIVERSAL_MODULI = tuple(
    loop_symbol("q", w) for w in [(0,), (0, 1), (0, 1, 2), (0, 1, 0, 2)]
)


def transfer_identity_check(max_length: int = 6) -> bool:
    """Check the cyclic transfer identity for all words of lengths 1 through ``max_length``."""
    t_mat = sp.Matrix(3, 3, lambda i, j: 1 - 3 * sp.KroneckerDelta(i, j))
    for length in range(1, max_length + 1):
        for colors in product((0, 1, 2), repeat=length):
            prod_c = sp.eye(2)
            for s in colors:
                prod_c = prod_c * NEW_BOUNDARY_BLOCKS[s]
            rhs = sp.prod(
                t_mat[colors[i], colors[(i + 1) % length]] for i in range(length)
            )
            if sp.expand(sp.trace(prod_c) - rhs) != 0:
                return False
    return True


def _kappa(word: tuple) -> tuple:
    return tuple({0: 0, 1: 2, 2: 1}[s] for s in word)


def universal_correlator_symbol(word: tuple) -> sp.Expr:
    """Canonical q-symbol under color permutations, rotations and reversal. The empty trace is 1."""
    if not word:
        return sp.Integer(1)
    return loop_symbol("q", orbit_canonical_correlator_word(tuple(word), _S3_PERMS))


class NewBoundaryTower:
    """Generator of the block-resolvent loop system for the new boundary."""

    def __init__(self, blocks=None, scalar: bool = False):
        self.scalar = scalar
        self.blocks = SCALAR_FIXED_BLOCKS if scalar else (blocks or NEW_BOUNDARY_BLOCKS)
        self.dim = self.blocks[0].shape[0]

    @cache  # noqa: B019 -- the same tower words recur in many variations
    def omega(self, a: int, b: int, word: tuple) -> sp.Expr:
        """Canonical tower symbol with fold coefficient (0 if it vanishes)."""
        if self.scalar:
            kw = _kappa(word)
            w = min(word, tuple(reversed(word)), kw, tuple(reversed(kw)))
            return loop_symbol("omega", (7,) + w)
        if (a, b) == (2, 1):
            return 3 * self.omega(1, 2, tuple(reversed(word)))
        if a == b:
            kw = _kappa(word)
            w = min(word, tuple(reversed(word)), kw, tuple(reversed(kw)))
            return loop_symbol("omega", (_CHANNEL_TAG[(a, b)],) + w)
        kw = _kappa(word)
        if kw == word:
            return sp.Integer(0)
        if kw < word:
            return -loop_symbol("omega", (8,) + kw)
        return loop_symbol("omega", (8,) + word)

    def _channels(self):
        return [(1, 1)] if self.scalar else [(1, 1), (1, 2), (2, 1), (2, 2)]

    def recursion_equations(self, max_word_len: int) -> list[sp.Expr]:
        eqs = []
        rng = range(1, self.dim + 1)
        for length in range(0, max_word_len + 1):
            for word in product((0, 1, 2), repeat=length):
                for a, b in self._channels():
                    lhs = Z * self.omega(a, b, word)
                    if a == b:
                        lhs -= universal_correlator_symbol(word)
                    lhs -= sum(
                        self.blocks[s][a - 1, c - 1] * self.omega(c, b, word + (s,))
                        for c in rng for s in (0, 1, 2)
                        if self.blocks[s][a - 1, c - 1] != 0
                    )
                    eqs.append(sp.expand(lhs))
        return eqs

    def variation_equations(self, max_variation: int) -> list[sp.Expr]:
        eqs = []
        rng = range(1, self.dim + 1)
        for total in range(0, max_variation + 1):
            for ulen in range(0, total + 1):
                for u in product((0, 1, 2), repeat=ulen):
                    for v in product((0, 1, 2), repeat=total - ulen):
                        for s in (0, 1, 2):
                            o1, o2 = (c for c in (0, 1, 2) if c != s)
                            for a, b in self._channels():
                                action = (
                                    (T2 - 1) * self.omega(a, b, v + (s,) + u)
                                    + T3 * self.omega(a, b, v + (s, s) + u)
                                    - self.omega(a, b, v + (o1,) + u)
                                    - self.omega(a, b, v + (o2,) + u)
                                )
                                jac = sp.Integer(0)
                                for pos, letter in enumerate(u):
                                    if letter == s:
                                        jac += (universal_correlator_symbol(u[:pos])
                                                * self.omega(a, b, v + u[pos + 1:]))
                                for pos, letter in enumerate(v):
                                    if letter == s:
                                        jac += (self.omega(a, b, v[:pos] + u)
                                                * universal_correlator_symbol(v[pos + 1:]))
                                for c in rng:
                                    for d in rng:
                                        coeff = self.blocks[s][c - 1, d - 1]
                                        if coeff != 0:
                                            jac += coeff * self.omega(a, c, u) * self.omega(d, b, v)
                                eqs.append(sp.expand(action - jac))
        return eqs

    def target_equation(self) -> sp.Expr:
        omega = loop_symbol("omega")
        if self.scalar:
            return omega - self.omega(1, 1, ())
        return omega - self.omega(1, 1, ()) - self.omega(2, 2, ())

    def build_system(self, variation_level: int, word_horizon: int | None = None):
        """Return equations deduplicated up to scale, resolvent unknowns and q-symbols."""
        horizon = word_horizon if word_horizon is not None else variation_level + 2
        eqs = [self.target_equation()]
        eqs += self.recursion_equations(horizon - 1)
        eqs += self.variation_equations(variation_level)
        seen, unique = set(), []
        for eq in eqs:
            if eq == 0:
                continue
            terms = sp.Add.make_args(eq)
            lead = min(terms, key=sp.default_sort_key)
            normalized = sp.expand(eq / lead.as_coeff_Mul()[0])
            key = sp.srepr(normalized)
            if key not in seen:
                seen.add(key)
                unique.append(normalized)
        omegas, qs = set(), set()
        for eq in unique:
            for sym in eq.free_symbols:
                parsed = parse_loop_symbol(sym)
                if parsed is None:
                    continue
                if parsed[0] == "omega":
                    omegas.add(sym)
                elif parsed[0] == "q":
                    qs.add(sym)
        return (unique,
                sorted(omegas, key=sp.default_sort_key),
                sorted(qs, key=sp.default_sort_key))


def necklace_moment(length: int) -> sp.Expr:
    """Exact necklace moment W_L in universal q-correlators (W_0 = 2)."""
    if length == 0:
        return sp.Integer(2)
    t_mat = sp.Matrix(3, 3, lambda i, j: 1 - 3 * sp.KroneckerDelta(i, j))
    total = sp.Integer(0)
    for colors in product((0, 1, 2), repeat=length):
        weight = sp.prod(
            t_mat[colors[i], colors[(i + 1) % length]] for i in range(length)
        )
        if weight != 0:
            total += weight * universal_correlator_symbol(colors)
    return sp.expand(total)


__all__ = [
    "NEW_BOUNDARY_BLOCKS",
    "NewBoundaryTower",
    "UNIVERSAL_MODULI",
    "necklace_moment",
    "transfer_identity_check",
    "universal_correlator_symbol",
]
