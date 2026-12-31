"""Coefficient oracles from direct ribbon pairings, independent of the loop recursion."""

from collections import Counter
from itertools import product
from math import factorial

import pytest
import sympy as sp

from loop_equations.potts_topology import PottsTopology


# At mass four D_ii = 1/2 and D_ij = 1/4. Enumerate labelled cubic interaction
# vertices as ordinary traces, then retain transitive oriented Wick pairings.
def _wick_reference(weights, lengths, vertices):
    native = sp.eye(3).tolist()
    gram = (sp.eye(3) + sp.ones(3)) / 4
    sizes = (*lengths, *(3 for _ in range(vertices)))
    darts = tuple(range(sum(sizes)))
    rotate = []
    for size in sizes:
        start = len(rotate)
        rotate.extend([*range(start + 1, start + size), start])

    def pairings(darts):
        if not darts:
            yield {}
        else:
            a = darts[0]
            for i, b in enumerate(darts[1:], 1):
                for remaining in pairings(darts[1:i] + darts[i + 1:]):
                    yield {**remaining, a: b, b: a}

    counts = Counter()
    for pairing in pairings(darts):
        component = {darts[0]}
        todo = [darts[0]]
        while todo:
            dart = todo.pop()
            for other in (pairing[dart], rotate[dart]):
                if other not in component:
                    component.add(other)
                    todo.append(other)
        if component != set(darts):
            continue
        unseen = set(darts)
        faces = 0
        while unseen:
            faces += 1
            dart = next(iter(unseen))
            while dart in unseen:
                unseen.remove(dart)
                dart = rotate[pairing[dart]]
        genus = (2 - len(sizes) + len(darts) // 2 - faces) // 2
        for colors in product(range(3), repeat=vertices):
            rows = [*weights, *(native[i] for i in colors)]
            legs = [row for row, size in zip(rows, sizes, strict=True) for _ in range(size)]
            count = sp.prod((sp.Matrix(legs[a]).T * gram * sp.Matrix(legs[b]))[0]
                            for a, b in pairing.items() if a < b)
            counts[genus] += count * sp.Rational((-1)**vertices, 3**vertices * factorial(vertices))
    return counts


def test_gaussian_single_boundary_all_genera():
    weight = (sp.Symbol('a'), sp.Symbol('b'), sp.Symbol('c'))
    covariance = (sum(w**2 for w in weight) + sum(weight)**2) / 4
    engine = PottsTopology(4, [weight])
    assert sp.expand(engine.coefficient([4], genus=1) - covariance**2) == 0
    assert sp.expand(engine.coefficient([8], genus=2) - 21 * covariance**4) == 0
    assert engine.coefficient([3], genus=1) == 0
    assert engine.coefficient([0]) == 1
    assert engine.coefficient([0], genus=1) == 0
    assert engine.coefficient([1], vertices=1) != 0


def test_mixed_cylinder_overlap():
    fixed = (1, 0, 0)
    for mixed, overlap in [((1, 1, 0), sp.Rational(3, 4)), ((0, 1, 1), sp.Rational(1, 2))]:
        engine = PottsTopology(4, [fixed, mixed])
        assert engine.coefficient([1, 1]) == overlap
        assert engine.coefficient([2, 2]) == 2 * overlap**2
        assert engine.coefficient([1, 0]) == 0


@pytest.mark.parametrize(('weights', 'lengths', 'vertices'), [
    ([(1, 2, -1), (-1, 1, 2)], (3, 2), 1),   # toroidal and planar cylinders
    ([(1, 0, -1), (2, 1, 0), (0, 2, 1)], (2, 1, 2), 1),   # three labelled boundaries
    ([(1, -1, 1)], (2,), 2),                  # two cubic vertices, including a handle
])
def test_interacting_against_direct_wick_pairings(weights, lengths, vertices):
    reference = _wick_reference(weights, lengths, vertices)
    engine = PottsTopology(4, weights)
    for genus in (0, 1, 2):
        assert engine.coefficient(lengths, genus=genus, vertices=vertices) == reference[genus]


def test_input_and_singular_quadratic_form():
    for t2 in (0, 3):
        with pytest.raises(ValueError, match='singular'):
            PottsTopology(t2, [(1, 0, 0)])
    with pytest.raises(ValueError, match='three'):
        PottsTopology(4, [(1, 0)])
    engine = PottsTopology(4, [(1, 0, 0)])
    with pytest.raises(ValueError, match='length per boundary'):
        engine.coefficient([1, 2])
    with pytest.raises(ValueError, match='nonnegative'):
        engine.coefficient([1], genus=-1)


def test_free_cylinder_exceeds_the_two_endpoint_prediction_at_two_vertices():
    # At t2=4 the free marginal has Var(Tr A)=3 at zero coupling. Its
    # effective single-trace V'=(1/3-g²/72)x+g*x²/9+g/6 gives quarter
    # squared width r=(b-a)²/16=3+(41/8)g² from the one-cut moment equations.
    variance, alpha, linear = 3, sp.Rational(1, 144), sp.Rational(1, 6)
    center_slope = -variance * (2 * sp.Rational(variance, 9) + linear)
    one_cut = 2 * variance**2 * (alpha - center_slope / 9)
    engine = PottsTopology(4, [(1, 1, 1), (1, 1, 1)])
    actual = engine.coefficient([1, 1], vertices=2)
    assert one_cut == sp.Rational(41, 8)
    assert actual == sp.Rational(21, 4)
    assert actual - one_cut == 2 * alpha * variance**2


def test_single_free_slot_matches_the_all_genus_translation_identity():
    mass = sp.Symbol('m')
    weight = (1, 2, -1)
    disk = PottsTopology(mass, [weight])
    cylinder = PottsTopology(4, [weight, (1, 1, 1)])
    for length, genus, vertices in [(2, 0, 1), (4, 1, 1), (3, 1, 2)]:
        translation = sum(weight)*length*disk.coefficient([length-1], genus=genus, vertices=vertices)
        mass_shift = 2*disk.coefficient([length], genus=genus, vertices=vertices-1).diff(mass)
        prediction = ((translation + mass_shift)/(mass - 3)).subs(mass, 4)
        assert cylinder.coefficient([length, 1], genus=genus, vertices=vertices) == prediction
