"""Tests for the AOS new-boundary (T_ij = 1 - 3 delta_ij) tower generator."""

import sympy as sp

from loop_equations import create_resolvent_loop_equation
from loop_equations.benchmarks import build_three_state_potts_model
from loop_equations.benchmarks.new_boundary import (
    NewBoundaryTower,
    necklace_moment,
    transfer_identity_check,
    universal_correlator_symbol,
)


def test_transfer_identity():
    """tr_2(C_{s1}..C_{sL}) equals the signed transfer necklace weight."""
    assert transfer_identity_check(5)


def test_first_necklace_moments():
    q0 = universal_correlator_symbol((0,))
    q00 = universal_correlator_symbol((0, 0))
    q01 = universal_correlator_symbol((0, 1))
    assert necklace_moment(0) == 2
    assert sp.expand(necklace_moment(1) + 6 * q0) == 0
    assert sp.expand(necklace_moment(2) - 12 * q00 - 6 * q01) == 0


def test_tower_folds():
    """(2,1) folds onto reversed (1,2) with the D-frame factor 3; kappa-odd
    (1,2) symbols of kappa-symmetric words vanish."""
    t = NewBoundaryTower()
    assert t.omega(2, 1, (0, 1)) == 3 * t.omega(1, 2, (1, 0))
    assert t.omega(1, 2, (0,)) == 0
    assert t.omega(1, 1, (2,)) == t.omega(1, 1, (1,))


def _contains_up_to_scalar(rows, expected):
    return any((ratio := sp.cancel(row / expected)).is_Rational and ratio != 0 for row in rows)


def test_tower_includes_the_full_trace_target():
    tower = NewBoundaryTower()
    rows, _, _ = tower.build_system(0)
    target = sp.Symbol("omega") - tower.omega(1, 1, ()) - tower.omega(2, 2, ())
    assert _contains_up_to_scalar(rows, target)


def test_scalar_tower_contains_the_fixed_potts_seed_variation():
    tower = NewBoundaryTower(scalar=True)
    model, _ = build_three_state_potts_model(5)
    omega, z, u, v, p = sp.symbols("omega z omega__1 omega__2 p__0")
    # Exchange of spectator nodes identifies the two one-letter resolvents.
    expected = create_resolvent_loop_equation(model, ((), ()), 0).xreplace({v: u})
    rules = {
        tower.omega(1, 1, ()): omega,
        tower.omega(1, 1, (0,)): z * omega - 1,
        tower.omega(1, 1, (0, 0)): z * (z * omega - 1) - p,
        tower.omega(1, 1, (1,)): u,
    }
    rows, _, _ = tower.build_system(0)
    assert _contains_up_to_scalar([row.xreplace(rules) for row in rows], expected)
