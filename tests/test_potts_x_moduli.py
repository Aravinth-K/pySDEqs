"""Trace and loop-equation checks in the S3 orbit basis of the original Potts matrices."""

import pytest
import sympy as sp

from loop_equations.solver.poly_bridge import PolynomialSpace
from loop_equations.solver.spectral.curve import decaying_resolvent_moments


@pytest.mark.parametrize(("name", "weights"), [
    ("three_state_potts", (1, 0, 0)),
    ("three_state_potts_mixed_boundary", (1, 1, 0)),
    ("three_state_potts_weighted_boundary", (1, sp.Rational(1, 2), sp.Rational(1, 2))),
    ("three_state_potts_free_boundary", (1, 1, 1)),
])
def test_decaying_moments_match_the_boundary_insertion(run_benchmark_once, name, weights):
    result = run_benchmark_once(name, run_solver=True, final_eliminate=True)
    curve = result["solver_checkpoint"]["spectral_polynomial"]
    z, omega, q0, q01 = sp.symbols("z omega q__0 q__0_1")
    assert not any(s.name.startswith("p__") for s in curve.free_symbols)
    # The constant variation of Xi gives t3*<tr Xi^2> = (3-t2)*q0.
    # At the numeric sample, m2 has diagonal contribution 2*q0/3 and
    # off-diagonal contribution q01 for each ordered pair of distinct colors.
    diagonal = sum(w**2 for w in weights)
    off_diagonal = sum(weights)**2 - diagonal
    assert decaying_resolvent_moments(curve, z, omega, order=2) == [
        sum(weights) * q0,
        diagonal * 2 * q0 / 3 + off_diagonal * q01,
    ]


def test_fixed_potts_curve_satisfies_all_final_rows_after_measure_identity(run_benchmark_once):
    """Check the full finite system, including rows outside the resultant pair."""
    model = "three_state_potts"
    result = run_benchmark_once(model, run_solver=True, final_eliminate=True)["solver_checkpoint"]
    rows = result["final_elimination_input"]["SelectedEquations"]
    curve = result["spectral_polynomial"]

    # Level 3 in the correlator sector relates the two fourth-order orbit variables.
    deeper = run_benchmark_once(model, run_solver=True, correlator_level=3, symbolic_parameters=False)
    relations = dict(deeper["solver_checkpoint"]["correlator_rules"])
    q = sp.Symbol("q__0_1_0_1")
    basis_change = {q: relations[q]}

    # Eliminate the auxiliary with a constant pivot, avoiding any restriction on z or the moduli.
    aux = sp.Symbol("omega__1")
    seed = next(row for row in rows if row.has(aux) and row.diff(aux).is_Rational and row.diff(aux) != 0)
    solve_aux = {aux: -seed.xreplace({aux: 0}) / seed.diff(aux)}
    reduced = [row.xreplace(solve_aux).xreplace(basis_change) for row in rows]
    curve = curve.xreplace(basis_change)
    symbols = set(curve.free_symbols).union(*(row.free_symbols for row in reduced))
    space = PolynomialSpace(sorted(symbols, key=str))
    divisor = space.to_fmpq_mpoly(curve)
    assert divisor is not None and divisor.degrees()[space.gens.index(sp.Symbol("omega"))] == 5
    residuals = [space.to_fmpq_mpoly(row) for row in reduced]
    assert any(residuals)
    for index, residual in enumerate(residuals, 1):
        assert residual is not None and not (residual % divisor), index
