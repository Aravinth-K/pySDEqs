"""FLINT substitution in the S3 orbit basis of the fixed-boundary Potts model."""

from __future__ import annotations

import sympy as sp

from loop_equations.benchmarks import run_benchmark


def test_substitution_solver_recovers_fixed_potts_curve_in_the_q_basis():
    # Only the resolvent equations contain q__0_1_0_1 at these levels.
    # Limiting elimination to native p-correlators selected a spurious degree-six factor.
    result = run_benchmark("three_state_potts", final_eliminate=True, use_substitution_solver=True)
    symbolic = result["solver_checkpoint"]["spectral_polynomial"]
    omega, t2, t3 = sp.symbols("omega t2 t3")
    assert sp.Poly(symbolic, omega).degree() == 5
    assert result["substitution_solver"]["free_moduli"] == ["q__0", "q__0_1", "q__0_1_2", "q__0_1_0_1"]
    numeric = run_benchmark("three_state_potts", final_eliminate=True)["solver_checkpoint"]["spectral_polynomial"]
    specialized = sp.expand(symbolic.xreplace({t2: 2, t3: sp.Rational(3, 2)}))
    ratio = sp.cancel(specialized / sp.expand(sp.fraction(sp.together(numeric))[0]))
    assert ratio.is_number and ratio != 0
