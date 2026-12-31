"""Tests for the symbolic-coupling quartic-node curve and the FLINT cascade."""

from __future__ import annotations

import pytest
import sympy as sp

from loop_equations.benchmarks._registry import BENCHMARKS
from loop_equations.benchmarks.quartic_node_symbolic import (
    DEFAULT_CORRELATOR_LEVEL,
    DEFAULT_RESOLVENT_LEVEL,
    EXPECTED_MODULI,
    solve_quartic_node_correlator_sector,
)
from loop_equations.solver.flint_cascade import (
    eliminate_by_flint_cascade,
    proportional_curve_dicts,
    reference_curve_dict,
    specialize_curve_dict,
)


def test_flint_cascade_linear_and_resultant_stages():
    """Eliminate u linearly and v by a resultant.

    Substituting u = z + t2 leaves two quadratics in v. Their resultant is
    (z+t2)^2 * (omega^2*(z+1) - (z+t2))^2, so only the second factor depends on omega.
    """
    z, omega, t2 = sp.symbols("z omega t2")
    u = sp.Symbol("omega__1")
    v = sp.Symbol("omega__2_2")
    equations = [
        u - z - t2,
        v**2 - (z + 1) * u,
        omega**2 * v**2 - (t2 + z) * u,
    ]
    result = eliminate_by_flint_cascade(
        equations,
        omega,
        z,
        [z, t2],
    )
    assert set(result.eliminated) == {"omega__1", "omega__2_2"}
    assert result.resultant_stages == ["omega__2_2"]
    assert result.spectral_polynomial is not None
    expected = sp.expand(omega**2 * (z + 1) - z - t2)
    quotient = sp.simplify(result.spectral_polynomial / expected)
    assert quotient.is_constant() and quotient != 0


def test_flint_cascade_anchored_selection_picks_reference_factor():
    """Both factors are quadratic in omega, so their degrees alone cannot distinguish them."""
    z, omega, t2 = sp.symbols("z omega t2")
    modulus = sp.Symbol("p__0")
    curve = omega**2 * z - t2 * z**2 - modulus * t2**2
    decoy = omega**2 + (t2 + 1) * omega + z
    sample = {t2: sp.Integer(3)}
    reference = sp.expand(curve.xreplace(sample))
    result = eliminate_by_flint_cascade(
        [sp.expand(curve * decoy)],
        omega,
        z,
        [z, t2, modulus],
        coupling_sample=sample,
        reference_curve=reference,
    )
    assert result.spectral_polynomial is not None
    quotient = sp.simplify(result.spectral_polynomial / curve)
    assert quotient.is_constant() and quotient != 0


def test_specialize_and_proportional_curve_dicts_roundtrip():
    names = ["omega", "p__0", "t2", "z"]
    curve_dict = {(2, 0, 1, 0): 3, (0, 1, 0, 2): -6}
    specialized = specialize_curve_dict(curve_dict, names, {"t2": sp.Rational(1, 2)})
    z, omega, p0 = sp.Symbol("z"), sp.Symbol("omega"), sp.Symbol("p__0")
    reference = sp.Rational(3, 2) * omega**2 - 6 * p0 * z**2
    ref_dict = reference_curve_dict(reference, names)
    assert proportional_curve_dicts(specialized, ref_dict) == 1
    assert proportional_curve_dicts(specialized, {k: 2 * v for k, v in ref_dict.items()}) == sp.Rational(1, 2)


def test_quartic_node_symbolic_registered_benchmark_spec():
    spec = BENCHMARKS["three_state_potts_quartic_node_symbolic"]
    assert spec.default_resolvent_level == DEFAULT_RESOLVENT_LEVEL == 5
    assert spec.default_correlator_level == DEFAULT_CORRELATOR_LEVEL == 5
    assert spec.closure_protect_resolvent_levels == (1, 2)
    assert spec.force_numeric_final_parameters is False
    assert spec.default_symbolic_parameters is True
    assert spec.custom_final_elimination is not None
    assert spec.problem_reduction is not None


def test_quartic_node_correlator_sector_moduli():
    """At level 5 the eleven moduli determine every correlator in the resolvent equations."""
    from loop_equations.benchmarks._models import (
        build_three_state_potts_quartic_node_model,
        three_state_potts_quartic_node_parameter_sample,
    )
    from loop_equations.generation import (
        generate_correlator_loop_equations,
        generate_resolvent_loop_equations,
        get_all_correlator_variables,
        get_all_resolvent_variables,
        required_exact_max_level,
    )
    from loop_equations.solver import prepare_loop_problem
    from loop_equations.variables import loop_symbol

    base_model, _ = build_three_state_potts_quartic_node_model(1)
    horizon = required_exact_max_level(base_model, 5, 5)
    assert horizon == 8
    model, params = build_three_state_potts_quartic_node_model(horizon)
    sample = three_state_potts_quartic_node_parameter_sample(params)
    rg = generate_resolvent_loop_equations(model, 5, return_provenance=True)
    cg = generate_correlator_loop_equations(model, 5, return_provenance=True)
    unknowns = get_all_resolvent_variables(model, horizon) + get_all_correlator_variables(model, horizon)
    prep = prepare_loop_problem(
        model,
        rg.unique_equations,
        cg.unique_equations,
        unknowns,
        loop_symbol(model.resolvent_symbol),
        resolvent_generation=rg,
        correlator_generation=cg,
    )
    correlator_vars = [v for v in prep.unknown_variables if str(v).startswith("p__")]
    numeric_correlator_equations = [
        e.xreplace(sample) for e in prep.correlator_equations
    ]
    rules, free = solve_quartic_node_correlator_sector(
        numeric_correlator_equations, correlator_vars
    )
    assert sorted(str(s) for s in free) == sorted(EXPECTED_MODULI)
    referenced = {
        s
        for e in prep.resolvent_equations
        for s in e.free_symbols
        if str(s).startswith("p__")
    }
    uncovered = [str(s) for s in referenced if s not in rules and s not in set(free)]
    assert uncovered == []


@pytest.mark.slow
def test_quartic_node_symbolic_curve_end_to_end(run_benchmark_once):
    """The eliminator checks proportionality to a numeric reference. Check degrees and moduli here."""
    result = run_benchmark_once("three_state_potts_quartic_node_symbolic", run_solver=True, final_eliminate=True)
    checkpoint = result["solver_checkpoint"]
    assert checkpoint["spectral_polynomial_degree_omega"] == 15
    assert checkpoint["spectral_polynomial_degree_z"] == 28
    curve = checkpoint["spectral_polynomial"]
    moduli = sorted(str(s) for s in curve.free_symbols if str(s).startswith("p__"))
    assert moduli == sorted(EXPECTED_MODULI)
    for coupling in ("t2", "t3", "t4"):
        assert checkpoint[f"spectral_polynomial_degree_{coupling}"] > 0
    diagnostics = result["custom_final_elimination"]
    assert diagnostics["winner_count"] == 1
    assert diagnostics["resultant_stages"]
