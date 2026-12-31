"""Three-state Potts curves for the boundary insertion ``M0 = X0 + a*(X1 + X2)``."""

from functools import cache
from itertools import permutations

import pytest
import sympy as sp
from conftest import curve_degrees

from loop_equations.benchmarks.interpolating_boundary import (
    DEFAULT_CORRELATOR_LEVEL,
    DEFAULT_RESOLVENT_LEVEL,
    EXPECTED_MODULI,
    build_interpolating_boundary_model,
    extract_correlator_rules,
    interpolating_boundary_weights,
    solve_interpolating_boundary_curve,
)
from loop_equations.correlator_basis import correlator_expansion_rules
from loop_equations.generation import (
    generate_correlator_loop_equations,
    generate_resolvent_loop_equations,
    get_all_correlator_variables,
    get_all_resolvent_variables,
    required_exact_max_level,
)
from loop_equations.solver import prepare_loop_problem
from loop_equations.variables import loop_symbol


@cache
def _post_symmetry(a):
    m0, _ = build_interpolating_boundary_model(a, 1)
    req = required_exact_max_level(m0, DEFAULT_RESOLVENT_LEVEL, DEFAULT_CORRELATOR_LEVEL)
    model, params = build_interpolating_boundary_model(a, req)
    rg = generate_resolvent_loop_equations(model, DEFAULT_RESOLVENT_LEVEL, return_provenance=True)
    cg = generate_correlator_loop_equations(model, DEFAULT_CORRELATOR_LEVEL, return_provenance=True)
    unk = get_all_resolvent_variables(model, req) + get_all_correlator_variables(model, req)
    omega = loop_symbol(model.resolvent_symbol)
    prep = prepare_loop_problem(model, rg.unique_equations, cg.unique_equations, unk, omega, resolvent_generation=rg)
    return model, prep


def test_interpolating_boundary_post_symmetry_counts():
    """Exchange of X1 and X2 preserves the insertion for every ``a``."""
    a = sp.Symbol("a")
    _, prep = _post_symmetry(a)
    assert bool(prep.diagnostics["applied"]) is True
    assert len(prep.resolvent_equations) == 245
    assert len(prep.correlator_equations) == 36


def test_interpolating_boundary_section2_reduction_rules():
    """Check the seven M-to-X correlator identities as polynomials in ``a``."""
    a = sp.Symbol("a")
    _, prep = _post_symmetry(a)
    weights = interpolating_boundary_weights(a)
    s3 = [dict(zip((0, 1, 2), img, strict=True)) for img in permutations((0, 1, 2))]
    present = set().union(*(eq.free_symbols for eq in [*prep.resolvent_equations, *prep.correlator_equations]))

    def q(symbol_name: str) -> sp.Symbol:
        return sp.Symbol(symbol_name)

    expected = {
        "p__1": q("q__0"),
        "p__0": (1 + 2 * a) * q("q__0"),
        "p__1_2": q("q__0_1"),
        "p__0_1": a * q("q__0_0") + (1 + a) * q("q__0_1"),
        "p__1_2_1_2": q("q__0_1_0_1"),
        "p__0_1_1": a * q("q__0_0_0") + (1 + a) * q("q__0_0_1"),
        "p__0_1_2": 2 * a * q("q__0_0_1") + q("q__0_1_2"),
    }
    # Each word has its own expansion, independent of the other equations.
    correlators = [sp.Symbol(lhs) for lhs in expected]
    assert set(correlators) <= present
    rules = correlator_expansion_rules(correlators, weights, s3, source_base="p", target_base="q")
    for lhs, rhs in expected.items():
        assert sp.expand(rules[sp.Symbol(lhs)] - rhs) == 0


def test_interpolating_boundary_correlator_sector_is_a_independent():
    """The weight changes the insertion and leaves the Potts measure unchanged."""
    rules_a3 = extract_correlator_rules(sp.Integer(3))
    rules_a2 = extract_correlator_rules(sp.Integer(2))
    a = sp.Symbol("a")
    assert set(rules_a3) == set(rules_a2)
    assert len(rules_a3) == 16
    for lhs, rhs in rules_a3.items():
        assert not sp.together(rhs).has(a)
        assert sp.expand(rhs - rules_a2[lhs]) == 0
        leftover = {str(s) for s in rhs.free_symbols if str(s).startswith("q__")} - set(EXPECTED_MODULI)
        assert not leftover


def test_interpolating_boundary_registered_benchmark_spec():
    from loop_equations.benchmarks._registry import BENCHMARKS

    spec = BENCHMARKS["three_state_potts_interpolating_boundary"]
    assert spec.default_use_symmetry is True
    assert spec.closure_protect_resolvent_levels == (1, 2)
    assert spec.problem_reduction is not None
    assert spec.force_numeric_final_parameters is True


@pytest.mark.slow
def test_interpolating_boundary_registered_benchmark_symbolic_curve(run_benchmark_once):
    """The weight remains symbolic when the potential coefficients are numeric."""
    a = sp.Symbol("a")
    res = run_benchmark_once("three_state_potts_interpolating_boundary", run_solver=True, final_eliminate=True)
    poly = res["solver_checkpoint"]["spectral_polynomial"]
    assert poly is not None
    degrees = curve_degrees(poly)
    assert degrees["omega"] == 13
    assert degrees["z"] == 14
    assert degrees["a"] == 35
    assert not sp.fraction(sp.together(poly))[1].has(a)
    moduli = {str(s) for s in poly.free_symbols if str(s).startswith(("p__", "q__"))}
    assert moduli == set(EXPECTED_MODULI)


def test_interpolating_boundary_numeric_curve_and_presolved_equivalence():
    """Reusing the correlator rules from ``a = 3`` must preserve the curve at ``a = 1/2``."""
    direct = solve_interpolating_boundary_curve(sp.Rational(1, 2), final_eliminate=True)
    assert direct.spectral_polynomial is not None
    assert direct.degrees()["omega"] == 13
    assert set(direct.moduli) == set(EXPECTED_MODULI)

    rules = extract_correlator_rules(sp.Integer(3))
    presolved = solve_interpolating_boundary_curve(
        sp.Rational(1, 2), final_eliminate=True, correlator_rules=rules
    )
    assert presolved.spectral_polynomial is not None
    ratio = sp.simplify(sp.cancel(direct.spectral_polynomial / presolved.spectral_polynomial))
    assert ratio.free_symbols == set()  # identical up to a constant scalar
