"""Three-state Potts curves for the boundary insertion ``M0 = X0 + a*X1``."""

from functools import cache
from itertools import permutations

import pytest
import sympy as sp

from loop_equations.benchmarks.mixed_interpolating_boundary import (
    DEFAULT_CORRELATOR_LEVEL,
    DEFAULT_RESOLVENT_LEVEL,
    EXPECTED_MODULI,
    build_mixed_interpolating_boundary_model,
    extract_correlator_rules,
    mixed_interpolating_boundary_weights,
    solve_mixed_interpolating_boundary_curve,
)
from loop_equations.correlator_basis import correlator_expansion_rules, expand_correlators_to_reference_basis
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
    m0, _ = build_mixed_interpolating_boundary_model(a, 1)
    req = required_exact_max_level(m0, DEFAULT_RESOLVENT_LEVEL, DEFAULT_CORRELATOR_LEVEL)
    model, params = build_mixed_interpolating_boundary_model(a, req)
    rg = generate_resolvent_loop_equations(model, DEFAULT_RESOLVENT_LEVEL, return_provenance=True)
    cg = generate_correlator_loop_equations(model, DEFAULT_CORRELATOR_LEVEL, return_provenance=True)
    unk = get_all_resolvent_variables(model, req) + get_all_correlator_variables(model, req)
    omega = loop_symbol(model.resolvent_symbol)
    prep = prepare_loop_problem(model, rg.unique_equations, cg.unique_equations, unk, omega, resolvent_generation=rg)
    return model, prep


def test_mixed_interpolating_boundary_trivial_stabilizer_counts():
    """For generic ``a``, only the identity permutation preserves the weights (1, a, 0)."""
    a = sp.Symbol("a")
    _, prep = _post_symmetry(a)
    assert bool(prep.diagnostics["applied"]) is False
    assert len(prep.resolvent_equations) == 486
    assert len(prep.correlator_equations) == 69


def test_mixed_interpolating_boundary_reduction_rules():
    """Expand M-correlators in the S3 orbits of the original X matrices."""
    a = sp.Symbol("a")
    _, prep = _post_symmetry(a)
    weights = mixed_interpolating_boundary_weights(a)
    s3 = [dict(zip((0, 1, 2), img, strict=True)) for img in permutations((0, 1, 2))]
    present = set().union(*(eq.free_symbols for eq in [*prep.resolvent_equations, *prep.correlator_equations]))

    def q(symbol_name: str) -> sp.Symbol:
        return sp.Symbol(symbol_name)

    expected = {
        "p__1": q("q__0"),
        "p__0": (1 + a) * q("q__0"),
        "p__1_2": q("q__0_1"),
        "p__0_1": a * q("q__0_0") + q("q__0_1"),
        "p__0_2": (1 + a) * q("q__0_1"),
        "p__0_0": (1 + a**2) * q("q__0_0") + 2 * a * q("q__0_1"),
        "p__0_0_0": (1 + a**3) * q("q__0_0_0") + 3 * (a + a**2) * q("q__0_0_1"),
        "p__0_1_2": a * q("q__0_0_1") + q("q__0_1_2"),
    }
    # Each word has its own expansion, independent of the other equations.
    correlators = [sp.Symbol(lhs) for lhs in expected]
    assert set(correlators) <= present
    rules = correlator_expansion_rules(correlators, weights, s3, source_base="p", target_base="q")
    for lhs, rhs in expected.items():
        assert sp.expand(rules[sp.Symbol(lhs)] - rhs) == 0


def test_mixed_interpolating_boundary_correlator_sector_is_a_independent():
    """The weight changes the insertion and leaves the Potts measure unchanged.

    Here the correlator equations determine ``q__0_1_0_1``, which is a free
    modulus at the fixed boundary's default correlator level.
    """
    rules_a3 = extract_correlator_rules(sp.Integer(3))
    rules_a2 = extract_correlator_rules(sp.Integer(2))
    a = sp.Symbol("a")
    assert set(rules_a3) == set(rules_a2)
    assert len(rules_a3) == 16
    assert sp.Symbol("q__0_1_0_1") in rules_a3
    for lhs, rhs in rules_a3.items():
        assert not sp.together(rhs).has(a)
        assert sp.expand(rhs - rules_a2[lhs]) == 0
        leftover = {str(s) for s in rhs.free_symbols if str(s).startswith("q__")} - set(EXPECTED_MODULI)
        assert not leftover


def test_mixed_interpolating_boundary_registered_benchmark_spec():
    """With no symmetry reduction, closure leaves five auxiliaries.

    Interpolation of the carrier resultant avoids the memory cost of a
    symbolic resultant chain.
    """
    from loop_equations.benchmarks._registry import BENCHMARKS

    spec = BENCHMARKS["three_state_potts_mixed_interpolating_boundary"]
    assert spec.default_use_symmetry is False
    assert spec.closure_protect_resolvent_levels == (1, 2)
    assert spec.problem_reduction is not None
    assert spec.force_numeric_final_parameters is True
    assert spec.custom_final_elimination is not None


def test_mixed_interpolating_boundary_anchor_check_is_exact_fiber_proportionality():
    """The full curve at ``a = 3``, including its moduli, must agree up to a nonzero rational factor."""
    from loop_equations.benchmarks.mixed_interpolating_boundary import _fiber_is_proportional

    a, omega, z, q = sp.symbols("a omega z q__0")
    curve = sp.expand((a * omega**2 + z * q - a**2) * (omega - 3 * a * q + 1))
    anchor = sp.collect(sp.expand(sp.Rational(-5, 7) * curve.xreplace({a: 3})), omega)
    assert _fiber_is_proportional(curve, a, sp.Integer(3), anchor)
    assert not _fiber_is_proportional(curve, a, sp.Integer(2), anchor)
    assert not _fiber_is_proportional(curve + z * omega / 11, a, sp.Integer(3), anchor)
    assert not _fiber_is_proportional(curve, a, sp.Integer(3), anchor + q)


def _trace_linearity_moments(a_value, order, rules):
    """``m_k = <tr M0^k>`` by trace linearity, reduced to the 4 base moduli."""
    weights = mixed_interpolating_boundary_weights(a_value)
    s3 = [dict(zip((0, 1, 2), img, strict=True)) for img in permutations((0, 1, 2))]
    dummy = sp.Symbol("_dummy")
    p_moment_symbols = [sp.Symbol("p__" + "_".join(["0"] * k)) for k in range(1, order + 1)]
    rewritten, _ = expand_correlators_to_reference_basis(
        [s + dummy for s in p_moment_symbols],
        weights, s3, source_base="p", target_base="q",
    )
    return [sp.expand((eq - dummy).xreplace(rules)) for eq in rewritten]


@pytest.mark.slow
def test_mixed_interpolating_boundary_numeric_curve_and_presolved_equivalence():
    """Check the moments at ``a = 1/2`` and reuse the correlator rules from ``a = 3``."""
    from loop_equations.solver.spectral.curve import decaying_resolvent_moments

    direct = solve_mixed_interpolating_boundary_curve(sp.Rational(1, 2), final_eliminate=True)
    assert direct.spectral_polynomial is not None
    assert direct.degrees() == {"omega": 16, "z": 25}
    assert set(direct.moduli) == set(EXPECTED_MODULI)

    rules = extract_correlator_rules(sp.Integer(3))

    # Compare the first three moments with trace linearity at one rational
    # sample of the moduli to keep the series expansion small.
    expected_moments = _trace_linearity_moments(sp.Rational(1, 2), 3, rules)
    sample = {
        sp.Symbol("q__0"): sp.Rational(7, 11),
        sp.Symbol("q__0_1"): sp.Rational(3, 5),
        sp.Symbol("q__0_1_2"): sp.Rational(2, 7),
        sp.Symbol("q__0_1_0_2"): sp.Rational(5, 13),
    }
    num = sp.expand(sp.fraction(sp.together(direct.spectral_polynomial))[0])
    got = decaying_resolvent_moments(sp.expand(num.xreplace(sample)), direct.params["z"], direct.omega, 3)
    assert got is not None
    for m_expected, m_got in zip(expected_moments, got, strict=True):
        assert sp.expand(m_expected.xreplace(sample) - m_got) == 0

    presolved = solve_mixed_interpolating_boundary_curve(
        sp.Rational(1, 2), final_eliminate=True, correlator_rules=rules
    )
    assert presolved.spectral_polynomial is not None
    ratio = sp.simplify(sp.cancel(direct.spectral_polynomial / presolved.spectral_polynomial))
    assert ratio.free_symbols == set()  # identical up to a constant scalar


@pytest.mark.slow
def test_mixed_interpolating_boundary_registered_benchmark_symbolic_curve(run_benchmark_once):
    """The fixed and mixed curves divide the fibers at ``a = 0`` and ``a = 1``, respectively."""
    a = sp.Symbol("a")
    z, om = sp.Symbol("z"), sp.Symbol("omega")
    res = run_benchmark_once(
        "three_state_potts_mixed_interpolating_boundary", run_solver=True, final_eliminate=True
    )
    poly = res["solver_checkpoint"]["spectral_polynomial"]
    assert poly is not None
    num = sp.expand(sp.fraction(sp.together(poly))[0])
    # A single multivariate polynomial keeps the coefficients in QQ and
    # avoids SymPy's expensive EX domain for this large curve.
    gens = sorted(num.free_symbols, key=str)
    degrees = dict(zip(gens, sp.Poly(num, *gens, domain="QQ").degree_list(), strict=True))
    assert int(degrees[om]) == 16
    assert int(degrees[z]) == 25
    assert int(degrees[a]) == 51
    assert not sp.fraction(sp.together(poly))[1].has(a)
    moduli = {str(s) for s in poly.free_symbols if str(s).startswith(("p__", "q__"))}
    assert moduli == set(EXPECTED_MODULI)

    # Express the fixed curve in the same four moduli as the family before division.
    rules = extract_correlator_rules(sp.Integer(3))
    fixed = run_benchmark_once("three_state_potts", run_solver=True, final_eliminate=True)
    fixed_curve = sp.expand(
        sp.fraction(sp.together(fixed["solver_checkpoint"]["spectral_polynomial"]))[0].xreplace(rules)
    )
    fiber0 = sp.expand(num.xreplace({a: sp.Integer(0)}))
    _, remainder0 = sp.div(sp.Poly(fiber0, om), sp.Poly(fixed_curve, om))
    assert remainder0 == 0

    mixed = run_benchmark_once("three_state_potts_mixed_boundary", run_solver=True, final_eliminate=True)
    mixed_curve = sp.expand(sp.fraction(sp.together(mixed["solver_checkpoint"]["spectral_polynomial"]))[0])
    fiber1 = sp.expand(num.xreplace({a: sp.Integer(1)}))
    assert int(sp.degree(sp.Poly(fiber1, om))) == 10
    _, remainder1 = sp.div(sp.Poly(fiber1, om), sp.Poly(mixed_curve, om))
    assert remainder1 == 0
