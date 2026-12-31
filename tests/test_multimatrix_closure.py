"""Finite-level closure criteria, benchmark polynomials and algebraic collisions."""

from __future__ import annotations

import pytest
import sympy as sp

from loop_equations.benchmarks.multimatrix_closure import closure_search
from loop_equations.benchmarks.multimatrix_closure.closure_search import (
    DEFAULT_LADDER,
    LadderRung,
    _default_ladder,
    _stable_pair,
    search_closure,
)
from loop_equations.solver.common.errors import _ResultantNoCandidate
from loop_equations.solver.spectral import decaying_resolvent_moments, moduli_free_prefix
from loop_equations.variables import loop_symbol

Z = sp.Symbol("z")
OMEGA = loop_symbol("omega")


def test_decaying_moments_reject_degree_one_collapse():
    """The line omega = 2z + 4 has no normalized decaying branch."""
    assert decaying_resolvent_moments(OMEGA - (2 * Z + 4), Z, OMEGA, 3) is None


def test_moduli_free_prefix_truncates_at_first_modulus():
    q = sp.Symbol("p__0")
    curve = OMEGA**2 - Z * OMEGA + 1 + q * OMEGA / Z**3
    moments = decaying_resolvent_moments(curve, Z, OMEGA, 6)
    # The modulus first enters at m_4; the moduli-free prefix is m_1..m_3.
    assert moduli_free_prefix(moments, {Z, OMEGA}) == [0, 1, 0]


def _closing_rung(level, moments, degree_omega=4, degree_z=5):
    return LadderRung(
        resolvent_level=level,
        correlator_level=level - 1,
        seconds=0.0,
        spectral_polynomial=sp.Symbol("dummy_curve"),
        degree_omega=degree_omega,
        degree_z=degree_z,
        moduli=["p__0"],
        has_decaying_branch=True,
        moduli_free_moments=[],
        moments=[sp.sympify(m) for m in moments],
    )


def test_stable_pair_accepts_agreeing_closures():
    a = _closing_rung(3, ["0", "p__0", "1", "2*p__0"])
    b = _closing_rung(4, ["0", "p__0", "1", "2*p__0", "5"])
    assert _stable_pair(a, b)


def test_stable_pair_rejects_drifting_or_degree_change():
    a = _closing_rung(3, ["0", "p__0", "1", "2*p__0"])
    drift = _closing_rung(4, ["0", "p__0", "1", "9*p__0"])
    degree_change = _closing_rung(4, ["0", "p__0", "1", "2*p__0"], degree_omega=6)
    too_few = _closing_rung(4, ["0", "p__0"])  # fewer than MIN_STABLE_MOMENTS agreeing
    assert not _stable_pair(a, drift)
    assert not _stable_pair(a, degree_change)
    assert not _stable_pair(a, too_few)


def test_stable_pair_rejects_non_closing_rung():
    closing = _closing_rung(3, ["0", "p__0", "1", "2*p__0"])
    failed = LadderRung(4, 3, 0.0, None, None, None, [], False, [], None, error="boom")
    assert not _stable_pair(closing, failed)


def test_default_ladder_extends_to_requested_max_level():
    assert _default_ladder(5) == DEFAULT_LADDER
    assert _default_ladder(7) == ((3, 2), (4, 3), (5, 4), (6, 5), (7, 6))


@pytest.mark.parametrize("model", ["two_matrix_quartic_ggg", "two_matrix_quartic_ggm"])
def test_repeating_one_level_is_not_evidence_for_or_against_closure(model):
    with pytest.raises(ValueError, match="distinct"):
        search_closure(model, ladder=((3, 2), (3, 2)))


@pytest.mark.parametrize(
    ("outcomes", "verdict"),
    [
        ((MemoryError(), MemoryError()), "INCONCLUSIVE"),
        ((None, RuntimeError("solve failed"), None), "INCONCLUSIVE"),
        ((_ResultantNoCandidate("no viable equation pair"), None), "DOES_NOT_CLOSE"),
    ],
)
def test_closure_verdict_counts_only_completed_non_closing_rungs(monkeypatch, outcomes, verdict):
    def run_benchmark(spec, *, resolvent_level, **kwargs):
        outcome = outcomes[resolvent_level - 3]
        if isinstance(outcome, Exception):
            raise outcome
        return {"solver_checkpoint": {"spectral_polynomial": None}}

    monkeypatch.setattr(closure_search, "run_loop_equation_benchmark", run_benchmark)
    result = search_closure("generic_cubic_two_matrix", max_resolvent_level=2 + len(outcomes))
    assert result.verdict == verdict
    for rung, outcome in zip(result.rungs, outcomes, strict=True):
        if isinstance(outcome, _ResultantNoCandidate):
            assert rung.as_dict()["no_candidate_reason"] == str(outcome)
            assert rung.error is None
        elif isinstance(outcome, Exception):
            assert rung.error.startswith(type(outcome).__name__)


def test_closure_verdict_records_analysis_failures(monkeypatch):
    def fail_analysis(*args, **kwargs):
        raise ArithmeticError("moment expansion failed")

    monkeypatch.setattr(closure_search, "run_loop_equation_benchmark", lambda *args, **kwargs: {})
    monkeypatch.setattr(closure_search, "analyze_resolvent_curve", fail_analysis)
    result = search_closure("generic_cubic_two_matrix", max_resolvent_level=4)
    assert result.verdict == "INCONCLUSIVE"
    assert [rung.error for rung in result.rungs] == ["ArithmeticError: moment expansion failed"] * 2


def test_generic_cubic_two_matrix_closes_as_calibration():
    """Calibration: the known cubic two-matrix model closes to a stable deg-4 curve."""
    verdict = search_closure("generic_cubic_two_matrix", ladder=((3, 2), (4, 3)), max_resolvent_level=4)
    assert verdict.verdict == "CLOSES"
    assert verdict.rungs[0].degree_omega == 4


def test_symbolic_resolvent_curve_ggg_direct():
    """The raw symbolic eliminant already equals the selected quartic up to scale."""
    import dataclasses

    from loop_equations.benchmarks._registry import BENCHMARKS
    from loop_equations.benchmarks._standard import run_loop_equation_benchmark
    from loop_equations.benchmarks.multimatrix_closure.symbolic_curves import (
        symbolic_curve_critical_locus,
        symbolic_curve_degrees,
        symbolic_resolvent_curve,
    )

    g = sp.Symbol("g")
    p = sp.Symbol("p__0_0")
    spec = dataclasses.replace(
        BENCHMARKS["two_matrix_quartic_ggg"],
        force_numeric_final_parameters=False,
        default_symbolic_parameters=True,
    )
    raw = run_loop_equation_benchmark(
        spec, resolvent_level=3, correlator_level=2, final_eliminate=True, symbolic_parameters=True
    )["solver_checkpoint"]["spectral_polynomial"]
    expected = (
        g * OMEGA**3 * Z**3 - 4 * g * p * OMEGA**2 + g * OMEGA**2 * Z**2 - g * OMEGA * Z - g
        - OMEGA**4 + OMEGA**3 * Z - OMEGA**2
    )
    ratio = sp.cancel(raw / expected)
    assert ratio.is_Rational and ratio != 0

    curve = symbolic_resolvent_curve("two_matrix_quartic_ggg", 3, 2)
    ratio = sp.cancel(curve / raw)
    assert ratio.is_Rational and ratio != 0
    degrees = symbolic_curve_degrees(curve)
    assert degrees["degree_omega"] == 4
    assert degrees["degree_z"] == 3
    assert degrees["degree_g"] == 1

    critical = symbolic_curve_critical_locus(
        "two_matrix_quartic_ggg",
        3,
        2,
        parameters=[g, p],
        target_parameter=g,
    )
    assert critical is not None
    assert critical.maximal_critical_value is None
    assert any(sp.expand(factor - (2 * g * p + 1)) == 0 for factor in critical.factors)


@pytest.mark.parametrize("model", ["two_matrix_quartic_ggg", "two_matrix_quartic_gmg"])
def test_symbolic_curve_derivative_critical_point_quartic_branch(model):
    """The quartic deg-4 signed-sector curve has a fourth-order branch collision."""
    from loop_equations.benchmarks.multimatrix_closure.symbolic_curves import (
        symbolic_curve_derivative_critical_point,
    )

    g = sp.Symbol("g")
    p = sp.Symbol("p__0_0")
    critical = symbolic_curve_derivative_critical_point(
        model,
        3,
        2,
        point_variables=(Z, OMEGA, g, p),
        point_derivatives=((0, 0), (0, 1), (0, 2), (0, 3)),
    )

    assert critical is not None
    assert critical.diagnostics["status"] == "ok"
    assert len(critical.point_solutions) == 2
    assert critical.residuals == [0, 0, 0, 0]
    for solution in critical.point_solutions:
        assert sp.simplify(solution[g] - sp.Rational(1, 289)) == 0
        assert sp.simplify(solution[p] + sp.Rational(663, 4)) == 0
        assert sp.simplify(solution[Z] - 68 * solution[OMEGA]) == 0
        assert sp.simplify(solution[OMEGA] ** 2 + sp.Rational(1, 17)) == 0


@pytest.mark.parametrize(
    ("model", "solutions"),
    [
        (
            "two_matrix_quartic_ggm",
            [
                {
                    sp.Symbol("g"): 3,
                    Z: 0,
                    OMEGA: 0,
                    sp.Symbol("p__0_0"): sp.Rational(5, 12),
                    sp.Symbol("p__0_1_0_1"): sp.Rational(35, 144),
                },
                {
                    sp.Symbol("g"): -9,
                    Z: sp.Rational(2, 3),
                    OMEGA: sp.Rational(4, 3),
                    sp.Symbol("p__0_0"): -sp.Rational(1, 324),
                    sp.Symbol("p__0_1_0_1"): -sp.Rational(361, 11664),
                },
                {
                    sp.Symbol("g"): -9,
                    Z: -sp.Rational(2, 3),
                    OMEGA: -sp.Rational(4, 3),
                    sp.Symbol("p__0_0"): -sp.Rational(1, 324),
                    sp.Symbol("p__0_1_0_1"): -sp.Rational(361, 11664),
                },
            ],
        ),
        (
            "two_matrix_quartic_mgg",
            [
                {
                    sp.Symbol("g"): 9,
                    Z: sp.Rational(2, 3),
                    OMEGA: sp.Rational(4, 3),
                    sp.Symbol("p__0_0"): -sp.Rational(1, 324),
                    sp.Symbol("p__0_1_0_1"): sp.Rational(361, 11664),
                },
                {
                    sp.Symbol("g"): 9,
                    Z: -sp.Rational(2, 3),
                    OMEGA: -sp.Rational(4, 3),
                    sp.Symbol("p__0_0"): -sp.Rational(1, 324),
                    sp.Symbol("p__0_1_0_1"): sp.Rational(361, 11664),
                },
                {
                    sp.Symbol("g"): -3,
                    Z: 0,
                    OMEGA: 0,
                    sp.Symbol("p__0_0"): sp.Rational(5, 12),
                    sp.Symbol("p__0_1_0_1"): -sp.Rational(35, 144),
                },
            ],
        ),
    ],
)
def test_symbolic_curve_derivative_critical_point_degree6_branches(model, solutions):
    """At each listed point the specialized polynomial has an exact sixfold root."""
    from loop_equations.benchmarks.multimatrix_closure.symbolic_curves import (
        symbolic_curve_degrees,
        symbolic_resolvent_curve,
    )

    curve = symbolic_resolvent_curve(model, 4, 3)
    assert curve is not None
    degrees = symbolic_curve_degrees(curve)
    assert (degrees["degree_omega"], degrees["degree_z"], degrees["degree_g"]) == (6, 7, 2)
    for solution in solutions:
        specialized = curve.xreplace({s: value for s, value in solution.items() if s != OMEGA})
        leading = specialized.coeff(OMEGA, 6)
        assert leading != 0
        assert sp.expand(specialized - leading * (OMEGA - solution[OMEGA]) ** 6) == 0


def test_symbolic_resolvent_curve_gmg_signed_sector():
    """The (g,-g,g) sign config closes on the signed-even branch."""
    from loop_equations.benchmarks.multimatrix_closure.symbolic_curves import (
        symbolic_curve_degrees,
        symbolic_resolvent_curve,
    )

    degrees = symbolic_curve_degrees(symbolic_resolvent_curve("two_matrix_quartic_gmg", 3, 2))
    assert degrees["degree_omega"] == 4
    assert degrees["degree_z"] == 3
    assert degrees["degree_g"] == 1


def test_symbolic_resolvent_curve_three_matrix_cubic():
    """The cubic three-matrix model also has a closed-form curve with symbolic g."""
    from loop_equations.benchmarks.multimatrix_closure.symbolic_curves import (
        symbolic_curve_degrees,
        symbolic_resolvent_curve,
    )

    degrees = symbolic_curve_degrees(symbolic_resolvent_curve("three_matrix_cubic", 3, 2))
    assert degrees["degree_omega"] == 7
    assert degrees["degree_z"] == 6
    assert degrees["degree_g"] == 4


@pytest.mark.parametrize(
    ("model", "ladder", "degrees", "moduli"),
    [
        ("two_matrix_quartic_ggg", ((3, 2), (4, 3)), (4, 3), ["p__0_0"]),
        ("two_matrix_quartic_gmg", ((3, 2), (4, 3)), (4, 3), ["p__0_0"]),
        ("two_matrix_quartic_ggm", DEFAULT_LADDER, (6, 7), ["p__0_0", "p__0_1_0_1"]),
        ("two_matrix_quartic_mgg", DEFAULT_LADDER, (6, 7), ["p__0_0", "p__0_1_0_1"]),
        # The three-matrix comparison increases only the correlator level.
        ("three_matrix_cubic", ((3, 2), (3, 3)), (7, 6), ["p__0", "p__0_1"]),
    ],
)
def test_numeric_closure_reproduces_the_same_polynomial_across_levels(model, ladder, degrees, moduli):
    verdict = search_closure(model, ladder=ladder)
    assert verdict.verdict == "CLOSES"
    assert verdict.closing_level == ladder[-1]
    previous, current = verdict.rungs[-2:]
    assert (current.degree_omega, current.degree_z) == degrees
    assert current.moduli == moduli
    # This strengthens the finite moment comparison used by the verdict.
    assert sp.expand(previous.spectral_polynomial - current.spectral_polynomial) == 0
    if model == "two_matrix_quartic_gmg":
        p = sp.Symbol("p__0_0")
        assert current.moments[:4] == [0, p, 0, p**2 - 4 * p + 4]


def test_two_matrix_quartic_ggg_closes_for_symbolic_coupling():
    """With g symbolic (the CLI's --symbolic) the decaying-branch pivot is 4*g, so the
    resolvent moments are Laurent polynomials in g; the ladder closes at the same rung."""
    verdict = search_closure(
        "two_matrix_quartic_ggg", ladder=((3, 2), (4, 3)), max_resolvent_level=4, symbolic=True
    )
    assert verdict.verdict == "CLOSES"
    assert verdict.closing_level == (4, 3)
    # The raw symbolic eliminants (no anchored factor selection on this route):
    # the stable-pair check alone would accept a spurious factor shared by both rungs.
    assert [(rung.degree_omega, rung.degree_z) for rung in verdict.rungs] == [(4, 3), (4, 3)]
    g, p = sp.Symbol("g"), sp.Symbol("p__0_0")
    assert verdict.rungs[-1].moments[:4] == [0, p, 0, p**2 - p / (4 * g) + 1 / (4 * g)]
