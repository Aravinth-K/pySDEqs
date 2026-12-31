from __future__ import annotations

from dataclasses import replace

import pytest
import sympy as sp

from loop_equations.benchmarks._models import build_three_state_potts_model
from loop_equations.benchmarks._registry import THREE_STATE_POTTS
from loop_equations.benchmarks._standard import (
    LoopEquationBenchmarkSpec,
    ProblemReductionResult,
    run_loop_equation_benchmark,
)


def test_runner_uses_spec_defaults_for_generation_only_run():
    spec = LoopEquationBenchmarkSpec(
        model_name="spec_defaults",
        build_model=build_three_state_potts_model,
        default_resolvent_level=3,
        default_correlator_level=2,
        default_use_symmetry=False,
        default_symbolic_parameters=True,
    )

    result = run_loop_equation_benchmark(spec)

    assert result["max_level"] == 5
    assert result["resolvent_level"] == 3
    assert result["correlator_level"] == 2
    assert result["use_symmetry"] is False
    assert result["symbolic_parameters"] is True
    assert result["parameter_mode"] == "symbolic_potential_coefficients"


def test_problem_reduction_hook_feeds_the_solver_and_records_its_diagnostics():
    calls = []
    base_reduction = THREE_STATE_POTTS.problem_reduction

    def recording(model, resolvent_equations, correlator_equations, unknown_variables):
        reduced = base_reduction(model, resolvent_equations, correlator_equations, unknown_variables)
        calls.append((len(resolvent_equations), len(correlator_equations)))
        return ProblemReductionResult(
            resolvent_equations=reduced.resolvent_equations[:-1],
            correlator_equations=reduced.correlator_equations,
            unknown_variables=reduced.unknown_variables,
            diagnostics={"tag": "recorded", **reduced.diagnostics},
        )

    result = run_loop_equation_benchmark(replace(THREE_STATE_POTTS, problem_reduction=recording), run_solver=True)

    checkpoint = result["solver_checkpoint"]
    # The hook runs once, on the post-symmetry problem, and the solver sees its output.
    assert calls == [
        (checkpoint["solver_input_resolvent_count"] + 1, checkpoint["solver_input_correlator_count"])
    ]
    assert result["problem_reduction"]["tag"] == "recorded"
    assert result["problem_reduction"]["kind"] == "correlator_basis_change"


def test_curve_degrees_read_the_exact_support_of_solver_curve_shapes():
    from loop_equations.benchmarks._common import curve_degrees

    omega, z, q, x, y = sp.symbols("omega z q__0 x y")
    curve = sp.expand((omega**3 * z + q * omega - sp.Rational(2, 3) * z**4) * (omega - 5 * q))
    expected = {omega: 4, z: 4, q: 2}
    # Expanded and solver-style omega-collected forms give the same exact degrees.
    assert curve_degrees(curve) == expected
    assert curve_degrees(sp.collect(curve, omega)) == expected
    assert curve_degrees(curve) == {s: sp.degree(curve, s) for s in (omega, z, q)}
    # Cancelling terms are merged, so the support (and degree) is exact.
    cancelling = sp.Add(sp.Mul(x**2, y + 1, evaluate=False), -(x**2) * y, evaluate=False)
    assert curve_degrees(cancelling) == {x: 2}
    # Unexpanded polynomial trees are evaluated exactly too.
    assert curve_degrees((x + 1) * (x - y) ** 2) == {x: 3, y: 2}
    # A non-polynomial form falls back, loudly, to one Poly of its numerator.
    with pytest.warns(UserWarning, match="multivariate Poly"):
        assert curve_degrees(x**2 + 1 / y) == {x: 2, y: 1}


def test_problem_reduction_result_still_unpacks_as_a_tuple():
    x, y, u = sp.symbols("x y u")
    reduction = ProblemReductionResult([x], [y], [u], {"tag": "t"})

    resolvent, correlator, unknowns, diagnostics = reduction

    assert (resolvent, correlator, unknowns, diagnostics) == ([x], [y], [u], {"tag": "t"})
