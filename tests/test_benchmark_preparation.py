"""Benchmark equation provenance, parameter modes and boundary basis changes."""

from itertools import permutations

import pytest
import sympy as sp

from loop_equations.benchmarks import run_benchmark
from loop_equations.benchmarks._potts_boundary_family import PottsBoundaryFamily
from loop_equations.correlator_basis import correlator_expansion_rules


@pytest.mark.parametrize("use_symmetry", [False, True])
def test_fixed_potts_report_tracks_the_generated_rows_and_seed_equations(use_symmetry):
    report = run_benchmark(
        "three_state_potts", run_solver=True, use_symmetry=use_symmetry, resolvent_level=1, correlator_level=1,
    )
    checkpoint = report["solver_checkpoint"]
    assert report["parameter_mode"] == "numeric_potential_coefficients"
    assert checkpoint["parameter_substitution"] == {"t2": 2, "t3": sp.Rational(3, 2)}
    assert checkpoint["symmetry_applied"] is use_symmetry
    assert checkpoint["stop_before_final_eliminate"] is True

    groups = {
        "resolvent": [[1], [2, 3], [4, 7], [5, 9], [6, 8]],
        "correlator": [[1, 2, 3], [4, 6, 7, 8], [5, 9]],
    }
    for sector, orbits in groups.items():
        support = checkpoint[f"reduced_{sector}_sources"]
        rows = support[f"{sector}_loop_equations"]
        expected = orbits if use_symmetry else [[i] for i in range(1, 10)]
        source_key = "pre_symmetry_source_indices" if use_symmetry else "raw_source_indices"
        assert [row[source_key] for row in rows] == expected
        assert [row["source_index"] for row in rows] == list(range(1, len(expected) + 1))
        assert [(row["variation_index"], row["matrix_index"]) for row in rows] == [
            (1 + (group[0] - 1) // 3, (group[0] - 1) % 3) for group in expected
        ]

    # The provenance retains the symbolic action while the solver uses the sample.
    t2, t3, z, omega, u, v, q, q00 = sp.symbols("t2 t3 z omega omega__1 omega__2 q__0 q__0_0")
    seed = (t2 - 1) * (z * omega - 1) + t3 * (z**2 * omega - z - q) - omega**2 - u - (u if use_symmetry else v)
    resolvent = checkpoint["reduced_resolvent_sources"]["resolvent_loop_equations"][0]
    correlator = checkpoint["reduced_correlator_sources"]["correlator_loop_equations"][0]
    assert resolvent["equation"] == sp.expand(seed)
    assert correlator["equation"] == sp.expand((t2 - 3) * q + t3 * q00)
    assert dict(checkpoint["correlator_rules"])[q00] == 2 * q / 3


@pytest.mark.parametrize(("weights", "count"), [((1, 1), 5), ((1, 0), 9)])
def test_boundary_family_basis_change_preserves_equation_order(weights, count):
    family = PottsBoundaryFamily(weights)
    a, t3, q = sp.symbols("a t3 q__0")
    levels = {"resolvent_level": 1, "correlator_level": 1}
    native = family.prepared_problem(a, apply_correlator_basis=False, **levels)
    reduced = family.prepared_problem(a, **levels)
    assert reduced.model.max_level == native.model.max_level == 3
    assert reduced.node_symmetry_applied == native.node_symmetry_applied == (weights == (1, 1))
    assert not native.reduction_data["applied"] and reduced.reduction_data["applied"]
    assert not any(s.name.startswith("p__") for s in reduced.unknown_variables)

    s3 = [dict(enumerate(image)) for image in permutations(range(3))]
    rules = correlator_expansion_rules(native.unknown_variables, family.weights(a), s3)
    for before, after in (
        (native.resolvent_equations, reduced.resolvent_equations),
        (native.correlator_equations, reduced.correlator_equations),
    ):
        assert len(before) == count
        assert after == [sp.expand(row.xreplace(rules)) for row in before]
    assert reduced.resolvent_equations[0].coeff(q) == a * sum(weights) * t3 - t3


def test_generation_only_does_not_run_problem_reduction():
    from dataclasses import replace

    from loop_equations.benchmarks._registry import THREE_STATE_POTTS
    from loop_equations.benchmarks._standard import run_loop_equation_benchmark

    def unexpected_reduction(*args):
        raise AssertionError("generation-only requests must not prepare solver inputs")

    report = run_loop_equation_benchmark(
        replace(THREE_STATE_POTTS, problem_reduction=unexpected_reduction),
        resolvent_level=1,
        correlator_level=1,
    )
    assert report["workflow"] == "generation"
    assert "problem_reduction" not in report
    assert "solver_checkpoint" not in report


@pytest.mark.parametrize("use_symmetry", [False, True])
def test_signed_quartic_support_traces_survivors_to_their_generating_variations(use_symmetry):
    from loop_equations.benchmarks import split_support_presentation_payload

    report = run_benchmark(
        "two_matrix_quartic_ggg", run_solver=True, resolvent_level=1, correlator_level=1,
        use_symmetry=use_symmetry,
    )
    checkpoint = report["solver_checkpoint"]
    support = split_support_presentation_payload(report)
    assert checkpoint["post_symmetry_resolvent_count"] == 4
    assert checkpoint["solver_input_resolvent_count"] == 2
    # The signed-even reduction removes rows 2 and 3. Reduced row 2 comes
    # from the level-one variation on matrix 1 (original resolvent row 4).
    resolvent = support["reduced_resolvent"]
    assert resolvent["index_space"] == "reduced_resolvent_equations"
    assert [row["pre_reduction_source_indices"] for row in resolvent["rows"]] == [[1], [4]]
    row = resolvent["rows"][1]
    assert (row["variation_index"], row["matrix_index"]) == (2, 1)
    # Correlator row 4 reduces first by the optional swap, then signed parity.
    correlator = support["reduced_correlator"]["rows"][0]
    assert correlator["pre_reduction_source_indices"] == ([3] if use_symmetry else [4])
    assert correlator["pre_symmetry_source_indices"] == ([4] if use_symmetry else [])
    assert (correlator["variation_index"], correlator["matrix_index"]) == (2, 1)
    assert correlator["equivalent_matrix_indices"] == [1]


def test_signed_quartic_reduction_retains_all_input_positions_for_equal_images():
    from loop_equations.benchmarks.multimatrix_closure._specs import _two_matrix_quartic_signed_sector_problem_reduction

    p_odd, omega, z = sp.symbols("p__0 omega z")
    reduction = _two_matrix_quartic_signed_sector_problem_reduction(
        None, [p_odd, omega + z, omega + z + p_odd], [], [p_odd, omega],
    )
    assert reduction.resolvent_equations == [omega + z]
    assert reduction.resolvent_source_groups == [[2, 3]]


@pytest.mark.parametrize(("benchmark", "weights", "symbolic"), [
    ("three_state_potts_interpolating_boundary", (1, 1), True),
    ("three_state_potts_mixed_interpolating_boundary", (1, 0), False),
])
def test_registry_uses_the_requested_levels_and_couplings_for_boundary_correlator_rules(
    benchmark, weights, symbolic,
):
    family = PottsBoundaryFamily(weights)
    t2, t3, a = sp.symbols("t2 t3 a")
    sample = {t2: 2, t3: sp.Rational(3, 2)}
    options = {"resolvent_level": 1, "correlator_level": 1}
    rules = family.correlator_rules(parameter_substitution={} if symbolic else sample, **options)
    prepared = family.prepared_problem(a, **options)
    expected = [sp.expand(eq.xreplace(rules)) for eq in prepared.resolvent_equations]

    result = run_benchmark(benchmark, run_solver=True, symbolic_parameters=symbolic, **options)
    rows = result["solver_checkpoint"]["reduced_resolvent_sources"]["resolvent_loop_equations"]
    assert result["problem_reduction"]["presolved_correlator_rule_count"] == len(rules) == 3
    assert [row["equation"] for row in rows] == expected
    reported_sample = {"t2": 2, "t3": sp.Rational(3, 2)}
    if symbolic:
        assert result["potential_parameter_sample"] == reported_sample
        assert result["potential_parameter_substitution"] == {}
    else:
        assert result["potential_parameter_substitution"] == reported_sample


def test_quartic_symbolic_endgame_rejects_a_mislabeled_numeric_curve():
    with pytest.raises(ValueError, match="requires symbolic potential coefficients"):
        run_benchmark("three_state_potts_quartic_node_symbolic", final_eliminate=True, symbolic_parameters=False)


def test_fixed_numeric_final_reports_its_actual_coefficient_mode():
    result = run_benchmark("three_state_potts", final_eliminate=True, symbolic_parameters=True)
    assert result["symbolic_parameters"] is False
    assert result["parameter_mode"] == "numeric_potential_coefficients_for_spectral_curve"
    assert result["potential_parameter_substitution"] == {"t2": 2, "t3": sp.Rational(3, 2)}
