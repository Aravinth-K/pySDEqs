"""Regression checks for every registered benchmark.

The reference digests record the curves verified for the initial release.
Making each polynomial monic before hashing preserves every rational
coefficient up to an overall scale.
The per-generator degrees help locate changes. The older p-basis fixtures
in tests/golden are inputs to separate sheet and critical-point tests.
"""

import pytest
from conftest import canonical_curve

from loop_equations.benchmarks import BENCHMARKS
from loop_equations.benchmarks.__main__ import main


def _oracle(name, degrees, sha256, *, slow=False, **overrides):
    levels = "".join(f"-{key.split('_')[0][:3]}{value}" for key, value in overrides.items())
    return pytest.param(
        name,
        overrides,
        {"degrees": degrees, "sha256": sha256},
        id=name + levels,
        marks=[pytest.mark.slow] if slow else [],
    )


CURVE_ORACLES = [
    _oracle(
        "three_state_potts",
        {"omega": 5, "q__0": 2, "q__0_1": 1, "q__0_1_0_1": 1, "q__0_1_2": 1, "z": 8},
        "56bf9679afd91f9444f92d844a837e500cd735aea67c14d5634b357dc35ef0d5",
    ),
    _oracle(
        "generic_cubic_two_matrix",
        {"omega": 4, "p__0": 2, "p__1": 2, "p__1_1": 1, "z": 5},
        "37d7ff65e2d53c1f1cada76921408f0becf792b15b590ed3174b02f328e815a3",
    ),
    # The two sign choices give proportional polynomials.
    _oracle(
        "two_matrix_quartic_ggg",
        {"omega": 4, "p__0_0": 1, "z": 3},
        "c2e81cc821d5e1dee436f7970d890cd9ef00947d5abf567d65a1de87ff7ef650",
    ),
    _oracle(
        "two_matrix_quartic_gmg",
        {"omega": 4, "p__0_0": 1, "z": 3},
        "c2e81cc821d5e1dee436f7970d890cd9ef00947d5abf567d65a1de87ff7ef650",
    ),
    # The default 3/2 levels for ggm and mgg are checked separately below.
    _oracle(
        "two_matrix_quartic_ggm",
        {"omega": 6, "p__0_0": 2, "p__0_1_0_1": 1, "z": 7},
        "fe555724154683199f885e419da32d4c412fa53ea6d54093297a2954366c0a7d",
        resolvent_level=4,
        correlator_level=3,
    ),
    _oracle(
        "two_matrix_quartic_mgg",
        {"omega": 6, "p__0_0": 2, "p__0_1_0_1": 1, "z": 7},
        "b828541c8d3ef43d550eb036be9b8e3b7da6d9d6dba8eb8828c81486e49ed34b",
        resolvent_level=4,
        correlator_level=3,
    ),
    _oracle(
        "three_matrix_cubic",
        {"omega": 7, "p__0": 3, "p__0_1": 2, "z": 6},
        "7874406afb242999ef94b7568eaa6c3cb28847b4ead568f53baf293ff5a5087c",
    ),
    _oracle(
        "three_state_potts_free_boundary",
        {"omega": 5, "q__0": 2, "q__0_1": 1, "q__0_1_0_2": 1, "q__0_1_2": 1, "z": 5},
        "4d809e83910ade01d6b9f99541b60ceb2ea9595788d02b7355fb8dcaf345c434",
    ),
    _oracle(
        "three_state_potts_mixed_boundary",
        {"omega": 10, "q__0": 4, "q__0_1": 3, "q__0_1_0_2": 2, "q__0_1_2": 2, "z": 13},
        "dc1b96275bb475f0f4929346a581994012f7875d1301b01ddc73480f29f9c969",
    ),
    _oracle(
        "three_state_potts_weighted_boundary",
        {"omega": 13, "q__0": 5, "q__0_1": 3, "q__0_1_0_2": 2, "q__0_1_2": 3, "z": 14},
        "3f9e64338ea9f6cf55920c3f56a004360bca6163371ef79b280e794927559fb9",
    ),
    _oracle(
        "three_state_potts_nonidentical_cubic",
        {
            "omega": 7, "p__0": 2, "p__0_1": 2, "p__0_1_2": 1, "p__0_2": 2, "p__0_2_2": 1,
            "p__1": 2, "p__1_2": 1, "p__1_2_1_2": 1, "p__2": 2, "z": 12,
        },
        "40b79d9c2ced8402315cc961815c0f95295fabac8bcd6d51659900447e48b885",
    ),
    _oracle(
        "three_state_potts_mixed_boundary_symbolic",
        {"omega": 10, "q__0": 4, "q__0_1": 3, "q__0_1_0_2": 2, "q__0_1_2": 2, "t2": 9, "t3": 12, "z": 13},
        "30de3acda0e2d0f1fead960fc0f107c195a2e98b1376e4e438cfa28eab64547f",
        slow=True,
    ),
    _oracle(
        "three_state_potts_interpolating_boundary",
        {"a": 35, "omega": 13, "q__0": 5, "q__0_1": 3, "q__0_1_0_2": 2, "q__0_1_2": 3, "z": 14},
        "9e0a278417a2f1aaf3fc95cd59a26e09e8d407d761809233030877c88ccb0595",
        slow=True,
    ),
    _oracle(
        "three_state_potts_mixed_interpolating_boundary",
        {"a": 51, "omega": 16, "q__0": 8, "q__0_1": 4, "q__0_1_0_2": 3, "q__0_1_2": 4, "z": 25},
        "f42b74da6a8c8c54c86d7ce2c8ec6d3e4498f1e7766468790ebba430dbe2dc98",
        slow=True,
    ),
    _oracle(
        "three_state_potts_quartic_node",
        {
            "omega": 15, "p__0": 4, "p__0_1": 4, "p__0_1_0_1_0_2": 2, "p__0_1_0_1_2_2": 2, "p__0_1_2": 2,
            "p__0_2": 3, "p__0_2_0_2": 2, "p__0_2_1_2": 2, "p__0_2_1_2_2": 2, "p__0_2_2": 2, "p__2": 4,
            "p__2_2": 3, "z": 28,
        },
        "61dff45160cb9ed7bb01c97cdedc253a7921edfd0a74fd72fdcf3a7060831552",
        slow=True,
    ),
    _oracle(
        "three_state_potts_quartic_node_symbolic",
        {
            "omega": 15, "p__0": 4, "p__0_1": 4, "p__0_1_2": 2, "p__0_2": 4, "p__0_2_0_2": 2, "p__0_2_1_2": 2,
            "p__0_2_1_2_2": 2, "p__0_2_2": 2, "p__0_2_2_1_2_2": 2, "p__2": 4, "p__2_2": 3,
            "t2": 14, "t3": 25, "t4": 4, "z": 28,
        },
        "5a648c16acc77d9eb9ce42e728eb5ae56970e7d7359ccb2ad119a79f99e1217e",
        slow=True,
    ),
]


def test_every_registered_benchmark_has_a_reference_outcome():
    pinned = {case.values[0] for case in CURVE_ORACLES}
    assert pinned | {"two_matrix_quartic_general"} == set(BENCHMARKS)


@pytest.mark.parametrize(("name", "overrides", "expected"), CURVE_ORACLES)
def test_spectral_curve_matches_exact_oracle(run_benchmark_once, name, overrides, expected):
    result = run_benchmark_once(name, run_solver=True, final_eliminate=True, **overrides)
    curve = result["solver_checkpoint"]["spectral_polynomial"]
    assert curve is not None
    assert canonical_curve(curve) == expected


@pytest.mark.parametrize("name", ["two_matrix_quartic_ggm", "two_matrix_quartic_mgg"])
def test_signed_quartic_default_level_has_no_curve_candidate(name, capsys):
    with pytest.raises(SystemExit) as exc:
        main([name, "--spectral-curve"])
    assert exc.value.code == 2
    output = capsys.readouterr()
    assert not output.out
    assert "no curve candidate at levels 3/2" in output.err
    assert "--resolvent-level 4 --correlator-level 3" in output.err


def test_general_quartic_two_matrix_has_no_post_closure_equations(run_benchmark_once):
    result = run_benchmark_once("two_matrix_quartic_general", run_solver=True, final_eliminate=True)
    checkpoint = result["solver_checkpoint"]
    assert checkpoint["post_closure_count"] == 0
    assert checkpoint["spectral_polynomial"] is None


def test_run_benchmark_once_hands_out_detached_results(run_benchmark_once):
    first = run_benchmark_once("three_state_potts", run_solver=True, final_eliminate=True)
    first["solver_checkpoint"]["spectral_polynomial"] = None
    first["generation"].clear()
    second = run_benchmark_once("three_state_potts", run_solver=True, final_eliminate=True)
    assert second["solver_checkpoint"]["spectral_polynomial"] is not None
    assert second["generation"]["resolvent_count"]
