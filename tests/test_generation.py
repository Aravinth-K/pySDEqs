import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import sympy as sp
from conftest import assert_zero, curve_degrees, make_potts_model

from loop_equations import (
    create_correlator_loop_equation,
    create_loop_model,
    create_resolvent_loop_equation,
    generate_correlator_loop_equations,
    generate_resolvent_loop_equations,
    get_correlator_variables,
    get_resolvent_variables,
    loop_symbol,
    matrix_symbols,
)
from loop_equations.benchmarks import (
    build_three_state_potts_free_boundary_model,
    build_three_state_potts_weighted_boundary_model,
    run_benchmark,
    support_presentation_payload,
    wolfram_data,
    wolfram_export_string,
)
from loop_equations.benchmarks.__main__ import main as benchmark_cli_main
from loop_equations.benchmarks._common import _selected_resolvent_source_summary
from loop_equations.solver.spectral.curve import decaying_resolvent_moments

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_benchmark_cli_wrappers_accept_current_options(capsys):
    # The export test below also checks the module entry point in a subprocess.
    benchmark_names = [
        "three_state_potts",
        "three_state_potts_mixed_boundary",
        "three_state_potts_weighted_boundary",
        "generic_cubic_two_matrix",
    ]
    args = ["--max-level", "3", "--resolvent-level", "1", "--correlator-level", "1"]

    for name in benchmark_names:
        benchmark_cli_main([name, *args, "--indent", "0"])
        assert json.loads(capsys.readouterr().out)["model"] == name


def test_benchmark_cli_can_present_support_and_export_wolfram(tmp_path):
    export_path = tmp_path / "generic_support.wl"
    export_dir = tmp_path / "wolfram_data"
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "loop_equations.benchmarks",
            "generic_cubic_two_matrix",
            "--spectral-curve",
            "--output",
            "support",
            "--wolfram-export",
            str(export_path),
            "--wolfram-export-dir",
            str(export_dir),
            "--indent",
            "0",
        ],
        cwd=REPO_ROOT,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT)},
        text=True,
        capture_output=True,
        check=True,
    )

    payload = json.loads(completed.stdout)
    assert payload["model"] == "generic_cubic_two_matrix"
    assert payload["rows"]
    exported = export_path.read_text()
    assert "postSymmetryLoopEquations" in exported
    assert "finalSpectralInputEquations" in exported
    assert "omega$1" in exported

    equations_export = (export_dir / "equations" / "generic_cubic_two_matrix.wl").read_text()
    support_export = (export_dir / "support" / "generic_cubic_two_matrix.wl").read_text()
    correlators_export = (export_dir / "correlators" / "generic_cubic_two_matrix.wl").read_text()
    spectral_export = (export_dir / "spectral_curves" / "generic_cubic_two_matrix.wl").read_text()
    metadata_export = (export_dir / "metadata" / "generic_cubic_two_matrix.wl").read_text()
    assert "loopEquationEquations" in equations_export
    assert "minimalResolventLoopEquations" in equations_export
    assert "reducedResolventLoopEquations" in equations_export
    assert "reducedCorrelatorLoopEquations" in equations_export
    assert "finalSpectralInputEquations" in equations_export
    assert "minimalResolventSupport" in support_export
    assert "reducedResolventSupport" in support_export
    assert "reducedCorrelatorSupport" in support_export
    assert "reducedCorrelatorVariations" in support_export
    assert "loopEquationCorrelators" in correlators_export
    assert "correlatorRules" in correlators_export
    assert "spectralCurveEquation" in spectral_export
    assert '"Model" -> "generic_cubic_two_matrix"' in metadata_export


def test_wolfram_data_cli_can_export_already_computed_curve_json(tmp_path, capsys):
    curve_json = tmp_path / "curve.json"
    curve_json.write_text(
        json.dumps(
            {
                "polynomial": "omega**2 + z + q__0",
                "degrees": {"omega": 2, "z": 1},
                "moduli": ["q__0"],
            }
        )
    )
    export_dir = tmp_path / "wolfram_data"

    wolfram_data.main(
        [
            "curve-json",
            str(curve_json),
            "--name",
            "toy_symbolic_curve",
            "--model",
            "toy_model",
            "--output-dir",
            str(export_dir),
        ]
    )

    assert "toy_symbolic_curve.wl" in capsys.readouterr().out
    spectral_export = (export_dir / "spectral_curves" / "toy_symbolic_curve.wl").read_text()
    metadata_export = (export_dir / "metadata" / "toy_symbolic_curve.wl").read_text()
    assert "spectralPolynomial" in spectral_export
    assert "omega^2 + q$0 + z" in spectral_export
    assert '"Model" -> "toy_model"' in metadata_export
    assert '"q__0" -> "q$0"' in metadata_export


def make_ising_model(max_level=3):
    m0, m1 = matrix_symbols("M", 2)
    t2, t3, z = sp.symbols("t2 t3 z")
    action = ((t2 - 1) / 2) * (m0**2 + m1**2) + (t3 / 3) * (m0**3 + m1**3) - m0 * m1
    return create_loop_model(action, (m0, m1), max_level, matrix_indices=(0, 1), spectral_parameter=z)


def test_model_words_and_variations_match_wolfram_shape():
    model = make_ising_model(3)

    assert get_resolvent_variables(model, 2) == [loop_symbol("omega", (1, 1))]
    assert get_correlator_variables(model, 2) == [
        loop_symbol("p", (0, 0)),
        loop_symbol("p", (0, 1)),
        loop_symbol("p", (1, 1)),
    ]


def test_ising_reference_single_equations():
    model = make_ising_model(3)
    t2, t3, z = sp.symbols("t2 t3 z")
    omega = loop_symbol("omega")
    omega1 = loop_symbol("omega", (1,))
    omega11 = loop_symbol("omega", (1, 1))
    p0 = loop_symbol("p", (0,))
    p1 = loop_symbol("p", (1,))
    p01 = loop_symbol("p", (0, 1))
    p00 = loop_symbol("p", (0, 0))
    p11 = loop_symbol("p", (1, 1))
    p001 = loop_symbol("p", (0, 0, 1))

    expected_seed_resolvent = (
        1 - z * omega - omega**2 - t2 + z * omega * t2 - z * t3 + z**2 * omega * t3 - p0 * t3 - omega1
    )
    expected_seed_correlator = -p0 - p1 + p0 * t2 + p00 * t3
    assert_zero(create_resolvent_loop_equation(model, ((), ()), 0) - expected_seed_resolvent)
    assert_zero(create_correlator_loop_equation(model, ((), ()), 0) - expected_seed_correlator)

    expected_var_resolvent = (
        p1
        - p1 * t2
        - z * p1 * t3
        - p01 * t3
        - z * omega1
        - omega * omega1
        + z * t2 * omega1
        + z**2 * t3 * omega1
        - omega11
    )
    expected_var_correlator = -p01 - p11 + p01 * t2 + p001 * t3
    assert_zero(create_resolvent_loop_equation(model, ((1,), ()), 0) - expected_var_resolvent)
    assert_zero(create_correlator_loop_equation(model, ((1,), ()), 0) - expected_var_correlator)


def test_potts_high_level_generation_counts_match_wolfram_reference():
    model = make_potts_model(6)

    assert len(generate_resolvent_loop_equations(model, 4)) == 507
    assert len(generate_resolvent_loop_equations(model, 4, deduplicate=True)) == 486
    assert len(generate_correlator_loop_equations(model, 3)) == 129
    assert len(generate_correlator_loop_equations(model, 3, deduplicate=True)) == 69

    provenance = generate_resolvent_loop_equations(model, 4, return_provenance=True)
    assert provenance.raw_equation_count == 507
    assert provenance.unique_equation_count == 486
    assert any(entry.source_count > 1 for entry in provenance.unique_entries)


# SHA-256 of newline-separated srepr values from the original SymPy generator
# and sp.expand. Deduplication and pivot ranking depend on expression structure.
# Changes to SymPy's srepr format also affect these digests.
FRONT_SREPR_DIGESTS = {
    "three_state_potts": {
        "raw": "5ffeb37cf80f455d991c8f59f63038529fa500099deee7f8393871a17d14084b",
        "prepared": "a85496dbeb8e1053d97275fb84e19d1a844e94a5c301eb461d9f25feaa4ae5cb",
        "reduced": "ea9891a77cf91e8e87afeaf7d0993cb5228058dbedba07a81baa1e75c69d03fd",
    },
    "three_state_potts_mixed_boundary": {
        "raw": "ac0901d68ba1ebe65d40c08be352a3dda0830489c5df8cba62885de8e3a6634e",
        "prepared": "7372bef8ab2d0fc7283baaa96be57ebc44c8fc6e286c73937edc001fdf116c16",
        "reduced": "7caa2353e3eecf07a02872fa1267b26615f6da5c80ce211c950cf362a965f2a8",
    },
    "two_matrix_quartic_ggg": {
        "raw": "01edaa3df92c0565d9c7564f1a09beb696733945ad269c99fc481e8d6d89149c",
        "prepared": "9a34b195c50b6d963c8370fd711ca32a963f2f5091b4ae44b91c3cc486d8bc1f",
        "reduced": "f97b6395c7cf4a10b76c048cac9877a6a575fc934cb17a7a6bddeb4041204861",
    },
}


@pytest.mark.parametrize("name", sorted(FRONT_SREPR_DIGESTS))
def test_pre_solver_front_expressions_are_byte_identical(name):
    import hashlib

    from loop_equations import get_all_correlator_variables, get_all_resolvent_variables
    from loop_equations.benchmarks import BENCHMARKS
    from loop_equations.generation import required_exact_max_level
    from loop_equations.solver import prepare_loop_problem
    from loop_equations.solver.common.loop_symbols import _max_loop_symbol_level

    def digest(exprs):
        return hashlib.sha256("\n".join(sp.srepr(expr) for expr in exprs).encode()).hexdigest()

    spec = BENCHMARKS[name]
    resolvent_level, correlator_level = spec.default_resolvent_level, spec.default_correlator_level
    model, _ = spec.build_model(1)
    model, _ = spec.build_model(required_exact_max_level(model, resolvent_level, correlator_level))
    raw_resolvent = generate_resolvent_loop_equations(model, resolvent_level)
    raw_correlator = generate_correlator_loop_equations(model, correlator_level)
    resolvent = generate_resolvent_loop_equations(model, resolvent_level, return_provenance=True)
    correlator = generate_correlator_loop_equations(model, correlator_level, return_provenance=True)
    unknowns = get_all_resolvent_variables(model, model.max_level) + get_all_correlator_variables(
        model, model.max_level
    )
    prepared = prepare_loop_problem(
        model,
        resolvent.unique_equations,
        correlator.unique_equations,
        unknowns,
        loop_symbol(model.resolvent_symbol),
        resolvent_generation=resolvent,
        correlator_generation=correlator,
    )
    reduced = (
        spec.problem_reduction(
            model,
            prepared.resolvent_equations,
            prepared.correlator_equations,
            prepared.unknown_variables,
        )
        if spec.problem_reduction is not None
        else prepared
    )

    expected = FRONT_SREPR_DIGESTS[name]
    assert digest(raw_resolvent + raw_correlator) == expected["raw"]
    assert digest(prepared.resolvent_equations + prepared.correlator_equations) == expected["prepared"]
    assert digest(reduced.resolvent_equations + reduced.correlator_equations) == expected["reduced"]
    # Deduplication keeps first occurrences, in generation order.
    assert resolvent.unique_equations == list(dict.fromkeys(raw_resolvent))
    assert correlator.unique_equations == list(dict.fromkeys(raw_correlator))
    # The generator's own word-length bookkeeping equals a scan of its output.
    resolvent_base, correlator_base = str(model.resolvent_symbol), str(model.correlator_symbol)
    assert resolvent.max_resolvent_loop_function_level == _max_loop_symbol_level(
        resolvent.unique_equations, resolvent_base
    )
    assert resolvent.max_correlator_loop_function_level == _max_loop_symbol_level(
        resolvent.unique_equations, correlator_base
    )
    assert correlator.max_correlator_loop_function_level == _max_loop_symbol_level(
        correlator.unique_equations, correlator_base
    )


@pytest.mark.parametrize(
    ("cubic", "hopping", "monomial_wise"),
    [
        (sp.Rational(1, 3), 1 / (sp.Symbol("a") * (sp.Symbol("a") + 1)), True),  # one polynomial denominator
        (sp.sqrt(2), sp.Integer(1), False),  # radical: generic re-expansion, with a warning
        (sp.Float(0.5), 1 / sp.Symbol("a"), False),  # float and Laurent couplings likewise
    ],
)
def test_generation_with_non_polynomial_couplings_is_canonical_and_exact(cubic, hopping, monomial_wise):
    # Linearity in the couplings lets us specialize before or after generation.
    # Compare rational functions to allow different denominator normalizations.
    import warnings

    m0, m1 = matrix_symbols("M", 2)
    s, u, z = sp.symbols("s u z")
    values = {s: cubic, u: hopping}

    def action(cubic_coupling, hopping_coupling):
        return cubic_coupling * m0**3 / 3 + (m0**2 + m1**2) / 2 - hopping_coupling * m0 * m1 + m1**3

    symbolic = create_loop_model(action(s, u), (m0, m1), 5, spectral_parameter=z)
    direct_model = create_loop_model(action(cubic, hopping), (m0, m1), 5, spectral_parameter=z)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        direct = generate_resolvent_loop_equations(direct_model, 2) + generate_correlator_loop_equations(
            direct_model, 2
        )
    assert any("neither rational polynomials" in str(w.message) for w in caught) is not monomial_wise
    symbolic_equations = generate_resolvent_loop_equations(symbolic, 2) + generate_correlator_loop_equations(
        symbolic, 2
    )
    assert len(direct) == len(symbolic_equations) == 20
    for equation, reference in zip(direct, symbolic_equations, strict=True):
        assert equation == sp.expand(equation)
        assert sp.cancel(equation - reference.xreplace(values)) == 0


def test_substitute_and_expand_matches_generic_expand():
    from loop_equations.variables import is_expanded_polynomial, substitute_and_expand

    x, y, z, t = sp.symbols("x y z t")
    p, q, r = sp.symbols("p q r")
    rules = {p: sp.Rational(1, 2) * x + y, q: x * t - 3, r: sp.Integer(0)}
    equations = [
        sp.expand(z * p**2 * q + 2 * p * r - q**3 + t * z + 5),
        sp.expand(p * q - x * t * p + 3 * p),  # every rule-dependent term cancels
        sp.Integer(7),
        z,
    ]
    assert all(is_expanded_polynomial(equation) for equation in equations)
    fast = substitute_and_expand(equations, rules)
    assert [sp.srepr(e) for e in fast] == [sp.srepr(sp.expand(eq.xreplace(rules))) for eq in equations]

    # Non-polynomial equations or rules trigger a fallback warning.
    unexpanded = [z * (p + 1), p / (t + 1)]
    assert not any(is_expanded_polynomial(equation) for equation in unexpanded)
    with pytest.warns(UserWarning, match="fell back"):
        generic = substitute_and_expand(unexpanded, rules)
    assert generic == [sp.expand(equation.xreplace(rules)) for equation in unexpanded]
    rational_rule = {p: x / (t + 1)}
    with pytest.warns(UserWarning, match="fell back"):
        generic = substitute_and_expand(equations[:1], rational_rule)
    assert generic == [sp.expand(equations[0].xreplace(rational_rule))]


def test_selected_resolvent_source_summary_reports_variation_provenance():
    model = make_ising_model(3)
    provenance = generate_resolvent_loop_equations(model, 1, return_provenance=True)

    summary = _selected_resolvent_source_summary(
        model,
        provenance.unique_equations,
        [1, 3],
        generation_data=provenance,
    )

    assert summary["source_indices"] == [1, 3]
    assert summary["equation_count"] == 2
    assert summary["variation_count"] == 2
    assert summary["max_variation_level"] == 1
    assert summary["variations"] == [
        {"variation_index": 1, "level": 0, "left": (), "right": ()},
        {"variation_index": 2, "level": 1, "left": (1,), "right": ()},
    ]
    assert [entry["source_index"] for entry in summary["resolvent_loop_equations"]] == [1, 3]
    assert [entry["raw_source_indices"] for entry in summary["resolvent_loop_equations"]] == [[1], [3]]


def test_selected_resolvent_source_summary_reports_post_symmetry_sources():
    model = make_ising_model(3)
    provenance = generate_resolvent_loop_equations(model, 1, return_provenance=True)
    first = provenance.unique_entries[0]
    third = provenance.unique_entries[2]
    post_symmetry_generation = SimpleNamespace(
        unique_entries=[
            SimpleNamespace(
                equation=first.equation,
                sources=first.sources + third.sources,
                source_count=len(first.sources) + len(third.sources),
                pre_symmetry_source_indices=[1, 3],
            )
        ]
    )

    summary = _selected_resolvent_source_summary(
        model,
        [first.equation],
        [1],
        generation_data=post_symmetry_generation,
    )
    equation_data = summary["resolvent_loop_equations"][0]

    assert summary["source_indices"] == [1]
    assert summary["variation_count"] == 1
    assert equation_data["pre_symmetry_source_indices"] == [1, 3]
    assert equation_data["raw_source_index"] == 1
    assert equation_data["variation_index"] == 1
    assert equation_data["matrix_index"] == 0
    assert equation_data["equivalent_raw_source_indices"] == [1, 3]
    assert equation_data["equivalent_variation_indices"] == [1, 2]
    assert summary["variations"] == [
        {
            "source_index": 1,
            "raw_index": 1,
            "variation_index": 1,
            "matrix_index": 0,
            "level": 0,
            "left": (),
            "right": (),
        }
    ]


@pytest.mark.parametrize("name", ["three_state_potts", "three_state_potts_quartic_node"])
def test_one_level_potts_generation_counts(name):
    result = run_benchmark(
        name,
        max_level=3,
        resolvent_level=1,
        correlator_level=1,
    )

    assert result["model"] == name
    assert result["generation"]["raw_resolvent_count"] == 9
    assert result["generation"]["resolvent_count"] == 9
    assert result["generation"]["raw_correlator_count"] == 9
    assert result["generation"]["correlator_count"] == 9


def test_three_state_potts_spectral_curve_is_irreducible_six_five(run_benchmark_once):
    """The fixed-boundary F(x, y) should exclude the extraneous factor of the older (8, 6) relation."""
    result = run_benchmark_once("three_state_potts", run_solver=True, final_eliminate=True)
    checkpoint = result["solver_checkpoint"]

    assert checkpoint["spectral_polynomial_degree_omega"] == 5
    assert checkpoint["curve_fxy_degrees"] == {"x": 6, "y": 5}
    assert checkpoint["final_elimination_diagnostics"]["Source"] == "PostClosureEquations"
    assert checkpoint["protected_resolvent_closure_variables"] == ["omega", "omega__1"]
    assert checkpoint["final_elimination_input"]["SelectedEquations"]

    # The four moduli represent S3 orbits of the original X-correlators.
    poly = checkpoint["spectral_polynomial"]
    moduli = {str(s) for s in poly.free_symbols if str(s).startswith(("p__", "q__"))}
    assert len(moduli) == 4 and all(name.startswith("q__") for name in moduli)
    curve = sp.sympify(checkpoint["curve_fxy"])
    x, y = sp.symbols("x y")
    nontrivial_factors = [f for f in sp.factor(curve).as_ordered_factors() if f.has(x) or f.has(y)]
    assert len(nontrivial_factors) == 1

    support = support_presentation_payload(result)
    assert support["index_space"] == "post_symmetry_resolvent_equations"
    assert support["equation_count"] == len(support["rows"]) > 0
    assert {"source_index", "variation_index", "matrix_index", "equation"} <= set(support["rows"][0])

    wolfram = wolfram_export_string(result)
    assert "postSymmetryLoopEquations" in wolfram
    assert "finalSpectralInputEquations" in wolfram
    assert "spectralPolynomial" in wolfram
    assert "omega$1" in wolfram
    assert '"omega__1" -> "omega$1"' in wolfram


@pytest.mark.slow
def test_three_state_potts_quartic_node_exact_curve_degrees(run_benchmark_once):
    """Check the uniform horizon, degrees and first six independent trace identities."""
    result = run_benchmark_once("three_state_potts_quartic_node", run_solver=True, final_eliminate=True)
    checkpoint = result["solver_checkpoint"]

    assert result["closure_mode"] == "exact"
    assert result["max_level"] == 8
    assert result["resolvent_level"] == 5
    assert result["correlator_level"] == 4
    assert checkpoint["spectral_polynomial_degree_omega"] == 15
    assert checkpoint["spectral_polynomial_degree_z"] == 28

    # Compare the normalized branch of the eliminant against the separate
    # correlator-sector calculation of <tr M0^k>, with the moduli left free.
    z, omega = sp.symbols("z omega")
    curve = checkpoint["spectral_polynomial"]
    assert len(curve.free_symbols - {z, omega}) == 12
    moments = decaying_resolvent_moments(curve, z, omega, order=6)
    assert moments is not None
    assert moments[:2] == [loop_symbol("p", (0,)), 2 * loop_symbol("p", (2,)) / 3]
    rules = dict(checkpoint["correlator_rules"])
    for k, moment in enumerate(moments, start=1):
        assert moment.free_symbols
        assert_zero(moment - loop_symbol("p", (0,) * k).xreplace(rules))


def test_three_state_potts_nonidentical_cubic_symmetry_is_trivial():
    """Distinct couplings break the permutation symmetry while preserving the word inventory."""
    from loop_equations import get_all_correlator_variables, get_all_resolvent_variables
    from loop_equations.benchmarks._models import build_three_state_potts_nonidentical_cubic_model
    from loop_equations.solver.symmetry import reduce_loop_equations_by_symmetry

    model, _ = build_three_state_potts_nonidentical_cubic_model(5)
    res = generate_resolvent_loop_equations(model, 3, deduplicate=True)
    cor = generate_correlator_loop_equations(model, 2, deduplicate=True)
    unknowns = get_all_resolvent_variables(model, 5) + get_all_correlator_variables(model, 5)
    omega = loop_symbol(model.resolvent_symbol)
    symmetry = reduce_loop_equations_by_symmetry(
        list(res) + list(cor), unknowns, model, preserve_variables=[omega]
    )

    assert symmetry.nontrivial_symmetry_count == 0
    assert len(res) == 126
    assert len(cor) == 24


def test_three_state_potts_nonidentical_cubic_curve_degrees(run_benchmark_once):
    """The chosen levels matter because lower levels can yield extraneous factors."""
    result = run_benchmark_once(
        "three_state_potts_nonidentical_cubic", run_solver=True, final_eliminate=True
    )
    checkpoint = result["solver_checkpoint"]

    assert result["resolvent_level"] == 4
    assert result["correlator_level"] == 3
    assert checkpoint["spectral_polynomial_degree_omega"] == 7
    assert checkpoint["spectral_polynomial_degree_z"] == 12


@pytest.mark.slow
def test_three_state_potts_nonidentical_cubic_symbolic_curve():
    """All six couplings must survive, and the leading coefficients must specialize correctly."""
    result = run_benchmark(
        "three_state_potts_nonidentical_cubic",
        final_eliminate=True,
        use_substitution_solver=True,
    )
    checkpoint = result["solver_checkpoint"]
    poly = checkpoint["spectral_polynomial"]
    omega = loop_symbol("omega")
    z = sp.Symbol("z")
    couplings = {sp.Symbol(s) for s in ("t2", "t3", "s2", "s3", "r2", "r3")}

    assert poly is not None
    assert checkpoint["spectral_polynomial_degree_omega"] == 7
    assert result["parameter_mode"] == "symbolic_potential_coefficients"
    assert couplings <= poly.free_symbols
    moduli = {str(s) for s in poly.free_symbols if str(s).startswith("p__")}
    assert len(moduli) == 9

    # The ratio of the leading coefficients is invariant under rescaling.
    sample = {sp.Symbol("t2"): 2, sp.Symbol("t3"): sp.Rational(3, 2), sp.Symbol("s2"): 3,
              sp.Symbol("s3"): 1, sp.Symbol("r2"): sp.Rational(5, 2), sp.Symbol("r3"): 2}
    pol = sp.Poly(sp.expand(poly.xreplace(sample)), omega)
    assert pol.degree() == 7
    lead7 = pol.coeff_monomial(omega**7)
    assert lead7 != 0 and lead7.free_symbols == set()  # moduli-free constant
    assert sp.cancel(pol.coeff_monomial(omega**6) / lead7) == sp.Rational(-1, 4) * (36 * z**2 + 28 * z + 41)


@pytest.mark.slow
def test_three_state_potts_mixed_boundary_symbolic_curve(run_benchmark_once):
    """The symbolic mixed curve must specialize to the numeric curve up to a nonzero scale."""
    result = run_benchmark_once("three_state_potts_mixed_boundary_symbolic", run_solver=True, final_eliminate=True)
    checkpoint = result["solver_checkpoint"]
    t2, t3 = sp.symbols("t2 t3")

    poly = checkpoint["spectral_polynomial"]
    assert poly is not None
    assert result["parameter_mode"] == "symbolic_potential_coefficients"
    assert checkpoint["spectral_polynomial_degree_omega"] == 10
    assert checkpoint["spectral_polynomial_degree_z"] == 13
    degrees = curve_degrees(poly)
    assert degrees["t2"] == 9
    assert degrees["t3"] == 12
    moduli = {str(s) for s in poly.free_symbols if str(s).startswith(("p__", "q__"))}
    assert moduli == {"q__0", "q__0_1", "q__0_1_2", "q__0_1_0_2"}

    # Specializes to the numeric mixed curve (t2=2, t3=3/2) up to a nonzero constant.
    numeric_poly = run_benchmark_once(
        "three_state_potts_mixed_boundary", run_solver=True, final_eliminate=True
    )["solver_checkpoint"]["spectral_polynomial"]
    ratio = sp.cancel(sp.expand(poly.xreplace({t2: sp.Integer(2), t3: sp.Rational(3, 2)})) / numeric_poly)
    assert ratio.is_Rational and ratio != 0


def test_generic_cubic_two_matrix_benchmark_generation_counts():
    result = run_benchmark("generic_cubic_two_matrix")

    assert result["model"] == "generic_cubic_two_matrix"
    assert result["generation"]["raw_resolvent_count"] == 22
    assert result["generation"]["resolvent_count"] == 22
    assert result["generation"]["raw_correlator_count"] == 10
    assert result["generation"]["correlator_count"] == 8


@pytest.mark.parametrize(
    ("boundary", "insertion"),
    [
        ("mixed", "X0 + X1"),
        ("weighted", "X0 + (1/2)*X1 + (1/2)*X2"),
        ("free", "X0 + X1 + X2"),
    ],
)
def test_potts_boundary_convention_and_generation_counts(boundary, insertion):
    name = f"three_state_potts_{boundary}_boundary"
    result = run_benchmark(name)
    assert result["model"] == name
    assert result["resolvent_convention"] == f"M0 = {insertion} in the original Potts X variables"
    counts = result["generation"]
    assert (counts["raw_resolvent_count"], counts["resolvent_count"]) == (507, 486)
    assert (counts["raw_correlator_count"], counts["correlator_count"]) == (129, 69)


def test_three_state_potts_weighted_boundary_model_uses_weighted_resolvent_map():
    model, _ = build_three_state_potts_weighted_boundary_model(3)
    x_matrices = matrix_symbols("X", 3)
    m_matrices = matrix_symbols("M", 3)
    t2, t3 = sp.symbols("t2 t3")
    x_action = ((t2 - 1) / 2) * sum(x**2 for x in x_matrices)
    x_action += (t3 / 3) * sum(x**3 for x in x_matrices)
    x_action += -x_matrices[0] * x_matrices[1] - x_matrices[1] * x_matrices[2] - x_matrices[2] * x_matrices[0]
    x_to_m = {
        x_matrices[0]: (3 * m_matrices[0] - m_matrices[1] - m_matrices[2]) / 2,
        x_matrices[1]: (-m_matrices[0] + 3 * m_matrices[1] - m_matrices[2]) / 2,
        x_matrices[2]: (-m_matrices[0] - m_matrices[1] + 3 * m_matrices[2]) / 2,
    }

    assert_zero(model.action - sp.expand(x_action.xreplace(x_to_m)))
    half = sp.Rational(1, 2)
    assert_zero((x_matrices[0] + half * x_matrices[1] + half * x_matrices[2]).xreplace(x_to_m) - m_matrices[0])
    assert_zero((x_matrices[1] + half * x_matrices[2] + half * x_matrices[0]).xreplace(x_to_m) - m_matrices[1])
    assert_zero((x_matrices[2] + half * x_matrices[0] + half * x_matrices[1]).xreplace(x_to_m) - m_matrices[2])
    # The S3-symmetric companions keep the full Potts symmetry, including the
    # node-1/node-2 exchange that fixes the resolvent node.
    for permutation in ((0, 1, 2), (1, 2, 0), (2, 0, 1), (0, 2, 1), (1, 0, 2), (2, 1, 0)):
        replacements = {m_matrices[index]: m_matrices[permutation[index]] for index in range(3)}
        assert_zero(model.action - model.action.xreplace(replacements))


def test_three_state_potts_free_boundary_model_uses_free_resolvent_map():
    model, _ = build_three_state_potts_free_boundary_model(3)
    x_matrices = matrix_symbols("X", 3)
    m_matrices = matrix_symbols("M", 3)
    t2, t3 = sp.symbols("t2 t3")
    x_action = ((t2 - 1) / 2) * sum(x**2 for x in x_matrices)
    x_action += (t3 / 3) * sum(x**3 for x in x_matrices)
    x_action += -x_matrices[0] * x_matrices[1] - x_matrices[1] * x_matrices[2] - x_matrices[2] * x_matrices[0]
    x_to_m = {
        x_matrices[0]: m_matrices[0] - m_matrices[1] - m_matrices[2],
        x_matrices[1]: m_matrices[1],
        x_matrices[2]: m_matrices[2],
    }

    assert_zero(model.action - sp.expand(x_action.xreplace(x_to_m)))
    assert_zero((x_matrices[0] + x_matrices[1] + x_matrices[2]).xreplace(x_to_m) - m_matrices[0])
    # The X-model's node-1/node-2 exchange survives as a Z2 symmetry of the M
    # action that fixes the resolvent node.
    swap = {m_matrices[1]: m_matrices[2], m_matrices[2]: m_matrices[1]}
    assert_zero(model.action - model.action.xreplace(swap))


@pytest.mark.parametrize(
    ("boundary", "protected"),
    [("free", ["omega"]), ("weighted", ["omega", "omega__1"]), ("mixed", ["omega", "omega__1"])],
)
def test_boundary_final_elimination_uses_protected_post_closure_rows(boundary, protected):
    result = run_benchmark(
        f"three_state_potts_{boundary}_boundary",
        max_level=3,
        resolvent_level=1,
        correlator_level=1,
        run_solver=True,
        final_eliminate=True,
    )
    checkpoint = result["solver_checkpoint"]
    assert result["workflow"] == "numeric_parameter_protected_closure_spectral_curve"
    assert result["parameter_mode"] == "numeric_potential_coefficients_for_spectral_curve"
    assert checkpoint["parameter_substitution"] == {"t2": sp.Integer(2), "t3": sp.Rational(3, 2)}
    assert checkpoint["elimination_strategy"] == "Full"
    assert checkpoint["final_elimination_diagnostics"]["Source"] == "PostClosureEquations"
    assert checkpoint["final_curve_source"] == "post_closure_numeric_parameter_elimination"
    assert checkpoint["stop_before_final_eliminate"] is False
    assert checkpoint["symmetry_applied"] is True
    assert checkpoint["protected_resolvent_closure_variables"] == protected
    if boundary == "free":
        # S3 symmetry fixes both auxiliary resolvents before closure.
        assert result["problem_reduction"]["resolvent_identity_rules"] == {
            "omega__1": "omega*z/3 - 1/3",
            "omega__2": "omega*z/3 - 1/3",
        }
    elif boundary == "weighted":
        assert checkpoint["spectral_polynomial_convention"] is None


def test_three_state_potts_mixed_boundary_solver_uses_post_symmetry_problem():
    result = run_benchmark(
        "three_state_potts_mixed_boundary",
        max_level=3,
        resolvent_level=1,
        correlator_level=1,
        run_solver=True,
    )

    checkpoint = result["solver_checkpoint"]
    summary = checkpoint["minimal_resolvent_sources_for_spectral"]
    prepared = checkpoint["upfront_symmetry_reduction"]

    assert checkpoint["solver_input_resolvent_count"] == prepared["resolvent_count"]
    assert checkpoint["solver_input_correlator_count"] == prepared["correlator_count"]
    assert summary["index_space"] == "post_symmetry_resolvent_equations"
    assert checkpoint["symmetry_applied"] is True


def test_mixed_potts_ordered_word_coefficient_matches_wolfram_reference():
    x_matrices = matrix_symbols("X", 3)
    m_matrices = matrix_symbols("M", 3)
    t2, t3, z = sp.symbols("t2 t3 z")
    x_action = ((t2 - 1) / 2) * sum(x**2 for x in x_matrices)
    x_action += (t3 / 3) * sum(x**3 for x in x_matrices)
    x_action += -x_matrices[0] * x_matrices[1] - x_matrices[1] * x_matrices[2] - x_matrices[2] * x_matrices[0]
    x_to_m = {
        x_matrices[0]: (m_matrices[0] - m_matrices[1] + m_matrices[2]) / 2,
        x_matrices[1]: (m_matrices[0] + m_matrices[1] - m_matrices[2]) / 2,
        x_matrices[2]: (-m_matrices[0] + m_matrices[1] + m_matrices[2]) / 2,
    }
    model = create_loop_model(
        sp.expand(x_action.xreplace(x_to_m)),
        m_matrices,
        3,
        matrix_indices=(0, 1, 2),
        spectral_parameter=z,
    )

    schema_position = model.loop_schema.index((1, 2))
    equation = create_resolvent_loop_equation(model, ((1,), ()), 0)

    assert_zero(model.action_coefficient_vectors[0][schema_position] + 3 * t3 / 8)
    assert_zero(sp.expand(equation).coeff(loop_symbol("omega", (1, 2, 1))) + 3 * t3 / 8)


def test_correlator_basis_expansion_single_letter_matches_weight_sum():
    from itertools import permutations

    from loop_equations.correlator_basis import correlator_expansion_rules

    weights = {
        0: {0: sp.Integer(1), 1: sp.Rational(1, 2), 2: sp.Rational(1, 3)},
        1: {1: sp.Integer(1)},
        2: {2: sp.Integer(1)},
    }
    s3 = [dict(zip((0, 1, 2), image, strict=True)) for image in permutations((0, 1, 2))]
    p0 = loop_symbol("p", (0,))
    p1 = loop_symbol("p", (1,))
    q0 = loop_symbol("q", (0,))

    rules = correlator_expansion_rules([p0, p1], weights, s3)

    # <tr M0> = (1 + 1/2 + 1/3) <tr X0> once all single-letter X-correlators
    # are identified by the S3 symmetry of the reference Potts measure.
    assert_zero(rules[p0] - sp.Rational(11, 6) * q0)
    assert_zero(rules[p1] - q0)


def test_correlator_basis_expansion_reconstructs_two_letter_word():
    from itertools import permutations

    from loop_equations.correlator_basis import (
        correlator_expansion_rules,
        orbit_canonical_correlator_word,
    )

    weights = {
        0: {0: sp.Integer(1), 1: sp.Rational(1, 2), 2: sp.Rational(1, 3)},
        1: {1: sp.Integer(1)},
        2: {2: sp.Integer(1)},
    }
    s3 = [dict(zip((0, 1, 2), image, strict=True)) for image in permutations((0, 1, 2))]
    p01 = loop_symbol("p", (0, 1))

    rules = correlator_expansion_rules([p01], weights, s3)

    # In <tr (X0 + X1/2 + X2/3) X1>, the diagonal pair contributes q__0_0/2.
    # The two distinct-letter pairs lie in the same S3 orbit and give 4*q__0_1/3.
    q_same = loop_symbol("q", orbit_canonical_correlator_word((1, 1), s3))
    q_diff = loop_symbol("q", orbit_canonical_correlator_word((0, 1), s3))
    expected = q_diff + sp.Rational(1, 2) * q_same + sp.Rational(1, 3) * q_diff
    assert_zero(rules[p01] - sp.expand(expected))
