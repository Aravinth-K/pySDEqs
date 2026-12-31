"""Wolfram loader contracts for live benchmarks and saved calculations."""

import json
from pathlib import Path

import pytest
import sympy as sp

from loop_equations.benchmarks import _export as export


def _live_result():
    omega, aux, q, z = sp.symbols("omega omega__1 q__0 z")
    row = {
        "source_index": 7,
        "variation_index": 3,
        "variation_level": 2,
        "matrix_index": 1,
        "variation": (0, 1),
        "pre_symmetry_source_indices": [7, 9],
        "equivalent_variation_indices": [3, 4],
        "equivalent_matrix_indices": [1, 2],
        "equation": omega * aux - q + z,
    }
    support = {
        "index_space": "post_symmetry_resolvent_equations",
        "source_indices": [7],
        "equation_count": 1,
        "variation_count": 1,
        "max_variation_level": 2,
        "max_resolvent_loop_function_level": 3,
        "max_correlator_loop_function_level": 1,
        "variations": [(0, 1)],
        "resolvent_loop_equations": [row],
    }
    return {
        "model": "Model / one",
        "workflow": "exact",
        "closure_mode": "exact",
        "max_level": 6,
        "resolvent_level": 4,
        "correlator_level": 3,
        "parameter_mode": "symbolic",
        "symbolic_parameters": ["t2"],
        "potential_parameter_substitution": {"t3": sp.Rational(3, 2)},
        "solver_checkpoint": {
            "minimal_resolvent_sources_for_spectral": support,
            "reduced_resolvent_sources": {**support, "index_space": "reduced_resolvent"},
            "reduced_correlator_sources": {
                "source_indices": [2],
                "variations": [(1,)],
                "correlator_loop_equations": [{**row, "source_index": 2, "equation": q - sp.Rational(1, 3)}],
            },
            "post_symmetry_resolvent_count": 12,
            "post_symmetry_correlator_count": 5,
            "final_elimination_input": {"SelectedEquations": [aux + q, "ignored"], "SelectedEquationCount": 2},
            "final_elimination_diagnostics": {
                "Source": "PostClosureEquations",
                "EliminateVariables": [aux, "literal"],
                "DerivedCorrelatorRules": {q: 2 * q + 1},
                "LinearPreElimination": {"Status": "done", "Rules": {aux: omega + 1}, "Denominators": [z]},
                "Nested": {"Z": True, "A": {3, 1}},
            },
            "spectral_polynomial": omega**2 + q * z - 1,
            "spectral_polynomial_degree_omega": 2,
            "spectral_polynomial_degree_z": 1,
            "spectral_polynomial_convention": "M0 = X0 + X1",
            "correlator_rules": [(q, q / 2), "ignored", (q, 3, 4)],
            "protected_resolvent_closure_variables": ["omega", "omega__1"],
            "linear_level_summary": [{"level": 3, "count": 2}],
        },
    }


def _computed_data():
    omega, q, z = sp.symbols("omega q__0 z")
    return {
        "name": "saved / data",
        "spectral_polynomial": "omega**2 + z + q__0",
        "metadata": {"Origin": "saved", "deg_z": 1, "deg_omega": 2, "weight_convention": "X0 + a X1"},
        "equation_sets": {"Z extra": [q - z], "MinimalResolventLoopEquations": ["omega + q__0", omega * z]},
        "correlator_rules": {q: q + 1},
        "final_derived_correlator_rules": [(q, sp.Rational(2, 3))],
        "support": {"MinimalResolvent": [{"source_index": 2, "equation": omega + q}], "ReducedCorrelator": [1, 3]},
        "diagnostics": {"Z": {"source_indices": [2, 5]}, "A": True},
    }


def _category_contents(files, name):
    # Get returns the final expression in each file to LoadLoopEquationData.wl.
    associations = {
        "metadata": "loopEquationMetadata",
        "equations": "loopEquationEquations",
        "correlators": "loopEquationCorrelators",
        "spectral_curves": "loopEquationSpectralCurve",
        "support": "loopEquationSupport",
        "diagnostics": "loopEquationDiagnostics",
    }
    assert set(files) == {Path(category, f"{name}.wl") for category in associations}
    result = {}
    for category, variable in associations.items():
        text = files[Path(category, f"{name}.wl")]
        assert f'loopEquationExportName = "{name}";' in text
        assert f"{variable} = <|" in text
        assert text.rstrip().endswith(variable)
        result[category] = text
    return result


def test_live_export_preserves_equations_rules_and_provenance():
    files = export.wolfram_data_export_strings(_live_result(), name=" live / export ")
    data = _category_contents(files, "live___export")
    assert '"Model" -> "Model / one"' in data["metadata"]
    assert '"t3" -> 3/2' in data["metadata"]
    assert '"omega__1" -> "omega$1"' in data["metadata"]
    assert '"q__0" -> "q$0"' in data["metadata"]
    assert "omega*omega$1 - q$0 + z == 0" in data["equations"]
    assert "q$0 - 1/3 == 0" in data["equations"]
    assert "omega$1 + q$0 == 0" in data["equations"]
    assert "correlatorRules = {q$0 -> (1/2)*q$0};" in data["correlators"]
    assert "finalDerivedCorrelatorRules = {q$0 -> 2*q$0 + 1};" in data["correlators"]
    assert "spectralPolynomial = omega^2 + q$0*z - 1;" in data["spectral_curves"]
    assert '"pre_symmetry_source_indices" -> {7, 9}' in data["support"]
    assert '"equivalent_matrix_indices" -> {1, 2}' in data["support"]
    assert '"Source" -> "PostClosureEquations"' in data["diagnostics"]
    assert '"DenominatorCount" -> 1' in data["diagnostics"]


def test_computed_export_preserves_supplied_equation_sets_and_convention():
    files = export.wolfram_computed_data_export_strings(**_computed_data())
    data = _category_contents(files, "saved___data")
    assert '"Origin" -> "saved"' in data["metadata"]
    assert '"q__0" -> "q$0"' in data["metadata"]
    assert '"Z extra" -> Z_extra' in data["equations"]
    assert "q$0 - z == 0" in data["equations"]
    assert data["equations"].index("omega + q$0 == 0") < data["equations"].index("omega*z == 0")
    assert "finalDerivedCorrelatorRules = {q$0 -> 2/3};" in data["correlators"]
    assert "spectralPolynomial = omega^2 + q$0 + z;" in data["spectral_curves"]
    assert '"Convention" -> "X0 + a X1"' in data["spectral_curves"]
    assert "reducedCorrelatorSupport = {1, 3};" in data["support"]
    assert '"source_indices" -> {2, 5}' in data["diagnostics"]


@pytest.mark.parametrize("computed", [False, True])
def test_empty_export_marks_missing_curve_and_uses_default_filename(computed):
    files = (
        export.wolfram_computed_data_export_strings(name=" ")
        if computed
        else export.wolfram_data_export_strings({})
    )
    data = _category_contents(files, "loop_equations_export")
    assert 'spectralPolynomial = Missing["NotComputed"];' in data["spectral_curves"]
    assert 'spectralCurveEquation = Missing["NotComputed"];' in data["spectral_curves"]
    assert "correlatorRules = {};" in data["correlators"]


def test_single_file_export_preserves_support_provenance():
    result = _live_result()
    text = export.wolfram_export_string(result)
    assert '"IndexSpace" -> "post_symmetry_resolvent_equations"' in text
    assert '"pre_symmetry_source_indices" -> {7, 9}' in text
    assert "omega*omega$1 - q$0 + z == 0" in text
    assert "spectralPolynomial = omega^2 + q$0*z - 1;" in text
    support = export.support_presentation_payload(result)
    assert support["source_indices"] == [7]
    assert support["rows"][0]["pre_symmetry_source_indices"] == [7, 9]
    assert support["rows"][0]["equivalent_matrix_indices"] == [1, 2]


def test_saved_curve_preserves_source_path_and_writes_the_same_files(tmp_path):
    source = tmp_path / "curve.json"
    source.write_text(json.dumps({"polynomial": "omega**2 + q__0 + z", "degrees": {"omega": 2, "z": 1}}))
    files = export.wolfram_curve_json_export_strings(source, name="saved", model="model")
    direct = export.wolfram_computed_data_export_strings(
        name="saved",
        spectral_polynomial="omega**2 + q__0 + z",
        metadata={"degrees": {"omega": 2, "z": 1}, "SourcePath": str(source), "Model": "model"},
    )
    assert files == direct
    root = tmp_path / "wolfram"
    written = export.write_wolfram_curve_json_export(source, root, name="saved", model="model")
    assert list(written) == [str(path) for path in files]
    for relative_path, text in files.items():
        assert written[str(relative_path)] == root / relative_path
        assert (root / relative_path).read_text() == text
    assert json.dumps(str(source)) in files[Path("metadata/saved.wl")]


def test_unparsed_large_curve_keeps_the_text_fallback(monkeypatch):
    polynomial = "omega**2 + q__0 + q__0_1"
    original_sympify = sp.sympify
    attempts = []

    def depth_limited_sympify(value, *args, **kwargs):
        if isinstance(value, str) and value == polynomial:
            attempts.append(value)
            if len(attempts) > 1:
                pytest.fail("the renderer tried to parse an already-coerced curve again")
            raise RecursionError("simulate the saved large-curve parser limit")
        return original_sympify(value, *args, **kwargs)

    monkeypatch.setattr(sp, "sympify", depth_limited_sympify)
    files = export.wolfram_computed_data_export_strings(name="large", spectral_polynomial=polynomial)
    assert len(attempts) == 1
    assert "spectralPolynomial = omega^2 + q$0 + q$0$1;" in files[Path("spectral_curves/large.wl")]
    assert '"q__0_1" -> "q$0$1"' in files[Path("metadata/large.wl")]


def test_curve_json_reads_the_archived_benchmark_report():
    path = Path(__file__).parent / "golden" / "potts_fixed_numeric.json"
    report = json.loads(path.read_text())
    checkpoint = report["solver_checkpoint"]
    files = export.wolfram_curve_json_export_strings(path, name="archive")
    expected = export.wolfram_computed_data_export_strings(
        name="archive",
        spectral_polynomial=checkpoint["spectral_polynomial"],
        metadata={"degrees": {"omega": 5}},
    )
    curve_file = Path("spectral_curves/archive.wl")
    assert files[curve_file] == expected[curve_file]
    metadata = files[Path("metadata/archive.wl")]
    assert '"Model" -> "three_state_potts"' in metadata
    assert '"parameter_substitution"' in metadata
    assert "solver_checkpoint" not in metadata


def test_curve_json_rejects_a_report_without_a_curve(tmp_path):
    path = tmp_path / "unfinished.json"
    path.write_text(json.dumps({"solver_checkpoint": {"spectral_polynomial": None}}))
    with pytest.raises(ValueError, match="no spectral polynomial"):
        export.wolfram_curve_json_export_strings(path)
