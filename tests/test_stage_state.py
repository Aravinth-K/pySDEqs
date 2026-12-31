"""Stage records preserve checkpoint resume, provenance, and public result boundaries."""

import pickle

import pytest
import sympy as sp

import loop_equations.solver.levelwise as levelwise
import loop_equations.solver.pipeline.stages as stages
from loop_equations.options import SpectralCurveOptions
from loop_equations.solver.common import TrackedEquation, _PipelineCheckpoint
from loop_equations.solver.pipeline.orchestrator import solve_spectral_curve
from loop_equations.solver.stage_state import ClosureStageState, LinearStageState


def _input():
    omega, z = sp.symbols("omega z")
    level2, level3 = sp.symbols("omega__1_1 omega__1_1_1")
    equations = [level3 - level2, 2 * level3 - 2 * omega, level2**2 + omega - z]
    entries = [TrackedEquation(equation, (index,)) for index, equation in enumerate(equations, start=1)]
    return entries, [omega, level2, level3]


def _linear(checkpoint=None, callback=None):
    entries, variables = _input()
    return levelwise._run_levelwise_linear_elimination(
        entries,
        "omega",
        variables,
        False,
        1,
        checkpoint_signature={"CorrelatorRuleFingerprint": "test-fingerprint"},
        checkpoint=checkpoint,
        progress_callback=callback,
    )


def _linear_digest(state):
    return (
        state.levels,
        state.closure_start_level,
        [(sp.srepr(entry.equation), entry.sources, entry.carry_constraint) for entry in state.entries],
        {
            level: {key: value for key, value in data.items() if not key.endswith("Seconds")}
            for level, data in state.data_by_level.items()
        },
        state.correlator_rule_fingerprint,
    )


def test_completed_linear_checkpoint_keeps_legacy_payload_and_resumes(tmp_path, monkeypatch):
    path = tmp_path / "linear.pkl"
    first = _linear(_PipelineCheckpoint(path))
    assert isinstance(first, LinearStageState)
    assert first.levels == [3]
    assert first.closure_start_level == 2
    with path.open("rb") as handle:
        disk = pickle.load(handle)
    payload = disk["stages"]["levelwise_linear_elimination"]
    assert disk["version"] == 2
    assert set(payload) == {"Config", "Done", "CompletedLevels", "Result"}
    assert payload["Result"] == {
        "LinearLevels": first.levels,
        "LinearStageDataByLevel": first.data_by_level,
        "ClosureStartLevel": first.closure_start_level,
        "ClosureBaseEntries": first.entries,
        "ClosureBaseEquations": first.equations,
    }

    def no_recompute(*args, **kwargs):
        pytest.fail("a completed legacy-format checkpoint recomputed the linear stage")

    monkeypatch.setattr(levelwise, "LaurentLevelElimination", no_recompute)
    events = []
    resumed = _linear(_PipelineCheckpoint(path), lambda event, data: events.append(event))
    assert "linear_elimination_checkpoint_hit" in events
    assert resumed == first


def test_partial_linear_checkpoint_resumes_after_the_saved_level(tmp_path):
    class Interrupted(Exception):
        pass

    def stop_after_first_level(event, data):
        if event == "linear_level_done":
            raise Interrupted

    path = tmp_path / "partial.pkl"
    with pytest.raises(Interrupted):
        _linear(_PipelineCheckpoint(path), stop_after_first_level)
    checkpoint = _PipelineCheckpoint(path)
    saved = checkpoint.load("levelwise_linear_elimination")
    assert set(saved) == {
        "Config", "Done", "CompletedLevels", "LinearLevels", "LinearStageDataByLevel", "ConstraintsFromHigher"
    }
    assert saved["Done"] is False
    assert saved["CompletedLevels"] == [3]
    assert all(isinstance(entry, TrackedEquation) for entry in saved["ConstraintsFromHigher"])
    events = []
    resumed = _linear(checkpoint, lambda event, data: events.append((event, data)))
    assert any(event == "linear_level_checkpoint_skip" and data["level"] == 3 for event, data in events)
    assert not any(event == "linear_level_start" and data["level"] == 3 for event, data in events)
    assert _linear_digest(resumed) == _linear_digest(_linear())


def _closure(linear, checkpoint, callback=None):
    _, variables = _input()
    return stages._run_protected_closure_stage(
        linear,
        variables,
        "omega",
        variables[0],
        None,
        {},
        simplify_intermediate=False,
        checkpoint=checkpoint,
        progress_callback=callback,
    )


def test_closure_checkpoint_keeps_legacy_payload_and_resumes(tmp_path, monkeypatch):
    linear = _linear()
    path = tmp_path / "closure.pkl"
    first = _closure(linear, _PipelineCheckpoint(path))
    assert isinstance(first, ClosureStageState)
    omega, level2, _ = _input()[1]
    assert first.solved_variables == [level2]
    assert first.protected_variables == [omega]
    assert first.entries[0].sources == (1, 2, 3)
    checkpoint = _PipelineCheckpoint(path)
    payload = checkpoint.load("post_closure_stage")
    assert set(payload) == {"Config", "ResolventLinearClosureData", "PostEntries"}
    assert payload["ResolventLinearClosureData"] == {
        "SolvedVariables": first.solved_variables,
        "ProtectedVariables": first.protected_variables,
        "Representation": first.representation,
    }
    assert payload["PostEntries"] == first.entries

    def no_recompute(*args, **kwargs):
        pytest.fail("a completed legacy-format checkpoint recomputed closure")

    monkeypatch.setattr(stages, "_protected_resolvent_closure", no_recompute)
    events = []
    resumed = _closure(linear, checkpoint, lambda event, data: events.append(event))
    assert "post_closure_checkpoint_hit" in events
    assert resumed == first


def test_entries_are_authoritative_and_equation_lists_are_derived():
    linear = _linear()
    payload = linear.to_checkpoint_result()
    payload["ClosureBaseEquations"] = [sp.Symbol("stale_duplicate")]
    restored = LinearStageState.from_checkpoint_result(payload)
    assert restored.equations == [entry.equation for entry in restored.entries]
    equations = restored.equations
    equations.clear()
    assert restored.equations == linear.equations
    closure = _closure(linear, _PipelineCheckpoint(None))
    assert closure.equations == [entry.equation for entry in closure.entries]


def test_public_pipeline_result_keeps_curve_metadata_and_provenance(tmp_path):
    entries, variables = _input()
    omega, z = sp.symbols("omega z")
    path = tmp_path / "pipeline.pkl"
    result = solve_spectral_curve(
        [entry.equation for entry in entries],
        [],
        variables,
        omega,
        options=SpectralCurveOptions(simplify_intermediate=False, checkpoint_path=path),
    )
    assert result.spectral_polynomial == omega**2 + omega - z
    assert result.linear.levels == [3]
    assert result.linear.closure_start_level == 2
    assert isinstance(result.linear.closure_base_equations, list)
    assert result.resolvent_closure.resolvent_linear_closure == {
        "SolvedVariables": [variables[1]],
        "ProtectedVariables": [omega],
        "Representation": "FLINT",
    }
    assert result.resolvent_closure.input_equations == result.resolvent_closure.post_equations
    assert result.equations_for_spectral == result.resolvent_closure.post_equations
    assert result.final_elimination.selected_backprojected_original_indices == [1, 2, 3]
    events = []
    resumed = solve_spectral_curve(
        [entry.equation for entry in entries],
        [],
        variables,
        omega,
        options=SpectralCurveOptions(
            simplify_intermediate=False,
            checkpoint_path=path,
            progress_callback=lambda event, data: events.append(event),
        ),
    )
    assert "linear_elimination_checkpoint_hit" in events
    assert "post_closure_checkpoint_hit" in events
    assert resumed == result


def test_reusing_checkpoint_for_different_input_recomputes_curve_and_support(tmp_path):
    omega, z = sp.symbols("omega z")
    options = SpectralCurveOptions(simplify_intermediate=False, checkpoint_path=tmp_path / "pipeline.pkl")
    original = solve_spectral_curve([omega - z, 0], [], [omega], omega, options=options)
    changed = solve_spectral_curve([0, omega - 2 * z], [], [omega], omega, options=options)
    assert original.spectral_polynomial == omega - z
    assert changed.spectral_polynomial == omega - 2 * z
    assert changed.final_elimination.selected_backprojected_original_indices == [2]


def test_failed_checkpoint_write_keeps_last_complete_snapshot(tmp_path):
    path = tmp_path / "pipeline.pkl"
    checkpoint = _PipelineCheckpoint(path)
    checkpoint.save("linear", 42)
    checkpoint.save("closure", lambda: None)  # A local function cannot be pickled.
    assert checkpoint.load("closure") is None
    assert _PipelineCheckpoint(path).load("linear") == 42
    assert list(tmp_path.iterdir()) == [path]
