"""Word-length bounds for exact generation and the benchmark runner."""

import pickle
from dataclasses import replace

import pytest

import loop_equations.model as model_module
from loop_equations import (
    generate_correlator_loop_equations,
    generate_resolvent_loop_equations,
    max_schema_length,
    required_exact_max_level,
)
from loop_equations.benchmarks._models import (
    build_three_state_potts_model,
    build_three_state_potts_quartic_node_model,
)
from loop_equations.benchmarks._registry import THREE_STATE_POTTS, THREE_STATE_POTTS_QUARTIC_NODE
from loop_equations.benchmarks._standard import run_loop_equation_benchmark
from loop_equations.generation import LoopEquationTruncationError
from loop_equations.words import unique_correlator_words, unique_resolvent_words, variations_for_level


def test_generation_only_enumerates_requested_variations(monkeypatch):
    visited = []

    def record_variations(level, matrix_indices, resolvent_index):
        visited.append(level)
        return variations_for_level(level, matrix_indices, resolvent_index)

    def unexpected_word_inventory(*args, **kwargs):
        pytest.fail("generation enumerated a full inventory of solver unknowns")

    monkeypatch.setattr(model_module, "variations_for_level", record_variations)
    monkeypatch.setattr(model_module, "unique_correlator_words", unexpected_word_inventory)
    monkeypatch.setattr(model_module, "unique_resolvent_words", unexpected_word_inventory)
    model, _ = build_three_state_potts_model(8)
    assert list(model.variations_by_level) == list(range(1, 9))
    assert 8 in model.variations_by_level
    assert model.variations_by_level.get(9) is None
    for generate in (generate_resolvent_loop_equations, generate_correlator_loop_equations):
        raw = generate(model, 2)
        assert generate(model, 2, deduplicate=True) == list(dict.fromkeys(raw))
        with pytest.raises(ValueError, match="nonnegative"):
            generate(model, -1)
    assert visited == [1, 2]


def test_model_word_inventories_keep_level_order_and_survive_pickling():
    model, _ = build_three_state_potts_model(4)
    # Round-trip a partially materialized model, as can happen after generation.
    assert model.variations_by_level[2]
    loaded = pickle.loads(pickle.dumps(model))
    for level in range(1, 5):
        assert loaded.resolvent_words_by_level[level] == tuple(unique_resolvent_words(level, (0, 1, 2), 0))
        assert loaded.correlator_words_by_level[level] == tuple(unique_correlator_words(level, (0, 1, 2)))
        assert loaded.variations_by_level[level] == tuple(variations_for_level(level, (0, 1, 2), 0))


def test_max_schema_length_is_d_max_minus_one():
    assert max_schema_length(build_three_state_potts_model(5)[0]) == 2
    assert max_schema_length(build_three_state_potts_quartic_node_model(8)[0]) == 3


def test_required_exact_max_level_matches_known_horizons():
    cubic = build_three_state_potts_model(5)[0]
    quartic = build_three_state_potts_quartic_node_model(8)[0]
    # Differentiating the potential adds two letters for a cubic and three for a quartic.
    assert required_exact_max_level(cubic, 3, 2) == 5
    assert required_exact_max_level(quartic, 4, 3) == 7
    assert required_exact_max_level(quartic, 5, 4) == 8
    assert required_exact_max_level(quartic, 6, 5) == 9


def test_exact_generation_at_required_horizon_does_not_truncate():
    level = 3
    required = required_exact_max_level(build_three_state_potts_quartic_node_model(1)[0], level)
    assert required == level + 3

    model_ok, _ = build_three_state_potts_quartic_node_model(required)
    generate_resolvent_loop_equations(model_ok, level)

    model_short, _ = build_three_state_potts_quartic_node_model(required - 1)
    with pytest.raises(LoopEquationTruncationError):
        generate_resolvent_loop_equations(model_short, level)


def test_runner_auto_raises_horizon_in_exact_mode():
    # Rebuild the model at the global horizon to retain the full set of variations.
    spec = replace(
        THREE_STATE_POTTS_QUARTIC_NODE,
        default_resolvent_level=3,
        default_correlator_level=2,
    )
    result = run_loop_equation_benchmark(spec, max_level=4)  # generation only
    assert result["closure_mode"] == "exact"
    assert result["max_level"] == 6  # global: max(3, 2) + (4 - 1)


def test_runner_defaults_to_the_exact_horizon_and_keeps_a_larger_max_level():
    result = run_loop_equation_benchmark(THREE_STATE_POTTS)
    assert result["closure_mode"] == "exact"
    assert result["max_level"] == 5  # max(3, 2) + (3 - 1)
    assert run_loop_equation_benchmark(THREE_STATE_POTTS, max_level=7)["max_level"] == 7


__all__: list[str] = []
