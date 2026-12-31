"""Compare Laurent and fraction-field elimination and check correlator reduction."""

from functools import cache

import pytest
import sympy as sp

import loop_equations.solver.correlators.solve as correlator_solve
import loop_equations.solver.linalg.laurent as laurent
from loop_equations import (
    generate_correlator_loop_equations,
    generate_resolvent_loop_equations,
    get_all_correlator_variables,
    get_all_resolvent_variables,
)
from loop_equations.benchmarks._models import build_three_state_potts_model
from loop_equations.solver.common import (
    TrackedEquation,
    _dedup_equations,
    _numeric_probe_value,
    normalize_equation_list_with_indices,
)
from loop_equations.solver.levelwise import _run_levelwise_linear_elimination
from loop_equations.solver.linalg import constraints as general
from loop_equations.solver.linalg.independence import IndependentRowData
from loop_equations.variables import compose_rules

T2, T3 = sp.symbols("t2 t3")


def test_linearity_requires_the_whole_coefficient_to_be_target_free():
    x, a = sp.symbols("x a")
    assert general.equations_linear_in_variables([x / (1 + a)], [x])
    assert not general.equations_linear_in_variables([x / (1 + x)], [x])
    assert not general.equations_linear_in_variables([x * a**x], [x])


def _entries_from_raw(equations):
    """Normalize ``equations``, drop the zeros, and tag each with its 1-based input position."""
    normalized = normalize_equation_list_with_indices(equations)
    return [
        TrackedEquation(eq, (source,))
        for eq, source in zip(normalized["Equations"], normalized["OriginalIndices"], strict=True)
    ]


@cache
def _potts_levelwise_input(numeric_couplings):
    model, _ = build_three_state_potts_model(4)
    equations = generate_resolvent_loop_equations(model, 2, deduplicate=True)
    if numeric_couplings:
        equations = [sp.expand(eq.xreplace({T2: 2, T3: sp.Rational(3, 2)})) for eq in equations]
    return tuple(_entries_from_raw(equations)), tuple(get_all_resolvent_variables(model, 4))


def _levelwise(entries, resolvent_vars, events=None):
    return _run_levelwise_linear_elimination(
        list(entries),
        "omega",
        list(resolvent_vars),
        False,
        3,
        progress_callback=None if events is None else (lambda event, data: events.append(event)),
    )


def _digest(result):
    entries = [(sp.srepr(e.equation), e.sources, e.carry_constraint) for e in result.entries]
    counts = {
        level: {key: value for key, value in data.items() if not key.endswith("Seconds")}
        for level, data in result.data_by_level.items()
    }
    return entries, result.levels, result.closure_start_level, counts


@pytest.mark.parametrize("numeric_couplings", [False, True], ids=["symbolic-couplings", "numeric-couplings"])
def test_laurent_levels_match_general_path(monkeypatch, numeric_couplings):
    entries, resolvent_vars = _potts_levelwise_input(numeric_couplings)
    events = []
    fast = _levelwise(entries, resolvent_vars, events)
    # Falling back at any level would hide a performance regression.
    assert "linear_level_general_path" not in events
    assert fast.levels == [4, 3]
    assert all(isinstance(entry, TrackedEquation) for entry in fast.entries)

    monkeypatch.setattr(laurent.LaurentLevelElimination, "working_set", lambda self, *args: None)
    general_events = []
    assert _digest(fast) == _digest(_levelwise(entries, resolvent_vars, general_events))
    assert "linear_level_general_path" in general_events

    if not numeric_couplings:
        # Symbolic t3 makes the carried constraints genuine Laurent polynomials.
        denominators = [
            sp.fraction(sp.together(entry.equation))[1]
            for entry in fast.entries
            if entry.carry_constraint
        ]
        assert any(d.has(T3) for d in denominators)
        assert all(sp.Poly(d, T3).is_monomial for d in denominators if d.has(T3))


def test_laurent_monomial_pivots_match_general_path(monkeypatch):
    t2, t3, z = sp.symbols("t2 t3 z")
    x1, x2 = sp.symbols("omega__1 omega__2")
    w1, w2, w3 = sp.symbols("omega__1_1 omega__1_2 omega__2_1")
    # Pivots t3 and 3*t2*z (units of the Laurent ring), denominators on the input,
    # a dependent row that cancels to zero and one combining both basis rows.
    equations = [
        sp.expand(t3 * w1 + x1 / t3 + 1),
        sp.expand(3 * t2 * z * w2 + w1 + x2),
        sp.expand(2 * w1 + 2 * x1 / t3**2 + 2 / t3),
        sp.expand(t3 * w1 + 6 * t2 * z * w2 + x1 * x2 / t2),
        sp.expand(w3 / t3 + x1),
        sp.expand(w3 - x2 + z),
    ]
    entries = _entries_from_raw(equations)
    variables = [x1, x2, w1, w2, w3]
    events = []
    fast = _run_levelwise_linear_elimination(
        entries, "omega", variables, False, 2, progress_callback=lambda event, data: events.append(event)
    )
    assert "linear_level_general_path" not in events
    assert fast.levels == [2]
    monkeypatch.setattr(laurent.LaurentLevelElimination, "working_set", lambda self, *args: None)
    general_events = []
    general = _run_levelwise_linear_elimination(
        entries, "omega", variables, False, 2, progress_callback=lambda event, data: general_events.append(event)
    )
    assert _digest(fast) == _digest(general)
    assert "linear_level_general_path" in general_events


def test_laurent_level_falls_back_when_a_coefficient_is_not_laurent():
    a, x1, x2 = sp.symbols("a omega__1 omega__2")
    w1, w2 = sp.Symbol("omega__1_1"), sp.Symbol("omega__1_2")
    # Level-2 coefficient (1 + a) makes a dependency coefficient 1/(1 + a).
    equations = [
        sp.expand((1 + a) * w1 + x1),
        sp.expand(w1 + w2 + x2),
        sp.expand(w1 + x1 + x2),
        sp.expand(w2 + x1 * x2),
    ]
    events = []
    result = _run_levelwise_linear_elimination(
        _entries_from_raw(equations),
        "omega",
        [x1, x2, w1, w2],
        False,
        2,
        progress_callback=lambda event, data: events.append(event),
    )
    assert "linear_level_general_path" in events
    assert result.levels == [2]
    constraint = next(entry.equation for entry in result.entries if entry.carry_constraint)
    assert sp.simplify(constraint - (x1 / (1 + a) - x1 - x2)) == 0


def test_unlucky_modular_rank_is_recomputed_exactly(monkeypatch):
    x1, x2, x3 = sp.symbols("omega__1_1 omega__1_2 omega__2_1")
    working = [TrackedEquation(eq, (index,)) for index, eq in enumerate([x1 + 1, x2 + 2, x3 + 3], start=1)]
    # A probe that wrongly calls the third row dependent.
    monkeypatch.setattr(
        general,
        "_independent_row_data",
        lambda rows, columns, **kwargs: IndependentRowData([1, 2], [0, 1]),
    )
    events = []
    data = general._linear_constraint_data(
        working, [x1, x2, x3], False, progress_callback=lambda event, payload: events.append(event)
    )
    assert "linear_dependency_exact_recompute" in events
    assert data.independent_count == 3
    assert data.constraint_entries == []


@pytest.mark.parametrize("use_laurent", [True, False], ids=["laurent", "general"])
def test_zero_sampled_rank_is_recomputed_exactly(monkeypatch, use_laurent):
    a, x = sp.symbols("a omega__1_1")
    # All primes use the same rational sample. It annihilates this coefficient,
    # but the equation still solves for x over QQ(a); it must not become -1 = 0.
    equation = sp.expand((a - _numeric_probe_value(1, 17)) * x + 1)
    if not use_laurent:
        monkeypatch.setattr(laurent.LaurentLevelElimination, "working_set", lambda self, *args: None)
    events = []
    result = _run_levelwise_linear_elimination(
        _entries_from_raw([equation]),
        "omega",
        [x],
        False,
        2,
        progress_callback=lambda event, data: events.append(event),
    )
    assert "linear_dependency_exact_recompute" in events
    assert result.data_by_level[2]["IndependentCount"] == 1
    assert result.equations == []


@pytest.mark.parametrize("use_laurent", [True, False], ids=["laurent", "general"])
def test_truly_zero_coefficient_rows_keep_their_constraints(use_laurent):
    x, y = sp.symbols("omega__1_1 y")
    entries = [TrackedEquation(y + 1, (1,))]
    if use_laurent:
        engine = laurent.LaurentLevelElimination([entry.equation for entry in entries])
        result = engine.eliminate(engine.working_set(entries, []), [x])
        constraints = engine.tracked(result.constraint_entries)
    else:
        result = general._linear_constraint_data(entries, [x], False)
        constraints = result.constraint_entries
    assert result.independent_count == 0
    assert constraints == [TrackedEquation(-y - 1, (1,))]


def test_rationally_zero_coefficient_row_keeps_its_constraint():
    a, x, y = sp.symbols("a omega__1_1 y")
    coefficient = sp.expand((a**2 - 1) / (a - 1) - a - 1)
    assert coefficient != 0 and sp.cancel(coefficient) == 0
    equation = sp.expand(coefficient * x + y)
    result = general._linear_constraint_data([TrackedEquation(equation, (1,))], [x], False)
    assert result.independent_count == 0
    assert result.constraint_entries == [TrackedEquation(-y, (1,))]


def test_correlator_solve_simplify_memo_is_exact(monkeypatch):
    # Compare cached and uncached simplification for symbolic Potts couplings.
    model, _ = build_three_state_potts_model(4)
    equations = generate_correlator_loop_equations(model, 2, deduplicate=True)
    variables = get_all_correlator_variables(model, 4)

    def digest(result):
        rules = [(sp.srepr(lhs), sp.srepr(rhs)) for lhs, rhs in result.rules]
        return rules, [sp.srepr(eq) for eq in result.reduced_equations], result.iterations

    memoized = digest(correlator_solve.solve_correlator_constraints_levelwise_linear(equations, variables))
    monkeypatch.setattr(correlator_solve, "_memoized_simplify", lambda: sp.simplify)
    plain = digest(correlator_solve.solve_correlator_constraints_levelwise_linear(equations, variables))
    assert memoized == plain
    assert len(memoized[0]) == 24


@pytest.mark.parametrize("simplify_equations", [False, True], ids=["plain", "simplified"])
def test_correlator_reduced_equations_equal_the_composed_rule_reduction(simplify_equations):
    # Compare incremental block reduction with applying the composed rules
    # to the original equations in one pass.
    model, _ = build_three_state_potts_model(4)
    resolvent = generate_resolvent_loop_equations(model, 2, deduplicate=True)[:12]
    equations = generate_correlator_loop_equations(model, 2, deduplicate=True) + resolvent
    result = correlator_solve.solve_correlator_constraints_levelwise_linear(
        equations,
        get_all_correlator_variables(model, 4),
        excluded_variables=get_all_resolvent_variables(model, 4),
        simplify_equations=simplify_equations,
    )
    rule_map = compose_rules(dict(result.rules))
    expected = []
    for equation in normalize_equation_list_with_indices(equations)["Equations"]:
        if equation.free_symbols & set(rule_map):
            equation = sp.expand(equation.xreplace(rule_map))
            if simplify_equations:
                equation = sp.simplify(equation)
        expected.append(equation)
    expected = _dedup_equations(expected)
    assert len(expected) == 12
    assert [sp.srepr(eq) for eq in result.reduced_equations] == [sp.srepr(eq) for eq in expected]
