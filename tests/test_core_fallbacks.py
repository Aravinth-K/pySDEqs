"""Exact solves for coefficients outside the FLINT polynomial ring.

Radical couplings and free symbols require a fraction field over an algebraic
extension of QQ. Rows with noncommutative symbols or indexed couplings use
SymPy expressions. The reference values come from the earlier expression-based
solver, with exceptions noted where it failed to eliminate a variable.
"""

import hashlib

import pytest
import sympy as sp

from loop_equations import (
    FinalEliminationOptions,
    SpectralCurveOptions,
    create_loop_model,
    generate_correlator_loop_equations,
    generate_resolvent_loop_equations,
    get_all_correlator_variables,
    get_all_resolvent_variables,
    loop_symbol,
    matrix_symbols,
    solve_spectral_curve,
)
from loop_equations.benchmarks._models import build_three_state_potts_model

# These inputs trigger expected warnings when the solver switches to SymPy.
pytestmark = pytest.mark.filterwarnings(
    "ignore:.*FLINT path declined:RuntimeWarning",
    "ignore:action coefficients are neither:UserWarning",
)

OMEGA = loop_symbol("omega")
X1, X2 = loop_symbol("omega", (1,)), loop_symbol("omega", (2,))
W11, W12 = loop_symbol("omega", (1, 1)), loop_symbol("omega", (1, 2))
P1, P11 = loop_symbol("p", (1,)), loop_symbol("p", (1, 1))
T, Z, A_ = sp.symbols("t z a")
NC = sp.Symbol("A", commutative=False)
INDEXED = sp.IndexedBase("c")[1]


def _solve(resolvent, correlator, unknowns, *, simplify, stop, rules=None, events=None):
    return solve_spectral_curve(
        resolvent,
        correlator,
        unknowns,
        OMEGA,
        options=SpectralCurveOptions(
            simplify_intermediate=simplify,
            parameter_substitution_rules=rules or {},
            progress_callback=None if events is None else lambda event, payload: events.append(event),
            final_elimination=FinalEliminationOptions(stop_before_eliminate=stop, simplify_result=False),
        ),
    )


def _srepr_digest(exprs):
    return hashlib.sha256("\n".join(sp.srepr(e) for e in exprs).encode()).hexdigest()[:16]


def _radical_toy(radical):
    return [radical * W11 + X1 + P1, T * W12 + X2, W11 + W12 + Z, X1 * X2 + OMEGA - Z, X1 - Z * OMEGA + 1]


@pytest.mark.parametrize("simplify", [False, True], ids=["plain", "simplified"])
def test_radical_next_to_a_symbol_solves_exactly(simplify):
    # SymPy infers EX for [sqrt(2), t]. The solver uses QQ<sqrt(2)>(t, ...).
    data = _solve(_radical_toy(sp.sqrt(2)), [P1 - 3], [OMEGA, X1, X2, W11, W12, P1], simplify=simplify, stop=False)
    r2 = sp.sqrt(2)
    assert data.linear.levels == [2]
    assert data.linear.closure_base_equations == [
        OMEGA + X1 * X2 - Z,
        -OMEGA * Z + X1 + 1,
        r2 * X1 / 2 + X2 / T + r2 * P1 / 2 - Z,
    ]
    assert data.spectral_polynomial == (
        r2 * OMEGA**2 * T * Z**2 + OMEGA * (-2 * T * Z**2 + r2 * T * Z - 2) + 2 * T * Z - 2 * r2 * T + 2 * Z
    )


def test_radical_pivot_constraint_eliminates_the_level_exactly():
    # With the pivot 3 + sqrt(47), the expression-based solve failed to cancel
    # a level-2 resolvent with zero coefficient and lost the second closure equation.
    data = _solve(_radical_toy(3 + sp.sqrt(47)), [P1 - 3], [OMEGA, X1, X2, W11, W12, P1], simplify=False, stop=True)
    k = 3 + sp.sqrt(47)
    assert data.linear.closure_base_equations == [
        OMEGA + X1 * X2 - Z,
        -OMEGA * Z + X1 + 1,
        X1 / k + X2 / T + P1 / k - Z,
    ]
    assert data.resolvent_closure.post_equations == [
        -OMEGA * Z + X1 + 1,
        -OMEGA / T + X1**2 / k - X1 * Z + 3 * X1 / k + Z / T,
    ]


def _potts(resolvent_level, correlator_level, rules):
    model, parameters = build_three_state_potts_model(5)
    resolvent = generate_resolvent_loop_equations(model, resolvent_level, deduplicate=True)
    correlator = generate_correlator_loop_equations(model, correlator_level, deduplicate=True)
    present = set().union(*(eq.free_symbols for eq in resolvent + correlator))
    unknowns = [OMEGA] + [
        var
        for var in get_all_resolvent_variables(model, 6) + get_all_correlator_variables(model, 7)
        if var in present and var != OMEGA
    ]
    data = _solve(
        resolvent,
        correlator,
        unknowns,
        simplify=False,
        stop=True,
        rules={parameters[name]: value for name, value in rules.items()},
    )
    return (
        data.linear.levels,
        _srepr_digest(data.linear.closure_base_equations),
        _srepr_digest(data.resolvent_closure.post_equations),
    )


@pytest.mark.parametrize(
    ("rules", "expected"),
    [
        ({"t3": sp.sqrt(2)}, ([4, 3], "00e54c374eee482e", "fd6051efe4b36c9e")),
        ({"t3": 8 / sp.sqrt(105)}, ([4, 3], "ac0393d3f91de5ed", "4fbde20072ce730f")),
    ],
    ids=["t3=sqrt(2)", "t3=8/sqrt(105)"],
)
def test_potts_radical_coupling_with_symbolic_t2_matches_main(rules, expected):
    assert _potts(2, 2, rules) == expected


def _fixture(symbol, where):
    resolvent = [W11 + P11, 2 * W11 + 2 * P11 + X1, 3 * W11 + 3 * P11 + 2 * X1, X1**2 + OMEGA + P1]
    correlator = [P11 - 2 * P1, P1 - A_]
    if where == "resolvent":
        resolvent[0] += symbol
    else:
        correlator[0] -= symbol
    return resolvent, correlator


@pytest.mark.parametrize("simplify", [False, True], ids=["plain", "simplified"])
@pytest.mark.parametrize("symbol", [NC, INDEXED], ids=["noncommutative", "indexed"])
@pytest.mark.parametrize("where", ["resolvent", "correlator"])
def test_non_generator_atoms_take_the_general_path(where, symbol, simplify):
    resolvent, correlator = _fixture(symbol, where)
    events = []
    data = _solve(resolvent, correlator, [OMEGA, X1, W11, P1, P11], simplify=simplify, stop=True, events=events)
    if where == "resolvent":
        expected = [A_ + OMEGA + X1**2, -X1 + 2 * symbol, -2 * X1 + 3 * symbol]
        if not simplify:
            assert "linear_level_general_path" in events
    else:
        expected = [A_ + OMEGA + X1**2, -X1, -2 * X1]
        assert dict(data.correlator_rules)[P11] == 2 * A_ + symbol
    assert data.resolvent_closure.post_equations == expected


@pytest.mark.parametrize("simplify", [False, True], ids=["plain", "simplified"])
@pytest.mark.parametrize("symbol", [NC, INDEXED], ids=["noncommutative", "indexed"])
def test_non_generator_atom_cancelling_in_the_level_gives_main_curve(symbol, simplify):
    resolvent = [W11 * Z - 1 + symbol, W11 * Z + X1 + symbol, X1**2 + OMEGA * X1 - Z + P1]
    data = _solve(resolvent, [P1 - 3], [OMEGA, X1, W11, P1], simplify=simplify, stop=False)
    assert data.spectral_polynomial == OMEGA + Z - 4


@pytest.mark.parametrize("symbol", [NC, INDEXED], ids=["noncommutative", "indexed"])
def test_closure_block_solve_with_non_generator_atoms(symbol):
    # The product W11*W12 defers level 2 to closure, where the atom appears
    # on the right-hand side of the sparse linear system.
    resolvent = [W11 + W12 + symbol, W11 - W12 + OMEGA * Z, W11 * W12 + X1 * OMEGA - Z]
    events = []
    data = _solve(resolvent, [], [OMEGA, X1, W11, W12], simplify=False, stop=True, events=events)
    assert data.resolvent_closure.post_equations == [-(OMEGA**2) * Z**2 + 4 * OMEGA * X1 - 4 * Z + symbol**2]
    assert "resolvent_closure_expr_fallback" in events
    if not symbol.is_commutative:
        assert "correlator_block_rref_expr_fallback" in events


def test_noncommutative_level_coefficient_raises_cleanly():
    # A noncommutative pivot has no commutative coefficient field. The earlier
    # expression-based solve left the level resolvents in the closure equations.
    resolvent = [NC * W11 + X1, W12 + X2, W11 + W12 + Z, X1 * X2 + OMEGA - Z, X1 - Z * OMEGA + 1]
    with pytest.raises(ValueError, match="no exact commutative coefficient field"):
        _solve(resolvent, [], [OMEGA, X1, X2, W11, W12], simplify=True, stop=True)


@pytest.mark.parametrize("simplify", [False, True], ids=["plain", "simplified"])
def test_indexed_couplings_give_the_symbol_coupling_curve(simplify):
    # Compare indexed and symbolic couplings for the same cubic one-matrix action.
    def curve(t2, t3):
        (m,) = matrix_symbols("M", 1)
        model = create_loop_model(
            (t2 / 2) * m**2 + (t3 / 3) * m**3, [m], 5, matrix_indices=(0,), resolvent_index=0, spectral_parameter=Z
        )
        resolvent = generate_resolvent_loop_equations(model, 3, deduplicate=True)
        correlator = generate_correlator_loop_equations(model, 2, deduplicate=True)
        unknowns = get_all_resolvent_variables(model, 5) + get_all_correlator_variables(model, 5)
        return _solve(resolvent, correlator, unknowns, simplify=simplify, stop=False).spectral_polynomial

    g = sp.IndexedBase("g")
    t2, t3 = sp.symbols("t2 t3")
    assert curve(g[2], g[3]).xreplace({g[2]: t2, g[3]: t3}) == curve(t2, t3)
