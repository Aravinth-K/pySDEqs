import pytest
import sympy as sp
from conftest import assert_same_curve, assert_zero, make_potts_model

from loop_equations import (
    find_loop_equation_dependencies,
    generate_correlator_loop_equations,
    generate_resolvent_loop_equations,
    get_all_correlator_variables,
    get_all_resolvent_variables,
    loop_symbol,
    normalize_polynomial_leading_coefficient,
    omega_polynomial_to_g_curve,
    prepare_loop_problem,
    reduce_loop_equations_by_symmetry,
    select_independent_loop_equations,
    solve_correlator_constraints_levelwise_linear,
    solve_spectral_curve,
)
from loop_equations.benchmarks import build_three_state_potts_model
from loop_equations.solver import (
    find_spectral_curve_polynomial_data,
)
from loop_equations.solver.closure import (
    _protected_resolvent_closure,
)
from loop_equations.solver.common import TrackedEquation, _numeric_probe_value
from loop_equations.solver.linalg import _dependency_coefficients
from loop_equations.solver.spectral import (
    _select_spectral_polynomial_candidate_from_eliminated,
    select_factor_by_numeric_anchor,
)


def test_independence_and_dependencies_reconstruct_rows():
    x, y = sp.symbols("x y")
    equations = [x + y, 2 * x + 2 * y, x - y]

    data = select_independent_loop_equations(equations, [x, y])
    deps = find_loop_equation_dependencies(equations, [x, y])

    assert len(data.independent_equations) == 2
    assert sorted(deps) == data.dependent_original_indices
    dep_index = next(iter(deps))
    reconstructed = sum(coeff * equations[index - 1] for index, coeff in deps[dep_index].items())
    assert_zero(equations[dep_index - 1] - reconstructed)


@pytest.mark.parametrize("track_dependencies", [False, True])
def test_independence_survives_parameter_rank_drop(track_dependencies):
    a, x, y = sp.symbols("a x y")
    # The second direction disappears at the rational probe point for every
    # prime. Over QQ(a) both rows are necessary and the third depends on both.
    second = x + (a - _numeric_probe_value(1, 17)) * y
    rows = [sp.S.Zero, x, second, x + second]
    result = select_independent_loop_equations(rows, [x, y], track_dependencies=track_dependencies)
    assert result.independent_original_indices == [2, 3]
    assert result.dependent_original_indices == [4]
    assert result.dependencies == ({4: {2: 1, 3: 1}} if track_dependencies else {})


def test_correlator_rules_survive_zero_sampled_rank():
    a, p, q = sp.symbols("a p__1 p__2")
    coefficient = a - _numeric_probe_value(1, 17)
    result = solve_correlator_constraints_levelwise_linear(
        [coefficient * (p + q - 3), coefficient * (p - q - 1)], [p, q]
    )
    assert dict(result.rules) == {p: 2, q: 1}
    assert result.reduced_equations == []


def test_dependency_coefficients_keep_symbolic_model_parameters():
    t3 = sp.symbols("t3")

    coeffs = _dependency_coefficients(
        [-1, 0, 0],
        [[0, t3, 0], [0, 0, t3], [t3, 0, 0]],
        [1, 2, 3],
    )

    assert coeffs == {3: -1 / t3}


def test_spectral_elimination_keeps_plain_parameters_in_coefficient_domain():
    t3 = sp.symbols("t3")
    omega = loop_symbol("omega")
    omega1 = loop_symbol("omega", (1,))

    data = find_spectral_curve_polynomial_data(
        [t3 * omega1 - 1, omega - omega1],
        omega,
        eliminate_variables=[omega1],
        simplify_result=False,
    )

    assert_zero(data.polynomial - (t3 * omega - 1))


def test_one_variable_spectral_elimination_uses_resultant():
    omega = loop_symbol("omega")
    omega1 = loop_symbol("omega", (1,))
    z = sp.symbols("z")

    data = find_spectral_curve_polynomial_data(
        [omega1**2 - omega, omega1 - z],
        omega,
        eliminate_variables=[omega1],
        simplify_result=False,
    )

    assert data.diagnostics["EliminationMode"] == "ResultantPair"
    assert data.diagnostics["ResultantPairOriginalIndices"] == [1, 2]
    assert_zero(data.polynomial - (z**2 - omega))


def test_resultant_pair_allows_correlators_in_coefficients():
    omega = loop_symbol("omega")
    omega1 = loop_symbol("omega", (1,))
    p1 = loop_symbol("p", (1,))
    z = sp.symbols("z")

    data = find_spectral_curve_polynomial_data(
        [omega1 - p1 * z, omega - omega1],
        omega,
        eliminate_variables=[omega1],
        simplify_result=False,
    )

    assert data.diagnostics["EliminationMode"] == "ResultantPair"
    assert_same_curve(data.polynomial, omega - p1 * z)


def test_one_variable_direct_target_fallback_reports_original_index():
    omega = loop_symbol("omega")
    omega1 = loop_symbol("omega", (1,))
    z = sp.symbols("z")

    data = find_spectral_curve_polynomial_data(
        [omega1 - z, omega**2 + z],
        omega,
        eliminate_variables=[omega1],
        simplify_result=False,
    )

    assert data.diagnostics["EliminationMode"] == "DirectTargetConstraint"
    assert data.diagnostics["DirectTargetOriginalIndices"] == [2]
    assert_zero(data.polynomial - (omega**2 + z))


def test_resultant_pair_selects_spectral_factor_not_target_product():
    omega = loop_symbol("omega")
    omega1 = loop_symbol("omega", (1,))
    p1 = loop_symbol("p", (1,))
    z = sp.symbols("z")
    trivial_branch = omega - z
    spectral_branch = omega**2 + p1 * omega + z

    data = find_spectral_curve_polynomial_data(
        [omega1 - trivial_branch, omega1 * spectral_branch],
        omega,
        eliminate_variables=[omega1],
        correlator_variables=[p1],
        simplify_result=False,
    )

    assert_same_curve(data.polynomial, spectral_branch)


def test_direct_elimination_selects_spectral_factor_not_target_product():
    omega = loop_symbol("omega")
    p1 = loop_symbol("p", (1,))
    z = sp.symbols("z")
    spectral_branch = omega**2 + p1 * omega + z

    data = find_spectral_curve_polynomial_data(
        [(omega - z) * spectral_branch],
        omega,
        eliminate_variables=[],
        correlator_variables=[p1],
        simplify_result=False,
    )

    assert_same_curve(data.polynomial, spectral_branch)
    assert data.diagnostics["DirectTargetOriginalIndices"] == [1]


@pytest.mark.parametrize("multiple_first", [False, True])
def test_redundant_multiple_preserves_the_gaussian_curve(multiple_first):
    omega, z = sp.symbols("omega z")
    gaussian = omega**2 - z * omega + 1
    cubic = omega**3 + z * omega + 1
    rows = [gaussian, gaussian * cubic]
    if multiple_first:
        rows.reverse()
    result = solve_spectral_curve(rows, [], [omega], omega)
    assert_same_curve(result.spectral_polynomial, gaussian)


def test_direct_constraints_intersect_before_ranking_and_retain_sources():
    omega, z = sp.symbols("omega z")
    gaussian = omega**2 - z * omega + 1
    cubic = omega**3 - z * omega + 1
    # All three components admit a normalized branch. Only the quadratic
    # occurs in both equations.
    rows = [gaussian * cubic, gaussian * (z * omega - 1)]
    result = find_spectral_curve_polynomial_data(rows, omega, eliminate_variables=[], spectral_parameter=z)
    assert_same_curve(result.polynomial, gaussian)
    assert result.diagnostics["DirectTargetOriginalIndices"] == [1, 2]
    with pytest.raises(ValueError, match="no common spectral factor"):
        solve_spectral_curve([gaussian, cubic], [], [omega], omega)
    with pytest.raises(ValueError, match="unambiguous spectral factor"):
        solve_spectral_curve([gaussian * cubic], [], [omega], omega)


@pytest.mark.parametrize("reverse", [False, True])
def test_direct_and_resultant_rows_use_the_same_correlator_constraints(reverse):
    omega, u, z = sp.symbols("omega omega__1 z")
    p, q, r = sp.symbols("p__0 p__1 p__2")
    constraints = [p - q, q - r]
    if reverse:
        constraints.reverse()
    target = omega**2 - z * omega + r
    rows = [*constraints, target, target + p - r, u - omega, u**2 - z * u + q]
    result = find_spectral_curve_polynomial_data(rows, omega, eliminate_variables=[u], spectral_parameter=z)
    assert_same_curve(result.polynomial, target)
    assert result.diagnostics["DirectTargetOriginalIndices"] == [1, 2, 3]
    assert result.diagnostics["ResultantPairOriginalIndices"] == [5, 6]


def test_resultant_pair_excludes_denominator_components_before_selection():
    omega, u, z, c = sp.symbols("omega omega__1 z c")
    target = omega**2 - z * omega + 1
    excluded = omega**3 - z * omega + 1
    result = find_spectral_curve_polynomial_data(
        [u - excluded, u * target], omega, eliminate_variables=[u], denominator_factors=[c, c * excluded]
    )
    assert_same_curve(result.polynomial, target)


def test_resolvent_normalization_excludes_opposite_residue():
    omega, z = sp.symbols("omega z")
    gaussian = omega**2 - z * omega + 1
    result = solve_spectral_curve([gaussian * (omega**3 + z * omega + 1)], [], [omega], omega)
    assert_same_curve(result.spectral_polynomial, gaussian)


def test_resultant_pair_respects_direct_constraint():
    omega, u, z = sp.symbols("omega omega__1 z")
    gaussian = omega**2 - z * omega + 1
    product = (u**2 - z * u + 1) * (u**3 - z * u + 1)
    result = find_spectral_curve_polynomial_data(
        [sp.S.Zero, u - omega, product, gaussian], omega, eliminate_variables=[u], spectral_parameter=z
    )
    assert_same_curve(result.polynomial, gaussian)
    assert result.diagnostics["ResultantPairOriginalIndices"] == [2, 3]
    assert result.diagnostics["DirectTargetOriginalIndices"] == [4]


def test_unanchored_substitution_requires_one_common_normalized_component():
    from loop_equations.solver.flint_substitution import eliminate_by_substitution

    omega, z = sp.symbols("omega z")
    gaussian = omega**2 - z * omega + 1
    cubic = omega**3 - z * omega + 1

    def solve(*rows):
        return eliminate_by_substitution(list(rows), omega, [z], spectral_parameter=z).spectral_polynomial

    assert solve(gaussian * cubic) is None
    assert solve(gaussian, cubic) is None
    assert_same_curve(solve(gaussian * cubic, gaussian * (omega**4 - z * omega + 1)), gaussian)


def test_select_factor_by_numeric_anchor_accepts_direct_hit():
    omega = loop_symbol("omega")
    p0 = loop_symbol("p", (0,))
    z, c = sp.symbols("z c")
    genuine = c * z * omega**2 - omega - p0
    reference = genuine.subs(c, 2)

    selected = select_factor_by_numeric_anchor(genuine, reference, {c: sp.Integer(2)}, omega, spectral_parameter=z)

    assert selected is not None
    assert_same_curve(selected, genuine)


def test_select_factor_by_numeric_anchor_matches_eliminant_factor():
    omega = loop_symbol("omega")
    p0 = loop_symbol("p", (0,))
    z, c = sp.symbols("z c")
    genuine = c * z * omega**2 - omega - p0
    spurious = omega**3 + c * z + p0
    reference = genuine.subs(c, 2)

    selected = select_factor_by_numeric_anchor(
        sp.expand(genuine * spurious),
        reference,
        {c: sp.Integer(2)},
        omega,
        spectral_parameter=z,
    )

    assert selected is not None
    assert_same_curve(selected, genuine)


def test_select_factor_by_numeric_anchor_accepts_factor_list_entries():
    omega = loop_symbol("omega")
    p0 = loop_symbol("p", (0,))
    z, c = sp.symbols("z c")
    genuine = c * z * omega**2 - omega - p0
    spurious = omega**3 + c * z + p0
    reference = genuine.subs(c, 2)

    selected = select_factor_by_numeric_anchor(
        [(spurious, 1), (genuine, 1)],
        reference,
        {c: sp.Integer(2)},
        omega,
        spectral_parameter=z,
    )

    assert selected is not None
    assert_same_curve(selected, genuine)


def test_select_factor_by_numeric_anchor_returns_none_without_match():
    omega = loop_symbol("omega")
    p0 = loop_symbol("p", (0,))
    z, c = sp.symbols("z c")
    genuine = c * z * omega**2 - omega - p0
    wrong = c * z * omega**2 - omega - p0 + 1
    reference = genuine.subs(c, 2)

    selected = select_factor_by_numeric_anchor(wrong, reference, {c: sp.Integer(2)}, omega, spectral_parameter=z)

    assert selected is None


def test_eliminate_by_substitution_prefers_normalized_branch():
    from loop_equations.solver.flint_substitution import eliminate_by_substitution

    omega, omega1, p0, z = sp.symbols("omega omega__1 p__0 z")
    # The cubic has a decaying branch with residue -1. The quadratic has
    # omega = 1/z + p0/z**2 + ... after eliminating the auxiliary omega1.
    quadratic = omega**2 + (p0 - z) * omega + 1
    cubic = omega**3 + z * omega + 1
    result = eliminate_by_substitution(
        [omega1 - z * omega, (omega**2 + p0 * omega - omega1 + 1) * cubic],
        omega,
        [z, p0],
        spectral_parameter=z,
    )

    assert omega1 in result.eliminated
    assert result.free_moduli == [p0]
    assert_same_curve(result.spectral_polynomial, quadratic)


@pytest.mark.parametrize("candidate", ["omega**3 - z", "z*omega**2 - omega - p__0", "omega**3 + z*omega + 1"])
def test_eliminate_by_substitution_rejects_incompatible_leading_term(candidate):
    from loop_equations.solver.flint_substitution import eliminate_by_substitution

    omega, p0, z = sp.symbols("omega p__0 z")
    result = eliminate_by_substitution([sp.sympify(candidate)], omega, [z, p0], spectral_parameter=z)

    assert result.spectral_polynomial is None
    assert result.diagnostics["candidate_factor_scores"][0]["admits_decaying_branch"] is False


def test_eliminate_by_substitution_respects_nonunit_trace():
    from loop_equations.solver.flint_substitution import eliminate_by_substitution

    omega, z = sp.symbols("omega z")
    # The full trace over two channels has leading coefficient 2.
    full_trace = omega**2 - z * omega + 2
    unit_trace = omega**3 - z * omega + 1
    result = eliminate_by_substitution(
        [full_trace * unit_trace], omega, [z], spectral_parameter=z, resolvent_normalization=2
    )
    assert_same_curve(result.spectral_polynomial, full_trace)


def test_eliminate_by_substitution_checks_normalization_before_specialization():
    from loop_equations.solver.flint_substitution import eliminate_by_substitution

    omega, z, c = sp.symbols("omega z c")
    # The leading equation imposes c = 2, which holds only at the sample.
    result = eliminate_by_substitution(
        [omega**2 - z * omega + c - 1], omega, [z, c], spectral_parameter=z, coupling_sample={c: 2}
    )
    assert result.spectral_polynomial is None


def test_eliminate_by_substitution_numeric_anchor_distinguishes_normalized_factors():
    from loop_equations.solver.flint_substitution import eliminate_by_substitution

    omega, p0, z, c = sp.symbols("omega p__0 z c")
    # Both factors have a +1/z branch. Their leading coefficients in omega
    # at c = 2 are z - 2 and z + 2, which cannot be related by constant scaling.
    target = (z - c) * omega**2 + (p0 - z) * omega + 1
    other = (z + c) * omega**2 - z * omega + 1
    sample = {c: sp.Integer(2)}
    reference = target.xreplace(sample)

    def solve(equation):
        return eliminate_by_substitution(
            [equation], omega, [z, c, p0], spectral_parameter=z, coupling_sample=sample, reference_curve=reference
        )

    assert_same_curve(solve(target * other).spectral_polynomial, target)
    assert solve(other).spectral_polynomial is None


def test_resultant_pair_strips_linear_target_free_correlator_content():
    omega = loop_symbol("omega")
    omega1 = loop_symbol("omega", (1,))
    p1 = loop_symbol("p", (1,))
    p11 = loop_symbol("p", (1, 1))
    z = sp.symbols("z")

    data = find_spectral_curve_polynomial_data(
        [omega1 - z, (p11 - p1) * (omega - omega1)],
        omega,
        eliminate_variables=[omega1],
        correlator_variables=[p1, p11],
        simplify_result=False,
    )

    assert_same_curve(data.polynomial, omega - z)
    assert data.diagnostics["DerivedCorrelatorRules"] == [(p11, p1)]


def test_resultant_pair_does_not_derive_constant_correlator_rule():
    omega = loop_symbol("omega")
    omega1 = loop_symbol("omega", (1,))
    p0 = loop_symbol("p", (0,))
    z = sp.symbols("z")

    data = find_spectral_curve_polynomial_data(
        [omega1 - z, p0 * (omega - omega1)],
        omega,
        eliminate_variables=[omega1],
        correlator_variables=[p0],
        simplify_result=False,
    )

    assert_same_curve(data.polynomial, omega - z)
    assert data.diagnostics["DerivedCorrelatorRules"] == []


def test_resultant_pair_rejects_auxiliary_resolvent_candidates():
    omega = loop_symbol("omega")
    omega1 = loop_symbol("omega", (1,))
    omega2 = loop_symbol("omega", (2,))

    with pytest.raises(ValueError, match="auxiliary resolvent"):
        find_spectral_curve_polynomial_data(
            [omega1 - omega2, omega - omega1],
            omega,
            eliminate_variables=[omega1],
            simplify_result=False,
        )


def test_low_level_resolvent_linear_solve_substitutes_levels_in_order():
    omega = loop_symbol("omega")
    omega1 = loop_symbol("omega", (1,))
    omega11 = loop_symbol("omega", (1, 1))
    omega111 = loop_symbol("omega", (1, 1, 1))
    entries = [
        TrackedEquation(omega111 - omega11 - 1, (1,)),
        TrackedEquation(omega11 - omega1 - 2, (2,)),
        TrackedEquation(omega1 + omega - 5, (3,)),
        TrackedEquation(omega111 + omega11 + omega1 - 10, (4,)),
    ]

    data, post = _protected_resolvent_closure(
        entries,
        [omega, omega1, omega11, omega111],
        "omega",
        [omega, omega1],
    )

    assert data["SolvedVariables"] == [omega111, omega11]
    equations = [entry.equation for entry in post]
    assert all(not eq.has(omega111, omega11) for eq in equations)
    assert any(sp.simplify(eq - (omega1 + omega - 5)) == 0 for eq in equations)
    assert any(sp.simplify(eq - (3 * omega1 - 5)) == 0 for eq in equations)


def test_low_level_resolvent_batch_sources_track_only_used_pivots():
    omega = loop_symbol("omega")
    omega11 = loop_symbol("omega", (1, 1))
    omega22 = loop_symbol("omega", (2, 2))
    entries = [
        TrackedEquation(omega11 - 1, (1,)),
        TrackedEquation(omega22 - 2, (2,)),
        TrackedEquation(omega + omega11 - 3, (3,)),
        TrackedEquation(omega + omega22 - 5, (4,)),
    ]

    _, post = _protected_resolvent_closure(entries, [omega, omega11, omega22], "omega", [omega])

    source_by_equation = {sp.expand(entry.equation): list(entry.sources) for entry in post}
    assert source_by_equation[omega - 2] == [1, 3]
    assert source_by_equation[omega - 3] == [2, 4]


def test_low_level_resolvent_single_pivot_fallback_solves_coupled_rows():
    # No row carries exactly one level-2 auxiliary and the sparse block is
    # incomplete (only the third row is linear in the targets), so both pivots
    # come from the single-pivot fallback: first omega__2_2 (fewest free symbols)
    # from row 2, then omega__1_1 = (omega - omega__1_2**2)/z from row 1, whose
    # denominator z is cleared from the two surviving rows. Exact output pin.
    z = sp.Symbol("z")
    omega = loop_symbol("omega")
    omega1 = loop_symbol("omega", (1,))
    omega11 = loop_symbol("omega", (1, 1))
    omega12 = loop_symbol("omega", (1, 2))
    omega22 = loop_symbol("omega", (2, 2))
    entries = [
        TrackedEquation(sp.expand(z * omega11 + omega12**2 - omega), (1,)),
        TrackedEquation(sp.expand(omega11 * omega12 + omega22 - 1), (2,)),
        TrackedEquation(sp.expand(omega1 * omega22 + omega11 - z), (3,)),
        TrackedEquation(sp.expand(omega12 * omega22 + omega - 2), (4,)),
    ]

    data, post = _protected_resolvent_closure(
        entries,
        [omega, omega1, omega11, omega12, omega22],
        "omega",
        [omega, omega1],
    )

    assert data["SolvedVariables"] == [omega22, omega11]
    assert [entry.sources for entry in post] == [(1, 2, 3), (1, 2, 4)]
    assert [sp.srepr(entry.equation) for entry in post] == [
        sp.srepr(
            sp.expand(
                (omega1 - z) * z + (1 - omega1 * omega12) * (omega - omega12**2),
            )
        ),
        sp.srepr(sp.expand((omega12 + omega - 2) * z - omega12**2 * (omega - omega12**2))),
    ]


def test_low_level_resolvent_block_solve_transforms_its_own_pivot_rows():
    # Both level-2 auxiliaries only occur together, so the direct batch finds
    # nothing and the sparse block solves them jointly; the block substitutes
    # into EVERY row (its own pivot rows become 0 and drop out).
    z = sp.Symbol("z")
    omega = loop_symbol("omega")
    omega11 = loop_symbol("omega", (1, 1))
    omega12 = loop_symbol("omega", (1, 2))
    entries = [
        TrackedEquation(omega11 + omega12 - z, (1,)),
        TrackedEquation(omega11 - omega12 - 1, (2,)),
        TrackedEquation(omega11 * omega12 + omega, (3,)),
    ]

    data, post = _protected_resolvent_closure(entries, [omega, omega11, omega12], "omega", [omega])

    assert data["SolvedVariables"] == [omega11, omega12]
    assert [entry.sources for entry in post] == [(1, 2, 3)]
    assert sp.srepr(post[0].equation) == sp.srepr(sp.expand(4 * omega + z**2 - 1))


def test_correlator_constraints_and_spectral_elimination():
    omega = loop_symbol("omega")
    p1 = loop_symbol("p", (1,))
    z = sp.symbols("z")
    equations = [p1 - 1, omega**2 + p1 * z - 2]

    constraints = solve_correlator_constraints_levelwise_linear(equations, [p1], excluded_variables=[omega])
    assert (p1, sp.Integer(1)) in constraints.rules
    assert any(eq.has(omega) for eq in constraints.reduced_equations)

    spectral = find_spectral_curve_polynomial_data(equations, omega, eliminate_variables=[p1]).polynomial
    assert_zero(spectral - (omega**2 + z - 2))


def test_direct_elimination_rejects_equal_degree_branch_product():
    omega = loop_symbol("omega")

    with pytest.raises(ValueError, match="unambiguous spectral factor"):
        find_spectral_curve_polynomial_data(
            [omega**2 - 1],
            omega,
            eliminate_variables=[],
            simplify_result=False,
        )


def test_omega_polynomial_to_g_curve_uses_requested_g_convention():
    omega = loop_symbol("omega")
    z, x, y, t2, t3 = sp.symbols("z x y t2 t3")
    polynomial = omega**2 + z * omega + 1

    curve = omega_polynomial_to_g_curve(
        polynomial,
        omega_var=omega,
        spectral_parameter=z,
        x=x,
        y=y,
        t2=t2,
        t3=t3,
        primitive=False,
    )

    expected = (t3 * x**2 + t2 * x - y) ** 2 + x * (t3 * x**2 + t2 * x - y) + 1
    assert_zero(curve - expected)


def test_curve_normalization_makes_leading_coefficient_one():
    x, y = sp.symbols("x y")
    curve = 3 * x**5 + 27 * y**7 + 9 * x * y

    normalized = normalize_polynomial_leading_coefficient(curve, (x, y))

    assert_zero(normalized.coeff(y, 7) - 1)
    assert_zero(normalized - (x**5 / 9 + y**7 + x * y / 3))


def test_omega_polynomial_to_g_curve_can_report_monic_curve():
    omega = loop_symbol("omega")
    z, x, y = sp.symbols("z x y")
    polynomial = 2 * z**2 + omega

    curve = omega_polynomial_to_g_curve(
        polynomial,
        omega_var=omega,
        spectral_parameter=z,
        x=x,
        y=y,
        t2=0,
        t3=0,
        monic=True,
    )

    assert_zero(curve.coeff(x, 2) - 1)
    assert_zero(curve - (x**2 - y / 2))


def test_spectral_selection_removes_linear_pre_elimination_denominator_branch():
    omega = loop_symbol("omega")
    z = sp.symbols("z")
    p0 = loop_symbol("p", (0,))
    p1 = loop_symbol("p", (1,))
    denominator = omega - z
    target_free_constraint = p0**2 - p1
    expected = omega**5 + p1 + z
    eliminated = [
        sp.expand(denominator * (omega**5 + p0**2 + z)),
        sp.expand(denominator * target_free_constraint),
        sp.expand(target_free_constraint**2),
    ]

    selected, _source_index = _select_spectral_polynomial_candidate_from_eliminated(
        list(enumerate(eliminated, start=1)),
        omega,
        denominator_factors=[denominator],
        simplify_result=False,
    )

    assert sp.simplify(selected / expected) in {sp.Integer(1), sp.Integer(-1)}


def test_levelwise_linear_correlator_constraints_prefer_high_depth_pivots():
    p0 = loop_symbol("p", (0,))
    p1 = loop_symbol("p", (1,))
    p11 = loop_symbol("p", (1, 1))
    p111 = loop_symbol("p", (1, 1, 1))

    data = solve_correlator_constraints_levelwise_linear(
        [
            p111 + p11 + p1,
            2 * p111 + 3 * p11 + p0,
        ],
        [p0, p1, p11, p111],
        simplify_equations=False,
    )
    rules = dict(data.rules)

    assert p111 in rules
    assert p11 in rules
    assert p0 not in rules
    assert p1 not in rules
    assert all(not eq.has(p111, p11) for eq in data.reduced_equations)


def test_levelwise_pipeline_solves_toy_fixture_protecting_critical_variable():
    # Default closure must preserve both the target and omega__1. The
    # mixed Potts calculation relies on deferring omega__1 to elimination.
    omega = loop_symbol("omega")
    omega1 = loop_symbol("omega", (1,))
    omega11 = loop_symbol("omega", (1, 1))
    p1 = loop_symbol("p", (1,))
    p11 = loop_symbol("p", (1, 1))
    a = sp.symbols("a")

    data = solve_spectral_curve(
        [
            omega11 + p11,
            2 * omega11 + 2 * p11 + omega1,
            3 * omega11 + 3 * p11 + 2 * omega1,
            omega1**2 + omega + p1,
        ],
        [p11 - 2 * p1, p1 - a],
        [omega, omega1, omega11, p1, p11],
        omega,
    )

    assert data.linear.levels == [2]
    assert data.linear.closure_start_level == 1
    assert (p1, a) in data.correlator_rules
    assert all(not eq.has(p1, p11) for eq in data.resolvent_closure.input_equations)
    protected = set(data.resolvent_closure.resolvent_linear_closure["ProtectedVariables"])
    assert {omega, omega1} <= protected
    assert_zero(data.spectral_polynomial - (omega + a))


def test_symmetry_reduction_identifies_potts_orbits():
    model = make_potts_model(2)
    omega = loop_symbol("omega")
    omega1 = loop_symbol("omega", (1,))
    omega2 = loop_symbol("omega", (2,))
    p1 = loop_symbol("p", (1,))
    p2 = loop_symbol("p", (2,))
    equations = [omega1 + p1, omega2 + p2, omega + omega1 + omega2]
    unknown = [omega, omega1, omega2, p1, p2]

    data = reduce_loop_equations_by_symmetry(equations, unknown, model, preserve_variables=[omega])

    assert data.applied
    assert omega1 in data.unknown_variables
    assert omega2 not in data.unknown_variables


def test_prepare_loop_problem_tracks_post_symmetry_provenance():
    model, _ = build_three_state_potts_model(5)
    resolvent_generation = generate_resolvent_loop_equations(model, 3, return_provenance=True)
    correlator_generation = generate_correlator_loop_equations(model, 2, return_provenance=True)
    unknowns = get_all_resolvent_variables(model, 5) + get_all_correlator_variables(model, 5)

    prepared = prepare_loop_problem(
        model,
        resolvent_generation.unique_equations,
        correlator_generation.unique_equations,
        unknowns,
        loop_symbol("omega"),
        resolvent_generation=resolvent_generation,
    )

    # Post-symmetry reduction matches the canonical fixed-Potts solver counts.
    assert prepared.diagnostics == {
        "applied": True,
        "nontrivial_symmetry_count": 6,
        "input_resolvent_count": 126,
        "input_correlator_count": 24,
        "resolvent_count": 64,
        "correlator_count": 7,
        "unknown_variable_count": 74,
    }
    assert len(prepared.resolvent_equations) == 64
    assert len(prepared.resolvent_entries) == 64
    assert len(prepared.correlator_equations) == 7
    assert prepared.unique_entries is prepared.resolvent_entries

    # Each reduced equation carries exactly one representative variation/matrix
    # plus its pre-symmetry sources; symmetry genuinely merges some equations.
    for entry in prepared.resolvent_entries:
        assert entry.source_count == len(entry.sources) >= 1
        assert entry.pre_symmetry_source_indices
        representative = entry.sources[0]
        assert representative.variation_index >= 1
    assert any(len(entry.pre_symmetry_source_indices) > 1 for entry in prepared.resolvent_entries)


def test_iterated_resultant_elimination_handles_two_auxiliaries():
    z = sp.Symbol("z")
    omega = loop_symbol("omega")
    omega1 = loop_symbol("omega", (1,))
    omega2 = loop_symbol("omega", (2,))
    equations = [
        omega - omega1 - 1,
        omega1 - omega2 - z,
        omega2**2 - omega,
    ]

    # omega2 is removed by the linear-bulk elimination (it is linear in
    # omega2); omega1 (the "critical" variable, ordered last) goes through the
    # usual single-variable path.
    data = find_spectral_curve_polynomial_data(
        equations,
        omega,
        eliminate_variables=[omega2, omega1],
        simplify_result=False,
    )

    expected = sp.expand((omega - 1 - z) ** 2 - omega)
    assert data.diagnostics["EliminationMode"] == "IteratedResultant"
    assert len(data.diagnostics["IteratedEliminations"]) == 1
    assert data.diagnostics["IteratedEliminations"][0]["Action"] == "LinearBulkElimination"
    assert_same_curve(data.polynomial, expected)


def test_closure_back_substitutes_large_solutions():
    # The closure always back-substitutes a solved auxiliary, however large
    # (the never-used ``max_substitution_ops`` size cap was retired).
    z = sp.Symbol("z")
    omega = loop_symbol("omega")
    omega1 = loop_symbol("omega", (1,))
    omega2 = loop_symbol("omega", (2,))
    entries = [
        TrackedEquation(sp.expand(3 * omega2 - (z**4 + z**3 + z**2 + z + 1)), (1,)),
        TrackedEquation(sp.expand(omega * omega1 + omega2 - z), (2,)),
    ]

    data, post = _protected_resolvent_closure(entries, [omega1, omega2], "omega", [omega, omega1])

    assert data["SolvedVariables"] == [omega2]
    assert [entry.equation for entry in post] == [sp.expand(3 * omega * omega1 + z**4 + z**3 + z**2 - 2 * z + 1)]


def _closure_examples():
    z, t = sp.symbols("z t")
    omega = loop_symbol("omega")
    omega1 = loop_symbol("omega", (1,))
    omega11 = loop_symbol("omega", (1, 1))
    omega12 = loop_symbol("omega", (1, 2))
    omega22 = loop_symbol("omega", (2, 2))
    p0, p1, p11 = loop_symbol("p", (0,)), loop_symbol("p", (1,)), loop_symbol("p", (1, 1))
    resolvents = [omega, omega1, omega11, omega12, omega22]
    single_pivot = [
        TrackedEquation(sp.expand(z * omega11 + omega12**2 - omega), (1,)),
        TrackedEquation(sp.expand(omega11 * omega12 + omega22 - 1), (2,)),
        TrackedEquation(sp.expand(omega1 * omega22 + omega11 - z), (3,)),
        TrackedEquation(sp.expand(omega12 * omega22 + omega - 2), (4,)),
    ]
    direct_with_rules = [
        TrackedEquation(sp.expand((2 * z + 3) * omega11 - p1 * omega - 1), (1,)),
        TrackedEquation(sp.expand(omega11**2 * p11 + omega12 * omega - z), (2,), True),
        TrackedEquation(sp.expand(3 * omega12 + omega11 * p0 - omega1), (3,)),
        TrackedEquation(sp.expand(omega12**2 + omega11 * omega + omega1 * p11), (4,)),
        TrackedEquation(sp.expand(omega12**2 + omega11 * omega + omega1 * p11), (5,)),
    ]
    rules = {p11: 2 * p1 - t * p0, p1: sp.Rational(1, 2) * p0 + 3}
    return [
        (single_pivot, resolvents, [omega, omega1], {}),
        (direct_with_rules, resolvents, [omega, omega1], rules),
    ]


@pytest.mark.parametrize("example", range(2))
def test_closure_flint_and_expr_representations_agree_exactly(example, monkeypatch):
    import loop_equations.solver.closure as closure

    entries, resolvents, protected, rules = _closure_examples()[example]
    flint_data, flint_post = _protected_resolvent_closure(entries, resolvents, "omega", protected, rules)
    assert flint_data["Representation"] == "FLINT"

    events = []
    monkeypatch.setattr(closure._FlintRows, "build", classmethod(lambda cls, entries, composed: (None, None, "forced")))
    expr_data, expr_post = _protected_resolvent_closure(
        entries, resolvents, "omega", protected, rules, progress_callback=lambda e, d: events.append((e, d))
    )

    assert expr_data["Representation"] == "Expr"
    assert ("resolvent_closure_expr_fallback", {"reason": "forced"}) in events
    assert expr_data["SolvedVariables"] == flint_data["SolvedVariables"]
    assert [(sp.srepr(e.equation), e.sources, e.carry_constraint) for e in expr_post] == [
        (sp.srepr(e.equation), e.sources, e.carry_constraint) for e in flint_post
    ]


def test_closure_reruns_on_exprs_when_a_flint_step_is_not_polynomial(monkeypatch):
    import loop_equations.solver.closure as closure

    entries, resolvents, protected, rules = _closure_examples()[1]
    expected_data, expected_post = _protected_resolvent_closure(entries, resolvents, "omega", protected, rules)

    def refuse(self, numerator, denominator):
        raise closure._NotPolynomialOverQQ("refused for the test")

    monkeypatch.setattr(closure._FlintRows, "fraction", refuse)
    events = []
    data, post = _protected_resolvent_closure(
        entries, resolvents, "omega", protected, rules, progress_callback=lambda e, d: events.append((e, d))
    )

    assert ("resolvent_closure_expr_fallback", {"reason": "refused for the test"}) in events
    assert data["Representation"] == "Expr"
    assert data["SolvedVariables"] == expected_data["SolvedVariables"]
    assert [(sp.srepr(e.equation), e.sources) for e in post] == [
        (sp.srepr(e.equation), e.sources) for e in expected_post
    ]


def test_closure_runs_non_rational_coefficients_on_exprs_loudly():
    z = sp.Symbol("z")
    omega = loop_symbol("omega")
    omega11 = loop_symbol("omega", (1, 1))
    entries = [
        TrackedEquation(sp.expand(sp.sqrt(2) * omega11 - z), (1,)),
        TrackedEquation(sp.expand(omega11 * omega - 1), (2,)),
    ]
    events = []

    data, post = _protected_resolvent_closure(
        entries, [omega, omega11], "omega", [omega], progress_callback=lambda e, d: events.append(e)
    )

    assert "resolvent_closure_expr_fallback" in events
    assert data["Representation"] == "Expr"
    assert data["SolvedVariables"] == [omega11]
    # Same output as the historical Expr-only closure (cancel rationalizes z/sqrt(2)).
    assert [(entry.equation, entry.sources) for entry in post] == [(sp.sqrt(2) * omega * z - 2, (1, 2))]


def test_closure_runs_noncommutative_symbols_on_exprs():
    # FLINT generators must be commutative; such rows (and rules) take the
    # Expr representation instead of failing. Same output as the Expr-only closure.
    z = sp.Symbol("z")
    a = sp.Symbol("A", commutative=False)
    omega = loop_symbol("omega")
    omega1 = loop_symbol("omega", (1,))
    omega11 = loop_symbol("omega", (1, 1))
    p1 = loop_symbol("p", (1,))
    entries = [
        TrackedEquation(sp.expand(omega11 * z - 1 + a), (1,)),
        TrackedEquation(sp.expand(omega11**2 + omega + p1), (2,)),
    ]

    data, post = _protected_resolvent_closure(entries, [omega, omega1, omega11], "omega", [omega, omega1], {p1: a + z})

    assert data["Representation"] == "Expr"
    assert data["SolvedVariables"] == [omega11]
    assert [(sp.srepr(entry.equation), entry.sources) for entry in post] == [
        (sp.srepr(sp.expand((1 - a) ** 2 + (omega + a + z) * z**2)), (1, 2))
    ]


def test_closure_rejects_pivot_rows_with_the_variable_in_a_denominator():
    # Row 1 is "linear" in omega__1_1 by Expr.coeff, but its coefficient
    # 1/(omega__1_1 + 1) keeps the variable, so -rest/coeff is no solution and
    # the tied row 2 must be the pivot. Exact pin of the historical output.
    z = sp.Symbol("z")
    omega = loop_symbol("omega")
    omega1 = loop_symbol("omega", (1,))
    omega11 = loop_symbol("omega", (1, 1))
    entries = [
        TrackedEquation(sp.expand(omega11 / (omega11 + 1) + z), (1,)),
        TrackedEquation(sp.expand(omega11 * z - 1), (2,)),
        TrackedEquation(sp.expand(omega11**2 + omega * omega11 + z), (3,)),
    ]

    data, post = _protected_resolvent_closure(entries, [omega, omega1, omega11], "omega", [omega, omega1])

    assert data["Representation"] == "Expr"
    assert data["SolvedVariables"] == [omega11]
    assert [(sp.srepr(entry.equation), entry.sources) for entry in post] == [
        (sp.srepr(z**2 + z + 1), (1, 2)),
        (sp.srepr(omega * z + z**3 + 1), (2, 3)),
    ]


def test_laurent_correlator_rules_substitute_in_flint_exactly():
    # Symbolic couplings put monomial denominators (1/t) into rows and rules;
    # the FLINT substitution must reproduce expand(xreplace(...)) exactly,
    # including t * (1/t) cancellations, and decline anything else.
    from loop_equations.solver.closure import _substitute_rules_over_laurent

    t, s, z = sp.symbols("t s z")
    omega = loop_symbol("omega")
    p0, p1, p2 = loop_symbol("p", (0,)), loop_symbol("p", (1,)), loop_symbol("p", (2,))
    composed = {p1: p0 / t + sp.Rational(1, 3) * t * z, p2: -2 * p0**2 / (3 * t**2) + s}
    equations = [
        sp.expand(t * p1 * omega - p0 / t**2 + z),
        sp.expand(p1**2 / t + p2 * t**2 * omega + sp.Rational(5, 7)),
        sp.expand(omega * z - 1),
    ]

    substituted = _substitute_rules_over_laurent(equations, composed)

    assert [sp.srepr(eq) for eq in substituted] == [sp.srepr(sp.expand(eq.xreplace(composed))) for eq in equations]
    assert _substitute_rules_over_laurent([sp.expand(p1 / (1 + t))], composed) is None
    assert _substitute_rules_over_laurent([sp.expand(omega / p1)], composed) is None


def test_normalize_equation_matches_expand_and_keeps_expanded_input():
    # An already expanded (Laurent) polynomial is returned as it is; everything
    # else is expanded. Either way the result is srepr-identical to sp.expand.
    from loop_equations.solver.common import _equation_key, normalize_equation

    z, t = sp.symbols("z t")
    a = sp.Symbol("A", commutative=False)
    omega = loop_symbol("omega")
    p1 = loop_symbol("p", (1,))
    expanded = sp.expand((z - 2 * omega) ** 3 * p1 / 3 - 5 * omega / (7 * t**2) + sp.Rational(1, 2))
    assert normalize_equation(expanded) is expanded
    cases = [
        expanded,
        z,
        sp.Integer(0),
        7,
        (z + omega) ** 2 * (p1 - 1),
        z * (omega + 1) / t,
        sp.Float(1.5) * z + omega,
        sp.sqrt(2) * z + omega**2,
        z ** sp.Rational(1, 2) + omega,
        a * (z + a) + omega,
        sp.Eq(omega**2, z * (omega - 1)),
    ]
    for case in cases:
        lhs_minus_rhs = case.lhs - case.rhs if isinstance(case, sp.Equality) else case
        assert sp.srepr(normalize_equation(case)) == sp.srepr(sp.expand(lhs_minus_rhs))
        if not isinstance(case, sp.Equality):
            assert sp.srepr(_equation_key(case)) == sp.srepr(sp.expand(case))


def test_flint_backend_matches_sympy_resultant_and_factors():
    from loop_equations.solver._flint_backend import flint_factor_list, flint_resultant

    x, y, w = sp.symbols("x y w")
    f = x**2 * y + 3 * x * w - y**2 + sp.Rational(7, 2) * x**3 - 2
    g = x * y**2 - 5 * x**2 + w * y - 11
    via_flint = flint_resultant(f, g, (x, y, w))
    assert via_flint is not None
    assert sp.expand(via_flint - sp.resultant(f, g, x)) == 0

    product = sp.expand((x + 2 * y - 1) ** 2 * (x * y - 3))
    factors = flint_factor_list(product, (x, y))
    assert factors is not None
    reconstructed = sp.prod(factor**multiplicity for factor, multiplicity in factors)
    ratio = sp.cancel(product / reconstructed)
    assert ratio.is_number
