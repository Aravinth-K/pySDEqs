from __future__ import annotations

import sympy as sp

from ..model import LoopModel, create_loop_model, matrix_symbols
from ..variables import loop_symbol
from ._standard import ProblemReductionResult


def _potts_cubic_action(matrices: tuple[sp.Symbol, ...], t2: sp.Symbol, t3: sp.Symbol) -> sp.Expr:
    """The cubic 3-state Potts action on ``matrices`` (shared by the Potts builders)."""
    action = ((t2 - 1) / 2) * sum(matrix**2 for matrix in matrices)
    action += (t3 / 3) * sum(matrix**3 for matrix in matrices)
    action += -matrices[0] * matrices[1] - matrices[1] * matrices[2] - matrices[2] * matrices[0]
    return action


def build_three_state_potts_model(max_level: int = 5) -> tuple[LoopModel, dict[str, sp.Expr]]:
    matrices = matrix_symbols("M", 3)
    t2, t3, z = sp.symbols("t2 t3 z")
    action = _potts_cubic_action(matrices, t2, t3)
    model = create_loop_model(
        action,
        matrices,
        max_level,
        matrix_indices=(0, 1, 2),
        resolvent_index=0,
        spectral_parameter=z,
    )
    return model, {"t2": t2, "t3": t3, "z": z}


def build_three_state_potts_nonidentical_cubic_model(
    max_level: int = 6,
) -> tuple[LoopModel, dict[str, sp.Expr]]:
    """Fixed-boundary three-state Potts model with distinct cubic potentials.

    Node ``i`` has potential ``(c2_i - 1) X_i^2 / 2 + c3_i X_i^3 / 3``.
    The coefficient pairs are ``(t2, t3)``, ``(s2, s3)`` and ``(r2, r3)``.
    The pair interaction is ``-X0 X1 - X1 X2 - X2 X0`` and the resolvent
    uses ``X0``. Distinct potentials leave only the identity permutation.
    Equal potentials recover the S3-symmetric Potts measure.
    """
    matrices = matrix_symbols("X", 3)
    t2, t3, s2, s3, r2, r3, z = sp.symbols("t2 t3 s2 s3 r2 r3 z")
    action = (
        ((t2 - 1) / 2) * matrices[0] ** 2 + (t3 / 3) * matrices[0] ** 3
        + ((s2 - 1) / 2) * matrices[1] ** 2 + (s3 / 3) * matrices[1] ** 3
        + ((r2 - 1) / 2) * matrices[2] ** 2 + (r3 / 3) * matrices[2] ** 3
        - matrices[0] * matrices[1] - matrices[1] * matrices[2] - matrices[2] * matrices[0]
    )
    model = create_loop_model(
        sp.expand(action),
        matrices,
        max_level,
        matrix_indices=(0, 1, 2),
        resolvent_index=0,
        spectral_parameter=z,
    )
    return model, {"t2": t2, "t3": t3, "s2": s2, "s3": s3, "r2": r2, "r3": r3, "z": z}


def three_state_potts_nonidentical_cubic_parameter_sample(
    params: dict[str, sp.Expr],
) -> dict[sp.Symbol, sp.Expr]:
    """Distinct per-node cubic couplings (node 0 matches the standard Potts sample)."""
    return {
        params["t2"]: sp.Integer(2),
        params["t3"]: sp.Rational(3, 2),
        params["s2"]: sp.Integer(3),
        params["s3"]: sp.Integer(1),
        params["r2"]: sp.Rational(5, 2),
        params["r3"]: sp.Integer(2),
    }


def build_three_state_potts_quartic_node_model(max_level: int = 6) -> tuple[LoopModel, dict[str, sp.Expr]]:
    """Replace node 2's cubic interaction by ``t4 * M2**4 / 4``.

    Only the correlator sector retains the exchange of the cubic nodes
    0 and 1, since the resolvent singles out node 0.
    """
    matrices = matrix_symbols("M", 3)
    t2, t3, t4, z = sp.symbols("t2 t3 t4 z")
    action = ((t2 - 1) / 2) * sum(matrix**2 for matrix in matrices)
    action += (t3 / 3) * (matrices[0] ** 3 + matrices[1] ** 3)
    action += (t4 / 4) * matrices[2] ** 4
    action += -matrices[0] * matrices[1] - matrices[1] * matrices[2] - matrices[2] * matrices[0]
    model = create_loop_model(
        action,
        matrices,
        max_level,
        matrix_indices=(0, 1, 2),
        resolvent_index=0,
        spectral_parameter=z,
    )
    return model, {"t2": t2, "t3": t3, "t4": t4, "z": z}


def three_state_potts_quartic_node_parameter_sample(params: dict[str, sp.Expr]) -> dict[sp.Symbol, sp.Expr]:
    return {
        params["t2"]: sp.Integer(2),
        params["t3"]: sp.Rational(3, 2),
        params["t4"]: sp.Rational(1, 2),
    }


def build_three_state_potts_mixed_boundary_model(max_level: int = 6) -> tuple[LoopModel, dict[str, sp.Expr]]:
    x_matrices = matrix_symbols("X", 3)
    matrices = matrix_symbols("M", 3)
    t2, t3, z = sp.symbols("t2 t3 z")
    x_action = _potts_cubic_action(x_matrices, t2, t3)
    x_to_m = {
        x_matrices[0]: (matrices[0] - matrices[1] + matrices[2]) / 2,
        x_matrices[1]: (matrices[0] + matrices[1] - matrices[2]) / 2,
        x_matrices[2]: (-matrices[0] + matrices[1] + matrices[2]) / 2,
    }
    model = create_loop_model(
        sp.expand(x_action.xreplace(x_to_m)),
        matrices,
        max_level,
        matrix_indices=(0, 1, 2),
        resolvent_index=0,
        spectral_parameter=z,
    )
    return model, {"t2": t2, "t3": t3, "z": z}


def build_three_state_potts_free_boundary_model(max_level: int = 6) -> tuple[LoopModel, dict[str, sp.Expr]]:
    """Free-boundary Potts action for ``M0 = X0 + X1 + X2``.

    Taking ``M1 = X1`` and ``M2 = X2`` gives ``X0 = M0 - M1 - M2``.
    Exchanging nodes 1 and 2 preserves both the action and the insertion.
    The correlator reduction uses the full S3 symmetry in the X variables.
    """
    x_matrices = matrix_symbols("X", 3)
    matrices = matrix_symbols("M", 3)
    t2, t3, z = sp.symbols("t2 t3 z")
    x_action = _potts_cubic_action(x_matrices, t2, t3)
    x_to_m = {
        x_matrices[0]: matrices[0] - matrices[1] - matrices[2],
        x_matrices[1]: matrices[1],
        x_matrices[2]: matrices[2],
    }
    model = create_loop_model(
        sp.expand(x_action.xreplace(x_to_m)),
        matrices,
        max_level,
        matrix_indices=(0, 1, 2),
        resolvent_index=0,
        spectral_parameter=z,
    )
    return model, {"t2": t2, "t3": t3, "z": z}


def build_three_state_potts_weighted_boundary_model(max_level: int = 6) -> tuple[LoopModel, dict[str, sp.Expr]]:
    """Fixed Potts action rewritten for the resolvent of ``M0 = X0 + (X1 + X2)/2``.

    The companions are the S3 images ``Mi = Xi + (Xj + Xk)/2`` of the target
    combination, so the transformed action keeps the full S3 Potts symmetry:
    the transform matrix ``(I + J)/2`` (``J`` all-ones) commutes with index
    permutations and is invertible, ``Xi = (4*Mi - M0 - M1 - M2)/2``. In
    particular the exchange of nodes 1 and 2 fixes the resolvent node, so the
    symmetry reduction shrinks resolvent orbits as well as correlator orbits.
    """
    x_matrices = matrix_symbols("X", 3)
    matrices = matrix_symbols("M", 3)
    t2, t3, z = sp.symbols("t2 t3 z")
    x_action = _potts_cubic_action(x_matrices, t2, t3)
    x_to_m = {
        x_matrices[0]: (3 * matrices[0] - matrices[1] - matrices[2]) / 2,
        x_matrices[1]: (-matrices[0] + 3 * matrices[1] - matrices[2]) / 2,
        x_matrices[2]: (-matrices[0] - matrices[1] + 3 * matrices[2]) / 2,
    }
    model = create_loop_model(
        sp.expand(x_action.xreplace(x_to_m)),
        matrices,
        max_level,
        matrix_indices=(0, 1, 2),
        resolvent_index=0,
        spectral_parameter=z,
    )
    return model, {"t2": t2, "t3": t3, "z": z}


def three_state_potts_parameter_sample(params: dict[str, sp.Expr]) -> dict[sp.Symbol, sp.Expr]:
    return {params["t2"]: sp.Integer(2), params["t3"]: sp.Rational(3, 2)}


def _potts_x_basis_problem_reduction(
    weights: dict[int, dict[int, sp.Rational]],
    model: LoopModel,
    resolvent_equations: list[sp.Expr],
    correlator_equations: list[sp.Expr],
    unknown_vars: list[sp.Symbol],
) -> ProblemReductionResult:
    """Expand M-correlators of ``Mi = sum_j weights[i][j] Xj`` in the S3-orbit X basis."""
    from itertools import permutations as iter_permutations

    from ..correlator_basis import expand_correlators_to_reference_basis
    from ..variables import canonical_variable_sort, expression_loop_symbols, parse_loop_symbol

    s3 = [dict(zip((0, 1, 2), image, strict=True)) for image in iter_permutations((0, 1, 2))]
    correlator_unknowns_before = [
        var for var in unknown_vars if (parsed := parse_loop_symbol(var)) is not None and parsed[0] == "p"
    ]
    correlator_unknown_set = set(correlator_unknowns_before)
    resolvent_unknowns = [var for var in unknown_vars if var not in correlator_unknown_set]

    all_equations = list(resolvent_equations) + list(correlator_equations)
    rewritten, rules = expand_correlators_to_reference_basis(
        all_equations,
        weights,
        s3,
        source_base=model.correlator_symbol,
        target_base="q",
    )
    new_resolvent_equations = rewritten[: len(resolvent_equations)]
    new_correlator_equations = rewritten[len(resolvent_equations) :]
    reference_correlators = canonical_variable_sort(expression_loop_symbols(rewritten, ["q"]))
    diagnostics = {
        "kind": "correlator_basis_change",
        "reference_basis": "S3-orbit X-correlators (base q)",
        "rule_count": len(rules),
        "correlator_unknowns_before": len(correlator_unknowns_before),
        "correlator_unknowns_after": len(reference_correlators),
        "sample_rules": {
            str(lhs): str(rhs) for lhs, rhs in list(rules.items())[:3]
        },
    }
    return ProblemReductionResult(
        resolvent_equations=new_resolvent_equations,
        correlator_equations=new_correlator_equations,
        unknown_variables=list(resolvent_unknowns) + list(reference_correlators),
        diagnostics=diagnostics,
    )


def make_potts_x_basis_problem_reduction(
    weights: dict[int, dict[int, sp.Rational]],
):
    """Return a reduction to S3-orbit X-correlators for the given forward weights."""

    def reduction(
        model: LoopModel,
        resolvent_equations: list[sp.Expr],
        correlator_equations: list[sp.Expr],
        unknown_vars: list[sp.Symbol],
    ) -> ProblemReductionResult:
        return _potts_x_basis_problem_reduction(
            weights, model, resolvent_equations, correlator_equations, unknown_vars
        )

    return reduction


#: Forward transform for the free boundary, with ``M1 = X1`` and ``M2 = X2``.
THREE_STATE_POTTS_FREE_WEIGHTS: dict[int, dict[int, sp.Rational]] = {
    0: {0: sp.Integer(1), 1: sp.Integer(1), 2: sp.Integer(1)},
    1: {1: sp.Integer(1)},
    2: {2: sp.Integer(1)},
}


#: Forward weights ``M = W X``, inverse to each model's substitution for X.
#: These insertions share an S3-symmetric measure. At the default levels the
#: fourth free orbit is ``q__0_1_0_1`` for fixed and ``q__0_1_0_2`` for mixed
#: and weighted boundaries.
THREE_STATE_POTTS_POTTS_X_WEIGHTS: dict[str, dict[int, dict[int, sp.Rational]]] = {
    "three_state_potts": {
        0: {0: sp.Integer(1)},
        1: {1: sp.Integer(1)},
        2: {2: sp.Integer(1)},
    },
    "three_state_potts_mixed_boundary": {
        0: {0: sp.Integer(1), 1: sp.Integer(1)},
        1: {1: sp.Integer(1), 2: sp.Integer(1)},
        2: {0: sp.Integer(1), 2: sp.Integer(1)},
    },
    "three_state_potts_weighted_boundary": {
        0: {0: sp.Integer(1), 1: sp.Rational(1, 2), 2: sp.Rational(1, 2)},
        1: {0: sp.Rational(1, 2), 1: sp.Integer(1), 2: sp.Rational(1, 2)},
        2: {0: sp.Rational(1, 2), 1: sp.Rational(1, 2), 2: sp.Integer(1)},
    },
}


def three_state_potts_free_boundary_problem_reduction(
    model: LoopModel,
    resolvent_equations: list[sp.Expr],
    correlator_equations: list[sp.Expr],
    unknown_vars: list[sp.Symbol],
) -> ProblemReductionResult:
    """Apply S3 symmetry to the free-boundary correlators and resolvent.

    The insertion ``1/(z - M0)`` is invariant under all permutations of the
    X variables. Hence each ``<tr Xi/(z - M0)>`` is one third of the sum
    ``<tr M0/(z - M0)> = z*omega - 1``. Substituting this identity for
    ``omega__1`` and ``omega__2`` removes a common factor that would make
    pairwise resultants vanish at the default levels.
    """
    omega = loop_symbol(model.resolvent_symbol)
    single_letter_value = (model.spectral_parameter * omega - 1) / 3
    resolvent_rules = {
        loop_symbol(model.resolvent_symbol, (index,)): single_letter_value for index in (1, 2)
    }
    resolvent_equations = [sp.expand(equation.xreplace(resolvent_rules)) for equation in resolvent_equations]
    correlator_equations = [sp.expand(equation.xreplace(resolvent_rules)) for equation in correlator_equations]
    unknown_vars = [var for var in unknown_vars if var not in resolvent_rules]
    reduction = _potts_x_basis_problem_reduction(
        THREE_STATE_POTTS_FREE_WEIGHTS,
        model,
        resolvent_equations,
        correlator_equations,
        unknown_vars,
    )
    diagnostics = dict(reduction.diagnostics)
    diagnostics["resolvent_identity_rules"] = {str(key): str(value) for key, value in resolvent_rules.items()}
    return ProblemReductionResult(
        resolvent_equations=reduction.resolvent_equations,
        correlator_equations=reduction.correlator_equations,
        unknown_variables=reduction.unknown_variables,
        diagnostics=diagnostics,
    )


def build_generic_cubic_two_matrix_model(max_level: int = 5) -> tuple[LoopModel, dict[str, sp.Expr]]:
    q, r = sp.symbols("Q R")
    alpha, beta, gamma, a, b, d, e, z = sp.symbols("alpha beta gamma a b d e z")
    denominator = alpha * beta - gamma**2
    action = (alpha * q**2 + beta * r**2 - 2 * gamma * q * r) / (2 * denominator)
    action += -(a * q**3 + 3 * b * q**2 * r + 3 * d * q * r**2 + e * r**3) / 3
    model = create_loop_model(
        action,
        (q, r),
        max_level,
        matrix_indices=(0, 1),
        resolvent_index=0,
        spectral_parameter=z,
    )
    return model, {
        "alpha": alpha,
        "beta": beta,
        "gamma": gamma,
        "a": a,
        "b": b,
        "d": d,
        "e": e,
        "z": z,
    }


def generic_cubic_two_matrix_parameter_sample(params: dict[str, sp.Expr]) -> dict[sp.Symbol, sp.Expr]:
    return {
        params["alpha"]: sp.Integer(3),
        params["beta"]: sp.Integer(5),
        params["gamma"]: sp.Integer(1),
        params["a"]: sp.Rational(2, 3),
        params["b"]: sp.Rational(1, 5),
        params["d"]: sp.Rational(-1, 7),
        params["e"]: sp.Rational(3, 11),
    }


# Former name, still imported by the mixed-boundary symbolic verification scripts.
make_potts_x_basis_problem_transform = make_potts_x_basis_problem_reduction


__all__ = [
    "THREE_STATE_POTTS_FREE_WEIGHTS",
    "THREE_STATE_POTTS_POTTS_X_WEIGHTS",
    "_potts_x_basis_problem_reduction",
    "make_potts_x_basis_problem_reduction",
    "make_potts_x_basis_problem_transform",
    "build_three_state_potts_model",
    "build_three_state_potts_free_boundary_model",
    "build_three_state_potts_mixed_boundary_model",
    "build_three_state_potts_nonidentical_cubic_model",
    "build_three_state_potts_quartic_node_model",
    "build_three_state_potts_weighted_boundary_model",
    "three_state_potts_free_boundary_problem_reduction",
    "three_state_potts_parameter_sample",
    "three_state_potts_nonidentical_cubic_parameter_sample",
    "three_state_potts_quartic_node_parameter_sample",
    "build_generic_cubic_two_matrix_model",
    "generic_cubic_two_matrix_parameter_sample",
]
