"""Potts resolvents of ``M0 = X0 + a*(w1*X1 + w2*X2)``.

Both families start at the fixed insertion for ``a = 0``. At ``a = 1``,
weights ``(1, 1)`` give a free boundary and ``(1, 0)`` a mixed boundary.
With ``M1 = X1`` and ``M2 = X2`` the change of variables has determinant
one and its inverse is polynomial in ``a``.

The measure in the X variables is independent of the boundary weight.
We can therefore solve the correlator equations at a generic numerical
weight and substitute those rules before eliminating resolvents.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from time import perf_counter
from typing import Any

import sympy as sp

from ..model import LoopModel, create_loop_model, matrix_symbols
from ..solver import solve_correlator_sector, solve_spectral_curve
from ..variables import loop_symbol
from ._common import curve_degrees
from ._models import _potts_cubic_action, _potts_x_basis_problem_reduction
from ._preparation import ProblemReductionResult, build_exact_model, prepare_benchmark_problem
from ._standard import benchmark_solve_options

#: Resolvent / correlator generation levels of both families.
DEFAULT_RESOLVENT_LEVEL = 4
DEFAULT_CORRELATOR_LEVEL = 3
#: Weight used to compute the X-correlator rules.
DEFAULT_CORRELATOR_RULE_SAMPLE = sp.Integer(3)
#: Sample Potts couplings (``_potts_cubic_action`` convention ``(t2-1)/2``).
SAMPLE_T2 = sp.Integer(2)
SAMPLE_T3 = sp.Rational(3, 2)
#: Free S3-orbit X-correlators at the registered levels.
EXPECTED_MODULI = ("q__0", "q__0_1", "q__0_1_2", "q__0_1_0_2")


def as_weight(a: sp.Expr | int | str) -> sp.Expr:
    """Convert a weight to an exact SymPy expression."""
    if isinstance(a, sp.Expr):
        return a
    return sp.nsimplify(a)


@dataclass
class PottsBoundaryFamilySolution:
    """Output of a boundary-family solve (``solve_*_boundary_curve``)."""

    weight: sp.Expr
    spectral_polynomial: sp.Expr | None
    node_symmetry_applied: bool
    post_symmetry_resolvent_count: int
    post_symmetry_correlator_count: int
    problem_reduction: dict[str, Any]
    params: dict[str, sp.Symbol]
    omega: sp.Symbol
    solver_data: Any
    seconds: float
    #: Diagnostics from interpolation for symbolic mixed-boundary weights.
    endgame: dict[str, Any] | None = None

    @property
    def moduli(self) -> list[str]:
        if self.spectral_polynomial is None:
            return []
        return sorted(
            str(s)
            for s in self.spectral_polynomial.free_symbols
            if str(s).startswith(("p__", "q__"))
        )

    def degrees(self) -> dict[str, int | None]:
        poly = self.spectral_polynomial
        if poly is None:
            return {"omega": None, "z": None}
        degrees = curve_degrees(poly)
        return {"omega": degrees.get(self.omega, 0), "z": degrees.get(self.params["z"], 0)}


@dataclass(frozen=True)
class _FamilyProblem:
    """A family member's generated, symmetry-reduced and basis-changed problem."""

    weight: sp.Expr
    model: LoopModel
    params: dict[str, sp.Symbol]
    omega: sp.Symbol
    resolvent_equations: list[sp.Expr]
    correlator_equations: list[sp.Expr]
    unknown_variables: list[sp.Symbol]
    reduction_data: dict[str, Any]
    node_symmetry_applied: bool


def presubstitute_correlator_rules(
    resolvent_equations: list[sp.Expr],
    unknown_variables: list[sp.Symbol],
    rules: dict[sp.Symbol, sp.Expr],
) -> tuple[list[sp.Expr], list[sp.Symbol]]:
    """Substitute X-correlator rules and remove the corresponding unknowns."""
    return (
        [sp.expand(equation.xreplace(rules)) for equation in resolvent_equations],
        [var for var in unknown_variables if var not in rules],
    )


@dataclass(frozen=True)
class PottsBoundaryFamily:
    """``M0 = X0 + a*(w1*X1 + w2*X2)`` with sparse companions ``M1 = X1``, ``M2 = X2``."""

    #: ``(w1, w2)``: row 0 of ``T`` is ``(1, a*w1, a*w2)``; ``(1, 1)`` or ``(1, 0)``.
    companion_weights: tuple[int, int]

    def __post_init__(self) -> None:
        if self.companion_weights not in ((1, 1), (1, 0)):
            raise ValueError(f"unsupported companion weights {self.companion_weights}")

    def weights(self, a: sp.Expr | int | str) -> dict[int, dict[int, sp.Expr]]:
        """Forward weights ``M_i = sum_j W[i][j] X_j``."""
        a = as_weight(a)
        row0 = {0: sp.Integer(1), 1: a, 2: a} if self.companion_weights[1] else {0: sp.Integer(1), 1: a}
        return {0: row0, 1: {1: sp.Integer(1)}, 2: {2: sp.Integer(1)}}

    def build_model(self, a: sp.Expr | int | str, max_level: int) -> tuple[LoopModel, dict[str, sp.Symbol]]:
        """The cubic Potts X-action rewritten in the ``M`` letters (polynomial in ``a``)."""
        a = as_weight(a)
        w1, w2 = self.companion_weights
        x_matrices = matrix_symbols("X", 3)
        matrices = matrix_symbols("M", 3)
        t2, t3, z = sp.symbols("t2 t3 z")
        x_action = _potts_cubic_action(x_matrices, t2, t3)
        inverse = sp.Matrix([[1, -a * w1, -a * w2], [0, 1, 0], [0, 0, 1]])  # T^-1, polynomial in a
        x_to_m = {x_matrices[i]: sum(inverse[i, j] * matrices[j] for j in range(3)) for i in range(3)}
        model = create_loop_model(
            sp.expand(x_action.xreplace(x_to_m)),
            matrices,
            max_level,
            matrix_indices=(0, 1, 2),
            resolvent_index=0,
            spectral_parameter=z,
        )
        return model, {"t2": t2, "t3": t3, "z": z}

    def problem_reduction(self, a: sp.Expr | int | str):
        """Expand M-correlators in S3-orbit X-correlators by trace linearity.

        The resolvent words remain in the M variables.
        """
        weights = self.weights(a)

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

    def prepared_problem(
        self,
        a: sp.Expr | int | str,
        *,
        resolvent_level: int = DEFAULT_RESOLVENT_LEVEL,
        correlator_level: int = DEFAULT_CORRELATOR_LEVEL,
        apply_correlator_basis: bool = True,
    ) -> _FamilyProblem:
        """Generate at the exact horizon, reduce by upfront symmetry, change the correlator basis."""
        a = as_weight(a)
        model, params, _ = build_exact_model(
            lambda horizon: self.build_model(a, horizon), resolvent_level, correlator_level
        )
        prepared = prepare_benchmark_problem(
            model, resolvent_level, correlator_level,
            problem_reduction=self.problem_reduction(a) if apply_correlator_basis else None,
        )
        reduction_data = dict(prepared.reduction_data or {})
        reduction_data["applied"] = bool(apply_correlator_basis)
        return _FamilyProblem(
            weight=a,
            model=model,
            params=params,
            omega=loop_symbol(model.resolvent_symbol),
            resolvent_equations=prepared.resolvent_equations,
            correlator_equations=prepared.correlator_equations,
            unknown_variables=prepared.unknown_variables,
            reduction_data=reduction_data,
            node_symmetry_applied=bool(prepared.symmetry and prepared.symmetry.diagnostics["applied"]),
        )

    def correlator_rules(
        self,
        a_numeric: sp.Expr = DEFAULT_CORRELATOR_RULE_SAMPLE,
        *,
        resolvent_level: int = DEFAULT_RESOLVENT_LEVEL,
        correlator_level: int = DEFAULT_CORRELATOR_LEVEL,
        parameter_substitution: dict[sp.Symbol, sp.Expr] | None = None,
    ) -> dict[sp.Symbol, sp.Expr]:
        """Compute and cache X-correlator rules at a generic weight.

        The rules depend on the couplings and generation levels.
        ``parameter_substitution=None`` selects ``t2=2, t3=3/2``.
        An empty dictionary keeps both couplings symbolic.
        """
        if parameter_substitution is None:
            parameter_substitution = {sp.Symbol("t2"): SAMPLE_T2, sp.Symbol("t3"): SAMPLE_T3}
        substitution_key = tuple(sorted(parameter_substitution.items(), key=lambda pair: str(pair[0])))
        return dict(
            _cached_correlator_rules(
                self, as_weight(a_numeric), resolvent_level, correlator_level, substitution_key
            )
        )

    def presolved_problem_reduction(
        self,
        model: LoopModel,
        resolvent_equations: list[sp.Expr],
        correlator_equations: list[sp.Expr],
        unknown_vars: list[sp.Symbol],
        *,
        resolvent_level: int = DEFAULT_RESOLVENT_LEVEL,
        correlator_level: int = DEFAULT_CORRELATOR_LEVEL,
        parameter_substitution: dict[sp.Symbol, sp.Expr] | None = None,
    ) -> ProblemReductionResult:
        """Apply the S3 basis change and substitute the X-correlator rules.

        At the default levels this leaves four free correlators. The solver
        receives only the resolvent equations, which remain polynomial in ``a``.
        """
        reduction = self.problem_reduction(sp.Symbol("a"))(
            model, resolvent_equations, correlator_equations, unknown_vars
        )
        rules = self.correlator_rules(
            resolvent_level=resolvent_level, correlator_level=correlator_level,
            parameter_substitution=parameter_substitution,
        )
        resolvent, unknowns = presubstitute_correlator_rules(
            reduction.resolvent_equations, reduction.unknown_variables, rules
        )
        diagnostics = dict(reduction.diagnostics)
        diagnostics["presolved_correlator_rule_count"] = len(rules)
        diagnostics["presolved_correlator_note"] = (
            "The X-correlator rules are independent of a. Substitution leaves only "
            "the resolvent equations, polynomial in a."
        )
        return ProblemReductionResult(
            resolvent_equations=resolvent,
            correlator_equations=[],
            unknown_variables=unknowns,
            diagnostics=diagnostics,
        )

    def solve(
        self,
        a: sp.Expr | int | str,
        *,
        resolvent_level: int = DEFAULT_RESOLVENT_LEVEL,
        correlator_level: int = DEFAULT_CORRELATOR_LEVEL,
        protect_resolvent_levels: tuple[int, ...] | None = (1, 2),
        final_eliminate: bool = True,
        apply_correlator_basis: bool = True,
        correlator_rules: dict[sp.Symbol, sp.Expr] | None = None,
        parameter_substitution: dict[sp.Symbol, sp.Expr] | None = None,
        progress_callback: Any = None,
        symbolic_weight_endgame: Any = None,
    ) -> PottsBoundaryFamilySolution:
        """Solve at a numeric or symbolic boundary weight.

        By default, use S3-orbit X-correlators and defer resolvents of levels
        1 and 2 to final elimination. Substituting ``omega__1`` earlier can
        introduce a common factor and yield a linear candidate.

        For symbolic ``a`` the default basis change also computes and applies
        :meth:`correlator_rules` before closure. Callers can supply those rules
        for the same levels and couplings. A nonempty rule map replaces the
        correlator sector, so it must cover the required relations.

        For a symbolic weight, ``symbolic_weight_endgame`` can replace the final
        elimination. It accepts the post-closure equations, ``omega``, ``z``,
        ``a`` and the progress callback and returns ``(curve, diagnostics)``.
        """
        start = perf_counter()
        problem = self.prepared_problem(
            a,
            resolvent_level=resolvent_level,
            correlator_level=correlator_level,
            apply_correlator_basis=apply_correlator_basis,
        )
        a = problem.weight
        resolvent_equations = problem.resolvent_equations
        correlator_equations = problem.correlator_equations
        unknown_variables = problem.unknown_variables
        reduction_data = problem.reduction_data

        if correlator_rules is None and apply_correlator_basis and a.free_symbols:
            correlator_rules = self.correlator_rules(
                resolvent_level=resolvent_level,
                correlator_level=correlator_level,
                parameter_substitution=parameter_substitution,
            )
        if correlator_rules:
            rule_map = dict(correlator_rules)
            resolvent_equations, unknown_variables = presubstitute_correlator_rules(
                resolvent_equations, unknown_variables, rule_map
            )
            correlator_equations = []
            reduction_data["presolved_correlator_rule_count"] = len(rule_map)

        substitution = parameter_substitution
        if substitution is None:
            substitution = {problem.params["t2"]: SAMPLE_T2, problem.params["t3"]: SAMPLE_T3}
        run_endgame = final_eliminate and bool(a.free_symbols) and symbolic_weight_endgame is not None
        solver_data = solve_spectral_curve(
            resolvent_equations,
            correlator_equations,
            unknown_variables,
            problem.omega,
            options=benchmark_solve_options(
                substitution,
                protect_resolvent_levels,
                final_eliminate=final_eliminate and not run_endgame,
                progress_callback=progress_callback,
            ),
        )
        spectral_polynomial = solver_data.spectral_polynomial
        endgame: dict[str, Any] | None = None
        if run_endgame:
            spectral_polynomial, endgame = symbolic_weight_endgame(
                solver_data.resolvent_closure.post_equations,
                problem.omega,
                problem.params["z"],
                a,
                progress_callback=progress_callback,
            )
        return PottsBoundaryFamilySolution(
            weight=a,
            spectral_polynomial=spectral_polynomial,
            node_symmetry_applied=problem.node_symmetry_applied,
            post_symmetry_resolvent_count=len(problem.resolvent_equations),
            post_symmetry_correlator_count=len(problem.correlator_equations),
            problem_reduction=reduction_data,
            params=problem.params,
            omega=problem.omega,
            solver_data=solver_data,
            seconds=perf_counter() - start,
            endgame=endgame,
        )


@lru_cache(maxsize=32)
def _cached_correlator_rules(
    family: PottsBoundaryFamily,
    a_numeric: sp.Expr,
    resolvent_level: int,
    correlator_level: int,
    substitution_key: tuple[tuple[sp.Symbol, sp.Expr], ...],
) -> tuple[tuple[sp.Symbol, sp.Expr], ...]:
    problem = family.prepared_problem(
        a_numeric, resolvent_level=resolvent_level, correlator_level=correlator_level
    )
    sector = solve_correlator_sector(
        problem.resolvent_equations,
        problem.correlator_equations,
        problem.unknown_variables,
        problem.omega,
        options=benchmark_solve_options(dict(substitution_key), (1, 2), final_eliminate=False),
    )
    return tuple((lhs, sp.expand(rhs)) for lhs, rhs in sector.rules)


__all__ = [
    "DEFAULT_CORRELATOR_LEVEL",
    "DEFAULT_CORRELATOR_RULE_SAMPLE",
    "DEFAULT_RESOLVENT_LEVEL",
    "EXPECTED_MODULI",
    "PottsBoundaryFamily",
    "PottsBoundaryFamilySolution",
    "SAMPLE_T2",
    "SAMPLE_T3",
    "as_weight",
    "presubstitute_correlator_rules",
]
