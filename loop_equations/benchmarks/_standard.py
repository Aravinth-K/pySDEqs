from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from functools import partial
from time import perf_counter
from typing import Any

import sympy as sp

from ..model import LoopModel
from ..results import SpectralCurveResult
from ..solver import (
    FinalEliminationOptions,
    ResolventClosureOptions,
    SpectralCurveOptions,
    solve_spectral_curve,
)
from ..variables import loop_symbol
from ._preparation import (
    ProblemReductionHook,
    ProblemReductionResult,
    build_exact_model,
    prepare_benchmark_problem,
)
from ._reporting import solver_checkpoint


def _empty_parameter_sample(params: dict[str, sp.Expr]) -> dict[sp.Symbol, sp.Expr]:
    return {}


@dataclass(frozen=True)
class RunDependentReduction:
    """A reduction that also needs the run's generation levels and coupling sample.

    Calling it directly uses the wrapped reduction's defaults, as for a
    four-argument problem reduction.
    """

    apply: Callable[..., ProblemReductionResult]

    def __call__(self, *args: Any, **kwargs: Any) -> ProblemReductionResult:
        return self.apply(*args, **kwargs)


@dataclass(frozen=True)
class LoopEquationBenchmarkSpec:
    """Model builder, parameter sample, reporting hook and defaults for a benchmark."""

    model_name: str
    build_model: Callable[[int], tuple[LoopModel, dict[str, sp.Expr]]]
    parameter_sample: Callable[[dict[str, sp.Expr]], dict[sp.Symbol, sp.Expr]] = _empty_parameter_sample
    attach_curve_fields: Callable[..., None] | None = None
    extra_metadata: dict[str, Any] = field(default_factory=dict)
    force_numeric_final_parameters: bool = False
    symbolic_parameter_description: str = "model parameters remain symbolic"
    default_resolvent_level: int = 3
    default_correlator_level: int = 2
    #: Reduce by the model's node-permutation symmetry upfront (``prepare_loop_problem``).
    default_use_symmetry: bool = True
    default_symbolic_parameters: bool = False
    #: Optional exact reduction of the generated problem before solving, e.g. a
    #: correlator basis change. Its diagnostics are recorded as
    #: ``result["problem_reduction"]``.
    problem_reduction: ProblemReductionHook | None = None
    #: Defer these resolvent word lengths to final elimination. This limits
    #: the size of rational expressions introduced during closure.
    closure_protect_resolvent_levels: tuple[int, ...] | None = None
    #: Use FLINT substitution with symbolic couplings. The nonidentical
    #: cubic benchmark uses this route for the six-coupling polynomial.
    use_substitution_solver: bool = False
    #: For final elimination, call the model-specific solver on the reduced
    #: inputs. It receives the model, equations, unknowns, parameters, sample,
    #: protection levels and progress callback as keyword arguments and returns
    #: ``(SpectralCurveResult, diagnostics_dict)``.
    custom_final_elimination: Callable[..., tuple[SpectralCurveResult, dict[str, Any]]] | None = None
    #: Companion benchmark for numeric requests to a symbolic-only solver.
    numeric_final_alternative: str | None = None


def benchmark_solve_options(
    parameter_substitution: dict[sp.Symbol, sp.Expr] | None,
    protect_resolvent_levels: tuple[int, ...] | None,
    *,
    final_eliminate: bool,
    progress_callback: Any = None,
    equation_source: str = "PostClosureEquations",
    linear_pre_eliminate: bool = False,
    checkpoint_path: str | None = None,
) -> SpectralCurveOptions:
    """Set options for a prepared benchmark problem.

    Preparation has already handled symmetry. The standard curve solve
    uses protected closure and passes the post-closure equations to the
    full elimination strategy. With ``final_eliminate=False`` the solver
    stops after closure.
    """
    return SpectralCurveOptions(
        parameter_substitution_rules=parameter_substitution,
        progress_callback=progress_callback,
        checkpoint_path=checkpoint_path,
        closure=ResolventClosureOptions(protect_resolvent_levels=protect_resolvent_levels),
        final_elimination=FinalEliminationOptions(
            stop_before_eliminate=not final_eliminate,
            linear_pre_eliminate=linear_pre_eliminate,
            equation_source=equation_source,
            simplify_result=False,
        ),
        simplify_intermediate=False,
    )


def _string_keyed_parameter_payload(rules: dict[sp.Symbol, sp.Expr]) -> dict[str, sp.Expr]:
    return {str(key): value for key, value in rules.items()}


def _workflow(
    *,
    run_solver: bool,
    final_eliminate: bool,
    numeric_final_parameters: bool,
) -> str:
    if final_eliminate:
        parameter_prefix = "numeric_parameter" if numeric_final_parameters else "symbolic_parameter"
        return f"{parameter_prefix}_protected_closure_spectral_curve"
    if run_solver:
        return "linear_checkpoint"
    return "generation"


def _final_curve_source(
    final_eliminate: bool,
    parameter_values: dict[sp.Symbol, sp.Expr] | None,
) -> str | None:
    if not final_eliminate:
        return None
    return (
        "post_closure_numeric_parameter_elimination"
        if parameter_values is not None
        else "post_closure_symbolic_parameter_elimination"
    )


def _parameter_mode(
    *,
    final_eliminate: bool,
    parameter_values: dict[sp.Symbol, sp.Expr] | None,
    symbolic_parameters: bool,
) -> str:
    if final_eliminate and parameter_values is not None:
        return "numeric_potential_coefficients_for_spectral_curve"
    if symbolic_parameters:
        return "symbolic_potential_coefficients"
    return "numeric_potential_coefficients"


def run_loop_equation_benchmark(
    spec: LoopEquationBenchmarkSpec,
    *,
    max_level: int | None = None,
    resolvent_level: int | None = None,
    correlator_level: int | None = None,
    run_solver: bool = False,
    final_eliminate: bool = False,
    use_symmetry: bool | None = None,
    symbolic_parameters: bool | None = None,
    final_linear_pre_eliminate: bool = False,
    use_substitution_solver: bool | None = None,
    progress_callback: Any = None,
    checkpoint_path: str | None = None,
) -> dict[str, Any]:
    """Generate equations and optionally compute a checkpoint or spectral curve.

    Unset options inherit the benchmark defaults. Numeric runs specialize
    the potential coefficients and keep the spectral parameter symbolic.
    The runner raises ``max_level`` to the exact generation horizon when
    necessary and honors larger values.
    """
    resolvent_level = spec.default_resolvent_level if resolvent_level is None else resolvent_level
    correlator_level = spec.default_correlator_level if correlator_level is None else correlator_level
    use_symmetry = spec.default_use_symmetry if use_symmetry is None else use_symmetry
    symbolic_parameters = spec.default_symbolic_parameters if symbolic_parameters is None else symbolic_parameters
    use_substitution_solver = (
        spec.use_substitution_solver if use_substitution_solver is None else use_substitution_solver
    )
    # Substitution keeps the potential couplings symbolic even when the
    # benchmark normally specializes them for final elimination.
    if use_substitution_solver and final_eliminate:
        symbolic_parameters = True
    elif final_eliminate and spec.force_numeric_final_parameters:
        symbolic_parameters = False
    elif (
        final_eliminate and spec.custom_final_elimination is not None
        and not symbolic_parameters and spec.numeric_final_alternative is not None
    ):
        raise ValueError(
            f"{spec.model_name} requires symbolic potential coefficients for its custom final elimination. "
            f"Use {spec.numeric_final_alternative} for numeric couplings."
        )
    run_solver = run_solver or final_eliminate

    total_start = perf_counter()
    model, params, max_level = build_exact_model(
        spec.build_model, resolvent_level, correlator_level, max_level
    )

    parameter_sample = spec.parameter_sample(params)
    parameter_sample_payload = _string_keyed_parameter_payload(parameter_sample)
    parameter_values = parameter_sample if run_solver and not symbolic_parameters else None

    reduction = spec.problem_reduction
    if isinstance(reduction, RunDependentReduction):
        reduction = partial(
            reduction.apply,
            resolvent_level=resolvent_level,
            correlator_level=correlator_level,
            parameter_substitution=parameter_values if parameter_values is not None else {},
        )
    problem = prepare_benchmark_problem(
        model, resolvent_level, correlator_level,
        for_solver=run_solver,
        use_symmetry=use_symmetry,
        problem_reduction=reduction,
    )

    result: dict[str, Any] = {
        "model": spec.model_name,
        **spec.extra_metadata,
        "max_level": max_level,
        "resolvent_level": resolvent_level,
        "correlator_level": correlator_level,
        "use_symmetry": use_symmetry,
        "symbolic_parameters": symbolic_parameters,
        "parameter_mode": _parameter_mode(
            final_eliminate=final_eliminate,
            parameter_values=parameter_values,
            symbolic_parameters=symbolic_parameters,
        ),
        "potential_parameter_substitution": parameter_sample_payload,
        "closure_mode": "exact",
        "workflow": _workflow(
            run_solver=run_solver,
            final_eliminate=final_eliminate,
            numeric_final_parameters=parameter_values is not None,
        ),
        "generation": {
            "resolvent_count": problem.resolvent_generation.unique_equation_count,
            "correlator_count": problem.correlator_generation.unique_equation_count,
            "raw_resolvent_count": problem.resolvent_generation.raw_equation_count,
            "raw_correlator_count": problem.correlator_generation.raw_equation_count,
            "seconds": problem.generation_seconds,
        },
    }
    if run_solver and parameter_values is None and parameter_sample_payload:
        # A symbolic solve may use this sample for factor selection or
        # verification. It is not a substitution in the reported polynomial.
        result["potential_parameter_sample"] = parameter_sample_payload
        result["potential_parameter_substitution"] = {}

    if run_solver:
        if problem.reduction_data is not None:
            result["problem_reduction"] = problem.reduction_data

        solver_start = perf_counter()
        custom_endgame = use_substitution_solver or spec.custom_final_elimination is not None
        if checkpoint_path is not None and final_eliminate and custom_endgame:
            warnings.warn(
                f"checkpoint_path is ignored for {spec.model_name!r}: stage checkpoints are only "
                "written by the standard solve, not by the substitution solver or a "
                "benchmark-owned final elimination",
                stacklevel=2,
            )
        if use_substitution_solver and final_eliminate:
            # Retain the levelwise solution for the checkpoint and supply the
            # polynomial selected by the substitution solver.
            from ..solver.flint_substitution import solve_spectral_curve_by_substitution

            coupling_symbols = [symbol for key, symbol in params.items() if key != "z"]
            substitution_result, solver_data = solve_spectral_curve_by_substitution(
                problem.resolvent_equations,
                problem.correlator_equations,
                problem.unknown_variables,
                loop_symbol(model.resolvent_symbol),
                keep_symbols=[params["z"], *coupling_symbols],
                spectral_parameter=params["z"],
                coupling_sample=parameter_sample,
                protect_resolvent_levels=spec.closure_protect_resolvent_levels,
                return_levelwise=True,
                progress_callback=progress_callback,
            )
            solver_data = replace(
                solver_data,
                spectral_polynomial=substitution_result.spectral_polynomial,
                stop_before_final_eliminate=False,
            )
            result["substitution_solver"] = {
                **substitution_result.diagnostics,
                "free_moduli": [str(modulus) for modulus in substitution_result.free_moduli],
                "leftover_resolvents": [
                    str(symbol) for symbol in substitution_result.diagnostics.get("leftover_resolvents", [])
                ],
            }
        elif spec.custom_final_elimination is not None and final_eliminate:
            solver_data, custom_diagnostics = spec.custom_final_elimination(
                model=model,
                resolvent_equations=problem.resolvent_equations,
                correlator_equations=problem.correlator_equations,
                unknown_variables=problem.unknown_variables,
                params=params,
                parameter_sample=parameter_sample,
                protect_resolvent_levels=spec.closure_protect_resolvent_levels,
                progress_callback=progress_callback,
            )
            result["custom_final_elimination"] = custom_diagnostics
        else:
            solver_data = solve_spectral_curve(
                problem.resolvent_equations,
                problem.correlator_equations,
                problem.unknown_variables,
                loop_symbol(model.resolvent_symbol),
                options=benchmark_solve_options(
                    parameter_values,
                    spec.closure_protect_resolvent_levels,
                    final_eliminate=final_eliminate,
                    progress_callback=progress_callback,
                    # A solver-only checkpoint run uses the unprotected closure.
                    equation_source="PostClosureEquations" if final_eliminate else "EquationsForSpectral",
                    linear_pre_eliminate=final_linear_pre_eliminate,
                    checkpoint_path=checkpoint_path,
                ),
            )
        solver_seconds = perf_counter() - solver_start

        checkpoint = solver_checkpoint(
            problem, solver_data,
            seconds=solver_seconds,
            final_linear_pre_eliminate=final_linear_pre_eliminate,
            parameter_substitution=(
                _string_keyed_parameter_payload(parameter_values)
                if parameter_values is not None
                else spec.symbolic_parameter_description
            ),
            final_curve_source=_final_curve_source(
                final_eliminate=final_eliminate,
                parameter_values=parameter_values,
            ),
        )
        result["solver_checkpoint"] = checkpoint
        if final_eliminate and spec.attach_curve_fields is not None:
            spec.attach_curve_fields(
                checkpoint,
                spectral_polynomial=solver_data.spectral_polynomial,
                params=params,
                parameter_sample=parameter_sample,
                symbolic_parameters=parameter_values is None,
            )

    result["total_seconds"] = perf_counter() - total_start
    return result


__all__ = [
    "LoopEquationBenchmarkSpec",
    "ProblemReductionHook",
    "ProblemReductionResult",
    "run_loop_equation_benchmark",
]
