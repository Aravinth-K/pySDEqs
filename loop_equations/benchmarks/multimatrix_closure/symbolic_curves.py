"""Closed-form spectral curves ``P(z, omega; g)`` for the closing models.

Keeping the coupling ``g`` symbolic, the STANDARD resultant endgame closes these
NC models (the Potts-tuned FLINT substitution solver does not). The registered
quartic specs first apply the exact signed-sector zero rules. When the symbolic
resultant returns extra factors, the genuine curve is recovered by **anchored
factor-selection**: factor over the rationals and keep the factor whose degree
matches, and whose specialization at the numeric coupling sample agrees with, the
numerically-solved curve (where the discriminants are sharp).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from functools import lru_cache
from typing import Any

import sympy as sp

from ...solver.spectral import (
    CriticalLocusAnalysis,
    PlaneCurveDerivativeCriticalAnalysis,
    critical_locus_from_resolvent_curve,
    select_factor_by_numeric_anchor,
    solve_plane_curve_derivative_critical_point,
)
from ...variables import canonical_variable_sort, loop_symbol
from .._standard import LoopEquationBenchmarkSpec, run_loop_equation_benchmark


def symbolic_resolvent_curve(
    model: str | LoopEquationBenchmarkSpec,
    resolvent_level: int,
    correlator_level: int,
) -> sp.Expr | None:
    """Closed-form ``P(z, omega; g)`` for ``model`` at the given levels.

    Returns the genuine spectral polynomial (polynomial in the coupling ``g`` and
    the spectral parameter ``z``), or ``None`` if no factor of the symbolic
    eliminant matches the numerically-solved curve (e.g. the model does not close).
    Each curve costs two full benchmark solves (symbolic + numeric anchor), so
    curves of REGISTERED model names are memoized per process (the solve is
    deterministic); the critical-locus / critical-point helpers below reuse them.
    """
    if isinstance(model, str):
        return _registered_symbolic_resolvent_curve(model, resolvent_level, correlator_level)
    return _solve_symbolic_resolvent_curve(model, resolvent_level, correlator_level)


@lru_cache(maxsize=16)
def _registered_symbolic_resolvent_curve(name: str, resolvent_level: int, correlator_level: int) -> sp.Expr | None:
    # Keyed by name: specs carry dicts (extra_metadata) and are unhashable.
    from .._registry import BENCHMARKS

    return _solve_symbolic_resolvent_curve(BENCHMARKS[name], resolvent_level, correlator_level)


def _solve_symbolic_resolvent_curve(
    spec: LoopEquationBenchmarkSpec,
    resolvent_level: int,
    correlator_level: int,
) -> sp.Expr | None:
    z = sp.Symbol("z")
    omega = loop_symbol("omega")
    _, params = spec.build_model(1)
    coupling_sample = spec.parameter_sample(params)

    symbolic_spec = replace(spec, force_numeric_final_parameters=False, default_symbolic_parameters=True)
    symbolic = run_loop_equation_benchmark(
        symbolic_spec,
        resolvent_level=resolvent_level,
        correlator_level=correlator_level,
        final_eliminate=True,
        symbolic_parameters=True,
    )["solver_checkpoint"]["spectral_polynomial"]
    numeric = run_loop_equation_benchmark(
        spec,
        resolvent_level=resolvent_level,
        correlator_level=correlator_level,
        final_eliminate=True,
    )["solver_checkpoint"]["spectral_polynomial"]
    if symbolic is None or numeric is None:
        return None

    return select_factor_by_numeric_anchor(symbolic, numeric, coupling_sample, omega, spectral_parameter=z)


def symbolic_curve_degrees(curve: sp.Expr | None) -> dict[str, Any] | None:
    """Degrees of a symbolic curve in omega, z, and the coupling g (and term count)."""
    if curve is None:
        return None
    gens = (loop_symbol("omega"), sp.Symbol("z"), sp.Symbol("g"))
    expanded = sp.expand(curve)
    # One Poly over every symbol (moduli included): a single-generator sp.degree
    # pushes the other symbols into a slow coefficient domain.
    poly = sp.Poly(expanded, *gens, *canonical_variable_sort(expanded.free_symbols - set(gens)))
    degree_omega, degree_z, degree_g = poly.degree_list()[: len(gens)]
    return {
        "degree_omega": int(degree_omega),
        "degree_z": int(degree_z),
        "degree_g": int(degree_g),
        "terms": len(sp.Add.make_args(expanded)),
    }


def symbolic_curve_critical_locus(
    model: str | LoopEquationBenchmarkSpec,
    resolvent_level: int,
    correlator_level: int,
    *,
    parameters: Sequence[sp.Symbol] | None = None,
    target_parameter: sp.Symbol | None = None,
    substitutions: Mapping[sp.Symbol, sp.Expr] | None = None,
    branch_derivative_order: int = 1,
) -> CriticalLocusAnalysis | None:
    """Critical-locus projection for a closed-form multi-matrix symbolic curve.

    This is a convenience wrapper around
    :func:`critical_locus_from_resolvent_curve`. It computes the symbolic
    resolvent curve, then projects branch-point collisions to the retained
    parameter space. Free moduli remain as parameters unless the caller supplies
    ``substitutions``.
    """
    curve = symbolic_resolvent_curve(model, resolvent_level, correlator_level)
    if curve is None:
        return None
    z = sp.Symbol("z")
    omega = loop_symbol("omega")
    return critical_locus_from_resolvent_curve(
        curve,
        z,
        omega,
        parameters=parameters,
        target_parameter=target_parameter,
        substitutions=substitutions,
        branch_derivative_order=branch_derivative_order,
    )


def symbolic_curve_derivative_critical_point(
    model: str | LoopEquationBenchmarkSpec,
    resolvent_level: int,
    correlator_level: int,
    *,
    point_derivatives: Sequence[tuple[int, int]],
    parameter_values: Mapping[sp.Symbol, sp.Expr] | None = None,
    point_variables: Sequence[sp.Symbol] | None = None,
    sequential_derivatives: Sequence[tuple[tuple[int, int], sp.Symbol]] = (),
    solution_index: int = 0,
) -> PlaneCurveDerivativeCriticalAnalysis | None:
    """Solve prescribed derivative-vanishing equations on a symbolic curve.

    This is the notebook-style multicritical workflow: compute the closed-form
    curve for ``model`` and solve selected partial derivatives of ``P(z, omega)``
    for the curve point, coupling, and/or modulus variables. Free parameters not
    included in ``point_variables`` remain symbolic unless supplied through
    ``parameter_values``.
    """
    curve = symbolic_resolvent_curve(model, resolvent_level, correlator_level)
    if curve is None:
        return None
    z = sp.Symbol("z")
    omega = loop_symbol("omega")
    return solve_plane_curve_derivative_critical_point(
        curve,
        z,
        omega,
        parameter_values=parameter_values,
        point_derivatives=point_derivatives,
        point_variables=point_variables,
        sequential_derivatives=sequential_derivatives,
        solution_index=solution_index,
    )


__all__ = [
    "symbolic_curve_critical_locus",
    "symbolic_curve_degrees",
    "symbolic_curve_derivative_critical_point",
    "symbolic_resolvent_curve",
]
