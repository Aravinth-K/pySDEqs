"""Spectral-curve elimination split into single-responsibility modules.

This package replaces the former ``solver/spectral.py`` module. The public
entry points are re-exported here so every existing ``from .spectral import``
and ``loop_equations.solver.spectral`` import keeps resolving unchanged.
"""

from __future__ import annotations

from .candidate import _select_spectral_polynomial_candidate_from_eliminated, select_factor_by_numeric_anchor
from .critical import (
    CriticalLocusAnalysis,
    PlaneCurveDerivativeCriticalAnalysis,
    critical_locus_from_resolvent_curve,
    solve_plane_curve_derivative_critical_point,
)
from .curve import (
    PlaneCurveAffineNormalization,
    ResolventCurveAnalysis,
    affine_normalize_plane_curve,
    analyze_resolvent_curve,
    decaying_resolvent_moments,
    moduli_free_prefix,
    normalize_polynomial_leading_coefficient,
    omega_polynomial_to_g_curve,
)
from .eliminate import find_spectral_curve_polynomial_data
from .series import (
    FormalSeriesAnalysis,
    ParametrizedCurveSeriesConditions,
    QuadraticRadicalBasis,
    RationalParametrizationConditions,
    SingularityLineParametrization,
    parametrized_curve_first_variation_conditions,
    parametrized_curve_series_conditions,
    polynomial_coefficients_in_symbol,
    rational_parametrization_conditions,
    rational_parametrization_from_singularity,
    solve_formal_series,
)
from .sheets import (
    SheetAsymptotics,
    SheetExpansion,
    resolvent_sheet_expansions,
    sheet_asymptotic_expansions,
)

__all__ = [
    "CriticalLocusAnalysis",
    "FormalSeriesAnalysis",
    "ParametrizedCurveSeriesConditions",
    "PlaneCurveAffineNormalization",
    "PlaneCurveDerivativeCriticalAnalysis",
    "QuadraticRadicalBasis",
    "RationalParametrizationConditions",
    "ResolventCurveAnalysis",
    "SheetAsymptotics",
    "SheetExpansion",
    "SingularityLineParametrization",
    "affine_normalize_plane_curve",
    "analyze_resolvent_curve",
    "critical_locus_from_resolvent_curve",
    "decaying_resolvent_moments",
    "find_spectral_curve_polynomial_data",
    "moduli_free_prefix",
    "normalize_polynomial_leading_coefficient",
    "omega_polynomial_to_g_curve",
    "parametrized_curve_first_variation_conditions",
    "parametrized_curve_series_conditions",
    "polynomial_coefficients_in_symbol",
    "rational_parametrization_conditions",
    "rational_parametrization_from_singularity",
    "resolvent_sheet_expansions",
    "select_factor_by_numeric_anchor",
    "sheet_asymptotic_expansions",
    "solve_formal_series",
    "solve_plane_curve_derivative_critical_point",
    "_select_spectral_polynomial_candidate_from_eliminated",
]
