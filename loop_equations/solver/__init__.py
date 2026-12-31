"""Public solver API.

The implementation is split across focused internal modules (``common``,
``linalg``, ``spectral``, ``pipeline``, …). This package re-exports
only the genuinely public entry points; internal helpers stay module-private and
are imported from their concrete module when needed.
"""

from ..options import (
    FinalEliminationOptions,
    ResolventClosureOptions,
    SpectralCurveOptions,
    SymmetryOptions,
)
from ..results import (
    CorrelatorConstraintResult,
    FinalEliminationResult,
    IndependenceResult,
    LinearStageResult,
    PreparedLoopProblem,
    PreparedResolventEquation,
    ResolventClosureResult,
    SpectralCurveResult,
    SpectralPolynomialResult,
    SymmetryReductionResult,
)
from .correlators import solve_correlator_constraints_levelwise_linear
from .linalg import (
    find_loop_equation_dependencies,
    select_independent_loop_equations,
)
from .pipeline import solve_spectral_curve
from .pipeline.orchestrator import solve_correlator_sector
from .preprocessing import prepare_loop_problem
from .spectral import (
    CriticalLocusAnalysis,
    FormalSeriesAnalysis,
    ParametrizedCurveSeriesConditions,
    PlaneCurveDerivativeCriticalAnalysis,
    QuadraticRadicalBasis,
    RationalParametrizationConditions,
    SheetAsymptotics,
    SheetExpansion,
    SingularityLineParametrization,
    critical_locus_from_resolvent_curve,
    find_spectral_curve_polynomial_data,
    normalize_polynomial_leading_coefficient,
    omega_polynomial_to_g_curve,
    parametrized_curve_first_variation_conditions,
    parametrized_curve_series_conditions,
    polynomial_coefficients_in_symbol,
    rational_parametrization_conditions,
    rational_parametrization_from_singularity,
    resolvent_sheet_expansions,
    sheet_asymptotic_expansions,
    solve_formal_series,
    solve_plane_curve_derivative_critical_point,
)
from .symmetry import reduce_loop_equations_by_symmetry

__all__ = [
    "CorrelatorConstraintResult",
    "CriticalLocusAnalysis",
    "FormalSeriesAnalysis",
    "ParametrizedCurveSeriesConditions",
    "PlaneCurveDerivativeCriticalAnalysis",
    "QuadraticRadicalBasis",
    "RationalParametrizationConditions",
    "SheetAsymptotics",
    "SheetExpansion",
    "SingularityLineParametrization",
    "critical_locus_from_resolvent_curve",
    "FinalEliminationOptions",
    "ResolventClosureOptions",
    "FinalEliminationResult",
    "find_loop_equation_dependencies",
    "find_spectral_curve_polynomial_data",
    "IndependenceResult",
    "LinearStageResult",
    "ResolventClosureResult",
    "normalize_polynomial_leading_coefficient",
    "prepare_loop_problem",
    "PreparedLoopProblem",
    "PreparedResolventEquation",
    "omega_polynomial_to_g_curve",
    "parametrized_curve_first_variation_conditions",
    "parametrized_curve_series_conditions",
    "polynomial_coefficients_in_symbol",
    "rational_parametrization_conditions",
    "rational_parametrization_from_singularity",
    "reduce_loop_equations_by_symmetry",
    "resolvent_sheet_expansions",
    "select_independent_loop_equations",
    "sheet_asymptotic_expansions",
    "solve_formal_series",
    "solve_correlator_sector",
    "solve_spectral_curve",
    "solve_plane_curve_derivative_critical_point",
    "solve_correlator_constraints_levelwise_linear",
    "SpectralPolynomialResult",
    "SpectralCurveOptions",
    "SpectralCurveResult",
    "SymmetryOptions",
    "SymmetryReductionResult",
]
