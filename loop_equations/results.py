from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import sympy as sp


@dataclass(frozen=True)
class LoopEquationSource:
    """Provenance for one raw generated loop equation."""

    raw_index: int
    variation_index: int
    variation: tuple[tuple[Any, ...], tuple[Any, ...]]
    matrix_index: Any


@dataclass(frozen=True)
class UniqueLoopEquation:
    """A deduplicated equation and all raw sources that produced it."""

    equation: sp.Expr
    sources: list[LoopEquationSource]

    @property
    def source_count(self) -> int:
        return len(self.sources)


@dataclass(frozen=True)
class LoopEquationGenerationResult:
    """Deduplicated loop-equation generation output with raw-source provenance.

    ``unique_equations[i]`` is ``unique_entries[i].equation`` (first occurrence,
    generation order). The ``max_*_loop_function_level`` fields are the longest
    resolvent / correlator words present in the generated equations.
    """

    raw_equation_count: int
    unique_entries: list[UniqueLoopEquation]
    unique_equations: list[sp.Expr]
    max_resolvent_loop_function_level: int = 0
    max_correlator_loop_function_level: int = 0

    @property
    def unique_equation_count(self) -> int:
        return len(self.unique_entries)


@dataclass(frozen=True)
class IndependenceResult:
    """Independent/dependent equation split with optional row dependencies."""

    equations: list[sp.Expr]
    original_indices: list[int]
    independent_indices: list[int]
    dependent_indices: list[int]
    independent_original_indices: list[int]
    dependent_original_indices: list[int]
    independent_equations: list[sp.Expr]
    dependent_equations: list[sp.Expr]
    dependencies: dict[int, dict[int, sp.Expr]]
    variables: list[sp.Symbol]
    monomial_exponents: list[tuple[int, ...]]


@dataclass(frozen=True)
class SpectralPolynomialResult:
    """A spectral polynomial with elimination diagnostics."""

    polynomial: sp.Expr
    diagnostics: dict[str, Any]


@dataclass(frozen=True)
class CorrelatorConstraintResult:
    """Correlator replacement rules and the equations after applying them."""

    rules: list[tuple[sp.Symbol, sp.Expr]]
    reduced_equations: list[sp.Expr]
    iterations: int
    terminated_by_max_iterations: bool


@dataclass(frozen=True)
class SymmetryReductionResult:
    """Orbit-representative rules and reduced unknowns of an upfront symmetry reduction.

    Defaults describe the "not reduced" state, so a disabled-stage sentinel is
    just ``SymmetryReductionResult(reason="Disabled")``.
    """

    applied: bool = False
    reason: str = ""
    nontrivial_symmetry_count: int = 0
    representative_rules: dict[sp.Symbol, sp.Expr] = field(default_factory=dict)
    unknown_variables: list[sp.Symbol] = field(default_factory=list)


@dataclass(frozen=True)
class PreparedResolventEquation:
    """One post-symmetry loop equation with its generation provenance.

    ``sources`` are the raw generating variations/matrices (deduplicated) that
    collapse onto this equation, with ``sources[0]`` as the representative.
    ``pre_symmetry_source_indices`` are the 1-based positions in the
    pre-symmetry equation list that reduce to this equation.
    """

    equation: sp.Expr
    sources: list[LoopEquationSource]
    pre_symmetry_source_indices: list[int]

    @property
    def source_count(self) -> int:
        return len(self.sources)


@dataclass(frozen=True)
class PreparedLoopProblem:
    """A symmetry-reduced loop-equation problem ready for a model-backed solve.

    Indices are post-symmetry: ``resolvent_entries[i]`` describes
    ``resolvent_equations[i]``. ``diagnostics`` mirrors the pre/post reduction
    counts.
    """

    resolvent_equations: list[sp.Expr]
    correlator_equations: list[sp.Expr]
    unknown_variables: list[sp.Symbol]
    resolvent_entries: list[PreparedResolventEquation]
    symmetry: SymmetryReductionResult
    diagnostics: dict[str, Any]
    correlator_entries: list[PreparedResolventEquation] = field(default_factory=list)

    @property
    def unique_entries(self) -> list[PreparedResolventEquation]:
        """Alias so provenance reporting can consume this like generation data."""
        return self.resolvent_entries


@dataclass(frozen=True)
class LinearStageResult:
    """Levelwise linear-elimination stage result."""

    levels: list[int]
    data_by_level: dict[int, dict[str, Any]]
    closure_start_level: int
    closure_base_equations: list[sp.Expr]


@dataclass(frozen=True)
class ResolventClosureResult:
    """Post-linear-closure stage result."""

    input_equations: list[sp.Expr]
    resolvent_linear_closure: dict[str, Any]
    status: str
    post_equations: list[sp.Expr]


@dataclass(frozen=True)
class FinalEliminationResult:
    """Final spectral-elimination inputs, diagnostics, and polynomial."""

    input: dict[str, Any]
    diagnostics: dict[str, Any]
    selected_backprojected_original_indices: list[int]
    spectral_polynomial: sp.Expr | None


@dataclass(frozen=True)
class SpectralCurveResult:
    """Top-level typed result returned by ``solve_spectral_curve``."""

    symmetry: SymmetryReductionResult
    parameter_substitution_rules: dict[sp.Symbol, sp.Expr]
    unknown_variables: list[sp.Symbol]
    correlator_constraints: CorrelatorConstraintResult
    correlator_rules: list[tuple[sp.Symbol, sp.Expr]]
    linear: LinearStageResult
    resolvent_closure: ResolventClosureResult
    final_elimination: FinalEliminationResult
    elimination_strategy: str
    equations_for_spectral: list[sp.Expr]
    input_resolvent_equations: list[sp.Expr]
    post_symmetry_resolvent_equation_count: int
    post_symmetry_correlator_equation_count: int
    backprojection_data: dict[str, Any]
    backprojected_original_indices_with_intermediate_supports: list[int]
    stop_before_final_eliminate: bool
    spectral_polynomial: sp.Expr | None


__all__ = [
    "CorrelatorConstraintResult",
    "FinalEliminationResult",
    "IndependenceResult",
    "LinearStageResult",
    "LoopEquationGenerationResult",
    "LoopEquationSource",
    "PreparedLoopProblem",
    "PreparedResolventEquation",
    "ResolventClosureResult",
    "SpectralPolynomialResult",
    "SpectralCurveResult",
    "SymmetryReductionResult",
    "UniqueLoopEquation",
]
