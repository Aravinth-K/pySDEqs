from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

import sympy as sp

from .model import LoopModel


@dataclass(frozen=True)
class SymmetryOptions:
    """Deprecated compatibility option. Only ``enabled=False`` is accepted.

    Apply symmetry with :func:`loop_equations.prepare_loop_problem` before
    changing the correlator basis or substituting numeric couplings.
    """

    enabled: bool = False
    model: LoopModel | None = None

    def __post_init__(self) -> None:
        if self.enabled:
            raise ValueError(
                "in-pipeline symmetry reduction was removed; reduce the problem upfront "
                "with loop_equations.prepare_loop_problem before solve_spectral_curve"
            )


@dataclass(frozen=True)
class ResolventClosureOptions:
    """Options for the protected resolvent linear closure stage.

    ``protect_resolvent_levels`` protects every resolvent variable whose word
    has one of the given lengths from being solved-and-substituted at all,
    again deferring them to iterated resultant elimination. This is the right
    tool when no symmetry reduces the resolvent sector (trivial-stabilizer
    weighted resolvents): substituting the solved rational expressions drags
    their denominators across every surviving equation, while pairwise
    resultants keep the growth local.
    """

    protect_resolvent_levels: tuple[int, ...] | None = None


@dataclass(frozen=True)
class FinalEliminationOptions:
    """Options for final equation selection and spectral elimination.

    The deprecated ``strategy`` argument accepts only its default, ``"Full"``.
    Every post-closure equation is eligible for resultant elimination.
    """

    stop_before_eliminate: bool = False
    strategy: str = "Full"
    linear_pre_eliminate: bool = True
    equation_source: str = "PostClosureEquations"
    simplify_result: bool = True

    def __post_init__(self) -> None:
        if self.strategy != "Full":
            raise ValueError(f"unknown final-elimination strategy: {self.strategy!r}")
        if self.equation_source not in (
            "EquationsForSpectral",
            "PostClosureEquations",
        ):
            raise ValueError(f"unknown final-elimination equation source: {self.equation_source!r}")


@dataclass(frozen=True)
class SpectralCurveOptions:
    """Grouped controls for :func:`loop_equations.solve_spectral_curve`.

    ``checkpoint_path`` persists the stage results there and resumes from them on
    a re-run with the same configuration. Only use trusted checkpoint files
    because resuming deserializes Python objects with pickle.
    """

    parameter_substitution_rules: dict[sp.Symbol, sp.Expr] | None = None
    symmetry: SymmetryOptions = field(default_factory=SymmetryOptions)
    closure: ResolventClosureOptions = field(default_factory=ResolventClosureOptions)
    final_elimination: FinalEliminationOptions = field(default_factory=FinalEliminationOptions)
    simplify_intermediate: bool = True
    progress_callback: Any = None
    checkpoint_path: str | os.PathLike[str] | None = None


__all__ = [
    "FinalEliminationOptions",
    "ResolventClosureOptions",
    "SpectralCurveOptions",
    "SymmetryOptions",
]
