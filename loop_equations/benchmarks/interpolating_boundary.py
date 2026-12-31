"""Three-state Potts resolvent for ``M0 = X0 + a*(X1 + X2)``.

The insertion is fixed at ``a = 0`` and free at ``a = 1``. The companions
``M1 = X1`` and ``M2 = X2`` give ``X0 = M0 - a*(M1 + M2)`` and preserve the
exchange of nodes 1 and 2. The shared :mod:`._potts_boundary_family` solver
expresses the correlators in the S3-orbit basis of the Potts measure.

The generic polynomial at ``a = 1`` can have additional factors. The
free-boundary benchmark uses the extra symmetry of the insertion there
to fix the single-letter resolvents.
"""

from __future__ import annotations

import sympy as sp

from ..model import LoopModel
from ._potts_boundary_family import (
    DEFAULT_CORRELATOR_LEVEL,
    DEFAULT_RESOLVENT_LEVEL,
    EXPECTED_MODULI,
    SAMPLE_T2,
    SAMPLE_T3,
    PottsBoundaryFamily,
    PottsBoundaryFamilySolution,
)

#: ``M0 = X0 + a*(X1 + X2)``.
INTERPOLATING_BOUNDARY = PottsBoundaryFamily(companion_weights=(1, 1))

#: Output of :func:`solve_interpolating_boundary_curve`.
InterpolatingBoundarySolution = PottsBoundaryFamilySolution

build_interpolating_boundary_model = INTERPOLATING_BOUNDARY.build_model
interpolating_boundary_weights = INTERPOLATING_BOUNDARY.weights
extract_correlator_rules = INTERPOLATING_BOUNDARY.correlator_rules
solve_interpolating_boundary_curve = INTERPOLATING_BOUNDARY.solve
#: Substitute the X-correlator rules before solving for symbolic ``a``.
three_state_potts_interpolating_boundary_problem_reduction = INTERPOLATING_BOUNDARY.presolved_problem_reduction


def build_three_state_potts_interpolating_boundary_model(
    max_level: int = 6,
) -> tuple[LoopModel, dict[str, sp.Symbol]]:
    """Build the registered model with symbolic weight ``a``."""
    return INTERPOLATING_BOUNDARY.build_model(sp.Symbol("a"), max_level)


__all__ = [
    "DEFAULT_CORRELATOR_LEVEL",
    "DEFAULT_RESOLVENT_LEVEL",
    "EXPECTED_MODULI",
    "INTERPOLATING_BOUNDARY",
    "InterpolatingBoundarySolution",
    "SAMPLE_T2",
    "SAMPLE_T3",
    "build_interpolating_boundary_model",
    "build_three_state_potts_interpolating_boundary_model",
    "extract_correlator_rules",
    "interpolating_boundary_weights",
    "solve_interpolating_boundary_curve",
    "three_state_potts_interpolating_boundary_problem_reduction",
]
