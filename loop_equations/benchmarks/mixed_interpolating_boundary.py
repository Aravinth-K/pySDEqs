"""Three-state Potts resolvent for ``M0 = X0 + a*X1``.

The insertion is fixed at ``a = 0`` and mixed at ``a = 1``. The companions
``M1 = X1`` and ``M2 = X2`` give the polynomial inverse ``X0 = M0 - a*M1``.
At generic ``a`` the three weights ``(1, a, 0)`` are distinct, so no
nontrivial permutation preserves the insertion.

The measure still has S3 symmetry. The level-3 X-correlator rules express
``q__0_1_0_1`` in terms of the four moduli of the interpolating families.
For symbolic ``a`` the final step evaluates and interpolates a resultant
in the boundary weight.
"""

from __future__ import annotations

import warnings
from dataclasses import replace as dataclasses_replace
from functools import partial
from typing import Any

import flint
import sympy as sp

from ..model import LoopModel
from ..solver import solve_spectral_curve
from ..solver.poly_bridge import PolynomialSpace
from ..variables import loop_symbol
from ._common import polynomial_space
from ._potts_boundary_family import (
    DEFAULT_CORRELATOR_LEVEL,
    DEFAULT_RESOLVENT_LEVEL,
    EXPECTED_MODULI,
    SAMPLE_T2,
    SAMPLE_T3,
    PottsBoundaryFamily,
    PottsBoundaryFamilySolution,
)
from ._standard import benchmark_solve_options

#: ``M0 = X0 + a*X1``.
MIXED_INTERPOLATING_BOUNDARY = PottsBoundaryFamily(companion_weights=(1, 0))

#: Output of :func:`solve_mixed_interpolating_boundary_curve`.
MixedInterpolatingBoundarySolution = PottsBoundaryFamilySolution

#: Compare at a regular weight. The mixed endpoint can acquire extra factors.
VERIFY_ANCHOR = sp.Integer(3)


build_mixed_interpolating_boundary_model = MIXED_INTERPOLATING_BOUNDARY.build_model
mixed_interpolating_boundary_weights = MIXED_INTERPOLATING_BOUNDARY.weights
extract_correlator_rules = MIXED_INTERPOLATING_BOUNDARY.correlator_rules
#: Substitute the X-correlator rules before solving for symbolic ``a``.
three_state_potts_mixed_interpolating_boundary_problem_reduction = (
    MIXED_INTERPOLATING_BOUNDARY.presolved_problem_reduction
)


def _numerator_polynomial(space: PolynomialSpace, curve: sp.Expr) -> Any:
    """The curve as an exact FLINT polynomial (cleared to its numerator if it is not a plain polynomial)."""
    poly = space.to_fmpq_mpoly(curve)
    if poly is None:
        warnings.warn("anchor verification: clearing a non-polynomial curve form with sympy", stacklevel=2)
        poly = space.to_fmpq_mpoly(sp.expand(sp.fraction(sp.together(curve))[0]))
    if poly is None:
        raise ValueError("anchor verification expects curves with rational coefficients")
    return poly


def _fiber_is_proportional(curve: sp.Expr, weight: sp.Symbol, value: sp.Expr, reference: sp.Expr) -> bool:
    """Test proportionality at a fixed weight with all moduli kept symbolic.

    Both polynomials use the same FLINT context, so the ratio of their
    leading coefficients fixes the only possible rational scale.
    """
    space = polynomial_space(list(curve.free_symbols | reference.free_symbols | {weight}))
    rational = sp.Rational(value)
    at_value = {space.index[weight]: flint.fmpq(int(rational.p), int(rational.q))}
    fiber = _numerator_polynomial(space, curve).subs(at_value)
    anchor = _numerator_polynomial(space, reference)
    if fiber.is_zero() or anchor.is_zero():
        return False
    return fiber == anchor * (fiber.leading_coefficient() / anchor.leading_coefficient())


def _carrier_interpolation_endgame(
    post_equations: list[sp.Expr],
    omega: sp.Symbol,
    z: sp.Symbol,
    a: sp.Symbol,
    *,
    verify_anchor: sp.Expr = VERIFY_ANCHOR,
    progress_callback: Any = None,
) -> tuple[sp.Expr, dict[str, Any]]:
    """Eliminate the remaining auxiliaries and check a numeric specialization.

    At the default levels, linear substitution eliminates four of the five
    protected resolvents. The remaining equations are nonlinear in the fifth.
    Factor them before computing the resultant to separate shared factors
    introduced by clearing denominators. Compare the interpolated polynomial
    with a fresh solve at ``verify_anchor``, up to a nonzero rational scale.
    """
    from ..solver.carrier_interpolation import eliminate_by_carrier_interpolation

    equations = [sp.expand(e) for e in post_equations]
    equations = [e for e in equations if e != 0]
    symbols = set().union(*[e.free_symbols for e in equations])
    auxiliaries = sorted((s for s in symbols if str(s).startswith("omega__")), key=str)
    moduli = sorted((s for s in symbols if str(s).startswith("q__")), key=str)
    elimination = eliminate_by_carrier_interpolation(
        equations,
        omega,
        auxiliaries,
        a,
        [z] + moduli,
        progress_callback=progress_callback,
    )
    if elimination.spectral_polynomial is None:
        raise RuntimeError(
            f"carrier-interpolation elimination failed: {elimination.diagnostics.get('failure')}"
        )
    curve = elimination.spectral_polynomial

    anchor = solve_mixed_interpolating_boundary_curve(verify_anchor, final_eliminate=True)
    if anchor.spectral_polynomial is None:
        raise RuntimeError("numeric anchor solve returned no curve")
    if not _fiber_is_proportional(curve, a, verify_anchor, anchor.spectral_polynomial):
        raise RuntimeError(f"symbolic curve does not reproduce the numeric anchor at a={verify_anchor}")

    diagnostics = dict(elimination.diagnostics)
    diagnostics["verified_against_numeric_anchor"] = str(verify_anchor)
    return curve, diagnostics


#: Interpolate for symbolic weights and use the standard solver for numeric weights.
solve_mixed_interpolating_boundary_curve = partial(
    MIXED_INTERPOLATING_BOUNDARY.solve, symbolic_weight_endgame=_carrier_interpolation_endgame
)


def build_three_state_potts_mixed_interpolating_boundary_model(
    max_level: int = 6,
) -> tuple[LoopModel, dict[str, sp.Symbol]]:
    """Build the registered model with symbolic weight ``a``."""
    return MIXED_INTERPOLATING_BOUNDARY.build_model(sp.Symbol("a"), max_level)


def three_state_potts_mixed_interpolating_boundary_final_elimination(
    *,
    model: LoopModel,
    resolvent_equations: list[sp.Expr],
    correlator_equations: list[sp.Expr],
    unknown_variables: list[sp.Symbol],
    params: dict[str, sp.Symbol],
    parameter_sample: dict[sp.Symbol, sp.Expr],
    protect_resolvent_levels: tuple[int, ...] | None,
    progress_callback: Any = None,
):
    """Run protected closure at the sample couplings, then interpolate in ``a``."""
    omega = loop_symbol(model.resolvent_symbol)
    solver_data = solve_spectral_curve(
        resolvent_equations,
        correlator_equations,
        unknown_variables,
        omega,
        options=benchmark_solve_options(
            dict(parameter_sample),
            protect_resolvent_levels,
            final_eliminate=False,
            progress_callback=progress_callback,
        ),
    )
    curve, diagnostics = _carrier_interpolation_endgame(
        solver_data.resolvent_closure.post_equations,
        omega,
        params["z"],
        sp.Symbol("a"),
        progress_callback=progress_callback,
    )
    solver_data = dataclasses_replace(
        solver_data,
        spectral_polynomial=curve,
        stop_before_final_eliminate=False,
    )
    return solver_data, diagnostics


__all__ = [
    "DEFAULT_CORRELATOR_LEVEL",
    "DEFAULT_RESOLVENT_LEVEL",
    "EXPECTED_MODULI",
    "MIXED_INTERPOLATING_BOUNDARY",
    "MixedInterpolatingBoundarySolution",
    "SAMPLE_T2",
    "SAMPLE_T3",
    "build_mixed_interpolating_boundary_model",
    "build_three_state_potts_mixed_interpolating_boundary_model",
    "extract_correlator_rules",
    "mixed_interpolating_boundary_weights",
    "solve_mixed_interpolating_boundary_curve",
    "three_state_potts_mixed_interpolating_boundary_final_elimination",
    "three_state_potts_mixed_interpolating_boundary_problem_reduction",
]
