"""Benchmark specifications keyed by model name.

Each specification supplies the model, reductions and reporting options for
:func:`run_loop_equation_benchmark`. See ``docs/benchmarks.md`` for the
reference calculations and the conventions behind these settings.
"""

from __future__ import annotations

from typing import Any

from ._common import curve_attacher
from ._models import (
    THREE_STATE_POTTS_POTTS_X_WEIGHTS,
    build_generic_cubic_two_matrix_model,
    build_three_state_potts_free_boundary_model,
    build_three_state_potts_mixed_boundary_model,
    build_three_state_potts_model,
    build_three_state_potts_nonidentical_cubic_model,
    build_three_state_potts_quartic_node_model,
    build_three_state_potts_weighted_boundary_model,
    generic_cubic_two_matrix_parameter_sample,
    make_potts_x_basis_problem_reduction,
    three_state_potts_free_boundary_problem_reduction,
    three_state_potts_nonidentical_cubic_parameter_sample,
    three_state_potts_parameter_sample,
    three_state_potts_quartic_node_parameter_sample,
)
from ._standard import LoopEquationBenchmarkSpec, RunDependentReduction, run_loop_equation_benchmark
from .interpolating_boundary import (
    build_three_state_potts_interpolating_boundary_model,
    three_state_potts_interpolating_boundary_problem_reduction,
)
from .mixed_interpolating_boundary import (
    build_three_state_potts_mixed_interpolating_boundary_model,
    three_state_potts_mixed_interpolating_boundary_final_elimination,
    three_state_potts_mixed_interpolating_boundary_problem_reduction,
)
from .multimatrix_closure._specs import multimatrix_closure_specs
from .quartic_node_symbolic import (
    three_state_potts_quartic_node_symbolic_final_elimination,
    three_state_potts_quartic_node_symbolic_problem_reduction,
)


def _potts_spec(model_name: str, **fields: Any) -> LoopEquationBenchmarkSpec:
    """Default to symmetry reduction and levels 4/3 at ``(t2, t3) = (2, 3/2)``."""
    defaults: dict[str, Any] = {
        "parameter_sample": three_state_potts_parameter_sample,
        "force_numeric_final_parameters": True,
        "symbolic_parameter_description": "potential coefficients remain symbolic",
        "default_resolvent_level": 4,
        "default_correlator_level": 3,
    }
    return LoopEquationBenchmarkSpec(model_name=model_name, **{**defaults, **fields})


THREE_STATE_POTTS = _potts_spec(
    "three_state_potts",
    build_model=build_three_state_potts_model,
    attach_curve_fields=curve_attacher(None, degree_symbols=("omega",), report_g_curve=True),
    problem_reduction=make_potts_x_basis_problem_reduction(THREE_STATE_POTTS_POTTS_X_WEIGHTS["three_state_potts"]),
    default_resolvent_level=3,
    default_correlator_level=2,
)

THREE_STATE_POTTS_NONIDENTICAL_CUBIC = _potts_spec(
    "three_state_potts_nonidentical_cubic",
    build_model=build_three_state_potts_nonidentical_cubic_model,
    parameter_sample=three_state_potts_nonidentical_cubic_parameter_sample,
    attach_curve_fields=curve_attacher(
        "P(z, omega(z)) = 0 for the node-0 resolvent of the non-identical-cubic Potts measure"
    ),
    symbolic_parameter_description="per-node cubic coefficients remain symbolic",
    # Distinct potentials break permutation symmetry. Keep the native
    # X-correlators and the 4/3 levels used for the degree-seven reference.
    default_use_symmetry=False,
    closure_protect_resolvent_levels=(1, 2),
    extra_metadata={
        "boundary_condition": "fixed (resolvent on node 0)",
        "potential_convention": (
            "(t2-1)/2*X0**2 + t3/3*X0**3 + (s2-1)/2*X1**2 + s3/3*X1**3 "
            "+ (r2-1)/2*X2**2 + r3/3*X2**3 - X0*X1 - X1*X2 - X2*X0; "
            "sample (t2,t3,s2,s3,r2,r3) = (2, 3/2, 3, 1, 5/2, 2)"
        ),
        "residual_symmetry": "trivial (distinct cubic potentials)",
    },
)

_QUARTIC_NODE_METADATA = {
    "potential_convention": (
        "(t2 - 1)/2*(M0**2 + M1**2 + M2**2) + t3/3*(M0**3 + M1**3) "
        "+ t4/4*M2**4 - M0*M1 - M1*M2 - M2*M0; resolvent on the cubic node M0"
    ),
}

THREE_STATE_POTTS_QUARTIC_NODE = _potts_spec(
    "three_state_potts_quartic_node",
    build_model=build_three_state_potts_quartic_node_model,
    parameter_sample=three_state_potts_quartic_node_parameter_sample,
    attach_curve_fields=curve_attacher("P(z, omega(z)) = 0 for the cubic-node M0 resolvent"),
    # At levels 5/4, substituting omega__1 during closure can introduce
    # a common factor that makes all pairwise resultants vanish.
    closure_protect_resolvent_levels=(1, 2),
    extra_metadata={
        "boundary_condition": "fixed",
        **_QUARTIC_NODE_METADATA,
        "residual_symmetry": "Z2 exchange of the cubic nodes M0 and M1 (correlator sector only)",
    },
    default_resolvent_level=5,
    default_correlator_level=4,
)

THREE_STATE_POTTS_QUARTIC_NODE_SYMBOLIC = _potts_spec(
    "three_state_potts_quartic_node_symbolic",
    build_model=build_three_state_potts_quartic_node_model,
    parameter_sample=three_state_potts_quartic_node_parameter_sample,
    attach_curve_fields=curve_attacher(
        "P(z, omega(z); t2, t3, t4) = 0 for the cubic-node M0 resolvent, all couplings symbolic",
        degree_symbols=("omega", "z", "t2", "t3", "t4"),
    ),
    # The sample is used to select a factor and verify its specialization.
    force_numeric_final_parameters=False,
    default_symbolic_parameters=True,
    symbolic_parameter_description="potential couplings t2, t3, t4 remain symbolic",
    # Correlator level 5 leaves 11 free moduli at the same word horizon of 8.
    problem_reduction=three_state_potts_quartic_node_symbolic_problem_reduction,
    closure_protect_resolvent_levels=(1, 2),
    custom_final_elimination=three_state_potts_quartic_node_symbolic_final_elimination,
    numeric_final_alternative="three_state_potts_quartic_node",
    extra_metadata={
        "boundary_condition": "fixed (couplings t2, t3, t4 symbolic)",
        **_QUARTIC_NODE_METADATA,
        "residual_symmetry": "Z2 exchange of the cubic nodes M0 and M1 (correlator sector only)",
    },
    default_resolvent_level=5,
    default_correlator_level=5,
)

THREE_STATE_POTTS_FREE_BOUNDARY = _potts_spec(
    "three_state_potts_free_boundary",
    build_model=build_three_state_potts_free_boundary_model,
    attach_curve_fields=curve_attacher(
        "P(z, omega(z)) = 0 for the free-boundary resolvent", degree_symbols=("omega",)
    ),
    problem_reduction=three_state_potts_free_boundary_problem_reduction,
    extra_metadata={
        "boundary_condition": "free",
        "resolvent_convention": "M0 = X0 + X1 + X2 in the original Potts X variables",
        "linear_transform_convention": (
            "M0 = X0 + X1 + X2 with companions M1 = X1, M2 = X2; "
            "inverse X0 = M0 - M1 - M2"
        ),
        "correlator_basis": (
            "M-correlators expanded into S3-orbit X-correlators (base q) by "
            "linearity of the trace; resolvent words stay in M letters"
        ),
        "resolvent_identity": (
            "omega__1 = omega__2 = (z*omega - 1)/3, exact because the "
            "insertion 1/(z - M0) is S3-invariant for M0 = X0 + X1 + X2"
        ),
    },
)

THREE_STATE_POTTS_MIXED_BOUNDARY = _potts_spec(
    "three_state_potts_mixed_boundary",
    build_model=build_three_state_potts_mixed_boundary_model,
    attach_curve_fields=curve_attacher(
        "P(z, omega(z)) = 0 for the mixed-boundary resolvent", degree_symbols=("omega",)
    ),
    extra_metadata={
        "boundary_condition": "mixed",
        "resolvent_convention": "M0 = X0 + X1 in the original Potts X variables",
    },
    problem_reduction=make_potts_x_basis_problem_reduction(
        THREE_STATE_POTTS_POTTS_X_WEIGHTS["three_state_potts_mixed_boundary"]
    ),
)

THREE_STATE_POTTS_WEIGHTED_BOUNDARY = _potts_spec(
    "three_state_potts_weighted_boundary",
    build_model=build_three_state_potts_weighted_boundary_model,
    attach_curve_fields=curve_attacher(
        "P(z, omega(z)) = 0 for the weighted-boundary resolvent", degree_symbols=("omega",)
    ),
    extra_metadata={
        "boundary_condition": "weighted",
        "resolvent_convention": "M0 = X0 + (1/2)*X1 + (1/2)*X2 in the original Potts X variables",
        "linear_transform_convention": (
            "Mi = Xi + (Xj + Xk)/2 for each node i (S3-symmetric companions); "
            "inverse Xi = (4*Mi - M0 - M1 - M2)/2"
        ),
    },
    problem_reduction=make_potts_x_basis_problem_reduction(
        THREE_STATE_POTTS_POTTS_X_WEIGHTS["three_state_potts_weighted_boundary"]
    ),
)

GENERIC_CUBIC_TWO_MATRIX = LoopEquationBenchmarkSpec(
    model_name="generic_cubic_two_matrix",
    build_model=build_generic_cubic_two_matrix_model,
    parameter_sample=generic_cubic_two_matrix_parameter_sample,
    attach_curve_fields=curve_attacher("P(z, omega(z)) = 0 for the Q-resolvent"),
    symbolic_parameter_description="all Carroll-Ortiz-Taylor cubic parameters remain symbolic",
    extra_metadata={
        "reference": "Carroll-Ortiz-Taylor hep-th/9510199, Section 5.1, Eq. (57)",
        "action": (
            "(alpha*Q**2 + beta*R**2 - 2*gamma*Q*R)/(2*(alpha*beta - gamma**2)) "
            "- (a*Q**3 + 3*b*Q**2*R + 3*d*Q*R**2 + e*R**3)/3"
        ),
    },
    default_resolvent_level=3,
    default_correlator_level=2,
    default_use_symmetry=False,
)

_WEIGHT_FAMILY_CORRELATOR_BASIS = (
    "M-correlators are expanded in S3-orbit X-correlators (base q). "
    "The X-correlator rules are independent of a, so the reduced equations are polynomial in a."
)

THREE_STATE_POTTS_INTERPOLATING_BOUNDARY = _potts_spec(
    "three_state_potts_interpolating_boundary",
    build_model=build_three_state_potts_interpolating_boundary_model,
    attach_curve_fields=curve_attacher(
        "P(z, omega(z); a) = 0 for the interpolating-boundary resolvent M0 = X0 + a*(X1 + X2), "
        "weight a symbolic",
        degree_symbols=("omega", "z", "a"),
    ),
    symbolic_parameter_description="potential coefficients t2, t3 and weight a kept symbolic",
    problem_reduction=RunDependentReduction(three_state_potts_interpolating_boundary_problem_reduction),
    closure_protect_resolvent_levels=(1, 2),
    extra_metadata={
        "boundary_condition": "interpolating-boundary weighted (symbolic weight a)",
        "resolvent_convention": "M0 = X0 + a*(X1 + X2) in the original Potts X variables; weight a is a free Symbol",
        "linear_transform_convention": (
            "M0 = X0 + a*X1 + a*X2; M1 = X1; M2 = X2 (sparse companions; unimodular "
            "transform T = [[1,a,a],[0,1,0],[0,0,1]], det T = 1, T^-1 polynomial in a)"
        ),
        "correlator_basis": _WEIGHT_FAMILY_CORRELATOR_BASIS,
    },
)

THREE_STATE_POTTS_MIXED_INTERPOLATING_BOUNDARY = _potts_spec(
    "three_state_potts_mixed_interpolating_boundary",
    build_model=build_three_state_potts_mixed_interpolating_boundary_model,
    attach_curve_fields=curve_attacher(
        "P(z, omega(z); a) = 0 for the mixed-interpolating-boundary resolvent M0 = X0 + a*X1, "
        "weight a symbolic",
        degree_symbols=("omega", "z", "a"),
    ),
    symbolic_parameter_description="potential coefficients t2, t3 and weight a kept symbolic",
    # At generic a the entries of (1, a, 0) are distinct.
    default_use_symmetry=False,
    problem_reduction=RunDependentReduction(three_state_potts_mixed_interpolating_boundary_problem_reduction),
    closure_protect_resolvent_levels=(1, 2),
    # Four linear substitutions leave one nonlinear auxiliary. Interpolate
    # the resultant in a to limit the size of intermediate polynomials.
    custom_final_elimination=three_state_potts_mixed_interpolating_boundary_final_elimination,
    extra_metadata={
        "boundary_condition": "mixed-interpolating boundary (symbolic weight a)",
        "resolvent_convention": (
            "M0 = X0 + a*X1 in the original Potts X variables. "
            "The insertion is fixed at a=0 and mixed at a=1."
        ),
        "linear_transform_convention": (
            "M0 = X0 + a*X1; M1 = X1; M2 = X2 (sparse companions; unimodular "
            "transform T = [[1,a,0],[0,1,0],[0,0,1]], det T = 1, T^-1 polynomial in a)"
        ),
        "correlator_basis": _WEIGHT_FAMILY_CORRELATOR_BASIS,
        "residual_symmetry": "trivial (weights 1, a, 0 pairwise distinct at generic a)",
    },
)

THREE_STATE_POTTS_MIXED_BOUNDARY_SYMBOLIC = _potts_spec(
    "three_state_potts_mixed_boundary_symbolic",
    build_model=build_three_state_potts_mixed_boundary_model,
    attach_curve_fields=curve_attacher(
        "P(z, omega(z); t2, t3) = 0 for the mixed-boundary resolvent M0 = X0 + X1, "
        "couplings t2, t3 symbolic",
        degree_symbols=("omega", "z", "t2", "t3"),
    ),
    # With fixed boundary weights the standard resultant works over QQ(t2, t3).
    force_numeric_final_parameters=False,
    default_symbolic_parameters=True,
    symbolic_parameter_description="potential couplings t2, t3 remain symbolic",
    problem_reduction=make_potts_x_basis_problem_reduction(
        THREE_STATE_POTTS_POTTS_X_WEIGHTS["three_state_potts_mixed_boundary"]
    ),
    closure_protect_resolvent_levels=(1, 2),
    extra_metadata={
        "boundary_condition": "mixed (couplings t2, t3 symbolic)",
        "resolvent_convention": "M0 = X0 + X1 in the original Potts X variables; t2, t3 are free Symbols",
        "correlator_basis": (
            "M-correlators are expanded in S3-orbit X-correlators (base q). "
            "The correlator sector is solved over QQ(t2, t3)."
        ),
    },
)

BENCHMARKS: dict[str, LoopEquationBenchmarkSpec] = {
    spec.model_name: spec
    for spec in (
        THREE_STATE_POTTS,
        THREE_STATE_POTTS_NONIDENTICAL_CUBIC,
        THREE_STATE_POTTS_QUARTIC_NODE,
        THREE_STATE_POTTS_QUARTIC_NODE_SYMBOLIC,
        THREE_STATE_POTTS_FREE_BOUNDARY,
        THREE_STATE_POTTS_MIXED_BOUNDARY,
        THREE_STATE_POTTS_MIXED_BOUNDARY_SYMBOLIC,
        THREE_STATE_POTTS_WEIGHTED_BOUNDARY,
        THREE_STATE_POTTS_INTERPOLATING_BOUNDARY,
        THREE_STATE_POTTS_MIXED_INTERPOLATING_BOUNDARY,
        GENERIC_CUBIC_TWO_MATRIX,
    )
}

# The arXiv:2409.07565 multi-matrix SD-closure benchmarks (two-matrix quartic
# configs + the three-matrix cubic), defined in the multimatrix_closure subdir.
BENCHMARKS.update(multimatrix_closure_specs())


def run_benchmark(name: str, **overrides: Any) -> dict[str, Any]:
    """Run the registered benchmark ``name``; keyword overrides go to the runner."""
    return run_loop_equation_benchmark(BENCHMARKS[name], **overrides)


__all__ = [
    "BENCHMARKS",
    "GENERIC_CUBIC_TWO_MATRIX",
    "THREE_STATE_POTTS",
    "THREE_STATE_POTTS_FREE_BOUNDARY",
    "THREE_STATE_POTTS_MIXED_BOUNDARY",
    "THREE_STATE_POTTS_MIXED_BOUNDARY_SYMBOLIC",
    "THREE_STATE_POTTS_NONIDENTICAL_CUBIC",
    "THREE_STATE_POTTS_INTERPOLATING_BOUNDARY",
    "THREE_STATE_POTTS_MIXED_INTERPOLATING_BOUNDARY",
    "THREE_STATE_POTTS_QUARTIC_NODE",
    "THREE_STATE_POTTS_QUARTIC_NODE_SYMBOLIC",
    "THREE_STATE_POTTS_WEIGHTED_BOUNDARY",
    "run_benchmark",
]
