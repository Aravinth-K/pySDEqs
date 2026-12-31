"""Benchmark specs for the arXiv:2409.07565 multi-matrix models.

Each model is a single :class:`LoopEquationBenchmarkSpec`. They are registered
in the main benchmark registry (so ``python -m loop_equations.benchmarks
<name> --spectral-curve`` works) and are also driven, across a level ladder, by
``closure_search.py`` to produce a closure verdict.
"""

from __future__ import annotations

from typing import Any

import sympy as sp

from ...variables import expression_symbols, parse_loop_symbol
from .._common import curve_attacher
from .._standard import LoopEquationBenchmarkSpec, ProblemReductionResult
from ._models import (
    _make_two_matrix_quartic_builder,
    build_three_matrix_cubic_model,
    build_two_matrix_quartic_general_model,
    three_matrix_cubic_parameter_sample,
    two_matrix_quartic_general_parameter_sample,
    two_matrix_quartic_parameter_sample,
)

TWO_MATRIX_QUARTIC_LABELS: dict[str, str] = {
    "ggg": "(g, alpha, beta) = (g, g, g)",
    "gmg": "(g, alpha, beta) = (g, -g, g)",
    "ggm": "(g, alpha, beta) = (g, g, -g)",
    "mgg": "(g, alpha, beta) = (-g, g, g)",
}


def _dedup_nonzero(equations: list[sp.Expr]) -> tuple[list[sp.Expr], list[list[int]]]:
    """Keep nonzero images in first-occurrence order and collect their source rows."""
    groups: dict[sp.Expr, list[int]] = {}
    for index, equation in enumerate(equations, start=1):
        expanded = sp.expand(equation)
        if expanded != 0:
            groups.setdefault(expanded, []).append(index)
    return list(groups), list(groups.values())


def _two_matrix_quartic_signed_sector_zero_rules(symbols: list[sp.Symbol]) -> dict[sp.Symbol, sp.Integer]:
    """Odd-sector zero rules for a quartic two-matrix branch.

    The action is even under independent sign flips ``A -> -A`` and ``B -> -B``.
    Since the target resolvent is on ``A``, every auxiliary resolvent with an odd
    number of explicit ``B`` insertions is odd and vanishes on the physical
    signed sector. Correlators are ordinary traces, so either odd ``A`` or odd
    ``B`` count vanishes.
    """
    rules: dict[sp.Symbol, sp.Integer] = {}
    for symbol in symbols:
        parsed = parse_loop_symbol(symbol)
        if parsed is None:
            continue
        base, word = parsed
        if base == "omega" and sum(1 for index in word if index == 1) % 2 == 1:
            rules[symbol] = sp.Integer(0)
        elif base == "p" and any(sum(1 for index in word if index == matrix) % 2 == 1 for matrix in (0, 1)):
            rules[symbol] = sp.Integer(0)
    return rules


def _two_matrix_quartic_signed_sector_problem_reduction(
    model: Any,
    resolvent_equations: list[sp.Expr],
    correlator_equations: list[sp.Expr],
    unknown_vars: list[sp.Symbol],
) -> ProblemReductionResult:
    """Select the signed-even branch for a quartic two-matrix benchmark.

    Without this exact symmetry reduction the final eliminator sees product
    equations such as ``omega*omega__1 = 0`` and can follow the nonphysical
    branch.
    """
    del model
    all_symbols = expression_symbols(resolvent_equations + correlator_equations + list(unknown_vars))
    rules = _two_matrix_quartic_signed_sector_zero_rules(all_symbols)
    transformed_resolvent, resolvent_groups = _dedup_nonzero([eq.xreplace(rules) for eq in resolvent_equations])
    transformed_correlator, correlator_groups = _dedup_nonzero([eq.xreplace(rules) for eq in correlator_equations])
    transformed_unknowns = [symbol for symbol in unknown_vars if symbol not in rules]
    return ProblemReductionResult(
        resolvent_equations=transformed_resolvent,
        correlator_equations=transformed_correlator,
        unknown_variables=transformed_unknowns,
        resolvent_source_groups=resolvent_groups,
        correlator_source_groups=correlator_groups,
        diagnostics={
            "name": "two_matrix_quartic_signed_even_sector",
            "zero_rule_count": len(rules),
            "zero_resolvent_count": sum(1 for symbol in rules if parse_loop_symbol(symbol)[0] == "omega"),
            "zero_correlator_count": sum(1 for symbol in rules if parse_loop_symbol(symbol)[0] == "p"),
            "input_resolvent_count": len(resolvent_equations),
            "output_resolvent_count": len(transformed_resolvent),
            "input_correlator_count": len(correlator_equations),
            "output_correlator_count": len(transformed_correlator),
        },
    )


#: Records the resolvent-curve omega/z degrees (None when nothing closed).
_attach_resolvent_curve_fields = curve_attacher("P(z, omega(z)) = 0 for the node-0 (A) resolvent")


def _two_matrix_quartic_spec(config: str) -> LoopEquationBenchmarkSpec:
    extra_metadata: dict[str, Any] = {
        "paper": "arXiv:2409.07565 (JHEP02(2025)158), eq. (8)",
        "action": (
            "1/2 (A^2 + B^2) + (g/4)(A^4 + B^4) + (alpha/2) ABAB + beta A^2B^2; "
            f"config {TWO_MATRIX_QUARTIC_LABELS[config]}"
        ),
        "resolvent_convention": "node 0 (A) in the original variables",
        "residual_symmetry": "A <-> B exchange (Z2)",
        "default_numeric_coupling": "g = 1/16",
        "signed_sector": (
            "applies the exact A -> -A and B -> -B odd-sector zero rules before solving; "
            "without them final elimination can retain signed-odd auxiliary branches"
        ),
    }

    return LoopEquationBenchmarkSpec(
        model_name=f"two_matrix_quartic_{config}",
        build_model=_make_two_matrix_quartic_builder(config),
        parameter_sample=two_matrix_quartic_parameter_sample,
        attach_curve_fields=_attach_resolvent_curve_fields,
        # A<->B exchange is a symmetry of every config; the resolvent on node 0 is
        # not fixed by it, but the correlator sector is reduced. Protect the
        # level-1/2 resolvents from back-substitution (as the quartic-node spec
        # needs) so a spurious omega__1 common factor cannot collapse the curve.
        force_numeric_final_parameters=True,
        symbolic_parameter_description="none; coupling g remains symbolic",
        closure_protect_resolvent_levels=(1, 2),
        extra_metadata=extra_metadata,
        problem_reduction=_two_matrix_quartic_signed_sector_problem_reduction,
        default_resolvent_level=3,
        default_correlator_level=2,
        default_use_symmetry=True,
    )


def _three_matrix_cubic_spec() -> LoopEquationBenchmarkSpec:
    return LoopEquationBenchmarkSpec(
        model_name="three_matrix_cubic",
        build_model=build_three_matrix_cubic_model,
        parameter_sample=three_matrix_cubic_parameter_sample,
        attach_curve_fields=_attach_resolvent_curve_fields,
        force_numeric_final_parameters=True,
        symbolic_parameter_description="none; coupling g remains symbolic",
        closure_protect_resolvent_levels=(1, 2),
        extra_metadata={
            "paper": "arXiv:2409.07565 (JHEP02(2025)158), eq. (4)",
            "action": "1/2 (A^2+B^2+C^2) + (g/3)(A^3+B^3+C^3) + g (ABC + ACB)",
            "resolvent_convention": "node 0 (A) in the original variables",
            "residual_symmetry": "B <-> C exchange (fixes the resolvent node); full S3 measure",
            "default_numeric_coupling": "g = 1/16",
        },
        default_resolvent_level=3,
        default_correlator_level=2,
        default_use_symmetry=True,
    )


def _two_matrix_quartic_general_spec() -> LoopEquationBenchmarkSpec:
    return LoopEquationBenchmarkSpec(
        model_name="two_matrix_quartic_general",
        build_model=build_two_matrix_quartic_general_model,
        parameter_sample=two_matrix_quartic_general_parameter_sample,
        attach_curve_fields=_attach_resolvent_curve_fields,
        force_numeric_final_parameters=True,
        symbolic_parameter_description="none; g, alpha, beta all remain symbolic",
        closure_protect_resolvent_levels=(1, 2),
        extra_metadata={
            "paper": "arXiv:2409.07565 (JHEP02(2025)158), eq. (8) -- fully general",
            "action": "1/2 (A^2+B^2) + (g/4)(A^4+B^4) + (alpha/2) ABAB + beta A^2B^2; g, alpha, beta independent",
            "resolvent_convention": "node 0 (A) in the original variables",
            "residual_symmetry": "A <-> B exchange (Z2)",
            "generic_numeric_point": "(g, alpha, beta) = (1/16, 1/13, 1/11)",
            "signed_sector": (
                "applies the exact A -> -A and B -> -B odd-sector zero rules before solving"
            ),
            "closure_search_verdict_override": "INCONCLUSIVE",
            "closure_search_verdict_override_reason": (
                "the fully-general quartic model is unresolved: the standard "
                "pipeline over-reduces to zero post-closure equations, while "
                "direct carried-constraint probes through level 8 have not "
                "produced an auxiliary-free resolvent relation"
            ),
        },
        problem_reduction=_two_matrix_quartic_signed_sector_problem_reduction,
        default_resolvent_level=3,
        default_correlator_level=2,
        default_use_symmetry=True,
    )


def multimatrix_closure_specs() -> dict[str, LoopEquationBenchmarkSpec]:
    """All paper benchmarks, keyed by model name."""
    specs = [_two_matrix_quartic_spec(config) for config in TWO_MATRIX_QUARTIC_LABELS]
    specs.append(_three_matrix_cubic_spec())
    specs.append(_two_matrix_quartic_general_spec())
    return {spec.model_name: spec for spec in specs}


__all__ = ["TWO_MATRIX_QUARTIC_LABELS", "multimatrix_closure_specs"]
