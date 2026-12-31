"""Three-state Potts curve with two cubic nodes and one quartic node.

The resolvent singles out cubic node 0. The coupling symbols ``t2, t3, t4``
remain in the polynomial. At correlator level 4, some length-six words,
including ``p__0_2_0_2_0_2``, still require the resolvent equations.
Raising the correlator level to 5 leaves the word horizon at 8 and lets
the correlator sector express all required words in terms of 11 moduli.

After substitution, the fraction-free FLINT cascade eliminates five
protected auxiliary resolvents. A second solve at the sample couplings
provides a reference for factor selection and a proportionality check.
"""

from __future__ import annotations

from dataclasses import replace as dataclasses_replace
from typing import Any

import sympy as sp

from ..solver import solve_correlator_constraints_levelwise_linear, solve_spectral_curve
from ..solver.common.loop_symbols import loop_variable_depth
from ..solver.flint_cascade import (
    eliminate_by_flint_cascade,
    proportional_curve_dicts,
    reference_curve_dict,
    specialize_curve_dict,
)
from ..solver.flint_substitution import complete_free_moduli
from ..variables import loop_symbol
from ._standard import ProblemReductionResult, benchmark_solve_options

DEFAULT_RESOLVENT_LEVEL = 5
DEFAULT_CORRELATOR_LEVEL = 5

#: Free correlators in the Z2-orbit basis at correlator level 5.
EXPECTED_MODULI = (
    "p__0",
    "p__2",
    "p__0_1",
    "p__0_2",
    "p__2_2",
    "p__0_1_2",
    "p__0_2_2",
    "p__0_2_0_2",
    "p__0_2_1_2",
    "p__0_2_1_2_2",
    "p__0_2_2_1_2_2",
)


def _is_correlator(symbol: sp.Symbol) -> bool:
    return str(symbol).startswith(("p__", "q__"))


def solve_quartic_node_correlator_sector(
    correlator_equations: list[sp.Expr],
    correlator_vars: list[sp.Symbol],
) -> tuple[dict[sp.Symbol, sp.Expr], list[sp.Symbol]]:
    """Solve the correlator equations and return the rules and remaining moduli.

    After levelwise elimination, solve any remaining linear relations
    starting with the longest words. Rule simplification is deferred because
    the next step clears denominators once per resolvent equation.
    """
    equations = [e for e in (sp.expand(e) for e in correlator_equations) if e != 0]
    solved = solve_correlator_constraints_levelwise_linear(equations, correlator_vars, simplify_equations=False)
    rules = {lhs: sp.expand(rhs) for lhs, rhs in solved.rules}
    reduced = [r for r in (sp.expand(e.xreplace(rules)) for e in equations) if r != 0]
    present = {s for e in equations for s in e.free_symbols if _is_correlator(s)}
    free = sorted(present - set(rules), key=lambda s: (loop_variable_depth(s), str(s)))
    free = complete_free_moduli(rules, reduced, free)
    return rules, free


def three_state_potts_quartic_node_symbolic_problem_reduction(
    model: Any,
    resolvent_equations: list[sp.Expr],
    correlator_equations: list[sp.Expr],
    unknown_vars: list[sp.Symbol],
) -> ProblemReductionResult:
    """Substitute the correlator rules computed over ``QQ(t2, t3, t4)``.

    The exchange of the cubic nodes reduces the correlator sector. Check
    that every correlator in a resolvent equation is either free or covered
    by a rule, then clear denominators and record the source of each row.
    """
    correlator_vars = [v for v in unknown_vars if _is_correlator(v)]
    rules, free = solve_quartic_node_correlator_sector(correlator_equations, correlator_vars)

    referenced = {
        s for e in resolvent_equations for s in e.free_symbols if _is_correlator(s)
    }
    free_set = set(free)
    uncovered = sorted(
        str(s) for s in referenced if s not in rules and s not in free_set
    )
    if uncovered:
        raise RuntimeError(
            "correlator sector does not cover the resolvent sector at this "
            f"correlator level; uncovered: {uncovered[:6]}"
        )
    needed = {k: v for k, v in rules.items() if k in referenced}

    reduced_resolvent: list[sp.Expr] = []
    resolvent_groups: list[list[int]] = []
    for index, equation in enumerate(resolvent_equations, start=1):
        substituted = equation.xreplace(needed)
        if substituted is not equation:
            substituted = sp.fraction(sp.together(substituted))[0]
        substituted = sp.expand(substituted)
        if substituted != 0:
            reduced_resolvent.append(substituted)
            resolvent_groups.append([index])

    unknowns = [v for v in unknown_vars if v not in rules]
    diagnostics = {
        "kind": "correlator_sector_presolve",
        "rule_count": len(rules),
        "substituted_rule_count": len(needed),
        "free_moduli": [str(s) for s in free],
        "note": (
            "The correlator sector was solved over QQ(t2,t3,t4). The solver receives "
            "the resolvent equations after substitution and denominator clearing."
        ),
    }
    return ProblemReductionResult(
        resolvent_equations=reduced_resolvent,
        correlator_equations=[],
        unknown_variables=unknowns,
        diagnostics=diagnostics,
        resolvent_source_groups=resolvent_groups,
    )


def _closure_post_equations(
    resolvent_equations: list[sp.Expr],
    unknown_variables: list[sp.Symbol],
    omega: sp.Symbol,
    protect_resolvent_levels: tuple[int, ...] | None,
    parameter_substitution: dict[sp.Symbol, sp.Expr] | None,
    progress_callback: Any,
    *,
    final: bool,
):
    """Standard pipeline to the protected closure (optionally full elimination)."""
    return solve_spectral_curve(
        resolvent_equations,
        [],
        unknown_variables,
        omega,
        options=benchmark_solve_options(
            parameter_substitution,
            protect_resolvent_levels,
            final_eliminate=final,
            progress_callback=progress_callback,
        ),
    )


def three_state_potts_quartic_node_symbolic_final_elimination(
    *,
    model: Any,
    resolvent_equations: list[sp.Expr],
    correlator_equations: list[sp.Expr],
    unknown_variables: list[sp.Symbol],
    params: dict[str, sp.Symbol],
    parameter_sample: dict[sp.Symbol, sp.Expr],
    protect_resolvent_levels: tuple[int, ...] | None,
    progress_callback: Any = None,
):
    """Eliminate the protected resolvents and verify the sample specialization.

    Use the standard resultant at the sample couplings and the fraction-free
    FLINT cascade for the symbolic system. Require the selected polynomial at
    the sample to be proportional to the complete reference polynomial.
    """
    omega = loop_symbol(model.resolvent_symbol)
    z = params["z"]
    couplings = [symbol for key, symbol in params.items() if key != "z"]
    moduli = [v for v in unknown_variables if _is_correlator(v)]

    solver_data = _closure_post_equations(
        resolvent_equations,
        unknown_variables,
        omega,
        protect_resolvent_levels,
        None,
        progress_callback,
        final=False,
    )
    post = [e for e in solver_data.resolvent_closure.post_equations if e != 0]

    numeric_equations = [
        e2
        for e2 in (sp.expand(e.xreplace(dict(parameter_sample))) for e in resolvent_equations)
        if e2 != 0
    ]
    reference_data = _closure_post_equations(
        numeric_equations,
        unknown_variables,
        omega,
        protect_resolvent_levels,
        {},
        progress_callback,
        final=True,
    )
    reference = reference_data.spectral_polynomial
    if reference is None:
        raise RuntimeError("numeric reference solve returned no curve")

    cascade = eliminate_by_flint_cascade(
        post,
        omega,
        z,
        [z, *couplings, *moduli],
        coupling_sample=dict(parameter_sample),
        reference_curve=reference,
        sympy_term_limit=2_000_000,
        progress_callback=progress_callback,
    )
    if cascade.spectral_polynomial is None and cascade.curve_dict is None:
        raise RuntimeError(f"FLINT cascade failed: {cascade.diagnostics.get('failure')}")

    sample_values = {str(k): sp.Rational(v) for k, v in parameter_sample.items()}
    specialized = specialize_curve_dict(
        cascade.curve_dict, cascade.generator_names, sample_values
    )
    ref_dict = reference_curve_dict(sp.expand(reference), cascade.generator_names)
    scale = proportional_curve_dicts(specialized, ref_dict)
    if scale is None:
        raise RuntimeError(
            "symbolic curve does not reproduce the numeric reference at the sample couplings"
        )

    diagnostics = dict(cascade.diagnostics)
    diagnostics["eliminated"] = cascade.eliminated
    diagnostics["resultant_stages"] = cascade.resultant_stages
    diagnostics["verified_against_sample"] = {k: str(v) for k, v in sample_values.items()}
    diagnostics["verification_scale"] = str(scale)
    solver_data = dataclasses_replace(
        solver_data,
        spectral_polynomial=cascade.spectral_polynomial,
        stop_before_final_eliminate=False,
    )
    return solver_data, diagnostics


__all__ = [
    "DEFAULT_CORRELATOR_LEVEL",
    "DEFAULT_RESOLVENT_LEVEL",
    "EXPECTED_MODULI",
    "solve_quartic_node_correlator_sector",
    "three_state_potts_quartic_node_symbolic_final_elimination",
    "three_state_potts_quartic_node_symbolic_problem_reduction",
]
