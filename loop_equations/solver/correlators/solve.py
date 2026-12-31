from __future__ import annotations

from typing import Any

import sympy as sp

from ...results import CorrelatorConstraintResult
from ...variables import (
    canonical_variable_sort,
    compose_rules,
)
from ..common import (
    ProgressCallback,
    _checkpoint_config_matches,
    _dedup_equations,
    _emit_progress,
    _PipelineCheckpoint,
    loop_variable_depth,
    normalize_equation_list_with_indices,
)
from .block import _sparse_linear_block_rule_data
from .rules import _memoized_simplify, _normalize_correlator_rules

#: Safety cap on solve passes (each pass solves one depth block, so the sector
#: is exhausted long before this).
_MAX_ITERATIONS = 200
#: Correlators of depth 0 (not loop words) are never solved for.
_MINIMUM_SOLVE_DEPTH = 1
_CHECKPOINT_STAGE = "correlator_constraints_levelwise_linear_state"


def solve_correlator_constraints_levelwise_linear(
    equations: list[sp.Expr],
    correlator_vars: list[sp.Symbol],
    *,
    excluded_variables: list[sp.Symbol] | None = None,
    simplify_equations: bool = True,
    progress_callback: ProgressCallback | None = None,
    checkpoint: _PipelineCheckpoint | None = None,
    checkpoint_config: dict[str, Any] | None = None,
) -> CorrelatorConstraintResult:
    """Solve correlator variables by descending-depth sparse linear blocks.

    Each pass solves the deepest correlator depth that has a usable linear
    block and substitutes its rules into the remaining equations. Returns the
    normalized rules (later rules substituted into earlier ones) and the
    equations they leave.
    """
    excluded_set = set(excluded_variables or [])
    simplify = _memoized_simplify()
    remaining = list(normalize_equation_list_with_indices(equations)["Equations"])
    correlator_set = set(correlator_vars)
    rules: list[tuple[sp.Symbol, sp.Expr]] = []
    iteration = 0
    partial_config = (
        {**checkpoint_config, "PartialStateImplementationVersion": 1} if checkpoint_config is not None else None
    )
    if checkpoint is not None and partial_config is not None:
        cached_partial = checkpoint.load(_CHECKPOINT_STAGE)
        if _checkpoint_config_matches(cached_partial, partial_config):
            state = cached_partial.get("State", {})
            remaining = list(state.get("Remaining", remaining))
            rules = list(state.get("Rules", []))
            iteration = int(state.get("Iteration", iteration))
            _emit_progress(
                progress_callback,
                "correlator_partial_checkpoint_hit",
                iteration=iteration,
                rule_count=len(rules),
                remaining_count=len(remaining),
            )

    while iteration < _MAX_ITERATIONS:
        present_correlators = canonical_variable_sort(
            symbol
            for equation in remaining
            for symbol in equation.free_symbols
            if symbol in correlator_set and symbol not in excluded_set
        )
        depths = [
            depth
            for depth in sorted({loop_variable_depth(var) for var in present_correlators}, reverse=True)
            if depth >= _MINIMUM_SOLVE_DEPTH
        ]
        if not depths:
            break
        solved_this_pass = False
        for depth in depths:
            target_vars = sorted([var for var in present_correlators if loop_variable_depth(var) == depth], key=str)
            target_set = set(target_vars)
            candidate_equations = [
                equation
                for equation in remaining
                if not (equation.free_symbols & excluded_set) and equation.free_symbols & target_set
            ]
            if not candidate_equations:
                continue

            data = _sparse_linear_block_rule_data(
                candidate_equations,
                target_vars,
                simplify_equations=simplify_equations,
                simplify=simplify,
                progress_callback=progress_callback,
                progress_prefix={"depth": depth, "iteration": iteration + 1},
            )
            block_rules = [
                (lhs, rhs) for lhs, rhs in data["Rules"] if lhs != rhs and not (rhs.free_symbols & excluded_set)
            ]
            _emit_progress(
                progress_callback,
                "correlator_linear_block_done",
                depth=depth,
                equation_count=len(candidate_equations),
                linear_equation_count=data["EquationCount"],
                rank=data["Rank"],
                rule_count=len(block_rules),
            )
            if not block_rules:
                continue

            rules.extend(block_rules)
            rule_map = compose_rules(dict(block_rules))
            rule_symbols = set(rule_map)
            updated_remaining = []
            for eq in remaining:
                if eq.free_symbols & rule_symbols:
                    eq = sp.expand(eq.xreplace(rule_map))
                    if simplify_equations:
                        eq = simplify(eq)
                updated_remaining.append(eq)
            remaining = _dedup_equations(updated_remaining)
            solved_this_pass = True
            if checkpoint is not None and partial_config is not None:
                checkpoint.save(
                    _CHECKPOINT_STAGE,
                    {
                        "Config": partial_config,
                        "State": {"Remaining": remaining, "Rules": rules, "Iteration": iteration + 1},
                    },
                )
            break

        iteration += 1
        if not solved_this_pass:
            break

    return CorrelatorConstraintResult(
        rules=_normalize_correlator_rules(rules, simplify if simplify_equations else None),
        reduced_equations=remaining,
        iterations=iteration,
        terminated_by_max_iterations=iteration >= _MAX_ITERATIONS,
    )
