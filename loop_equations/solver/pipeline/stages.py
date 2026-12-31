from __future__ import annotations

import sympy as sp

from ...results import (
    CorrelatorConstraintResult,
)
from ..closure import (
    _protected_resolvent_closure,
)
from ..common import (
    ProgressCallback,
    TrackedEquation,
    _checkpoint_config_matches,
    _emit_progress,
    _entry_loop_symbols,
    _loop_symbol_depth_counts,
    _PipelineCheckpoint,
)
from ..correlators import (
    _rules_fingerprint,
    solve_correlator_constraints_levelwise_linear,
)
from ..levelwise import (
    _run_levelwise_linear_elimination,
)
from ..stage_state import ClosureStageState, LinearStageState


def _run_correlator_constraint_stage(
    normalized_correlator_equations: list[sp.Expr],
    correlator_vars: list[sp.Symbol],
    *,
    simplify_intermediate: bool,
    checkpoint: _PipelineCheckpoint,
    progress_callback: ProgressCallback | None,
) -> CorrelatorConstraintResult:
    """Solve correlator constraints, reusing the checkpoint when its config matches."""
    correlator_constraint_data = CorrelatorConstraintResult(
        rules=[],
        reduced_equations=normalized_correlator_equations,
        iterations=0,
        terminated_by_max_iterations=False,
    )
    if not (normalized_correlator_equations and correlator_vars):
        return correlator_constraint_data
    correlator_checkpoint_config = {
        "EquationCount": len(normalized_correlator_equations),
        "VariableCount": len(correlator_vars),
        "SimplifyIntermediate": bool(simplify_intermediate),
        "RuleImplementationVersion": 5,
    }
    cached_correlator_constraints = checkpoint.load("correlator_constraints")
    if _checkpoint_config_matches(cached_correlator_constraints, correlator_checkpoint_config):
        correlator_constraint_data = cached_correlator_constraints["CorrelatorConstraintData"]
        _emit_progress(
            progress_callback,
            "correlator_constraints_checkpoint_hit",
            rule_count=len(correlator_constraint_data.rules),
            reduced_count=len(correlator_constraint_data.reduced_equations),
        )
    else:
        _emit_progress(
            progress_callback,
            "correlator_constraints_start",
            equation_count=len(normalized_correlator_equations),
            variable_count=len(correlator_vars),
        )
        correlator_constraint_data = solve_correlator_constraints_levelwise_linear(
            normalized_correlator_equations,
            correlator_vars,
            simplify_equations=simplify_intermediate,
            progress_callback=progress_callback,
            checkpoint=checkpoint,
            checkpoint_config=correlator_checkpoint_config,
        )
        checkpoint.save(
            "correlator_constraints",
            {
                "Config": correlator_checkpoint_config,
                "CorrelatorConstraintData": correlator_constraint_data,
            },
        )
        _emit_progress(
            progress_callback,
            "correlator_constraints_done",
            rule_count=len(correlator_constraint_data.rules),
            reduced_count=len(correlator_constraint_data.reduced_equations),
        )
    return correlator_constraint_data


def _run_linear_elimination_stage(
    entries_for_linear: list[TrackedEquation],
    resolvent_base: str,
    resolvent_vars: list[sp.Symbol],
    correlator_base: str,
    correlator_rule_map: dict[sp.Symbol, sp.Expr],
    *,
    simplify_intermediate: bool,
    minimum_linear_elimination_level: int,
    checkpoint: _PipelineCheckpoint,
    progress_callback: ProgressCallback | None,
) -> LinearStageState:
    """Run levelwise linear elimination and retain its correlator fingerprint for closure."""
    linear_input_correlator_symbols = _entry_loop_symbols(entries_for_linear, correlator_base)
    linear_checkpoint_signature = {
        "CorrelatorSymbolCount": len(linear_input_correlator_symbols),
        "CorrelatorDepthCounts": _loop_symbol_depth_counts(linear_input_correlator_symbols),
        "CorrelatorRuleCount": len(correlator_rule_map),
        # The srepr+sha256 fingerprint is only worth computing when stage
        # checkpoints can actually be persisted.
        "CorrelatorRuleFingerprint": (
            _rules_fingerprint(list(correlator_rule_map.items())) if checkpoint.path is not None else ""
        ),
    }

    _emit_progress(
        progress_callback,
        "linear_elimination_start",
        entry_count=len(entries_for_linear),
        variable_count=len(resolvent_vars),
    )
    linear_data = _run_levelwise_linear_elimination(
        entries_for_linear,
        resolvent_base,
        resolvent_vars,
        simplify_intermediate,
        minimum_linear_elimination_level,
        checkpoint_signature=linear_checkpoint_signature,
        checkpoint=checkpoint,
        progress_callback=progress_callback,
    )
    _emit_progress(
        progress_callback,
        "linear_elimination_done",
        linear_levels=linear_data.levels,
        closure_start_level=linear_data.closure_start_level,
        closure_base_count=len(linear_data.entries),
    )
    return linear_data


def _run_protected_closure_stage(
    linear: LinearStageState,
    resolvent_vars: list[sp.Symbol],
    resolvent_base: str,
    resolvent_var: sp.Symbol,
    protected_resolvent_variable: sp.Symbol | None,
    correlator_rule_map: dict[sp.Symbol, sp.Expr],
    *,
    simplify_intermediate: bool,
    extra_protected_variables: list[sp.Symbol] | None = None,
    checkpoint: _PipelineCheckpoint,
    progress_callback: ProgressCallback | None,
) -> ClosureStageState:
    """Run protected closure (plus correlator rules), preserving its checkpoint format."""
    protected_resolvent_closure = [
        var
        for var in dict.fromkeys([resolvent_var, protected_resolvent_variable, *(extra_protected_variables or [])])
        if var
    ]
    post_closure_checkpoint_config = {
        "InputEntryCount": len(linear.entries),
        "CorrelatorRuleCount": len(correlator_rule_map),
        "CorrelatorRuleFingerprint": linear.correlator_rule_fingerprint,
        "ResolventLinearClosureVersion": 3,
        "ProtectedResolventClosureVariables": [str(var) for var in protected_resolvent_closure],
        "SimplifyIntermediate": bool(simplify_intermediate),
        "ClosureStartLevel": int(linear.closure_start_level),
    }
    cached_post_closure = checkpoint.load("post_closure_stage")
    if _checkpoint_config_matches(cached_post_closure, post_closure_checkpoint_config):
        state = ClosureStageState.from_checkpoint_payload(cached_post_closure)
        _emit_progress(progress_callback, "post_closure_checkpoint_hit", post_count=len(state.entries))
    else:
        _emit_progress(
            progress_callback,
            "resolvent_linear_closure_start",
            equation_count=len(linear.entries),
            protected_count=len(protected_resolvent_closure),
            rule_count=len(correlator_rule_map),
        )
        resolvent_linear_closure_data, post_entries = _protected_resolvent_closure(
            linear.entries,
            resolvent_vars,
            resolvent_base,
            protected_resolvent_closure,
            correlator_rule_map,
            simplify_intermediate=simplify_intermediate,
            progress_callback=progress_callback,
        )
        state = ClosureStageState.from_closure_data(resolvent_linear_closure_data, post_entries)
        _emit_progress(
            progress_callback,
            "resolvent_linear_closure_done",
            solved_count=len(state.solved_variables),
            representation=state.representation,
            post_count=len(state.entries),
        )
        if checkpoint.path is not None:
            checkpoint.save("post_closure_stage", state.to_checkpoint_payload(post_closure_checkpoint_config))
    return state
