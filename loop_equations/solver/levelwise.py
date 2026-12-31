from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from time import perf_counter
from typing import Any

import sympy as sp

from .common import (
    ProgressCallback,
    TrackedEquation,
    _canonical_tracked_entries,
    _checkpoint_config_matches,
    _emit_progress,
    _max_loop_symbol_level,
    _PipelineCheckpoint,
    _resolvent_variable_level,
    _tracked_expressions,
)
from .linalg import (
    NONLINEAR,
    LaurentLevelElimination,
    _linear_constraint_data,
    equations_linear_in_variables,
)
from .stage_state import LinearStageState


def _run_levelwise_linear_elimination(
    normalized_resolvent_entries: Sequence[TrackedEquation],
    resolvent_base: str,
    resolvent_vars: list[sp.Symbol],
    simplify_intermediate: bool,
    minimum_linear_elimination_level: int,
    *,
    checkpoint_signature: dict[str, Any] | None = None,
    checkpoint: _PipelineCheckpoint | None = None,
    progress_callback: ProgressCallback | None = None,
) -> LinearStageState:
    """Eliminate the resolvent levels top-down while each level is linear in its resolvents.

    Every entry equation must be canonical (expanded), as the pipeline's
    normalized entries are; working sets are deduplicated on that form. A
    linear level runs in FLINT over a Laurent ring when its data fits (see
    ``linalg.laurent``; the carried constraints then stay in FLINT between
    levels), otherwise on the general fraction-field path; both give the same
    constraints. Returns the linear levels, per-level counts, the closure start
    level (first nonlinear level) and the closure's base entries.
    """
    levels_from_vars = [
        level
        for level in (_resolvent_variable_level(var, resolvent_base) for var in resolvent_vars)
        if level is not None
    ]
    # Each entry's resolvent depth is scanned once and reused by every level below.
    entry_levels = [_max_loop_symbol_level(entry.equation, resolvent_base) for entry in normalized_resolvent_entries]
    max_level = max([0] + levels_from_vars + entry_levels)
    min_level = max(1, min(int(minimum_linear_elimination_level), max_level))

    constraints_from_higher: list[Any] = []
    stage_data_by_level: dict[int, dict[str, Any]] = {}
    linear_levels: list[int] = []
    closure_start_level = 0
    completed_levels: set[int] = set()

    checkpoint_stage = "levelwise_linear_elimination"
    correlator_rule_fingerprint = (checkpoint_signature or {}).get("CorrelatorRuleFingerprint", "")
    checkpoint_config = {
        "InputEntryCount": len(normalized_resolvent_entries),
        "ResolventVariableCount": len(resolvent_vars),
        "ResolventBase": resolvent_base,
        "MaxLevel": max_level,
        "MinimumLinearEliminationLevel": min_level,
        "SimplifyIntermediate": bool(simplify_intermediate),
        "InputSignature": checkpoint_signature or {},
    }
    cached_state = checkpoint.load(checkpoint_stage) if checkpoint is not None else None
    if _checkpoint_config_matches(cached_state, checkpoint_config):
        if cached_state.get("Done") and isinstance(cached_state.get("Result"), dict):
            result = LinearStageState.from_checkpoint_result(
                cached_state["Result"], correlator_rule_fingerprint=correlator_rule_fingerprint
            )
            _emit_progress(
                progress_callback,
                "linear_elimination_checkpoint_hit",
                completed_levels=result.levels,
                closure_start_level=result.closure_start_level,
            )
            return result
        constraints_from_higher = cached_state.get("ConstraintsFromHigher", constraints_from_higher)
        stage_data_by_level = cached_state.get("LinearStageDataByLevel", stage_data_by_level)
        linear_levels = list(cached_state.get("LinearLevels", linear_levels))
        completed_levels = {int(level) for level in cached_state.get("CompletedLevels", [])}
        if completed_levels:
            _emit_progress(
                progress_callback,
                "linear_elimination_checkpoint_resume",
                completed_levels=sorted(completed_levels, reverse=True),
                carry_count=len(constraints_from_higher),
            )
    elif isinstance(cached_state, dict):
        _emit_progress(progress_callback, "linear_elimination_checkpoint_miss")

    # The simplify_intermediate mode reshapes constraints with sp.simplify, which
    # only the general path does.
    laurent = (
        None
        if simplify_intermediate
        else LaurentLevelElimination([entry.equation for entry in normalized_resolvent_entries])
    )

    def tracked(entries: Sequence[Any]) -> list[TrackedEquation]:
        return laurent.tracked(entries) if laurent is not None else list(entries)

    for level in range(max_level, min_level - 1, -1):
        if level in completed_levels:
            _emit_progress(progress_callback, "linear_level_checkpoint_skip", level=level)
            continue
        level_base = [
            entry
            for entry, entry_level in zip(normalized_resolvent_entries, entry_levels, strict=True)
            if entry_level == level
        ]
        if not level_base and not constraints_from_higher:
            _emit_progress(progress_callback, "linear_level_empty", level=level)
            continue

        level_vars = [var for var in resolvent_vars if _resolvent_variable_level(var, resolvent_base) == level]
        prefix = {"level": level}
        level_start = perf_counter()
        working = laurent.working_set(level_base, constraints_from_higher) if laurent is not None else None
        if working is None:
            if laurent is not None:
                _emit_progress(progress_callback, "linear_level_general_path", **prefix, reason="NonLaurentEquation")
            working = _canonical_tracked_entries(
                [replace(entry, carry_constraint=False) for entry in level_base]
                + [replace(entry, carry_constraint=True) for entry in tracked(constraints_from_higher)],
                assume_normalized=True,
            )
        _emit_progress(
            progress_callback,
            "linear_level_start",
            **prefix,
            base_count=len(level_base),
            carry_count=len(constraints_from_higher),
            equation_count=len(working),
            variable_count=len(level_vars),
        )
        if not level_vars or not working:
            constraints_from_higher = working
            _emit_progress(progress_callback, "linear_level_carry_without_elimination", **prefix)
            continue

        outcome = None
        if not isinstance(working[0], TrackedEquation):
            outcome = laurent.eliminate(
                working, level_vars, progress_callback=progress_callback, progress_prefix=prefix
            )
            if outcome is None:
                working = tracked(working)
        if outcome is None:
            linearity_start = perf_counter()
            is_linear = equations_linear_in_variables(_tracked_expressions(working), level_vars)
            linearity_seconds = perf_counter() - linearity_start
            if is_linear:
                outcome = _linear_constraint_data(
                    working,
                    level_vars,
                    simplify_intermediate,
                    progress_callback=progress_callback,
                    progress_prefix=prefix,
                )
                outcome = replace(outcome, linearity_seconds=linearity_seconds)
            else:
                outcome = NONLINEAR

        if outcome is NONLINEAR:
            closure_start_level = level
            _emit_progress(progress_callback, "linear_level_nonlinear", **prefix)
            break

        level_seconds = perf_counter() - level_start
        carry_count = len(constraints_from_higher)
        constraints_from_higher = [replace(entry, carry_constraint=True) for entry in outcome.constraint_entries]
        stage_data_by_level[level] = {
            "LevelBaseEntryCount": len(level_base),
            "CarryEntryCount": carry_count,
            "EquationCount": len(working),
            "VariableCount": len(level_vars),
            "IndependentCount": outcome.independent_count,
            "DependentCount": outcome.dependent_count,
            "ConstraintCount": len(constraints_from_higher),
            "LinearityCheckSeconds": outcome.linearity_seconds,
            "EliminationSeconds": level_seconds - outcome.linearity_seconds,
            "LevelTotalSeconds": level_seconds,
        }
        linear_levels.append(level)
        completed_levels.add(level)
        if checkpoint is not None and checkpoint.path is not None:
            checkpoint.save(
                checkpoint_stage,
                {
                    "Config": checkpoint_config,
                    "Done": False,
                    "CompletedLevels": sorted(completed_levels, reverse=True),
                    "LinearLevels": linear_levels,
                    "LinearStageDataByLevel": dict(stage_data_by_level),
                    "ConstraintsFromHigher": tracked(constraints_from_higher),
                },
            )
        _emit_progress(
            progress_callback,
            "linear_level_done",
            **prefix,
            constraint_count=len(constraints_from_higher),
            seconds=level_seconds,
        )

    if closure_start_level == 0:
        closure_start_level = max(0, min_level - 1)
    nonlinear_base_entries = _canonical_tracked_entries(
        [
            entry
            for entry, entry_level in zip(normalized_resolvent_entries, entry_levels, strict=True)
            if entry_level <= closure_start_level
        ]
        + tracked(constraints_from_higher),
        assume_normalized=True,
    )
    _emit_progress(
        progress_callback,
        "linear_levels_done",
        closure_start_level=closure_start_level,
        closure_base_count=len(nonlinear_base_entries),
    )

    result = LinearStageState(
        levels=linear_levels,
        data_by_level=stage_data_by_level,
        closure_start_level=closure_start_level,
        entries=nonlinear_base_entries,
        correlator_rule_fingerprint=correlator_rule_fingerprint,
    )
    if checkpoint is not None and checkpoint.path is not None:
        checkpoint.save(
            checkpoint_stage,
            {
                "Config": checkpoint_config,
                "Done": True,
                "CompletedLevels": sorted(completed_levels, reverse=True),
                "Result": result.to_checkpoint_result(),
            },
        )
    return result
