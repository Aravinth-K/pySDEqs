from __future__ import annotations

from .checkpoint import (
    _PIPELINE_CHECKPOINT_VERSION,
    _checkpoint_config_matches,
    _PipelineCheckpoint,
)
from .errors import NoSpectralEquationsError, _ResultantNoCandidate
from .loop_symbols import (
    _has_invalid_values,
    _linear_coeff_is_zero,
    _loop_symbol_depth_counts,
    _max_loop_symbol_level,
    _maybe_simplify_linear_coeff,
    _numeric_probe_value,
    _resolvent_symbol_from_variable,
    _resolvent_variable_for_symbol,
    _resolvent_variable_level,
    _structured_loop_symbols,
    _zero,
    loop_variable_depth,
)
from .normalize import (
    _dedup_equations,
    _equation_key,
    normalize_equation,
    normalize_equation_list_with_indices,
)
from .progress import (
    ProgressCallback,
    _emit_progress,
)
from .tracked import (
    TrackedEquation,
    _canonical_tracked_entries,
    _entry_loop_symbols,
    _merge_exact_duplicates,
    _source_indices_for_local,
    _tracked_expressions,
)

__all__ = [
    "NoSpectralEquationsError",
    "ProgressCallback",
    "TrackedEquation",
    "_PIPELINE_CHECKPOINT_VERSION",
    "_PipelineCheckpoint",
    "_ResultantNoCandidate",
    "_canonical_tracked_entries",
    "_checkpoint_config_matches",
    "_dedup_equations",
    "_emit_progress",
    "_entry_loop_symbols",
    "_equation_key",
    "_has_invalid_values",
    "_linear_coeff_is_zero",
    "_loop_symbol_depth_counts",
    "_max_loop_symbol_level",
    "_maybe_simplify_linear_coeff",
    "_merge_exact_duplicates",
    "_numeric_probe_value",
    "_resolvent_symbol_from_variable",
    "_resolvent_variable_for_symbol",
    "_resolvent_variable_level",
    "_source_indices_for_local",
    "_structured_loop_symbols",
    "_tracked_expressions",
    "_zero",
    "loop_variable_depth",
    "normalize_equation",
    "normalize_equation_list_with_indices",
]
