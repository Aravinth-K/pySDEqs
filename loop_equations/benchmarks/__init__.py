"""Registered matrix models and the shared benchmark runner.

Use :func:`run_benchmark` with a name from :data:`BENCHMARKS` or pass a
:class:`LoopEquationBenchmarkSpec` to :func:`run_loop_equation_benchmark`.
The command-line equivalent is ``python -m loop_equations.benchmarks <name>``.
"""

from ._export import (
    split_support_presentation_payload,
    support_presentation_payload,
    wolfram_computed_data_export_strings,
    wolfram_curve_json_export_strings,
    wolfram_data_export_strings,
    wolfram_export_string,
    write_wolfram_curve_json_export,
    write_wolfram_data_export,
    write_wolfram_export,
)
from ._models import (
    build_generic_cubic_two_matrix_model,
    build_three_state_potts_free_boundary_model,
    build_three_state_potts_mixed_boundary_model,
    build_three_state_potts_model,
    build_three_state_potts_quartic_node_model,
    build_three_state_potts_weighted_boundary_model,
    generic_cubic_two_matrix_parameter_sample,
    three_state_potts_parameter_sample,
    three_state_potts_quartic_node_parameter_sample,
)
from ._registry import BENCHMARKS, run_benchmark
from ._standard import LoopEquationBenchmarkSpec, run_loop_equation_benchmark

__all__ = [
    "BENCHMARKS",
    "LoopEquationBenchmarkSpec",
    "build_generic_cubic_two_matrix_model",
    "build_three_state_potts_free_boundary_model",
    "build_three_state_potts_mixed_boundary_model",
    "build_three_state_potts_model",
    "build_three_state_potts_quartic_node_model",
    "build_three_state_potts_weighted_boundary_model",
    "generic_cubic_two_matrix_parameter_sample",
    "run_benchmark",
    "run_loop_equation_benchmark",
    "split_support_presentation_payload",
    "support_presentation_payload",
    "three_state_potts_parameter_sample",
    "three_state_potts_quartic_node_parameter_sample",
    "wolfram_computed_data_export_strings",
    "wolfram_curve_json_export_strings",
    "wolfram_data_export_strings",
    "wolfram_export_string",
    "write_wolfram_curve_json_export",
    "write_wolfram_data_export",
    "write_wolfram_export",
]
