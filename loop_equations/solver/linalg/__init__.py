"""Linear-algebra helpers for the loop-equation solver.

- ``independence`` -- independent-row selection (modular probe, exact RREF).
- ``dependency`` -- dependency-coefficient reconstruction over a SymPy domain.
- ``constraints`` -- the general (fraction-field) linear level and the linearity test.
- ``laurent`` -- the same linear level in FLINT over a Laurent ring (fast path).
- ``selection`` -- public independent-subset / dependency entry points.

This package re-exports the surface imported elsewhere in the solver.
"""

from .constraints import (
    LevelConstraints,
    _linear_constraint_data,
    equations_linear_in_variables,
)
from .dependency import _dependency_coefficients
from .independence import _independent_row_data
from .laurent import NONLINEAR, LaurentLevelElimination
from .selection import (
    find_loop_equation_dependencies,
    select_independent_loop_equations,
)

__all__ = [
    "NONLINEAR",
    "LaurentLevelElimination",
    "LevelConstraints",
    "equations_linear_in_variables",
    "_linear_constraint_data",
    "_independent_row_data",
    "_dependency_coefficients",
    "select_independent_loop_equations",
    "find_loop_equation_dependencies",
]
