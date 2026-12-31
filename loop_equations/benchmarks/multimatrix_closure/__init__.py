"""Multi-matrix SD-closure benchmarks for arXiv:2409.07565.

The paper's "unsolved" two- and three-matrix models, expressed as ordered
(non-commutative) trace actions, plus a closure-verdict harness that climbs a
loop-equation level ladder and decides whether the resolvent Schwinger-Dyson
hierarchy closes into a finite algebraic spectral curve.
"""

from __future__ import annotations

from ._models import (
    TWO_MATRIX_QUARTIC_CONFIGS,
    build_three_matrix_cubic_model,
    build_two_matrix_quartic_model,
)
from ._specs import multimatrix_closure_specs
from .closure_search import ClosureVerdict, search_closure
from .symbolic_curves import (
    symbolic_curve_critical_locus,
    symbolic_curve_degrees,
    symbolic_curve_derivative_critical_point,
    symbolic_resolvent_curve,
)

__all__ = [
    "ClosureVerdict",
    "TWO_MATRIX_QUARTIC_CONFIGS",
    "build_three_matrix_cubic_model",
    "build_two_matrix_quartic_model",
    "multimatrix_closure_specs",
    "search_closure",
    "symbolic_curve_critical_locus",
    "symbolic_curve_degrees",
    "symbolic_curve_derivative_critical_point",
    "symbolic_resolvent_curve",
]
