"""Model builders for the multi-matrix models of arXiv:2409.07565.

"Bootstrapping the critical behavior of multi-matrix models" (Khalkhali,
Pagliaroli, Parfeni, Smith -- JHEP02(2025)158) studies several multi-matrix
models it calls *unsolved* (their critical behaviour is unknown, so the authors
bootstrap them numerically). These builders express them as ordered
(non-commutative) trace actions so we can ask the orthogonal question: does the
resolvent Schwinger-Dyson hierarchy *close* into a finite algebraic spectral
curve?

All models use the partition function ``exp(-N Tr S)``, resolvent on node 0
(``A``): ``omega(z) = <tr 1/(z - A)>``. The quartic interactions ``ABAB`` and
``A^2 B^2`` are genuinely distinct ordered words, so these models require the
non-commutative action engine (``create_loop_model(..., noncommutative=True)``).
"""

from __future__ import annotations

import sympy as sp

from ...model import LoopModel, create_loop_model
from ...noncommutative import noncommutative_symbols

#: Default numeric coupling: a generic small value inside the paper's regime.
#: Whether the SD hierarchy closes is a structural (generically g-independent)
#: property, so the precise value only needs to avoid accidental degeneracies.
DEFAULT_G = sp.Rational(1, 16)

#: Two-matrix quartic configurations ``(g, alpha, beta)`` from eq. (8), as the
#: sign each coupling carries relative to the base coupling ``g``.
TWO_MATRIX_QUARTIC_CONFIGS: dict[str, tuple[int, int, int]] = {
    "ggg": (1, 1, 1),
    "gmg": (1, -1, 1),
    "ggm": (1, 1, -1),
    "mgg": (-1, 1, 1),
}


def build_two_matrix_quartic_model(
    config: str = "ggg",
    max_level: int = 6,
) -> tuple[LoopModel, dict[str, sp.Expr]]:
    """Two-matrix quartic model (eq. 8):

    ``S = 1/2 (A^2 + B^2) + (g/4)(A^4 + B^4) + (alpha/2) ABAB + beta A^2 B^2``,

    with ``(g, alpha, beta)`` given by the sign triple of ``config`` times the
    base coupling ``g`` (kept symbolic). Every configuration is invariant under
    the ``A <-> B`` exchange (each interaction is individually exchange-symmetric
    as a trace), which the symmetry reduction discovers automatically.
    """
    if config not in TWO_MATRIX_QUARTIC_CONFIGS:
        raise ValueError(f"unknown config {config!r}; choose from {sorted(TWO_MATRIX_QUARTIC_CONFIGS)}")
    s_quartic, s_alpha, s_beta = TWO_MATRIX_QUARTIC_CONFIGS[config]

    A, B = noncommutative_symbols("X", 2)
    g, z = sp.symbols("g z")
    action = (
        sp.Rational(1, 2) * (A**2 + B**2)
        + (s_quartic * g / 4) * (A**4 + B**4)
        + (s_alpha * g / 2) * (A * B * A * B)
        + (s_beta * g) * (A * A * B * B)
    )
    model = create_loop_model(
        action,
        (A, B),
        max_level,
        matrix_indices=(0, 1),
        resolvent_index=0,
        spectral_parameter=z,
        noncommutative=True,
    )
    return model, {"g": g, "z": z}


def build_two_matrix_quartic_general_model(max_level: int = 6) -> tuple[LoopModel, dict[str, sp.Expr]]:
    """The FULLY GENERAL two-matrix quartic model of eq. (8), all couplings free:

    ``S = 1/2 (A^2 + B^2) + (g/4)(A^4 + B^4) + (alpha/2) ABAB + beta A^2 B^2``

    with ``g, alpha, beta`` three INDEPENDENT symbolic couplings. The four
    registered configs are special points of this model; computing its curve
    ``P(z, omega; g, alpha, beta)`` exhibits every config as a specialization.
    """
    A, B = noncommutative_symbols("X", 2)
    g, alpha, beta, z = sp.symbols("g alpha beta z")
    action = (
        sp.Rational(1, 2) * (A**2 + B**2)
        + (g / 4) * (A**4 + B**4)
        + (alpha / 2) * (A * B * A * B)
        + beta * (A * A * B * B)
    )
    model = create_loop_model(
        action, (A, B), max_level, matrix_indices=(0, 1), resolvent_index=0, spectral_parameter=z, noncommutative=True
    )
    return model, {"g": g, "alpha": alpha, "beta": beta, "z": z}


def two_matrix_quartic_general_parameter_sample(params: dict[str, sp.Expr]) -> dict[sp.Symbol, sp.Expr]:
    """A GENERIC numeric point (all couplings distinct, off the special sign loci)."""
    return {params["g"]: sp.Rational(1, 16), params["alpha"]: sp.Rational(1, 13), params["beta"]: sp.Rational(1, 11)}


def build_three_matrix_cubic_model(max_level: int = 5) -> tuple[LoopModel, dict[str, sp.Expr]]:
    """Three-matrix cubic model (eq. 4), generalizing the 3-colour model:

    ``S = 1/2 (A^2 + B^2 + C^2) + (g/3)(A^3 + B^3 + C^3) + g (ABC + ACB)``.

    The measure is fully S3-symmetric in (A, B, C); the resolvent on node 0
    leaves the B<->C exchange as the fixed-node residual symmetry.
    """
    A, B, C = noncommutative_symbols("X", 3)
    g, z = sp.symbols("g z")
    action = (
        sp.Rational(1, 2) * (A**2 + B**2 + C**2)
        + (g / 3) * (A**3 + B**3 + C**3)
        + g * (A * B * C + A * C * B)
    )
    model = create_loop_model(
        action,
        (A, B, C),
        max_level,
        matrix_indices=(0, 1, 2),
        resolvent_index=0,
        spectral_parameter=z,
        noncommutative=True,
    )
    return model, {"g": g, "z": z}


def _make_two_matrix_quartic_builder(config: str):
    def build(max_level: int = 6) -> tuple[LoopModel, dict[str, sp.Expr]]:
        return build_two_matrix_quartic_model(config, max_level)

    build.__name__ = f"build_two_matrix_quartic_{config}_model"
    build.__qualname__ = build.__name__
    return build


def two_matrix_quartic_parameter_sample(params: dict[str, sp.Expr]) -> dict[sp.Symbol, sp.Expr]:
    """Numeric coupling sample: ``g = 1/16`` (z stays symbolic)."""
    return {params["g"]: DEFAULT_G}


def three_matrix_cubic_parameter_sample(params: dict[str, sp.Expr]) -> dict[sp.Symbol, sp.Expr]:
    return {params["g"]: DEFAULT_G}


__all__ = [
    "DEFAULT_G",
    "TWO_MATRIX_QUARTIC_CONFIGS",
    "build_three_matrix_cubic_model",
    "build_two_matrix_quartic_general_model",
    "build_two_matrix_quartic_model",
    "three_matrix_cubic_parameter_sample",
    "two_matrix_quartic_general_parameter_sample",
    "two_matrix_quartic_parameter_sample",
    "_make_two_matrix_quartic_builder",
]
