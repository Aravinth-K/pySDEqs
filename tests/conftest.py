"""Polynomial checks and shared benchmark fixtures."""

import copy
import hashlib
import json

import pytest
import sympy as sp

from loop_equations.benchmarks import run_benchmark
from loop_equations.benchmarks._models import build_three_state_potts_model


def assert_zero(expr):
    # Every caller checks a polynomial identity, whose expanded canonical form
    # is zero exactly when the identity holds.
    assert sp.expand(expr) == 0


def assert_same_curve(actual, expected):
    ratio = sp.cancel(sp.expand(actual) / sp.expand(expected))
    assert ratio in {sp.Integer(1), sp.Integer(-1)}


def make_potts_model(max_level=6):
    model, _ = build_three_state_potts_model(max_level)
    return model


def _curve_numerator_poly(curve):
    # Using all generators keeps the coefficients in QQ. A single-generator
    # polynomial can force SymPy into the expensive EX domain on large curves.
    numerator, _ = sp.fraction(sp.together(curve))
    gens = sorted(numerator.free_symbols, key=str)
    return sp.Poly(numerator, *gens, domain="QQ")


def curve_degrees(curve):
    """``{generator name: degree}`` of a spectral curve's numerator."""
    poly = _curve_numerator_poly(curve)
    return {str(gen): degree for gen, degree in zip(poly.gens, poly.degree_list(), strict=True)}


def canonical_curve(curve):
    """Return the degrees and SHA-256 digest of the sorted monic numerator.

    Ordering generators by name and normalizing over QQ makes the digest
    invariant under rescaling by any nonzero rational number.
    """
    poly = _curve_numerator_poly(curve)
    if not poly.is_zero:
        poly = poly.monic()
    terms = sorted((tuple(monomial), str(coefficient)) for monomial, coefficient in poly.terms())
    return {
        "degrees": {str(gen): degree for gen, degree in zip(poly.gens, poly.degree_list(), strict=True)},
        "sha256": hashlib.sha256(json.dumps(terms).encode()).hexdigest(),
    }


def _detached_copy(value):
    # Copy containers but share immutable SymPy expressions to avoid rebuilding large curves.
    if isinstance(value, dict):
        return {key: _detached_copy(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return type(value)(_detached_copy(item) for item in value)
    if isinstance(value, (sp.Basic, str, bytes, int, float, complex, type(None))):
        return value
    return copy.deepcopy(value)


@pytest.fixture(scope="session")
def run_benchmark_once():
    """Cache successful runs by benchmark name and overrides for this session.

    Use ``run_solver=True, final_eliminate=True`` to share the curve computation
    across tests. Each call returns an independent copy of mutable containers.
    """
    results = {}

    def run(name, **overrides):
        key = (name, tuple(sorted(overrides.items())))
        if key not in results:
            results[key] = run_benchmark(name, **overrides)
        return _detached_copy(results[key])

    return run
