from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

import sympy as sp

from ..model import LoopModel
from ..solver import omega_polynomial_to_g_curve
from ..solver.common import _max_loop_symbol_level
from ..solver.poly_bridge import PolynomialSpace
from ..variables import loop_symbol


def polynomial_space(symbols: list[sp.Symbol]) -> PolynomialSpace:
    """The exact FLINT bridge over ``symbols`` (sorted by name for a stable generator order)."""
    return PolynomialSpace(sorted(symbols, key=str))


def curve_degrees(expr: sp.Expr) -> dict[sp.Symbol, int]:
    """Return the degree in each symbol that occurs in the polynomial.

    Read the multivariate support in FLINT to combine like terms and avoid
    SymPy's expression domain for coefficients involving other variables.
    If conversion fails, issue a warning and use a multivariate SymPy
    polynomial of the numerator after clearing denominators.
    """
    symbols = sorted(expr.free_symbols, key=str)
    if not symbols:
        return {}
    poly = polynomial_space(symbols).to_fmpq_mpoly(expr)
    if poly is not None:
        return {symbol: int(degree) for symbol, degree in zip(symbols, poly.degrees(), strict=True) if degree > 0}
    warnings.warn(
        "curve_degrees: expression is not a polynomial with rational coefficients; "
        "falling back to a multivariate Poly",
        stacklevel=2,
    )
    numerator = sp.expand(sp.fraction(sp.together(expr))[0])
    gens = sorted(numerator.free_symbols, key=str)
    if not gens:
        return {}
    try:
        poly = sp.Poly(numerator, *gens, domain="QQ")
    except sp.polys.polyerrors.BasePolynomialError:
        poly = sp.Poly(numerator, *gens)
    return {gen: int(degree) for gen, degree in zip(gens, poly.degree_list(), strict=True) if degree > 0}


def curve_attacher(
    convention: str | None,
    *,
    degree_symbols: tuple[str, ...] = ("omega", "z"),
    report_g_curve: bool = False,
) -> Callable[..., None]:
    """Build a reporting hook for the curve and its degrees in ``degree_symbols``.

    Optional fields record the resolvent convention and the fixed-boundary
    curve ``F(x, y)``. Missing curves produce ``None`` for the requested fields.
    """

    def attach(
        checkpoint: dict[str, Any],
        *,
        spectral_polynomial: sp.Expr | None,
        params: dict[str, sp.Symbol],
        parameter_sample: dict[sp.Symbol, sp.Expr],
        symbolic_parameters: bool,
    ) -> None:
        checkpoint["spectral_polynomial"] = spectral_polynomial
        degrees = None if spectral_polynomial is None else curve_degrees(spectral_polynomial)
        for name in degree_symbols:
            symbol = loop_symbol(name) if name == "omega" else params.get(name, sp.Symbol(name))
            checkpoint[f"spectral_polynomial_degree_{name}"] = (
                None if degrees is None else degrees.get(symbol, 0)
            )
        if convention is not None:
            checkpoint["spectral_polynomial_convention"] = None if spectral_polynomial is None else convention
        if report_g_curve:
            _attach_g_curve_fields(checkpoint, spectral_polynomial, params, parameter_sample, symbolic_parameters)

    return attach


def _attach_g_curve_fields(
    checkpoint: dict[str, Any],
    spectral_polynomial: sp.Expr | None,
    params: dict[str, sp.Symbol],
    parameter_sample: dict[sp.Symbol, sp.Expr],
    symbolic_parameters: bool,
) -> None:
    """Fixed-boundary ``F(x, y) = P(x, t3*x**2 + t2*x - y)``, monic in its leading term."""
    if spectral_polynomial is None:
        checkpoint["curve_fxy"] = None
        checkpoint["curve_fxy_normalization"] = None
        return
    x_symbol, y_symbol = sp.symbols("x y")
    curve_fxy = omega_polynomial_to_g_curve(
        spectral_polynomial,
        omega_var=loop_symbol("omega"),
        spectral_parameter=params["z"],
        x=x_symbol,
        y=y_symbol,
        t2=params["t2"] if symbolic_parameters else parameter_sample[params["t2"]],
        t3=params["t3"] if symbolic_parameters else parameter_sample[params["t3"]],
        monic=True,
        monic_variables=(x_symbol, y_symbol),
    )
    fxy_degrees = curve_degrees(curve_fxy)
    checkpoint["curve_fxy"] = curve_fxy
    checkpoint["curve_fxy_convention"] = "F(x,y) = P(x, t3*x**2 + t2*x - y), so F(x, G_1^0(x)) = 0"
    checkpoint["curve_fxy_degrees"] = {"x": fxy_degrees.get(x_symbol, 0), "y": fxy_degrees.get(y_symbol, 0)}
    checkpoint["curve_fxy_normalization"] = "coefficient 1 for the term with highest exponent"


def _fast_degree_in(expr: sp.Expr, variable: sp.Symbol) -> int | None:
    if expr == 0:
        return 0
    if expr == variable:
        return 1
    if not expr.has(variable):
        return 0
    if expr.is_Add:
        degrees = [_fast_degree_in(arg, variable) for arg in expr.args]
        degrees = [degree for degree in degrees if degree is not None]
        return max(degrees) if degrees else None
    if expr.is_Mul:
        total = 0
        for arg in expr.args:
            degree = _fast_degree_in(arg, variable)
            if degree is None:
                return None
            total += degree
        return total
    if expr.is_Pow and expr.exp.is_Integer and expr.exp >= 0:
        base_degree = _fast_degree_in(expr.base, variable)
        if base_degree is None:
            return None
        return base_degree * int(expr.exp)
    return None


def _max_degree_in(expressions: list[sp.Expr], variable: sp.Symbol) -> int | None:
    degrees: list[int] = []
    for expr in expressions:
        degree = _fast_degree_in(expr, variable)
        if degree is None:
            try:
                degree = sp.degree(expr, variable)
            except Exception:
                continue
        if degree is not None:
            degrees.append(int(degree))
    return max(degrees) if degrees else None


def _equation_level_summary(model: LoopModel, equations: list[sp.Expr]) -> dict[str, Any]:
    return {
        "equation_count": len(equations),
        "max_resolvent_loop_function_level": _max_loop_symbol_level(
            equations,
            model.resolvent_symbol,
        ),
        "max_correlator_loop_function_level": _max_loop_symbol_level(
            equations,
            model.correlator_symbol,
        ),
    }


def _variation_level(variation: tuple[tuple[Any, ...], tuple[Any, ...]]) -> int:
    return len(tuple(variation[0])) + len(tuple(variation[1]))


def _variation_summary(variation_index: int, variation: tuple[tuple[Any, ...], tuple[Any, ...]]) -> dict[str, Any]:
    left, right = tuple(variation[0]), tuple(variation[1])
    return {
        "variation_index": int(variation_index),
        "level": _variation_level((left, right)),
        "left": left,
        "right": right,
    }


def _selected_resolvent_source_summary(
    model: LoopModel,
    resolvent_equations: list[sp.Expr],
    source_indices: list[int],
    *,
    generation_data: Any = None,
    source_groups: list[list[int]] | None = None,
) -> dict[str, Any]:
    return _selected_loop_equation_source_summary(
        model,
        resolvent_equations,
        source_indices,
        generation_data=generation_data,
        source_groups=source_groups,
        equation_key="resolvent_loop_equations",
    )


def _selected_correlator_source_summary(
    model: LoopModel,
    correlator_equations: list[sp.Expr],
    source_indices: list[int],
    *,
    generation_data: Any = None,
    source_groups: list[list[int]] | None = None,
) -> dict[str, Any]:
    return _selected_loop_equation_source_summary(
        model,
        correlator_equations,
        source_indices,
        generation_data=generation_data,
        source_groups=source_groups,
        equation_key="correlator_loop_equations",
    )


def _selected_loop_equation_source_summary(
    model: LoopModel,
    equations: list[sp.Expr],
    source_indices: list[int],
    *,
    generation_data: Any = None,
    equation_key: str = "loop_equations",
    source_groups: list[list[int]] | None = None,
) -> dict[str, Any]:
    selected_indices = sorted({idx for idx in source_indices if 1 <= idx <= len(equations)})
    selected_equations = [equations[idx - 1] for idx in selected_indices]
    summary = {
        "source_indices": selected_indices,
        **_equation_level_summary(model, selected_equations),
    }
    if isinstance(generation_data, list):
        unique_entries = generation_data
    else:
        unique_entries = getattr(generation_data, "unique_entries", None)
    if unique_entries is None:
        return summary

    loop_equations: list[dict[str, Any]] = []
    raw_sources: list[dict[str, Any]] = []
    variations_by_index: dict[int, dict[str, Any]] = {}
    selected_variations: list[dict[str, Any]] = []
    post_symmetry = bool(unique_entries and hasattr(unique_entries[0], "pre_symmetry_source_indices"))
    for selected_index in selected_indices:
        equation_data: dict[str, Any] = {
            "source_index": selected_index,
            "equation": equations[selected_index - 1],
        }
        loop_equations.append(equation_data)
        input_indices = [selected_index] if source_groups is None else source_groups[selected_index - 1]
        if source_groups is not None:
            equation_data["pre_reduction_source_indices"] = input_indices
        entries = [unique_entries[index - 1] for index in input_indices]
        if not entries:
            continue

        sources = [source for entry in entries for source in entry.sources]
        equation_data["source_count"] = len(sources)
        raw_indices = [source.raw_index for source in sources]
        variation_indices = sorted({source.variation_index for source in sources})
        matrix_indices = sorted({source.matrix_index for source in sources}, key=str)
        if post_symmetry:
            generated_indices = sorted({index for entry in entries for index in entry.pre_symmetry_source_indices})
            equation_data.update(
                pre_symmetry_source_indices=generated_indices,
                pre_symmetry_source_count=len(generated_indices),
                equivalent_raw_source_indices=raw_indices,
                equivalent_variation_indices=variation_indices,
                equivalent_matrix_indices=matrix_indices,
            )
        else:
            equation_data.update(
                raw_source_indices=raw_indices,
                variation_indices=variation_indices,
                matrix_indices=matrix_indices,
            )

        # With upfront symmetry one representative suffices for each row.
        # Without it the variation inventory retains every generating source.
        for source in sources[:1] if post_symmetry else sources:
            variation = _variation_summary(source.variation_index, source.variation)
            raw = {
                "source_index": selected_index,
                "raw_index": source.raw_index,
                "variation_index": source.variation_index,
                "variation_level": variation["level"],
                "variation": {"left": variation["left"], "right": variation["right"]},
                "matrix_index": source.matrix_index,
            }
            raw_sources.append(raw)
            if source is sources[0]:
                equation_data.update(
                    raw_source_index=source.raw_index,
                    variation_index=source.variation_index,
                    variation_level=raw["variation_level"],
                    variation=raw["variation"],
                    matrix_index=source.matrix_index,
                )
            if post_symmetry:
                selected_variations.append(
                    {"source_index": selected_index, "raw_index": source.raw_index,
                     "matrix_index": source.matrix_index, **variation}
                )
            else:
                variations_by_index[source.variation_index] = variation

    variations = (
        selected_variations
        if post_symmetry
        else [variations_by_index[index] for index in sorted(variations_by_index)]
    )
    summary.update(
        {
            equation_key: loop_equations,
            "raw_loop_equation_sources": raw_sources,
            "variations": variations,
            "variation_count": len(variations),
            "max_variation_level": max((variation["level"] for variation in variations), default=0),
        }
    )
    return summary
