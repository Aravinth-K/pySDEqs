from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import sympy as sp
from sympy.printing.mathematica import mathematica_code

from ..variables import expression_symbols, parse_loop_symbol

WOLFRAM_DATA_CATEGORIES = (
    "metadata",
    "equations",
    "correlators",
    "spectral_curves",
    "support",
    "diagnostics",
)


def support_presentation_payload(result: dict[str, Any]) -> dict[str, Any]:
    """Return a compact view of the post-symmetry support used for the curve."""
    checkpoint = result.get("solver_checkpoint", {})
    return _support_payload(
        result,
        checkpoint.get("minimal_resolvent_sources_for_spectral", {}) or {},
        equation_key="resolvent_loop_equations",
        default_index_space="generated_resolvent_equations",
    )


def _support_payload(
    result: dict[str, Any],
    support: dict[str, Any],
    *,
    equation_key: str,
    default_index_space: str,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for entry in support.get(equation_key, []):
        rows.append(
            {
                "source_index": entry.get("source_index"),
                "variation_index": entry.get("variation_index"),
                "variation_level": entry.get("variation_level"),
                "matrix_index": entry.get("matrix_index"),
                "variation": entry.get("variation"),
                **(
                    {"pre_reduction_source_indices": entry["pre_reduction_source_indices"]}
                    if "pre_reduction_source_indices" in entry else {}
                ),
                "pre_symmetry_source_indices": entry.get("pre_symmetry_source_indices", []),
                "equivalent_variation_indices": entry.get(
                    "equivalent_variation_indices", entry.get("variation_indices", [])
                ),
                "equivalent_matrix_indices": entry.get("equivalent_matrix_indices", entry.get("matrix_indices", [])),
                "equation": entry.get("equation"),
            }
        )
    return {
        "model": result.get("model"),
        "workflow": result.get("workflow"),
        "index_space": support.get("index_space", default_index_space),
        "equation_count": support.get("equation_count", len(rows)),
        "source_indices": support.get("source_indices", []),
        "variation_count": support.get("variation_count", len(rows)),
        "max_variation_level": support.get("max_variation_level", 0),
        "max_resolvent_loop_function_level": support.get("max_resolvent_loop_function_level", 0),
        "max_correlator_loop_function_level": support.get("max_correlator_loop_function_level", 0),
        "variations": support.get("variations", []),
        "rows": rows,
    }


def split_support_presentation_payload(result: dict[str, Any]) -> dict[str, Any]:
    """Return separate support payloads for reduced resolvent/correlator sectors."""
    checkpoint = result.get("solver_checkpoint", {})
    return {
        "minimal_resolvent": support_presentation_payload(result),
        "reduced_resolvent": _support_payload(
            result,
            checkpoint.get("reduced_resolvent_sources", {}) or {},
            equation_key="resolvent_loop_equations",
            default_index_space="post_symmetry_resolvent_equations",
        ),
        "reduced_correlator": _support_payload(
            result,
            checkpoint.get("reduced_correlator_sources", {}) or {},
            equation_key="correlator_loop_equations",
            default_index_space="post_symmetry_correlator_equations",
        ),
    }


def _safe_wolfram_symbol_name(symbol: sp.Symbol) -> str:
    parsed = parse_loop_symbol(symbol)
    if parsed is not None:
        base, indices = parsed
        if indices:
            return base + "".join(f"${index}" for index in indices)
        return base
    return str(symbol).replace("__", "$")


def _symbol_replacements(expressions: list[sp.Expr]) -> dict[sp.Symbol, sp.Symbol]:
    symbols = expression_symbols(expressions)
    return {symbol: sp.Symbol(_safe_wolfram_symbol_name(symbol)) for symbol in symbols}


def _wolfram_expr(expr: sp.Expr, replacements: dict[sp.Symbol, sp.Symbol]) -> str:
    return mathematica_code(sp.expand(expr.xreplace(replacements)))


def _wolfram_string(value: str) -> str:
    return json.dumps(value)


def _wolfram_value(value: Any, replacements: dict[sp.Symbol, sp.Symbol]) -> str:
    if isinstance(value, sp.Expr):
        return _wolfram_expr(value, replacements)
    if isinstance(value, dict):
        fields = [
            f"{_wolfram_string(str(key))} -> {_wolfram_value(value[key], replacements)}"
            for key in sorted(value, key=str)
        ]
        return "<|" + ", ".join(fields) + "|>"
    if isinstance(value, (tuple, list)):
        return "{" + ", ".join(_wolfram_value(item, replacements) for item in value) + "}"
    if isinstance(value, set):
        return "{" + ", ".join(_wolfram_value(item, replacements) for item in sorted(value, key=str)) + "}"
    if isinstance(value, bool):
        return "True" if value else "False"
    if value is None:
        return "None"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return repr(value)
    return _wolfram_string(str(value))


def _wolfram_association(data: dict[str, Any], replacements: dict[sp.Symbol, sp.Symbol]) -> str:
    return _wolfram_fields([(str(key), _wolfram_value(value, replacements)) for key, value in data.items()])


def _coerce_rule_items(rules: Any) -> list[tuple[Any, Any]]:
    if isinstance(rules, dict):
        return list(rules.items())
    items: list[tuple[Any, Any]] = []
    for rule in rules or []:
        if isinstance(rule, (tuple, list)) and len(rule) == 2:
            items.append((rule[0], rule[1]))
    return items


def _wolfram_rule_list(rules: Any, replacements: dict[sp.Symbol, sp.Symbol]) -> str:
    rendered: list[str] = []
    for lhs, rhs in _coerce_rule_items(rules):
        lhs_text = _wolfram_value(lhs, replacements)
        rhs_text = _wolfram_value(rhs, replacements)
        rendered.append(f"{lhs_text} -> {rhs_text}")
    return "{" + ", ".join(rendered) + "}"


def _wolfram_equation_list(equations: list[sp.Expr], replacements: dict[sp.Symbol, sp.Symbol]) -> str:
    return "{\n" + ",\n".join(_wolfram_expr(equation, replacements) + " == 0" for equation in equations) + "\n}"


def _safe_export_name(name: str) -> str:
    safe = "".join(char if char.isalnum() or char in {"_", "-"} else "_" for char in str(name).strip())
    return safe or "loop_equations_export"


def _linear_pre_elimination_for_export(data: dict[str, Any]) -> dict[str, Any]:
    linear = dict(data)
    rules = linear.pop("Rules", {})
    denominators = linear.pop("Denominators", [])
    linear["RuleCount"] = len(_coerce_rule_items(rules))
    linear["DenominatorCount"] = len(denominators or [])
    return linear


def _wolfram_export_context(result: dict[str, Any]) -> dict[str, Any]:
    checkpoint = result.get("solver_checkpoint", {})
    split_support = split_support_presentation_payload(result)
    final_input = checkpoint.get("final_elimination_input", {}) or {}
    final_diagnostics = checkpoint.get("final_elimination_diagnostics", {}) or {}
    linear_pre_elimination = final_diagnostics.get("LinearPreElimination", {}) or {}
    context = {
        "checkpoint": checkpoint,
        "support": split_support["minimal_resolvent"],
        "split_support": split_support,
        "final_input": final_input,
        "final_diagnostics": final_diagnostics,
        "final_equations": [eq for eq in final_input.get("SelectedEquations", []) if isinstance(eq, sp.Expr)],
        "spectral_polynomial": checkpoint.get("spectral_polynomial"),
        "correlator_rules": checkpoint.get("correlator_rules", []) or [],
        "final_derived_correlator_rules": final_diagnostics.get("DerivedCorrelatorRules", []) or [],
        "eliminate_variables": list(final_diagnostics.get("EliminateVariables", [])),
        "protected_variables": [
            sp.Symbol(str(variable)) for variable in checkpoint.get("protected_resolvent_closure_variables", [])
        ],
    }
    expressions = list(context["final_equations"])
    for _, sector, _ in _SUPPORT_SECTORS:
        rows = split_support[sector].get("rows", [])
        equations = [row["equation"] for row in rows if isinstance(row.get("equation"), sp.Expr)]
        context[f"{sector}_rows"] = rows
        context[f"{sector}_equations"] = equations
        expressions.extend(equations)
    if isinstance(context["spectral_polynomial"], sp.Expr):
        expressions.append(context["spectral_polynomial"])
    for rules in (
        context["correlator_rules"],
        context["final_derived_correlator_rules"],
        linear_pre_elimination.get("Rules", {}) or {},
    ):
        expressions.extend(value for pair in _coerce_rule_items(rules) for value in pair if isinstance(value, sp.Expr))
    expressions.extend(
        value for value in (linear_pre_elimination.get("Denominators", []) or []) if isinstance(value, sp.Expr)
    )
    expressions.extend(value for value in context["eliminate_variables"] if isinstance(value, sp.Expr))
    expressions.extend(context["protected_variables"])
    context["replacements"] = _symbol_replacements(expressions)
    context["symbol_map"] = _symbol_map(context["replacements"])
    return context


def _symbol_map(replacements: dict[sp.Symbol, sp.Symbol]) -> dict[str, str]:
    return {
        str(original): str(replacement)
        for original, replacement in sorted(replacements.items(), key=lambda item: str(item[0]))
        if str(original) != str(replacement)
    }


def wolfram_export_string(result: dict[str, Any]) -> str:
    """Render selected benchmark support and spectral inputs as Wolfram code."""
    context = _wolfram_export_context(result)
    replacements = context["replacements"]
    metadata = {
        "Model": str(result.get("model")),
        "Workflow": str(result.get("workflow")),
        "IndexSpace": str(context["support"].get("index_space")),
    }
    rows = (
        "{\n" + ",\n".join(_wolfram_association(row, replacements) for row in context["minimal_resolvent_rows"]) + "\n}"
    )
    assignments = [
        ("benchmarkMetadata", _wolfram_association(metadata, replacements)),
        ("symbolMap", _wolfram_association(context["symbol_map"], replacements)),
        ("protectedVariables", _wolfram_value(context["protected_variables"], replacements)),
        ("eliminateVariables", _wolfram_value(context["eliminate_variables"], replacements)),
        ("postSymmetrySupport", rows),
        ("postSymmetryLoopEquations", _wolfram_equation_list(context["minimal_resolvent_equations"], replacements)),
        ("finalSpectralInputEquations", _wolfram_equation_list(context["final_equations"], replacements)),
    ]
    fields = [
        ("Metadata", "benchmarkMetadata"),
        ("SymbolMap", "symbolMap"),
        ("ProtectedVariables", "protectedVariables"),
        ("EliminateVariables", "eliminateVariables"),
        ("PostSymmetrySupport", "postSymmetrySupport"),
        ("PostSymmetryLoopEquations", "postSymmetryLoopEquations"),
        ("FinalSpectralInputEquations", "finalSpectralInputEquations"),
        ("SpectralPolynomial", "spectralPolynomial"),
    ]
    polynomial = context["spectral_polynomial"]
    polynomial = polynomial if isinstance(polynomial, sp.Expr) else None
    return (
        "(* Generated by loop_equations. Expressions are equations == 0. *)\n"
        + _assignments(assignments)
        + _spectral_assignments(polynomial, replacements)
        + "loop_equationsExport = <|\n"
        + ",\n".join(f"{_wolfram_string(key)} -> {value}" for key, value in fields)
        + "\n|>;\n"
    )


def _wolfram_fields(fields: list[tuple[str, str]]) -> str:
    """An ordered association whose values are already rendered Wolfram code."""
    return "<|" + ", ".join(f"{_wolfram_string(key)} -> {value}" for key, value in fields) + "|>"


def _assignments(values: list[tuple[str, str]], *, separator: str = "\n") -> str:
    return "".join(f"{name} = {value};{separator}" for name, value in values)


def _categorized_export(
    export_name: str,
    comment: str,
    categories: dict[str, tuple[str, str, str]],
) -> dict[Path, str]:
    """Render each category's (result variable, association, preceding assignments).

    Both input adapters provide this small rendering payload. Expressions have
    already been rendered; saved-curve strings are never parsed here.
    """
    header = f"(* {comment} *)\nloopEquationExportName = {_wolfram_string(export_name)};\n\n"
    return {
        Path(category) / f"{export_name}.wl": (f"{header}{assignments}{variable} = {association};\n\n{variable}\n")
        for category, (variable, association, assignments) in categories.items()
    }


_EQUATION_VARIABLES = (
    ("MinimalResolventLoopEquations", "minimalResolventLoopEquations"),
    ("ReducedResolventLoopEquations", "reducedResolventLoopEquations"),
    ("ReducedCorrelatorLoopEquations", "reducedCorrelatorLoopEquations"),
    ("FinalSpectralInputEquations", "finalSpectralInputEquations"),
)
_SUPPORT_SECTORS = (
    ("MinimalResolvent", "minimal_resolvent", "minimalResolvent"),
    ("ReducedResolvent", "reduced_resolvent", "reducedResolvent"),
    ("ReducedCorrelator", "reduced_correlator", "reducedCorrelator"),
)


def _equations_category(
    equation_sets: dict[str, list[sp.Expr]],
    replacements: dict[sp.Symbol, sp.Symbol],
    *,
    computed_sets: dict[str, list[sp.Expr]] | None = None,
) -> tuple[str, str, str]:
    assignments = [
        (variable, _wolfram_equation_list(equation_sets.get(key, []), replacements))
        for key, variable in _EQUATION_VARIABLES
    ]
    fields = list(_EQUATION_VARIABLES)
    alias = ("postSymmetryLoopEquations", "minimalResolventLoopEquations")
    if computed_sets is None:
        assignments.insert(3, alias)
        fields.insert(3, ("PostSymmetryLoopEquations", alias[0]))
        text = _assignments(assignments, separator="\n\n")
    else:
        extras = [
            (_safe_export_name(key), _wolfram_equation_list(equations, replacements))
            for key, equations in sorted(computed_sets.items())
        ]
        text = _assignments(extras, separator="\n\n") + _assignments([*assignments, alias]) + "\n"
        fields.append(
            ("ComputedEquationSets", _wolfram_fields([(key, _safe_export_name(key)) for key in sorted(computed_sets)]))
        )
    return "loopEquationEquations", _wolfram_fields(fields), text


def _correlators_category(
    rules: Any,
    derived_rules: Any,
    replacements: dict[sp.Symbol, sp.Symbol],
    *,
    rule_separator: str,
) -> tuple[str, str, str]:
    assignments = _assignments(
        [("correlatorRules", _wolfram_rule_list(rules, replacements))], separator=rule_separator
    ) + _assignments(
        [("finalDerivedCorrelatorRules", _wolfram_rule_list(derived_rules, replacements))], separator="\n\n"
    )
    fields = [
        ("CorrelatorRules", "correlatorRules"),
        ("FinalDerivedCorrelatorRules", "finalDerivedCorrelatorRules"),
        ("CorrelatorRuleCount", str(len(_coerce_rule_items(rules)))),
        ("FinalDerivedCorrelatorRuleCount", str(len(_coerce_rule_items(derived_rules)))),
    ]
    return "loopEquationCorrelators", _wolfram_fields(fields), assignments


def _spectral_assignments(polynomial: sp.Expr | str | None, replacements: dict[sp.Symbol, sp.Symbol]) -> str:
    missing = 'Missing["NotComputed"]'
    polynomial_text = missing if polynomial is None else _wolfram_expr_text(polynomial, replacements)
    equation_text = missing if polynomial is None else "spectralPolynomial == 0"
    return _assignments([("spectralPolynomial", polynomial_text), ("spectralCurveEquation", equation_text)])


def _spectral_category(
    polynomial: sp.Expr | str | None,
    metadata: dict[str, Any],
    replacements: dict[sp.Symbol, sp.Symbol],
) -> tuple[str, str, str]:
    assignments = _spectral_assignments(polynomial, replacements) + "\n"
    fields = [
        ("SpectralPolynomial", "spectralPolynomial"),
        ("SpectralCurveEquation", "spectralCurveEquation"),
        *((key, _wolfram_value(value, replacements)) for key, value in metadata.items()),
    ]
    return "loopEquationSpectralCurve", _wolfram_fields(fields), assignments


def wolfram_data_export_strings(
    result: dict[str, Any],
    *,
    name: str | None = None,
) -> dict[Path, str]:
    """Render a split Wolfram data export keyed by paths under ``wolfram/data``."""
    context = _wolfram_export_context(result)
    checkpoint = context["checkpoint"]
    support = context["support"]
    split_support = context["split_support"]
    replacements = context["replacements"]
    export_name = _safe_export_name(name or str(result.get("model") or "loop_equations_export"))
    equation_sets = {
        key: context[context_key]
        for (key, _), context_key in zip(
            _EQUATION_VARIABLES,
            (
                "minimal_resolvent_equations",
                "reduced_resolvent_equations",
                "reduced_correlator_equations",
                "final_equations",
            ),
            strict=True,
        )
    }
    metadata = {
        "Model": result.get("model"),
        "Workflow": result.get("workflow"),
        "ClosureMode": result.get("closure_mode"),
        "MaxLevel": result.get("max_level"),
        "ResolventLevel": result.get("resolvent_level"),
        "CorrelatorLevel": result.get("correlator_level"),
        "ParameterMode": result.get("parameter_mode"),
        "SymbolicParameters": result.get("symbolic_parameters"),
        "PotentialParameterSubstitution": result.get("potential_parameter_substitution", {}),
        "SymbolMap": context["symbol_map"],
        "ProtectedVariables": context["protected_variables"],
        "EliminateVariables": context["eliminate_variables"],
        "PostSymmetryResolventEquationCount": checkpoint.get("post_symmetry_resolvent_count"),
        "PostSymmetryCorrelatorEquationCount": checkpoint.get("post_symmetry_correlator_count"),
        "MinimalResolventEquationCount": len(context["minimal_resolvent_equations"]),
        "ReducedResolventEquationCount": len(context["reduced_resolvent_equations"]),
        "ReducedCorrelatorEquationCount": len(context["reduced_correlator_equations"]),
        "FinalSelectedEquationCount": context["final_input"].get("SelectedEquationCount"),
        "SpectralPolynomialDegreeOmega": checkpoint.get("spectral_polynomial_degree_omega"),
        "SpectralPolynomialDegreeZ": checkpoint.get("spectral_polynomial_degree_z"),
        "SpectralPolynomialConvention": checkpoint.get("spectral_polynomial_convention"),
    }
    if "potential_parameter_sample" in result:
        metadata["PotentialParameterSample"] = result["potential_parameter_sample"]
    rows = [
        (
            f"{prefix}Support",
            "{\n"
            + ",\n".join(_wolfram_association(row, replacements=replacements) for row in context[f"{sector}_rows"])
            + "\n}",
        )
        for _, sector, prefix in _SUPPORT_SECTORS
    ]
    variations = [
        (f"{prefix}Variations", _wolfram_value(split_support[sector].get("variations", []), replacements))
        for _, sector, prefix in _SUPPORT_SECTORS
    ]
    support_assignments = (
        _assignments(rows)
        + "\n"
        + _assignments(variations)
        + "\n"
        + _assignments([("postSymmetrySupport", "minimalResolventSupport")], separator="\n\n")
    )
    support_fields = [
        ("IndexSpace", _wolfram_value(support.get("index_space"), replacements)),
        ("EquationCount", _wolfram_value(support.get("equation_count"), replacements)),
        ("SourceIndices", _wolfram_value(support.get("source_indices", []), replacements)),
        ("Rows", "postSymmetrySupport"),
    ]
    support_fields.extend(
        (
            key,
            _wolfram_fields(
                [
                    ("IndexSpace", _wolfram_value(split_support[sector].get("index_space"), replacements)),
                    ("Rows", f"{prefix}Support"),
                    ("Variations", f"{prefix}Variations"),
                ]
            ),
        )
        for key, sector, prefix in _SUPPORT_SECTORS
    )
    final_diagnostics = dict(context["final_diagnostics"])
    final_diagnostics["DerivedCorrelatorRules"] = "See loopEquationCorrelators"
    if isinstance(final_diagnostics.get("LinearPreElimination"), dict):
        final_diagnostics["LinearPreElimination"] = _linear_pre_elimination_for_export(
            final_diagnostics["LinearPreElimination"]
        )
    diagnostic_assignments = [
        ("protectedVariables", _wolfram_value(context["protected_variables"], replacements)),
        ("eliminateVariables", _wolfram_value(context["eliminate_variables"], replacements)),
        (
            "finalEliminationDiagnostics",
            _wolfram_association(final_diagnostics, replacements=replacements),
        ),
        ("linearLevelSummary", _wolfram_value(checkpoint.get("linear_level_summary", []), replacements)),
    ]
    diagnostic_fields = [
        ("ProtectedVariables", "protectedVariables"),
        ("EliminateVariables", "eliminateVariables"),
        ("FinalEliminationDiagnostics", "finalEliminationDiagnostics"),
        ("LinearLevelSummary", "linearLevelSummary"),
    ]
    polynomial = context["spectral_polynomial"]
    return _categorized_export(
        export_name,
        "Generated by loop_equations. Load with wolfram/LoadLoopEquationData.wl.",
        {
            "metadata": (
                "loopEquationMetadata",
                _wolfram_association(metadata, replacements=replacements),
                "",
            ),
            "equations": _equations_category(equation_sets, replacements),
            "correlators": _correlators_category(
                context["correlator_rules"],
                context["final_derived_correlator_rules"],
                replacements,
                rule_separator="\n\n",
            ),
            "spectral_curves": _spectral_category(
                polynomial if isinstance(polynomial, sp.Expr) else None,
                {
                    "DegreeOmega": checkpoint.get("spectral_polynomial_degree_omega"),
                    "DegreeZ": checkpoint.get("spectral_polynomial_degree_z"),
                    "Convention": checkpoint.get("spectral_polynomial_convention"),
                },
                replacements,
            ),
            "support": ("loopEquationSupport", _wolfram_fields(support_fields), support_assignments),
            "diagnostics": (
                "loopEquationDiagnostics",
                _wolfram_fields(diagnostic_fields),
                _assignments(diagnostic_assignments) + "\n",
            ),
        },
    )


def _coerce_expr(value: sp.Expr | str | None) -> sp.Expr | str | None:
    """Parse trusted saved curves. SymPy evaluates expression strings."""
    if value is None:
        return None
    if isinstance(value, sp.Expr):
        return value
    try:
        return sp.sympify(value)
    except (RecursionError, SyntaxError, ValueError):
        return value


def _symbol_replacements_from_strings(expressions: list[str]) -> dict[sp.Symbol, sp.Symbol]:
    tokens: set[str] = set()
    for expression in expressions:
        tokens.update(re.findall(r"\b[A-Za-z][A-Za-z0-9_]*\b", expression))
    replacements: dict[sp.Symbol, sp.Symbol] = {}
    for token in tokens:
        if "__" not in token:
            continue
        original = sp.Symbol(token)
        replacement = sp.Symbol(_safe_wolfram_symbol_name(original))
        if original != replacement:
            replacements[original] = replacement
    return replacements


def _wolfram_expr_text(expr: sp.Expr | str, replacements: dict[sp.Symbol, sp.Symbol]) -> str:
    if isinstance(expr, sp.Expr):
        return _wolfram_expr(expr, replacements)
    text = expr.replace("**", "^")
    token_replacements = {
        str(original): str(replacement)
        for original, replacement in sorted(replacements.items(), key=lambda item: len(str(item[0])), reverse=True)
        if str(original) != str(replacement)
    }
    for original, replacement in token_replacements.items():
        text = re.sub(rf"\b{re.escape(original)}\b", replacement, text)
    return text


def _curve_json_payload(path: str | Path, *, name: str | None = None, model: str | None = None) -> dict[str, Any]:
    source_path = Path(path)
    data = json.loads(source_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{source_path} must contain a JSON object")
    polynomial = data.get("spectral_polynomial", data.get("polynomial"))
    checkpoint = data.get("solver_checkpoint")
    if polynomial is None and isinstance(checkpoint, dict):
        polynomial = checkpoint.get("spectral_polynomial")
        # The full benchmark report also contains large support and elimination
        # records. This importer exports the curve and its run metadata only.
        run_records = {"solver_checkpoint", "problem_reduction", "custom_final_elimination", "substitution_solver"}
        metadata = {key: value for key, value in data.items() if key not in run_records}
        metadata["degrees"] = {
            key.removeprefix("spectral_polynomial_degree_"): value
            for key, value in checkpoint.items()
            if key.startswith("spectral_polynomial_degree_")
        }
        if "spectral_polynomial_convention" in checkpoint:
            metadata["convention"] = checkpoint["spectral_polynomial_convention"]
        if "parameter_substitution" in checkpoint:
            metadata["parameter_substitution"] = checkpoint["parameter_substitution"]
        if model is None:
            model = data.get("model")
    else:
        metadata = {key: value for key, value in data.items() if key not in {"spectral_polynomial", "polynomial"}}
    if polynomial is None:
        raise ValueError(f"{source_path} has no spectral polynomial at the top level or under 'solver_checkpoint'")
    metadata["SourcePath"] = str(source_path)
    if model is not None:
        metadata["Model"] = model
    return {
        "name": name or source_path.stem,
        "spectral_polynomial": polynomial,
        "metadata": metadata,
    }


def _degree_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    if isinstance(metadata.get("degrees"), dict):
        return dict(metadata["degrees"])
    degrees: dict[str, Any] = {}
    for key, value in metadata.items():
        if key.startswith("deg_"):
            degrees[key.removeprefix("deg_")] = value
    return degrees


def wolfram_computed_data_export_strings(
    *,
    name: str,
    spectral_polynomial: sp.Expr | str | None = None,
    metadata: dict[str, Any] | None = None,
    equation_sets: dict[str, list[sp.Expr | str]] | None = None,
    correlator_rules: Any = None,
    final_derived_correlator_rules: Any = None,
    support: dict[str, Any] | None = None,
    diagnostics: dict[str, Any] | None = None,
) -> dict[Path, str]:
    """Render a categorized Wolfram export from already-computed data.

    This is intentionally looser than :func:`wolfram_data_export_strings`: callers
    can provide just a spectral polynomial and metadata, or add precomputed
    equation/support/rule payloads when they have them.
    """
    export_name = _safe_export_name(name)
    metadata = dict(metadata or {})
    diagnostics = dict(diagnostics or {})
    support = dict(support or {})
    polynomial = _coerce_expr(spectral_polynomial)
    equation_sets = {
        key: [_coerce_expr(equation) for equation in equations] for key, equations in (equation_sets or {}).items()
    }
    typed_equation_sets: dict[str, list[sp.Expr]] = {
        key: [equation for equation in equations if isinstance(equation, sp.Expr)]
        for key, equations in equation_sets.items()
    }

    expressions: list[sp.Expr] = []
    expression_strings: list[str] = []
    if isinstance(polynomial, sp.Expr):
        expressions.append(polynomial)
    elif isinstance(polynomial, str):
        expression_strings.append(polynomial)
    for equations in typed_equation_sets.values():
        expressions.extend(equations)
    for rules in (correlator_rules, final_derived_correlator_rules):
        for lhs, rhs in _coerce_rule_items(rules):
            if isinstance(lhs, sp.Expr):
                expressions.append(lhs)
            if isinstance(rhs, sp.Expr):
                expressions.append(rhs)
    replacements = _symbol_replacements(expressions)
    replacements.update(
        {
            symbol: replacement
            for symbol, replacement in _symbol_replacements_from_strings(expression_strings).items()
            if symbol not in replacements
        }
    )
    symbol_map = _symbol_map(replacements)
    degree_metadata = _degree_metadata(metadata)
    metadata_payload = {
        **metadata,
        "Name": export_name,
        "SymbolMap": symbol_map,
        "DegreeOmega": degree_metadata.get("omega"),
        "DegreeZ": degree_metadata.get("z"),
        "Degrees": degree_metadata,
    }
    support_assignments = [
        (f"{prefix}Support", _wolfram_value(support.get(key, []), replacements)) for key, _, prefix in _SUPPORT_SECTORS
    ]
    support_fields = [(key, f"{prefix}Support") for key, _, prefix in _SUPPORT_SECTORS]
    return _categorized_export(
        export_name,
        "Generated by loop_equations from already-computed data.",
        {
            "metadata": (
                "loopEquationMetadata",
                _wolfram_association(metadata_payload, replacements=replacements),
                "",
            ),
            "equations": _equations_category(typed_equation_sets, replacements, computed_sets=typed_equation_sets),
            "correlators": _correlators_category(
                correlator_rules, final_derived_correlator_rules, replacements, rule_separator="\n"
            ),
            "spectral_curves": _spectral_category(
                polynomial,
                {
                    "DegreeOmega": degree_metadata.get("omega"),
                    "DegreeZ": degree_metadata.get("z"),
                    "Degrees": degree_metadata,
                    "Convention": metadata.get("convention") or metadata.get("weight_convention"),
                },
                replacements,
            ),
            "support": (
                "loopEquationSupport",
                _wolfram_fields(support_fields),
                _assignments(support_assignments) + "\n",
            ),
            "diagnostics": (
                "loopEquationDiagnostics",
                _wolfram_association(diagnostics, replacements=replacements),
                "",
            ),
        },
    )


def wolfram_curve_json_export_strings(
    path: str | Path,
    *,
    name: str | None = None,
    model: str | None = None,
) -> dict[Path, str]:
    """Render a categorized Wolfram export from a saved spectral-curve JSON artifact."""
    payload = _curve_json_payload(path, name=name, model=model)
    return wolfram_computed_data_export_strings(
        name=payload["name"],
        spectral_polynomial=payload["spectral_polynomial"],
        metadata=payload["metadata"],
    )


def write_wolfram_export(result: dict[str, Any], path: str | Path) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(wolfram_export_string(result), encoding="utf-8")
    return output_path


def _write_wolfram_files(root: Path, files: dict[Path, str]) -> dict[str, Path]:
    written: dict[str, Path] = {}
    for relative_path, text in files.items():
        output_path = root / relative_path
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(text, encoding="utf-8")
        written[str(relative_path)] = output_path
    for category in WOLFRAM_DATA_CATEGORIES:
        (root / category).mkdir(parents=True, exist_ok=True)
    return written


def write_wolfram_data_export(
    result: dict[str, Any],
    output_dir: str | Path,
    *,
    name: str | None = None,
) -> dict[str, Path]:
    """Write a categorized Wolfram data tree under ``output_dir``."""
    root = Path(output_dir)
    return _write_wolfram_files(root, wolfram_data_export_strings(result, name=name))


def write_wolfram_curve_json_export(
    path: str | Path,
    output_dir: str | Path,
    *,
    name: str | None = None,
    model: str | None = None,
) -> dict[str, Path]:
    """Write a categorized Wolfram data tree from a saved spectral-curve JSON artifact."""
    root = Path(output_dir)
    return _write_wolfram_files(root, wolfram_curve_json_export_strings(path, name=name, model=model))


__all__ = [
    "WOLFRAM_DATA_CATEGORIES",
    "split_support_presentation_payload",
    "support_presentation_payload",
    "wolfram_computed_data_export_strings",
    "wolfram_curve_json_export_strings",
    "wolfram_data_export_strings",
    "wolfram_export_string",
    "write_wolfram_curve_json_export",
    "write_wolfram_data_export",
    "write_wolfram_export",
]
