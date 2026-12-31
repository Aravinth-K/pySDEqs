"""Exact simultaneous substitutions, including high-degree polynomial inputs."""

import pytest
import sympy as sp

import loop_equations.variables as variables


@pytest.mark.parametrize("kind", ["high_power", "overlapping_powers", "distinct_powers", "many_factors"])
def test_large_polynomial_substitution_avoids_cartesian_products(monkeypatch, kind):
    x, y, a, b = sp.symbols("x y a b")
    if kind == "high_power":
        equation, rules = x**32, {x: 1 + a + b}
    elif kind == "overlapping_powers":
        equation, rules = x**12 * y**9, {x: 1 + a + b, y: 1 + a + b}
    elif kind == "distinct_powers":
        equation, rules = x**12 * y**9, {x: 1 + a + b, y: 1 + a - b}
    else:
        symbols = sp.symbols("x0:16")
        equation, rules = sp.Mul(*symbols), {symbol: 1 + a + b for symbol in symbols}
    expected = sp.expand(equation.xreplace(rules))

    def no_cartesian_product(*args):
        pytest.fail("large substitution enumerated a Cartesian product of repeated terms")

    monkeypatch.setattr(variables, "product", no_cartesian_product)
    actual = variables.substitute_and_expand([equation], rules)[0]
    assert sp.srepr(actual) == sp.srepr(expected)


def test_large_power_of_a_monomial_uses_one_factor(monkeypatch):
    x, a, b = sp.symbols("x a b")
    original_product = variables.product

    def bounded_product(*choices):
        assert len(choices) == 1
        return original_product(*choices)

    monkeypatch.setattr(variables, "product", bounded_product)
    actual = variables.substitute_and_expand([x**1000], {x: -2 * a * b})[0]
    assert actual == 2**1000 * a**1000 * b**1000


def test_large_substitutions_are_simultaneous_and_preserve_symbol_identity():
    x, y = sp.symbols("x y")
    a = sp.Symbol("a")
    positive_a = sp.Symbol("a", positive=True)
    rules = {x: x + y + a + positive_a, y: x - positive_a}
    equations = [sp.Pow(x, 8, evaluate=False) * y**3, x + y]
    actual = variables.substitute_and_expand(equations, rules)
    expected = [sp.expand(equation.xreplace(rules)) for equation in equations]
    assert [sp.srepr(equation) for equation in actual] == [sp.srepr(equation) for equation in expected]


def test_unevaluated_product_uses_the_generic_substitution():
    x, a, b = sp.symbols("x a b")
    equation = sp.Mul(x, x, evaluate=False)
    rules = {x: 1 + a + b}
    with pytest.warns(UserWarning, match="generic sp.expand substitution"):
        actual = variables.substitute_and_expand([equation], rules)[0]
    assert sp.srepr(actual) == sp.srepr(sp.expand(equation.xreplace(rules)))
