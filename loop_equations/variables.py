from __future__ import annotations

import warnings
from collections.abc import Iterable, Mapping, Sequence
from functools import lru_cache
from itertools import product
from typing import Any

import sympy as sp

WORD_SEPARATOR = "_"
WORD_MARKER = "__"


Word = tuple[Any, ...]


def _encode_index(index: Any) -> str:
    return str(index)


def _decode_index(token: str) -> Any:
    try:
        return int(token)
    except ValueError:
        return token


def as_word(word: Iterable[Any] | None) -> Word:
    """Normalize a nullable iterable of indices to a word tuple."""
    if word is None:
        return ()
    return tuple(word)


def loop_symbol(base: str | sp.Symbol, word: Iterable[Any] | None = None) -> sp.Symbol:
    """Return the SymPy symbol used for a loop variable.

    Empty resolvent words are represented by the bare base symbol. Non-empty
    words use a reversible ASCII encoding, e.g. ``omega__1_2``.
    """

    base_name = str(base)
    resolved = as_word(word)
    if not resolved:
        return sp.Symbol(base_name)
    suffix = WORD_SEPARATOR.join(_encode_index(part) for part in resolved)
    return sp.Symbol(f"{base_name}{WORD_MARKER}{suffix}")


def resolvent_symbol(base: str | sp.Symbol, word: Iterable[Any] | None = None) -> sp.Symbol:
    """Return a resolvent loop-variable symbol for ``base`` and ``word``."""
    return loop_symbol(base, word)


def correlator_symbol(base: str | sp.Symbol, word: Iterable[Any] | None = None) -> sp.Expr:
    """Return a correlator symbol, using ``1`` for the empty correlator word."""
    resolved = as_word(word)
    if not resolved:
        return sp.Integer(1)
    return loop_symbol(base, resolved)


@lru_cache(maxsize=8192)
def parse_loop_symbol(symbol: sp.Expr) -> tuple[str, Word] | None:
    """Decode a symbol produced by :func:`loop_symbol` into ``(base, word)``.

    Cached: symbols are immutable/hashable and the decode is a pure function of
    the name, so this is the cheap root for the level/depth scans that run in the
    closure-driver and correlator-solver inner loops (it dominated the pure-Python
    profile of the symbolic runs).
    """
    if not isinstance(symbol, sp.Symbol):
        return None
    name = str(symbol)
    if WORD_MARKER not in name:
        return name, ()
    base, suffix = name.split(WORD_MARKER, 1)
    if suffix == "":
        return base, ()
    return base, tuple(_decode_index(part) for part in suffix.split(WORD_SEPARATOR))


def symbol_depth(symbol: sp.Expr, base: str | sp.Symbol | None = None) -> int | None:
    """Return the encoded word length for a loop symbol, optionally filtered by base."""
    parsed = parse_loop_symbol(symbol)
    if parsed is None:
        return None
    parsed_base, word = parsed
    if base is not None and parsed_base != str(base):
        return None
    return len(word)


def expression_symbols(exprs: sp.Expr | Iterable[sp.Expr]) -> list[sp.Symbol]:
    """Return all free symbols in canonical SymPy order."""
    if isinstance(exprs, sp.Expr):
        values = [exprs]
    else:
        values = list(exprs)
    symbols: set[sp.Symbol] = set()
    for expr in values:
        symbols.update(sp.sympify(expr).free_symbols)
    return canonical_variable_sort(symbols)


def expression_loop_symbols(
    exprs: sp.Expr | Iterable[sp.Expr],
    bases: Sequence[str | sp.Symbol] | None = None,
) -> list[sp.Symbol]:
    """Return free symbols that are encoded loop variables (of ``bases``, if given), canonically sorted."""
    values = [exprs] if isinstance(exprs, sp.Expr) else list(exprs)
    base_names = None if bases is None else {str(base) for base in bases}
    symbols: set[sp.Symbol] = set()
    for expr in values:
        for symbol in sp.sympify(expr).free_symbols:
            parsed = parse_loop_symbol(symbol)
            if parsed is not None and (base_names is None or parsed[0] in base_names):
                symbols.add(symbol)
    return canonical_variable_sort(symbols)


def is_expanded_polynomial(expr: Any, *, laurent: bool = False) -> bool:
    """Whether ``expr`` is the canonical expanded form of a polynomial over QQ.

    That is a sum of terms ``c * x1**k1 * x2**k2 ...`` -- ``c`` a Rational,
    the ``xi`` distinct commutative Symbols, the ``ki`` positive integers
    (any nonzero integers with ``laurent=True``) -- each term a ``Mul`` exactly
    as the constructor builds it: a leading Rational other than 0 and 1, then
    the powers in SymPy's canonical order. ``sp.expand`` is the identity on
    it (it rebuilds an Add only when one of its terms changes), so callers
    skip re-expanding it; on the Adds the solver builds (``sp.expand``, the
    ``Add``/``Mul`` constructors, the FLINT bridge) the terms are also distinct
    and sorted, and the term-reading replicas (``count_ops``, ``collect``,
    ``coeff``, ``degree``) read it term by term. The ONE such predicate of the
    package; a linear scan.
    """
    if not isinstance(expr, sp.Expr) or expr.is_commutative is not True:
        return False
    in_order: set[tuple[int, int]] = set()  # factor pairs (by id) already seen in canonical order
    for term in expr.args if expr.is_Add else (expr,):
        if term.is_Rational or term.is_Symbol:
            continue
        if term.is_Mul:
            factors = term.args
            if factors[0].is_Rational:
                if factors[0].q == 1 and factors[0].p in (0, 1):
                    return False
                factors = factors[1:]
        else:
            factors = (term,)
        previous = None
        bases: set[sp.Expr] = set()
        for factor in factors:
            if factor.is_Symbol:
                base = factor
            elif factor.is_Pow:
                base, exponent = factor.args
                if not (base.is_Symbol and exponent.is_Integer) or exponent.p in (0, 1):
                    return False
                if exponent.p < 0 and not laurent:
                    return False
            else:
                return False
            if base in bases:
                return False
            bases.add(base)
            if previous is not None:
                pair = (id(previous), id(factor))
                if pair not in in_order:
                    if previous.compare(factor) >= 0:
                        return False
                    in_order.add(pair)
            previous = factor
    return True


def substitute_and_expand(
    equations: Iterable[sp.Expr], rules: Mapping[sp.Symbol, sp.Expr]
) -> list[sp.Expr]:
    """``[sp.expand(eq.xreplace(rules)) for eq in equations]``, distributed term by term.

    For an expanded polynomial equation and expanded polynomial right-hand sides
    (see :func:`is_expanded_polynomial`), only the terms mentioning a rule symbol
    are multiplied out. Small products use the ``Add``/``Mul`` constructors;
    larger ones use exact polynomial arithmetic to avoid enumerating exponentially
    many repeated terms from powers of sums. Each result is the identical
    canonical expression, without re-expanding the untouched terms.
    Any other input takes the generic ``sp.expand`` route,
    with a warning (it is several times slower).
    """
    rule_map = dict(rules)
    rule_terms: dict[sp.Symbol, tuple[sp.Expr, ...]] | None = None
    if all(isinstance(lhs, sp.Symbol) and is_expanded_polynomial(rhs) for lhs, rhs in rule_map.items()):
        rule_terms = {lhs: sp.Add.make_args(rhs) for lhs, rhs in rule_map.items()}
    out: list[sp.Expr] = []
    generic = 0
    for equation in equations:
        if rule_terms is not None and is_expanded_polynomial(equation):
            out.append(_distribute_rule_terms(equation, rule_terms, rule_map))
        else:
            generic += 1
            out.append(sp.expand(equation.xreplace(rule_map)))
    if generic:
        warnings.warn(
            f"substitute_and_expand: {generic} of {len(out)} equations (or the rules) are not expanded "
            "rational polynomials; fell back to the generic sp.expand substitution",
            stacklevel=2,
        )
    return out


def _distribute_rule_terms(
    expr: sp.Expr,
    rule_terms: Mapping[sp.Symbol, tuple[sp.Expr, ...]],
    rule_map: Mapping[sp.Symbol, sp.Expr],
) -> sp.Expr:
    out: list[sp.Expr] = []
    for term in sp.Add.make_args(expr):
        kept: list[sp.Expr] = []
        choices: list[tuple[sp.Expr, ...]] = []
        combinations = 1
        for factor in sp.Mul.make_args(term):
            if factor in rule_terms:
                terms, exponent = rule_terms[factor], 1
            elif factor.is_Pow and factor.base in rule_terms:
                terms, exponent = rule_terms[factor.base], int(factor.exp)
            else:
                kept.append(factor)
                continue
            if len(terms) == 1:
                # A monomial to a large power needs just one product factor.
                choices.append((terms[0] ** exponent,))
                continue
            # Saturate the estimate: even a binomial to power seven exceeds
            # this limit. Never build an exponent-sized list or integer first.
            combinations *= len(terms) ** min(exponent, 7)
            if combinations > 64:
                break
            choices.extend([terms] * exponent)
        if combinations > 64:
            # The local import avoids the variables <-> solver import cycle.
            # FLINT combines duplicates during multiplication/exponentiation,
            # including overlapping replacements in multiple different powers.
            from .solver.poly_bridge import PolynomialSpace

            replaced = term.xreplace(rule_map)
            space = PolynomialSpace(sorted(replaced.free_symbols, key=sp.default_sort_key))
            polynomial = space.to_fmpq_mpoly(replaced)
            out.append(space.to_expr(polynomial) if polynomial is not None else sp.expand(replaced))
            continue
        if not choices:
            out.append(term)
            continue
        out.extend(sp.Mul(*kept, *combination) for combination in product(*choices))
    return sp.Add(*out)


def canonical_variable_sort(vars_: Iterable[sp.Expr]) -> list[sp.Expr]:
    """Deduplicate variables and sort them with SymPy's canonical ordering."""
    return sorted(dict.fromkeys(vars_), key=lambda item: sp.default_sort_key(item))


def compose_rules(rules: dict[sp.Expr, sp.Expr] | Sequence[tuple[sp.Expr, sp.Expr]]) -> dict[sp.Expr, sp.Expr]:
    """Compose an acyclic rule map so no right-hand side mentions a left-hand side.

    Applying the composed map once is then equivalent to applying the original
    map to a fixpoint. Cyclic maps are returned partially composed after the
    pass bound is hit.
    """
    mapping = dict(rules)
    if not mapping:
        return mapping
    lhs_symbols = {lhs for lhs in mapping if isinstance(lhs, sp.Symbol)}
    for _ in range(max(1, len(mapping) + 1)):
        stale = {
            lhs: rhs for lhs, rhs in mapping.items() if isinstance(rhs, sp.Expr) and rhs.free_symbols & lhs_symbols
        }
        if not stale:
            break
        for lhs, rhs in stale.items():
            mapping[lhs] = sp.expand(rhs.xreplace(mapping))
    return mapping
