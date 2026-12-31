"""Exact conversions between SymPy expressions, term dictionaries and FLINT.

:class:`PolynomialSpace` fixes an ordered sequence of generators. The key
of a term dictionary is an exponent tuple in that order. FLINT contexts
use positional names (``x0, x1, ...``) so that distinct symbols with the
same printed name, such as two Dummies, remain distinct. Generator and
monomial order matter for the leading terms and signs of FLINT factors.

``terms`` reads expanded polynomials over QQ without building a SymPy
``Poly``. It accepts negative integer exponents in Laurent mode. The
FLINT conversions can also evaluate unexpanded sums, products and
powers. Callers must report a fallback when a conversion returns
``None``. In the other direction, ``to_expr`` produces the same structure
as ``sp.expand`` for equality checks, deduplication and ``count_ops``.

Scale conventions matter when comparing equations.

* ``clear_denominators`` multiplies by the positive least common multiple
  of the coefficient denominators. ``cleared_numerator`` also clears
  negative powers in expanded Laurent input. Both preserve sign and
  leave integer content in place.
* ``primitive`` and ``fmpz_mpoly.primitive()`` extract nonnegative content,
  keeping the sign of the primitive part.
* ``term_content()`` gives the common monomial over QQ and includes
  positive integer content over ZZ. FLINT's ``factor()`` normalizes the
  leading coefficient of each factor to be positive.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from math import gcd, lcm
from typing import Any

import sympy as sp
from flint import fmpq, fmpq_mpoly, fmpq_mpoly_ctx, fmpz, fmpz_mpoly, fmpz_mpoly_ctx
from sympy.core.add import _addsort
from sympy.core.mul import _mulsort

Monomial = tuple[int, ...]
Terms = dict[Monomial, sp.Rational]

#: FLINT monomial orderings.
_ORDERINGS = frozenset({"lex", "deglex", "degrevlex"})

_ONE = sp.S.One
_ZERO = sp.S.Zero
# Rational from a reduced (p, q > 0) pair without re-running the gcd (SymPy >= 1.13).
_rational_from_coprime = getattr(sp.Rational, "from_coprime_ints", sp.Rational)


def mpoly_context(nvars: int, ordering: str = "lex", *, integer: bool = False) -> Any:
    """The FLINT context over QQ (or ZZ) with generators named ``x0 .. x{nvars-1}``.

    python-flint caches contexts by ``(names, ordering)``, so this returns the
    same object for the same ``(nvars, ordering, integer)``.
    """
    factory = fmpz_mpoly_ctx if integer else fmpq_mpoly_ctx
    return factory.get(("x", nvars), ordering)


class PolynomialSpace:
    """Polynomials and Laurent polynomials over QQ in distinct commutative symbols.

    Generator ``gens[i]`` corresponds to position ``i`` in exponent tuples and
    the FLINT context. The FLINT monomial ordering (``lex``, ``deglex`` or
    ``degrevlex``) leaves the SymPy expression unchanged.
    """

    def __init__(self, gens: Iterable[sp.Symbol], ordering: str = "lex"):
        gens = tuple(gens)
        if ordering not in _ORDERINGS:
            raise ValueError(f"unknown monomial ordering {ordering!r}")
        index: dict[sp.Symbol, int] = {}
        for position, gen in enumerate(gens):
            if not isinstance(gen, sp.Symbol) or not gen.is_commutative:
                raise TypeError(f"generators must be commutative Symbols, got {gen!r}")
            if gen in index:
                raise ValueError(f"duplicate generator {gen!r}")
            index[gen] = position
        self.gens = gens
        self.index = index
        self.ordering = ordering
        # Cache each generator power by its position and exponent.
        self._factor_exponents: dict[sp.Expr, tuple[int, int]] = {gen: (i, 1) for gen, i in index.items()}
        # (position, exponent) -> the canonical power Expr, for the builder.
        self._powers: dict[tuple[int, int], sp.Expr] = {(i, 1): gen for gen, i in index.items()}

    def __repr__(self) -> str:
        return f"PolynomialSpace({list(self.gens)!r}, ordering={self.ordering!r})"

    @property
    def nvars(self) -> int:
        return len(self.gens)

    @property
    def fmpq_context(self) -> Any:
        return mpoly_context(len(self.gens), self.ordering)

    @property
    def fmpz_context(self) -> Any:
        return mpoly_context(len(self.gens), self.ordering, integer=True)

    def terms(self, expr: sp.Expr, *, laurent: bool = False) -> Terms | None:
        """Map exponent tuples to rational coefficients, or return ``None`` for unsupported input.

        The expression must be expanded. Use ``laurent=True`` to allow
        negative integer exponents such as the power of ``t3`` in ``x/t3``.
        """
        return self._walk(expr, laurent)[0]

    def cleared_numerator(self, expr: sp.Expr) -> dict[Monomial, int] | None:
        """Integer terms of ``sp.expand(sp.fraction(sp.together(expr))[0])``, or ``None``.

        For expanded Laurent input, multiply by the smallest monomial
        clearing negative powers and the lcm of coefficient denominators.
        The numerator of ``together`` can depend on expression structure,
        so leave unexpanded quotients and non-monomial denominators to
        the caller.
        """
        cleared = self._clear_monomial_denominator(expr)
        if cleared is None:
            return None
        terms, _ = cleared
        denominator = lcm(*(c.q for c in terms.values())) if terms else 1
        return {m: c.p * (denominator // c.q) for m, c in terms.items()}

    def to_laurent_fmpq_mpoly(self, expr: sp.Expr) -> tuple[Any, Monomial] | None:
        """Return ``(poly, shift)`` with ``expr == poly / x**shift`` for Laurent input over QQ.

        ``shift`` is the least nonnegative exponent vector that clears all
        negative powers. FLINT also evaluates unexpanded expressions with
        monomial denominators such as ``(4*t2 - 2*t3*z - 4)/(3*t3)``.
        Use ``to_expr(poly, monomial_denominator=shift)`` to convert back.
        Unsupported input such as ``x/(1 + y)`` returns ``None``.
        """
        cleared = self._clear_monomial_denominator(expr)
        if cleared is not None:
            terms, monomial_denominator = cleared
            return self.from_terms(terms), monomial_denominator
        pair = self._evaluate_laurent(expr)
        if pair is None:
            return None
        poly, shift = pair
        if poly.is_zero():
            return poly, (0,) * len(self.gens)
        # Drop the monomial factor poly shares with the denominator.
        content = [int(e) for e in poly.term_content().monoms()[0]]
        common = [min(c, s) for c, s in zip(content, shift, strict=True)]
        if any(common):
            poly = poly / self._monomial(common)
            shift = [s - c for s, c in zip(shift, common, strict=True)]
        return poly, tuple(shift)

    def to_fmpq_mpoly(self, expr: sp.Expr) -> Any | None:
        """Evaluate a polynomial in the generators in :attr:`fmpq_context`.

        Accept unexpanded polynomial input. Return ``None`` on unsupported expressions.
        """
        terms = self.terms(expr)
        if terms is not None:
            return self.from_terms(terms)
        return self._evaluate(expr)

    def to_fmpz_mpoly(self, expr: sp.Expr) -> tuple[int, Any] | None:
        """``(denominator, fmpz_mpoly)`` with ``fmpz_mpoly == denominator * expr``.

        ``denominator`` is the lcm of the coefficient denominators, exactly
        ``Poly.clear_denoms(convert=True)``. ``None`` as for :meth:`to_fmpq_mpoly`.
        """
        terms = self.terms(expr)
        if terms is None:
            poly = self._evaluate(expr)
            if poly is None:
                return None
            terms = dict(zip(poly.monoms(), poly.coeffs(), strict=True))
        denominator, integer_terms = clear_denominators(terms)
        return denominator, self.from_terms(integer_terms, integer=True)

    def from_terms(self, terms: Mapping[Monomial, Any], *, integer: bool = False) -> Any:
        """Build a FLINT polynomial from a term dictionary.

        Coefficients may be SymPy Rationals, ints, ``fmpz``/``fmpq`` or
        ``Fraction``. Set ``integer=True`` for integral input to get an ``fmpz_mpoly``.
        """
        if integer:
            return self.fmpz_context.from_dict({m: _flint_integer(c) for m, c in terms.items()})
        return self.fmpq_context.from_dict({m: _flint_rational(c) for m, c in terms.items()})

    def to_expr(self, data: Mapping[Monomial, Any] | Any, *, monomial_denominator: Monomial | None = None) -> sp.Expr:
        """Build a canonical expanded expression from a term dictionary or FLINT polynomial.

        Dictionaries can use negative exponents and exact rational coefficients.
        Drop zero coefficients and divide by ``x**monomial_denominator`` when
        a denominator is supplied (see :meth:`to_laurent_fmpq_mpoly`).
        """
        if isinstance(data, Mapping):
            items = data.items()
        elif isinstance(data, (fmpq_mpoly, fmpz_mpoly)):
            if data.context().nvars() != len(self.gens):
                raise ValueError("FLINT polynomial has a different number of generators")
            items = zip(data.monoms(), data.coeffs(), strict=True)
        else:
            raise TypeError(f"cannot build an Expr from {type(data).__name__}")
        if monomial_denominator is not None and any(monomial_denominator):
            shift = tuple(monomial_denominator)
            items = ((tuple(e - s for e, s in zip(m, shift, strict=True)), c) for m, c in items)
        return self._canonical_sum(items)

    def _walk(self, expr: Any, laurent: bool) -> tuple[Terms | None, dict[int, int]]:
        """Read terms and record the lowest negative exponent at each affected position."""
        if not isinstance(expr, sp.Expr):
            if isinstance(expr, int):
                expr = sp.Integer(expr)
            else:
                return None, {}
        factor_exponents = self._factor_exponents
        nvars = len(self.gens)
        out: Terms = {}
        lowest: dict[int, int] = {}
        for term in expr.args if expr.is_Add else (expr,):
            if term.is_Mul:
                factors = term.args
                coeff = factors[0]
                if coeff.is_Number:  # a canonical Mul leads with its numeric coefficient
                    if not coeff.is_Rational:
                        return None, {}
                    factors = factors[1:]
                else:
                    coeff = _ONE
            elif term.is_Rational:
                coeff, factors = term, ()
            else:
                coeff, factors = _ONE, (term,)
            exponents = [0] * nvars
            negative = False
            for factor in factors:
                found = factor_exponents.get(factor)
                if found is None:
                    found = self._generator_power(factor)
                    if found is None:
                        return None, {}
                position, exponent = found
                if exponent < 0:
                    if not laurent:
                        return None, {}
                    negative = True
                exponents[position] += exponent
            if negative:
                for position, exponent in enumerate(exponents):
                    if exponent < lowest.get(position, 0):
                        lowest[position] = exponent
            key = tuple(exponents)
            previous = out.get(key)
            if previous is None:
                if coeff:
                    out[key] = coeff
            else:  # only for non-canonical input with repeated monomials
                total = previous + coeff
                if total:
                    out[key] = total
                else:
                    del out[key]
        return out, lowest

    def _clear_monomial_denominator(self, expr: Any) -> tuple[Terms, Monomial] | None:
        """Laurent walk, then multiply by the smallest monomial clearing every negative exponent."""
        terms, lowest = self._walk(expr, True)
        if terms is None:
            return None
        shift = [0] * len(self.gens)
        for position, exponent in lowest.items():
            shift[position] = -exponent
        if lowest:
            terms = {tuple(e + s for e, s in zip(m, shift, strict=True)): c for m, c in terms.items()}
        return terms, tuple(shift)

    def _generator_power(self, factor: sp.Expr) -> tuple[int, int] | None:
        """``(position, exponent)`` of ``gen**exponent`` (integer exponent), else ``None``."""
        if not factor.is_Pow:
            return None
        base, exponent = factor.args
        position = self.index.get(base)
        if position is None or not exponent.is_Integer:
            return None
        found = (position, int(exponent))
        self._factor_exponents[factor] = found
        return found

    def _evaluate(self, expr: sp.Expr) -> Any | None:
        """Exact FLINT evaluation of an (unexpanded) polynomial expression tree."""
        if not isinstance(expr, sp.Expr):
            return None
        terms = self.terms(expr)
        if terms is not None:
            return self.from_terms(terms)
        if expr.is_Add or expr.is_Mul:
            parts = [self._evaluate(arg) for arg in expr.args]
            if any(part is None for part in parts):
                return None
            result = parts[0]
            for part in parts[1:]:
                result = result + part if expr.is_Add else result * part
            return result
        if expr.is_Pow:
            base, exponent = expr.args
            if not exponent.is_Integer or exponent < 0:
                return None
            base_poly = self._evaluate(base)
            return None if base_poly is None else base_poly ** int(exponent)
        return None

    def _evaluate_laurent(self, expr: Any) -> tuple[Any, list[int]] | None:
        """Exact FLINT evaluation of a Laurent expression tree as ``(poly, monomial denominator)``."""
        if not isinstance(expr, sp.Expr):
            return None
        cleared = self._clear_monomial_denominator(expr)
        if cleared is not None:
            return self.from_terms(cleared[0]), list(cleared[1])
        if expr.is_Add or expr.is_Mul:
            parts = [self._evaluate_laurent(arg) for arg in expr.args]
            if any(part is None for part in parts):
                return None
            poly, shift = parts[0]
            for part, part_shift in parts[1:]:
                if expr.is_Mul:
                    poly = poly * part
                    shift = [a + b for a, b in zip(shift, part_shift, strict=True)]
                else:
                    common = [max(a, b) for a, b in zip(shift, part_shift, strict=True)]
                    poly = poly * self._monomial([c - a for c, a in zip(common, shift, strict=True)]) + part * (
                        self._monomial([c - b for c, b in zip(common, part_shift, strict=True)])
                    )
                    shift = common
            return poly, shift
        if expr.is_Pow:
            base, exponent = expr.args
            if not exponent.is_Integer:
                return None
            pair = self._evaluate_laurent(base)
            if pair is None:
                return None
            poly, shift = pair
            power = int(exponent)
            if power < 0:  # invert a single term c*x**m / x**shift -> (1/c)*x**shift / x**m
                if len(poly) != 1:
                    return None
                (monomial,), (coefficient,) = poly.monoms(), poly.coeffs()
                poly = self.fmpq_context.from_dict({tuple(shift): 1 / coefficient})
                shift = [int(e) for e in monomial]
                power = -power
            return poly**power, [e * power for e in shift]
        return None

    def _monomial(self, exponents: Iterable[int]) -> Any:
        return self.fmpq_context.from_dict({tuple(exponents): 1})

    def _power(self, position: int, exponent: int) -> sp.Expr:
        power = self._powers.get((position, exponent))
        if power is None:
            exponent = int(exponent)  # FLINT exponents arrive as fmpz
            power = sp.Pow(self.gens[position], exponent)
            self._powers[(position, exponent)] = power
        return power

    def _canonical_sum(self, items: Iterable[tuple[Monomial, Any]]) -> sp.Expr:
        """Construct a canonical sum of distinct monomials without calling ``flatten``.

        With nonzero rational coefficients and distinct commutative
        generators, no like terms remain to combine. SymPy orders each
        product by placing its coefficient first, omitting a unit
        coefficient. The constant term precedes the sorted terms of the sum.

        For large sums, rank the distinct factors once. ``Basic.compare``
        orders products by arity and then lexicographically by arguments,
        so tuples of ranks give the same order without repeatedly comparing
        the same powers and symbols.
        """
        power = self._power
        constant = None
        terms = []
        products = []
        for monomial, coefficient in items:
            c = _sympy_rational(coefficient)
            if not c:
                continue
            factors = [power(position, e) for position, e in enumerate(monomial) if e]
            if not factors:
                constant = c if constant is None else constant + c
                continue
            if c is _ONE and len(factors) == 1:
                terms.append(factors[0])
            else:
                products.append((c, factors))
        if len(products) < 64:
            for c, factors in products:
                if len(factors) > 1:
                    _mulsort(factors)
                if c is not _ONE:
                    factors.insert(0, c)
                terms.append(sp.Mul._from_args(factors, True))
            _addsort(terms)
        else:
            atoms = set()
            for c, factors in products:
                atoms.update(factors)
                if c is not _ONE:
                    atoms.add(c)
            ordered_atoms = list(atoms)
            _addsort(ordered_atoms)
            ranks = {atom: rank for rank, atom in enumerate(ordered_atoms)}
            rank = ranks.__getitem__
            ranked_products = []
            for c, factors in products:
                factors.sort(key=rank)
                if c is not _ONE:
                    factors.insert(0, c)
                ranked_products.append((len(factors), tuple(map(rank, factors)), factors))
            ranked_products.sort(key=lambda item: item[:2])
            sorted_products = [sp.Mul._from_args(factors, True) for _, _, factors in ranked_products]
            # All Muls have the same class order. Sort one representative with
            # the lone powers/Symbols (Dummies need not precede Mul), then splice
            # in the complete Mul block at that position.
            representative = sorted_products[0]
            terms.append(representative)
            _addsort(terms)
            position = terms.index(representative)
            terms[position : position + 1] = sorted_products
        if constant is not None and constant:
            terms.insert(0, constant)
        if not terms:
            return _ZERO
        if len(terms) == 1:
            return terms[0]
        return sp.Add._from_args(terms, True)


def clear_denominators(terms: Mapping[Monomial, Any]) -> tuple[int, dict[Monomial, int]]:
    """Apply ``Poly.clear_denoms(convert=True)`` to a term dictionary.

    Return the positive lcm of the denominators and the terms multiplied
    by it, preserving the sign and integer content.
    """
    rationals = {m: _python_fraction_parts(c) for m, c in terms.items()}
    denominator = lcm(*(q for _, q in rationals.values())) if rationals else 1
    return denominator, {m: p * (denominator // q) for m, (p, q) in rationals.items() if p}


def primitive(terms: Mapping[Monomial, Any]) -> tuple[sp.Rational, Terms]:
    """Return the rational content and a signed primitive term dictionary.

    The content is gcd(numerators) / lcm(denominators), or zero for the
    zero polynomial. The primitive part has coprime integer coefficients.
    A constant such as ``-3/2`` gives ``(3/2, {(): -1})`` with no generators.
    """
    rationals = {m: _python_fraction_parts(c) for m, c in terms.items()}
    rationals = {m: pq for m, pq in rationals.items() if pq[0]}
    if not rationals:
        return _ZERO, {}
    numerator_gcd = gcd(*(p for p, _ in rationals.values()))
    denominator = lcm(*(q for _, q in rationals.values()))
    content = sp.Rational(numerator_gcd, denominator)
    return content, {m: sp.Integer((p * (denominator // q)) // numerator_gcd) for m, (p, q) in rationals.items()}


def coefficients_by_power(poly: Any, position: int) -> list[Any]:
    """Split a FLINT polynomial by powers of generator ``position``.

    Return ``[C_0, ..., C_d]`` including zeros, where ``poly == sum C_k * x_position**k``.
    Each coefficient remains in the same FLINT context and is independent
    of the selected generator. Substitution and exact division avoid a
    Python loop over individual terms.
    """
    degree = poly.degrees()[position]
    if degree <= 0:
        return [poly]
    generator = poly.context().gen(position)
    coefficients = []
    remainder = poly
    for _ in range(degree):
        coefficient = remainder.subs({position: 0})
        coefficients.append(coefficient)
        remainder = (remainder - coefficient) / generator
    coefficients.append(remainder)
    return coefficients


def matches_resolvent_normalization(
    poly: fmpq_mpoly,
    omega_index: int,
    z_index: int,
    normalization: int | sp.Rational = 1,
) -> bool:
    """Check the leading equation at infinity for ``omega ~ normalization/z``.

    A term ``z**a * omega**b`` contributes to order ``a - b``. At the largest
    such order the sum must vanish identically in all couplings and moduli.
    A repeated root of this equation may still require further branch checks.
    """
    mass = sp.sympify(normalization)
    if not isinstance(mass, sp.Rational) or not mass:
        raise ValueError("resolvent normalization must be a nonzero exact rational")
    if omega_index == z_index:
        raise ValueError("resolvent and spectral parameter must be distinct")
    weight = _flint_rational(mass)
    top = None
    diagonal: dict[Monomial, fmpq] = {}
    for monomial, coefficient in poly.terms():
        power = int(monomial[omega_index])
        order = int(monomial[z_index]) - power
        if top is None or order > top:
            top = order
            diagonal.clear()
        if order == top:
            key = tuple(int(e) for i, e in enumerate(monomial) if i != omega_index and i != z_index)
            diagonal[key] = diagonal.get(key, 0) + coefficient * weight**power
    return bool(diagonal) and not any(diagonal.values())


def _python_fraction_parts(c: Any) -> tuple[int, int]:
    """``(numerator, denominator)`` as Python ints for any exact rational type."""
    if isinstance(c, sp.Rational):
        return int(c.p), int(c.q)
    if isinstance(c, int):
        return c, 1
    return int(c.numerator), int(c.denominator)


def _sympy_rational(c: Any) -> sp.Rational:
    if isinstance(c, sp.Rational):
        return c
    if isinstance(c, int):
        return sp.Integer(c)
    # fmpz/fmpq and Fraction values are already in lowest terms with a
    # positive denominator.
    return _rational_from_coprime(int(c.numerator), int(c.denominator))


def _flint_rational(c: Any) -> Any:
    if isinstance(c, sp.Rational):
        return int(c.p) if c.q == 1 else fmpq(int(c.p), int(c.q))
    if isinstance(c, (int, fmpz, fmpq)):
        return c
    return fmpq(int(c.numerator), int(c.denominator))


def _flint_integer(c: Any) -> Any:
    if isinstance(c, (int, fmpz)):
        return c
    p, q = _python_fraction_parts(c)
    if q != 1:
        raise ValueError(f"non-integral coefficient {c} for an integer polynomial")
    return p
